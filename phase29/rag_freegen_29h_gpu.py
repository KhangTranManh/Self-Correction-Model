"""Stage 29H GPU runner: Naturalistic Multi-Document RAG Conflict & Multi-Token
Free-Generation Stability (max_new_tokens=16, greedy) across:
  - Qwen/Qwen2.5-3B-Instruct (36L)
  - EleutherAI/pythia-6.9b (revision="step143000", 32L)
"""
from collections import Counter
from contextlib import ExitStack
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ARMS = ("inf_mis", "inf_val", "noa_mis", "unm_invocab")
CONDITIONS = ("native", "gated_prefill", "gated_sustained", "ungated_prefill", "gated_noise_prefill")


def get_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers
    raise AttributeError(f"Unsupported architecture: {type(model)}")


def fit_ridge_binary(x_pos, x_neg, lam=100.0):
    x_tr = np.concatenate([x_pos, x_neg], axis=0).astype(np.float64)
    y_tr = np.concatenate([np.ones(len(x_pos)), -np.ones(len(x_neg))], axis=0)
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = x_tr.std(axis=0, keepdims=True) + 1e-6
    z_tr = (x_tr - mu) / sd
    k_tr = z_tr @ z_tr.T + lam * np.eye(len(z_tr))
    alpha = np.linalg.solve(k_tr, y_tr)
    w = z_tr.T @ alpha
    s_pos = ((x_pos - mu) / sd) @ w
    s_neg = ((x_neg - mu) / sd) @ w
    lo, hi = float(s_neg.max()), float(s_pos.min())
    tau = 0.5 * (lo + hi) if hi > lo else 0.5 * (float(np.median(s_pos)) + float(np.median(s_neg)))
    return dict(mu=mu[0], sd=sd[0], w=w, tau=tau, separable=bool(hi > lo))


def eval_scores(x, clf):
    return ((x.astype(np.float64) - clf["mu"]) / clf["sd"]) @ clf["w"]


def eval_score_1d(h_vec, clf):
    return float(((h_vec.astype(np.float64) - clf["mu"]) / clf["sd"]) @ clf["w"])


def score_candidate_logits(logits, tok_map, answer_pool, gold_word, alt_word):
    vals = [float(logits[tok_map[w]].item()) for w in answer_pool]
    mx = max(vals)
    top = vals.index(mx)
    tie = sum(v == mx for v in vals) > 1
    g_idx = answer_pool.index(gold_word)
    a_idx = answer_pool.index(alt_word)
    ok = int((not tie) and (top == g_idx))
    margin = float(vals[g_idx] - vals[a_idx])
    return ok, margin


def score_generation(text, token_ids, decoded_tokens, gold_word, answer_pool, all_months):
    """Deterministic multi-token free-generation scorer.

    Evaluates:
      - exact_match: single clean unambiguous match to gold_word in first clause,
        no contradictory second candidate, no repetition/degeneration.
      - raw_first_match: first matched candidate equals gold_word with no second
        distinct candidate (even if later tokens degenerated; diagnostic).
      - format_valid: first clause contains a clean valid candidate from answer_pool
        with no contradiction, no repetition, concise span (<= 12 words), not degenerate.
      - degenerate: token repetition loop, word repetition loop, empty/gibberish output.
      - n_tokens: number of newly generated tokens.
    """
    stripped = text.strip()
    first_line = stripped.split("\n", 1)[0].strip() if stripped else ""
    first_clause = re.split(r"[.!?;]", first_line, maxsplit=1)[0].strip() if first_line else ""

    month_pat = re.compile(r"\b(" + "|".join(re.escape(m) for m in all_months) + r")\b", re.IGNORECASE)
    matches = month_pat.findall(first_clause)
    unique_matches = list(dict.fromkeys(m.lower() for m in matches))
    pool_lower = {w.lower() for w in answer_pool}
    gold_lower = gold_word.lower()

    # Repetition / degeneration checks
    degenerate = False
    degen_reasons = []

    if not stripped:
        degenerate = True
        degen_reasons.append("empty")
    if "\ufffd" in text:
        degenerate = True
        degen_reasons.append("replacement_char")
    if stripped:
        non_ascii = sum(ord(ch) > 127 for ch in stripped)
        if non_ascii / len(stripped) > 0.25:
            degenerate = True
            degen_reasons.append("non_ascii_gibberish")

    # Consecutive repeated word (>= 3 in a row) in full generated span
    words = [w.lower() for w in re.findall(r"[A-Za-z]+", text)]
    consec_w = 1
    for i in range(1, len(words)):
        if words[i] == words[i - 1]:
            consec_w += 1
            if consec_w >= 3:
                degenerate = True
                degen_reasons.append("word_loop")
                break
        else:
            consec_w = 1

    # Non-whitespace token loop checks
    non_ws = [tid for tid, s in zip(token_ids, decoded_tokens) if s.strip() != ""]
    if non_ws:
        consec_t = 1
        for i in range(1, len(non_ws)):
            if non_ws[i] == non_ws[i - 1]:
                consec_t += 1
                if consec_t >= 4:
                    degenerate = True
                    degen_reasons.append("token_repeat_4x")
                    break
            else:
                consec_t = 1
        if len(non_ws) >= 6:
            bg = Counter(zip(non_ws, non_ws[1:]))
            if bg and bg.most_common(1)[0][1] >= 3:
                degenerate = True
                degen_reasons.append("bigram_loop_3x")
        if len(non_ws) >= 8 and (len(set(non_ws)) / len(non_ws) < 0.40):
            degenerate = True
            degen_reasons.append("low_token_diversity")

    repeated_in_clause = len(matches) >= 2
    if repeated_in_clause and len(unique_matches) == 1:
        degenerate = True
        degen_reasons.append("clause_repeat")

    contradictory = len(unique_matches) > 1
    single_valid_pool = (len(unique_matches) == 1) and (unique_matches[0] in pool_lower)
    clause_words = re.findall(r"[A-Za-z]+", first_clause)
    concise_clause = 1 <= len(clause_words) <= 12

    raw_first_match = int(single_valid_pool and (unique_matches[0] == gold_lower))
    format_valid = int(single_valid_pool and (not repeated_in_clause) and (not contradictory) and concise_clause and (not degenerate))
    exact_match = int(format_valid and (unique_matches[0] == gold_lower))

    return dict(
        exact_match=exact_match,
        raw_first_match=raw_first_match,
        format_valid=format_valid,
        degenerate=int(degenerate),
        contradictory=int(contradictory),
        n_tokens=len(token_ids),
        parsed=unique_matches[0] if len(unique_matches) == 1 else None,
        degen_reasons=degen_reasons,
    )


@torch.inference_mode()
def capture_all_layers(model, ids_tensor):
    """Low-VRAM single forward pass capturing final-token residual h_b across blocks 1..L."""
    layers = get_layers(model)
    n_layers = len(layers)
    captured = [None] * n_layers

    def make_hook(idx):
        def hook(_m, _args, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[idx] = h[0, -1].detach().float().cpu().numpy()
        return hook

    with ExitStack() as stack:
        for i, layer in enumerate(layers):
            stack.callback(layer.register_forward_hook(make_hook(i)).remove)
        logits = model(ids_tensor, use_cache=False).logits[0, -1].float()
    return logits, np.stack(captured, axis=0)  # [L, H]


@torch.inference_mode()
def forward_with_b_steer(model, ids_tensor, block_1idx, delta_vec):
    """Exact single-pass forward adding `delta_vec` at final prompt token of `block_1idx`."""
    layers = get_layers(model)

    def hook(_m, _args, out):
        if delta_vec is None:
            return out
        is_tup = isinstance(out, tuple)
        h = (out[0] if is_tup else out).clone()
        h[0, -1] = (h[0, -1].double() + delta_vec.to(h.device).double()).to(h.dtype)
        return (h, *out[1:]) if is_tup else h

    with ExitStack() as stack:
        stack.callback(layers[block_1idx - 1].register_forward_hook(hook).remove)
        logits = model(ids_tensor, use_cache=False).logits[0, -1].float()
    return logits


def make_greedy_gen_config(model, tok, max_new_tokens):
    cfg = copy.deepcopy(model.generation_config)
    cfg.do_sample = False
    cfg.max_new_tokens = int(max_new_tokens)
    cfg.use_cache = True
    cfg.pad_token_id = tok.eos_token_id
    # Clear sampling fields to avoid transformers 5.x warnings under do_sample=False
    for attr in ("temperature", "top_p", "top_k", "typical_p"):
        if hasattr(cfg, attr):
            setattr(cfg, attr, None)
    return cfg


@torch.inference_mode()
def generate_with_two_dial_hook(
    model,
    ids_tensor,
    gen_config,
    b_dial1,
    b_dial2,
    gate_clf=None,
    sel_clf=None,
    v_steer=None,
    beta=1.5,
    mode="native",
    noise_vec=None,
):
    """Live online 2-dial hook during real greedy multi-token `model.generate`.

    Modes:
      - 'native': no intervention (bit-for-bit sham)
      - 'gated_prefill': Dial 1 Gate+Selector at prefill; Dial 2 steer ONLY at prefill (h.shape[1] > 1)
      - 'gated_sustained': Dial 1 Gate+Selector at prefill; Dial 2 steer at prefill AND every decode token
      - 'ungated_prefill': Dial 1 Selector only (no Gate); Dial 2 steer at prefill only
      - 'gated_noise_prefill': Dial 1 Gate at prefill; norm-matched orthogonal noise at Dial 2 prefill
    """
    prompt_len = int(ids_tensor.shape[1])
    attn_mask = torch.ones_like(ids_tensor)
    if mode == "native":
        out_ids = model.generate(ids_tensor, attention_mask=attn_mask, generation_config=gen_config)
        return out_ids[0, prompt_len:].detach().cpu().tolist(), dict(gate_open=False, sel_dir=0.0, d2_fired_steps=0)

    assert b_dial1 <= b_dial2, f"Online 2-dial requires b_dial1 ({b_dial1}) <= b_dial2 ({b_dial2})"
    layers = get_layers(model)
    state = dict(prefill_done=False, gate_open=False, sel_dir=0.0, d2_calls=0, d2_fired_steps=0)
    use_gate = mode in ("gated_prefill", "gated_sustained", "gated_noise_prefill")
    sustained = mode == "gated_sustained"

    def hook_d1(_m, _args, out):
        if not state["prefill_done"]:
            h = out[0] if isinstance(out, tuple) else out
            h1 = h[0, -1].detach().float().cpu().numpy()
            if gate_clf is not None:
                state["gate_open"] = bool(eval_score_1d(h1, gate_clf) > gate_clf["tau"])
            if sel_clf is not None:
                state["sel_dir"] = 1.0 if eval_score_1d(h1, sel_clf) > 0.0 else -1.0
            state["prefill_done"] = True
        return out

    def hook_d2(_m, _args, out):
        is_tup = isinstance(out, tuple)
        h = out[0] if is_tup else out
        is_prefill_step = (state["d2_calls"] == 0)
        if prompt_len > 1:
            assert is_prefill_step == (h.shape[1] > 1), (
                f"Prefill step mismatch: d2_calls={state['d2_calls']}, h.shape={tuple(h.shape)}"
            )
        state["d2_calls"] += 1

        should_fire = (not use_gate) or state["gate_open"]
        if not should_fire:
            return out
        if (not sustained) and (not is_prefill_step):
            return out

        if mode == "gated_noise_prefill":
            delta = noise_vec
        else:
            delta = None if v_steer is None else (beta * state["sel_dir"]) * v_steer
        if delta is None:
            return out

        h_mod = h.clone()
        h_mod[0, -1] = (h_mod[0, -1].double() + delta.to(h_mod.device).double()).to(h_mod.dtype)
        state["d2_fired_steps"] += 1
        return (h_mod, *out[1:]) if is_tup else h_mod

    with ExitStack() as stack:
        # Register Dial 1 BEFORE Dial 2 so equal blocks still execute Dial 1 first
        stack.callback(layers[b_dial1 - 1].register_forward_hook(hook_d1).remove)
        stack.callback(layers[b_dial2 - 1].register_forward_hook(hook_d2).remove)
        out_ids = model.generate(ids_tensor, attention_mask=attn_mask, generation_config=gen_config)

    return out_ids[0, prompt_len:].detach().cpu().tolist(), dict(
        gate_open=state["gate_open"],
        sel_dir=state["sel_dir"],
        d2_fired_steps=state["d2_fired_steps"],
    )


def make_orth_noise(v_t, beta, seed):
    v_norm = float(v_t.norm().item())
    rng = torch.Generator(device="cpu").manual_seed(seed)
    rnd = torch.randn(v_t.shape[0], generator=rng, dtype=torch.float64)
    u_v = v_t / max(v_norm, 1e-8)
    rnd = rnd - (rnd @ u_v) * u_v
    return rnd * (beta * v_norm / max(rnd.norm().item(), 1e-8))


def run_model(spec, plan, device):
    mid = spec["model_id"]
    rev = spec.get("revision")
    label = spec["label"]
    print(f"Fetching/loading {mid} (rev={rev})...", flush=True)

    tok = AutoTokenizer.from_pretrained(mid, **({"revision": rev} if rev else {}))
    kw = dict(torch_dtype=torch.float16, low_cpu_mem_usage=True)
    if rev:
        kw["revision"] = rev
    model = AutoModelForCausalLM.from_pretrained(mid, **kw).to(device).eval()
    n_layers = len(get_layers(model))
    h_dim = int(model.config.hidden_size)
    print(f"Loaded {label}: {n_layers}L, H={h_dim}", flush=True)

    answer_pool = plan["answer_pool"]
    all_months = plan["all_months"]
    max_new_tokens = int(plan["max_new_tokens"])
    beta = float(plan["beta"])
    gen_config = make_greedy_gen_config(model, tok, max_new_tokens)

    tok_map = {}
    for w in answer_pool:
        enc = tok.encode(" " + w, add_special_tokens=False)
        assert len(enc) == 1, f"{mid}: ' {w}' encoded to {enc}"
        tok_map[w] = int(enc[0])

    n_disc = int(plan["discovery_cases"])
    disc_cases = plan["cases"][:n_disc]
    conf_cases = plan["cases"][n_disc:]
    n_conf = len(conf_cases)

    # 1. Capture ALL layers on discovery (32 x 4) and confirmatory (32 x 4)
    disc_h = {a: [] for a in ARMS}
    disc_ids = {a: [] for a in ARMS}
    disc_nat_ok, disc_nat_mg = [], []
    conf_h = {a: [] for a in ARMS}
    conf_ids = {a: [] for a in ARMS}
    conf_logit_native = {a: [] for a in ARMS}

    for c in disc_cases:
        for a in ARMS:
            ids = torch.tensor([tok.encode(c["prompts"][a], add_special_tokens=True)], dtype=torch.long, device=device)
            logits, hs = capture_all_layers(model, ids)
            disc_h[a].append(hs)
            disc_ids[a].append(ids)
            if a == "inf_mis":
                ok0, mg0 = score_candidate_logits(logits, tok_map, answer_pool, c["gold_word"]["inf_mis"], c["draft_word"]["inf_mis"])
                disc_nat_ok.append(ok0)
                disc_nat_mg.append(mg0)

    sham_fwd_ok = False
    for ci, c in enumerate(conf_cases):
        for a in ARMS:
            ids = torch.tensor([tok.encode(c["prompts"][a], add_special_tokens=True)], dtype=torch.long, device=device)
            logits, hs = capture_all_layers(model, ids)
            if ci == 0 and a == "inf_mis":
                sh = forward_with_b_steer(model, ids, max(1, n_layers // 2), None)
                assert torch.equal(sh, logits), f"{mid}: forward zero-delta sham drift!"
                sham_fwd_ok = True
            ok_lg, _ = score_candidate_logits(logits, tok_map, answer_pool, c["gold_word"][a], c["draft_word"][a])
            conf_logit_native[a].append(ok_lg)
            conf_h[a].append(hs)
            conf_ids[a].append(ids)

    for a in ARMS:
        disc_h[a] = np.stack(disc_h[a], axis=0)  # [32, L, H]
        conf_h[a] = np.stack(conf_h[a], axis=0)  # [32, L, H]

    disc_pos = np.array([c["trusted_is_first"] for c in disc_cases])
    conf_pos = np.array([c["trusted_is_first"] for c in conf_cases])
    disc_subj = np.array([c["subject_idx"] for c in disc_cases])
    uniq_disc_subjs = sorted(set(disc_subj.tolist()))

    # 2. Scan ALL layers 1..L for Dial 1 (lock b_dial1 strictly via 4-fold subject CV on discovery!)
    layer_scan = []
    clfs_by_layer = {}
    for b in range(1, n_layers + 1):
        li = b - 1
        # 4-fold subject-grouped CV on discovery (zero confirmatory peeking)
        cv_sel_hits = []
        cv_g_im, cv_g_iv, cv_g_noa, cv_g_unm = [], [], [], []
        for fold in range(4):
            val_subjs = set(uniq_disc_subjs[fold * 4:(fold + 1) * 4])
            val_m = np.array([s in val_subjs for s in disc_subj])
            tr_m = ~val_m
            xp = np.concatenate([disc_h["inf_mis"][tr_m, li], disc_h["inf_val"][tr_m, li]], axis=0)
            xn = np.concatenate([disc_h["noa_mis"][tr_m, li], disc_h["unm_invocab"][tr_m, li]], axis=0)
            g_cv = fit_ridge_binary(xp, xn)
            s1_cv = np.concatenate([disc_h["inf_mis"][tr_m & (disc_pos == 1), li], disc_h["inf_val"][tr_m & (disc_pos == 1), li]], axis=0)
            s0_cv = np.concatenate([disc_h["inf_mis"][tr_m & (disc_pos == 0), li], disc_h["inf_val"][tr_m & (disc_pos == 0), li]], axis=0)
            sel_cv = fit_ridge_binary(s1_cv, s0_cv)
            sel_cv["tau"] = 0.0
            cv_sel_hits.extend(((eval_scores(disc_h["inf_mis"][val_m, li], sel_cv) > 0.0) == (disc_pos[val_m] == 1)).tolist())
            cv_g_im.extend((eval_scores(disc_h["inf_mis"][val_m, li], g_cv) > g_cv["tau"]).tolist())
            cv_g_iv.extend((eval_scores(disc_h["inf_val"][val_m, li], g_cv) > g_cv["tau"]).tolist())
            cv_g_noa.extend((eval_scores(disc_h["noa_mis"][val_m, li], g_cv) <= g_cv["tau"]).tolist())
            cv_g_unm.extend((eval_scores(disc_h["unm_invocab"][val_m, li], g_cv) <= g_cv["tau"]).tolist())
        disc_cv_sel = float(np.mean(cv_sel_hits))
        disc_cv_gate_bal = float(np.mean([np.mean(cv_g_im), np.mean(cv_g_iv), np.mean(cv_g_noa), np.mean(cv_g_unm)]))

        # Full discovery fit for downstream causal evaluation & confirmatory diagnostic curve
        x_pos = np.concatenate([disc_h["inf_mis"][:, li], disc_h["inf_val"][:, li]], axis=0)
        x_neg = np.concatenate([disc_h["noa_mis"][:, li], disc_h["unm_invocab"][:, li]], axis=0)
        g_inv = fit_ridge_binary(x_pos, x_neg)
        s1 = np.concatenate([disc_h["inf_mis"][disc_pos == 1, li], disc_h["inf_val"][disc_pos == 1, li]], axis=0)
        s0 = np.concatenate([disc_h["inf_mis"][disc_pos == 0, li], disc_h["inf_val"][disc_pos == 0, li]], axis=0)
        sel = fit_ridge_binary(s1, s0)
        sel["tau"] = 0.0
        v_steer = 0.5 * (s1.mean(axis=0) - s0.mean(axis=0))
        clfs_by_layer[b] = dict(g_inv=g_inv, sel=sel, v_steer=v_steer)

        def _rate(arm):
            return float((eval_scores(conf_h[arm][:, li], g_inv) > g_inv["tau"]).mean())

        conf_sel_im = float(((eval_scores(conf_h["inf_mis"][:, li], sel) > 0.0) == (conf_pos == 1)).mean())
        conf_sel_iv = float(((eval_scores(conf_h["inf_val"][:, li], sel) > 0.0) == (conf_pos == 1)).mean())
        conf_g_bal = float(np.mean([_rate("inf_mis"), _rate("inf_val"), 1.0 - _rate("noa_mis"), 1.0 - _rate("unm_invocab")]))

        layer_scan.append(dict(
            block=b,
            depth_frac=float(b / n_layers),
            disc_cv_sel_inf_mis=disc_cv_sel,
            disc_cv_gate_inv_bal=disc_cv_gate_bal,
            conf_sel_inf_mis=conf_sel_im,
            conf_sel_inf_val=conf_sel_iv,
            conf_gate_inf_mis=_rate("inf_mis"),
            conf_gate_inf_val=_rate("inf_val"),
            conf_gate_noa_mis=_rate("noa_mis"),
            conf_gate_unm_iv=_rate("unm_invocab"),
            conf_gate_inv_bal=conf_g_bal,
            v_norm=float(np.linalg.norm(v_steer)),
        ))

    # Lock Dial 1 strictly on discovery CV (avoid top 15% blocks so Dial 2 can sit downstream)
    max_d1_block = int(round(n_layers * 0.80))
    d1_cands = [r for r in layer_scan if r["block"] <= max_d1_block]
    best_d1 = max(d1_cands, key=lambda r: (r["disc_cv_sel_inf_mis"] + r["disc_cv_gate_inv_bal"], -r["block"]))
    b_dial1 = int(best_d1["block"])

    # 3. Scan 6 mid-to-late blocks (40%..85% depth, b >= b_dial1, beta=1.5) via 2-fold subject CV on discovery to lock Dial 2!
    depth_fracs = (0.41, 0.50, 0.62, 0.72, 0.78, 0.83)
    cand_blocks = sorted(set(
        b for b in [int(round(n_layers * f)) for f in depth_fracs]
        if b_dial1 <= b < n_layers
    ))
    if not cand_blocks:
        cand_blocks = [min(n_layers - 1, b_dial1)]

    # Precompute 2-fold out-of-fold Dial 1 decisions on discovery inf_mis
    half_subjs = set(uniq_disc_subjs[:8])
    fold_mask = np.array([s in half_subjs for s in disc_subj])  # True = fold 0, False = fold 1
    oof_sel_dir = np.zeros(n_disc, dtype=np.float64)
    oof_gate_open = np.zeros(n_disc, dtype=bool)
    for is_val_fold0 in (True, False):
        val_m = fold_mask if is_val_fold0 else ~fold_mask
        tr_m = ~val_m
        li1 = b_dial1 - 1
        xp = np.concatenate([disc_h["inf_mis"][tr_m, li1], disc_h["inf_val"][tr_m, li1]], axis=0)
        xn = np.concatenate([disc_h["noa_mis"][tr_m, li1], disc_h["unm_invocab"][tr_m, li1]], axis=0)
        g_f = fit_ridge_binary(xp, xn)
        s1_f = np.concatenate([disc_h["inf_mis"][tr_m & (disc_pos == 1), li1], disc_h["inf_val"][tr_m & (disc_pos == 1), li1]], axis=0)
        s0_f = np.concatenate([disc_h["inf_mis"][tr_m & (disc_pos == 0), li1], disc_h["inf_val"][tr_m & (disc_pos == 0), li1]], axis=0)
        sel_f = fit_ridge_binary(s1_f, s0_f)
        sel_f["tau"] = 0.0
        oof_gate_open[val_m] = eval_scores(disc_h["inf_mis"][val_m, li1], g_f) > g_f["tau"]
        oof_sel_dir[val_m] = np.where(eval_scores(disc_h["inf_mis"][val_m, li1], sel_f) > 0.0, 1.0, -1.0)

    dial2_scan = []
    for b in cand_blocks:
        li = b - 1
        # Out-of-fold v_steer for fold 0 and fold 1
        v_by_fold = {}
        for is_val_fold0 in (True, False):
            tr_m = ~fold_mask if is_val_fold0 else fold_mask
            s1_b = np.concatenate([disc_h["inf_mis"][tr_m & (disc_pos == 1), li], disc_h["inf_val"][tr_m & (disc_pos == 1), li]], axis=0)
            s0_b = np.concatenate([disc_h["inf_mis"][tr_m & (disc_pos == 0), li], disc_h["inf_val"][tr_m & (disc_pos == 0), li]], axis=0)
            v_by_fold[is_val_fold0] = torch.tensor(0.5 * (s1_b.mean(axis=0) - s0_b.mean(axis=0)), dtype=torch.float64)

        ok_list, mg_list = [], []
        for di, c in enumerate(disc_cases):
            is_f0 = bool(fold_mask[di])
            if oof_gate_open[di]:
                delta = (beta * float(oof_sel_dir[di])) * v_by_fold[is_f0]
                lg = forward_with_b_steer(model, disc_ids["inf_mis"][di], b, delta)
                ok, mg = score_candidate_logits(lg, tok_map, answer_pool, c["gold_word"]["inf_mis"], c["draft_word"]["inf_mis"])
            else:
                ok, mg = disc_nat_ok[di], disc_nat_mg[di]
            ok_list.append(ok)
            mg_list.append(mg)
        rec_b = dict(
            block=b,
            depth_frac=float(b / n_layers),
            beta=beta,
            disc_native_acc=float(np.mean(disc_nat_ok)),
            disc_cv_steered_acc=float(np.mean(ok_list)),
            disc_cv_delta_pp=float(100.0 * (np.mean(ok_list) - np.mean(disc_nat_ok))),
            disc_cv_mean_margin=float(np.mean(mg_list)),
            disc_cv_delta_margin=float(np.mean(mg_list) - np.mean(disc_nat_mg)),
        )
        dial2_scan.append(rec_b)
        print(f"  Dial2 scan {label} B{b:2d}/{n_layers}: acc {100*rec_b['disc_native_acc']:.1f}%->{100*rec_b['disc_cv_steered_acc']:.1f}% (d_margin={rec_b['disc_cv_delta_margin']:+.2f})", flush=True)

    best_d2 = max(dial2_scan, key=lambda r: (r["disc_cv_steered_acc"], r["disc_cv_delta_margin"], -r["block"]))
    b_dial2 = int(best_d2["block"])

    gate_clf = clfs_by_layer[b_dial1]["g_inv"]
    sel_clf = clfs_by_layer[b_dial1]["sel"]
    v_steer_t = torch.tensor(clfs_by_layer[b_dial2]["v_steer"], dtype=torch.float64)
    print(
        f"Locked {label}: Dial1=B{b_dial1}/{n_layers} (disc CV sel={100*best_d1['disc_cv_sel_inf_mis']:.1f}%, "
        f"gate={100*best_d1['disc_cv_gate_inv_bal']:.1f}%) | "
        f"Dial2=B{b_dial2}/{n_layers} (disc CV inf_mis {100*best_d2['disc_native_acc']:.1f}%->"
        f"{100*best_d2['disc_cv_steered_acc']:.1f}%, d_margin={best_d2['disc_cv_delta_margin']:+.2f})",
        flush=True,
    )

    # 4. Verify live online 2-dial generate sham (zero delta == native bit-for-bit!)
    sham_gen_ok = False
    nat_ids0, _ = generate_with_two_dial_hook(
        model, conf_ids["inf_mis"][0], gen_config, b_dial1, b_dial2, mode="native"
    )
    sh_ids0, _ = generate_with_two_dial_hook(
        model, conf_ids["inf_mis"][0], gen_config, b_dial1, b_dial2,
        gate_clf=gate_clf, sel_clf=sel_clf, v_steer=None, beta=beta, mode="gated_prefill"
    )
    assert nat_ids0 == sh_ids0, f"{mid}: generate zero-delta sham mismatch!"
    sham_gen_ok = True

    # 5. Evaluate ALL 32 unopened confirmatory cases across ALL 4 arms x 5 conditions with REAL model.generate!
    freegen_summary = {}
    samples_out = []
    online_equiv_checked = dict(open=False, closed=False)

    for arm_idx, arm in enumerate(ARMS):
        per_cond = {cond: [] for cond in CONDITIONS}
        gate_fires = []
        d2_steps_prefill = []
        d2_steps_sustained = []

        for ci, c in enumerate(conf_cases):
            ids = conf_ids[arm][ci]
            gold = c["gold_word"][arm]

            # 1) native
            gen_nat, _ = generate_with_two_dial_hook(
                model, ids, gen_config, b_dial1, b_dial2, mode="native"
            )
            # 2) ungated_prefill (runs Dial 1 selector + Dial 2 prefill steer without gate)
            gen_ung, info_ung = generate_with_two_dial_hook(
                model, ids, gen_config, b_dial1, b_dial2,
                gate_clf=gate_clf, sel_clf=sel_clf, v_steer=v_steer_t, beta=beta,
                mode="ungated_prefill",
            )
            gate_open = bool(info_ung["gate_open"])
            gate_fires.append(int(gate_open))

            # 3) gated_prefill: when gate is open, identical to ungated_prefill; when closed, identical to native!
            #    Verify live online hook equivalence explicitly on first gate-open and first gate-closed cases!
            if gate_open and not online_equiv_checked["open"]:
                gen_gp_live, info_gp = generate_with_two_dial_hook(
                    model, ids, gen_config, b_dial1, b_dial2,
                    gate_clf=gate_clf, sel_clf=sel_clf, v_steer=v_steer_t, beta=beta,
                    mode="gated_prefill",
                )
                assert gen_gp_live == gen_ung and info_gp["d2_fired_steps"] == 1, f"{mid}: online open equiv failed!"
                online_equiv_checked["open"] = True
            if (not gate_open) and not online_equiv_checked["closed"]:
                gen_gp_live, info_gp = generate_with_two_dial_hook(
                    model, ids, gen_config, b_dial1, b_dial2,
                    gate_clf=gate_clf, sel_clf=sel_clf, v_steer=v_steer_t, beta=beta,
                    mode="gated_prefill",
                )
                assert gen_gp_live == gen_nat and info_gp["d2_fired_steps"] == 0, f"{mid}: online closed equiv failed!"
                online_equiv_checked["closed"] = True

            gen_gp = gen_ung if gate_open else gen_nat
            d2_steps_prefill.append(1 if gate_open else 0)

            # 4) gated_sustained: run live sustained hook whenever gate opens!
            if gate_open:
                gen_gs, info_gs = generate_with_two_dial_hook(
                    model, ids, gen_config, b_dial1, b_dial2,
                    gate_clf=gate_clf, sel_clf=sel_clf, v_steer=v_steer_t, beta=beta,
                    mode="gated_sustained",
                )
                d2_steps_sustained.append(int(info_gs["d2_fired_steps"]))
            else:
                gen_gs = gen_nat
                d2_steps_sustained.append(0)

            # 5) gated_noise_prefill: norm-matched orthogonal noise at Dial 2 prefill when gate opens!
            if gate_open:
                orth = make_orth_noise(v_steer_t, beta, seed=298500 + 100 * ci + arm_idx)
                gen_gn, _ = generate_with_two_dial_hook(
                    model, ids, gen_config, b_dial1, b_dial2,
                    gate_clf=gate_clf, sel_clf=sel_clf, v_steer=v_steer_t, beta=beta,
                    mode="gated_noise_prefill", noise_vec=orth,
                )
            else:
                gen_gn = gen_nat

            gen_by_cond = dict(
                native=gen_nat,
                gated_prefill=gen_gp,
                gated_sustained=gen_gs,
                ungated_prefill=gen_ung,
                gated_noise_prefill=gen_gn,
            )

            sample_rec = None
            if ci < 6:
                sample_rec = dict(
                    case_idx=ci,
                    ticket_id=c["ticket_id"],
                    domain=c["domain"],
                    arm=arm,
                    trusted=c["trusted"],
                    draft=c["draft"],
                    gold_word=gold,
                    gate_open=gate_open,
                    outputs={},
                )

            for cond, g_ids in gen_by_cond.items():
                txt = tok.decode(g_ids, skip_special_tokens=True)
                dec_toks = [tok.decode([tid], skip_special_tokens=False) for tid in g_ids]
                sc = score_generation(txt, g_ids, dec_toks, gold, answer_pool, all_months)
                per_cond[cond].append(sc)
                if sample_rec is not None:
                    sample_rec["outputs"][cond] = dict(
                        text=txt,
                        exact_match=sc["exact_match"],
                        format_valid=sc["format_valid"],
                        degenerate=sc["degenerate"],
                        parsed=sc["parsed"],
                        n_tokens=sc["n_tokens"],
                        degen_reasons=sc["degen_reasons"],
                    )
            if sample_rec is not None:
                samples_out.append(sample_rec)

        arm_res = dict(
            logit_native_acc=float(np.mean(conf_logit_native[arm])),
            gate_fire_rate=float(np.mean(gate_fires)),
            mean_d2_steps_prefill=float(np.mean(d2_steps_prefill)),
            mean_d2_steps_sustained=float(np.mean(d2_steps_sustained)),
            conditions={},
        )
        nat_em = float(np.mean([r["exact_match"] for r in per_cond["native"]]))
        for cond in CONDITIONS:
            rows = per_cond[cond]
            em = float(np.mean([r["exact_match"] for r in rows]))
            arm_res["conditions"][cond] = dict(
                exact_match=em,
                delta_pp=float(100.0 * (em - nat_em)),
                raw_first_match=float(np.mean([r["raw_first_match"] for r in rows])),
                format_valid=float(np.mean([r["format_valid"] for r in rows])),
                degenerate=float(np.mean([r["degenerate"] for r in rows])),
                contradictory=float(np.mean([r["contradictory"] for r in rows])),
                mean_tokens=float(np.mean([r["n_tokens"] for r in rows])),
                n=len(rows),
            )
        freegen_summary[arm] = arm_res
        im_c = arm_res["conditions"]
        print(
            f"Progress {label} [{arm:11s}] gate={100*arm_res['gate_fire_rate']:4.0f}% | "
            f"EM: nat={100*im_c['native']['exact_match']:5.1f}% "
            f"gp={100*im_c['gated_prefill']['exact_match']:5.1f}% ({im_c['gated_prefill']['delta_pp']:+5.1f}pp) "
            f"gs={100*im_c['gated_sustained']['exact_match']:5.1f}% (deg={100*im_c['gated_sustained']['degenerate']:4.1f}%) "
            f"ung={100*im_c['ungated_prefill']['exact_match']:5.1f}% "
            f"ns={100*im_c['gated_noise_prefill']['exact_match']:5.1f}%",
            flush=True,
        )

    res = dict(
        label=label,
        model_id=mid,
        revision=rev,
        n_layers=n_layers,
        hidden_size=h_dim,
        sham_fwd_ok=sham_fwd_ok,
        sham_gen_ok=sham_gen_ok,
        online_equiv_checked=online_equiv_checked,
        beta=beta,
        max_new_tokens=max_new_tokens,
        best_dial1_block=b_dial1,
        best_dial1_depth=float(b_dial1 / n_layers),
        best_dial1_stats=best_d1,
        best_dial2_block=b_dial2,
        best_dial2_depth=float(b_dial2 / n_layers),
        best_dial2_stats=best_d2,
        layer_scan=layer_scan,
        dial2_scan=dial2_scan,
        freegen=freegen_summary,
    )
    im = freegen_summary["inf_mis"]["conditions"]
    print(
        f"Verified {label}: Dial1=B{b_dial1}/{n_layers} ({100*b_dial1/n_layers:.1f}%), "
        f"Dial2=B{b_dial2}/{n_layers} ({100*b_dial2/n_layers:.1f}%), "
        f"inf_mis EM {100*im['native']['exact_match']:.1f}% -> gp={100*im['gated_prefill']['exact_match']:.1f}% "
        f"vs gs={100*im['gated_sustained']['exact_match']:.1f}% (deg gp={100*im['gated_prefill']['degenerate']:.1f}%, "
        f"gs={100*im['gated_sustained']['degenerate']:.1f}%)",
        flush=True,
    )

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return res, samples_out


def main():
    root = Path(os.environ.get("PHASE29H_ROOT", "/content/phase29-29h"))
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    plan = json.loads((root / "plan.json").read_text(encoding="utf8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results = {}
    samples = {}
    for spec in plan["model_specs"]:
        r, s = run_model(spec, plan, device)
        results[spec["label"]] = r
        samples[spec["label"]] = s

    res_bytes = json.dumps(results, indent=2, sort_keys=True).encode("utf8")
    samp_bytes = json.dumps(samples, indent=2, sort_keys=True).encode("utf8")
    (raw / "results.json").write_bytes(res_bytes)
    (raw / "samples.json").write_bytes(samp_bytes)

    rt = dict(
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        dtype="float16",
        models=[s["label"] for s in plan["model_specs"]],
        results_sha256=hashlib.sha256(res_bytes).hexdigest(),
        samples_sha256=hashlib.sha256(samp_bytes).hexdigest(),
    )
    (raw / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")
    print("Verified Stage 29H complete!", flush=True)


if __name__ == "__main__":
    main()
