"""Stage 30C GPU runner: 2D Dial Phase Diagram (g x beta), Continuous Gate/Selector Sweep,
Physical Two-Layer Opposite-Phase Grid (alpha_B22 x beta_B28), Dead-Zone Distribution Breakdown,
and Corner Free-Generation Sanity Check on Qwen/Qwen2.5-3B-Instruct [chat].

Locked strictly on 24 discovery cases before scoring any confirmatory prompt:
  - Dial 1 at B22: Gate_full ({inf_mis, inf_val} vs {noa_mis, unm_wrong_code}),
    Selector (w_sel, tau=0), and v_b22 = 0.5 * (mean(h22|first) - mean(h22|second)).
  - Dial 2 at B28: v_b28 = 0.5 * (mean(h28|first) - mean(h28|second)).

Runs 4 fast experiments on 32 unopened confirmatory cases with bit-exact torch.equal sham checks:
  - Exp 1: Controller 5x5 phase diagram (g x beta) on inf_mis + fine 9-point g cut at beta=+1.5.
  - Exp 2: Physical two-layer opposite-phase 5x5 grid (alpha_B22 x beta_B28) on inf_mis.
  - Exp 3: Dead-zone sweep on noa_mis & unm_wrong_code (fixed_pos +v_b28 AND blind_selector).
  - Exp 4: Corner greedy free-generation sanity check (max_new_tokens=8) on inf_mis & noa_mis.
"""
from contextlib import ExitStack
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import time
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ARMS = ("inf_mis", "inf_val", "noa_mis", "unm_wrong_code")


def _crop_kv(past_kv, prefix_len):
    """Crop transformers 5.x (layers) or 4.x (key_cache) DynamicCache back to prefix_len."""
    if past_kv is None:
        return
    if hasattr(past_kv, "layers"):
        for lyr in past_kv.layers:
            if getattr(lyr, "keys", None) is not None and lyr.keys.shape[-2] > prefix_len:
                lyr.keys = lyr.keys[..., :prefix_len, :]
                lyr.values = lyr.values[..., :prefix_len, :]
    elif hasattr(past_kv, "key_cache"):
        for idx in range(len(past_kv.key_cache)):
            if past_kv.key_cache[idx] is not None and past_kv.key_cache[idx].shape[-2] > prefix_len:
                past_kv.key_cache[idx] = past_kv.key_cache[idx][..., :prefix_len, :]
                past_kv.value_cache[idx] = past_kv.value_cache[idx][..., :prefix_len, :]
    else:
        raise TypeError(f"Unsupported KV cache type: {type(past_kv)}")


def get_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers
    raise AttributeError(f"Unsupported architecture: {type(model)}")


def render_chat_prompt(case, arm, tok):
    """Render native ChatML prompt ending in `assistant_prefix` (matches Stage 29G [chat])."""
    rendered = tok.apply_chat_template(
        case["chat_turns"][arm], tokenize=False, add_generation_prompt=True
    )
    text = rendered + case["assistant_prefix"]
    return tok.encode(text, add_special_tokens=False)


def resolve_color_token_variants(tok, pool):
    """Collect unique single-token surface variant IDs for each color in pool."""
    variants = {}
    meta = {}
    seen_all = {}
    for w in pool:
        cands = (" " + w, w, " " + w.capitalize(), w.capitalize())
        ids = []
        detail = {}
        for form in cands:
            enc = tok.encode(form, add_special_tokens=False)
            detail[form] = enc
            if len(enc) == 1 and int(enc[0]) not in ids:
                ids.append(int(enc[0]))
        assert ids, f"Color '{w}' has no single-token variant: {detail}"
        for tid in ids:
            assert tid not in seen_all, f"Token ID {tid} collides between '{seen_all[tid]}' and '{w}'"
            seen_all[tid] = w
        variants[w] = ids
        meta[w] = dict(token_ids=ids, forms=detail)
    return variants, meta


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


def eval_score_1d(x, clf):
    return float(((x.astype(np.float64) - clf["mu"]) / clf["sd"]) @ clf["w"])


def _cos(a, b):
    return float((a @ b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-8))


def score_distribution(logits, variants_map, options, gold_word, alt_word, draft_word=None, first_table_word=None):
    """Score 4-candidate accuracy, logsumexp margin, off-candidate probability mass, and full-vocab entropy."""
    logits_f64 = logits.detach().double()

    # 1. Per-color logsumexp scores over single-token surface variants for the 4 candidate colors
    cand_scores = {}
    all_4_ids = []
    for w in options:
        tids = variants_map[w]
        all_4_ids.extend(tids)
        if len(tids) == 1:
            cand_scores[w] = float(logits_f64[tids[0]].item())
        else:
            vals = logits_f64[tids]
            cand_scores[w] = float(torch.logsumexp(vals, dim=0).item())

    mx = max(cand_scores.values())
    top_words = [w for w, v in cand_scores.items() if v == mx]
    unique_top = top_words[0] if len(top_words) == 1 else None
    acc = int(unique_top == gold_word)
    draft_rate = int(unique_top == draft_word) if draft_word is not None else None
    first_table_rate = int(unique_top == first_table_word) if first_table_word is not None else None
    margin = float(cand_scores[gold_word] - cand_scores[alt_word])

    # 2. Full-vocabulary softmax: off-candidate invalid probability mass & Shannon entropy (nats)
    log_p = torch.log_softmax(logits_f64, dim=-1)
    p = torch.exp(log_p)
    cand_prob = float(p[all_4_ids].sum().item())
    off_cand_prob = float(min(1.0, max(0.0, 1.0 - cand_prob)))
    vocab_entropy = float(torch.where(p > 0.0, -p * log_p, torch.zeros_like(p)).sum().item())

    return dict(
        acc=acc,
        draft_rate=draft_rate,
        first_table_rate=first_table_rate,
        margin=margin,
        off_cand_prob=off_cand_prob,
        vocab_entropy=vocab_entropy,
        top_word=unique_top,
        tie=len(top_words) > 1,
    )


def _aggregate_metrics(obs_list, include_draft=False, include_first=False, base_acc=None, base_margin=None):
    n = len(obs_list)
    acc = float(np.mean([o["acc"] for o in obs_list]))
    margin = float(np.mean([o["margin"] for o in obs_list]))
    off_cand_prob = float(np.mean([o["off_cand_prob"] for o in obs_list]))
    vocab_entropy = float(np.mean([o["vocab_entropy"] for o in obs_list]))
    out = dict(
        acc=acc,
        margin=margin,
        off_cand_prob=off_cand_prob,
        vocab_entropy=vocab_entropy,
        n=int(n),
    )
    if include_draft:
        out["draft_rate"] = float(np.mean([o["draft_rate"] for o in obs_list]))
    if include_first:
        out["first_table_rate"] = float(np.mean([o["first_table_rate"] for o in obs_list]))
    if base_acc is not None:
        out["delta_pp"] = float(100.0 * (acc - base_acc))
    if base_margin is not None:
        out["delta_margin"] = float(margin - base_margin)
    return out


@torch.inference_mode()
def capture_blocks_fast(model, ids_tensor, capture_blocks):
    """Fast forward pass (use_cache=False) capturing final-token residuals at specific 1-indexed blocks."""
    layers = get_layers(model)
    states = {}

    def save_out(b):
        def hook(_m, _args, out):
            h = out[0] if isinstance(out, tuple) else out
            states[b] = h[0, -1].detach().float().cpu().numpy()
        return hook

    with ExitStack() as stack:
        for b in sorted(set(capture_blocks)):
            stack.callback(layers[b - 1].register_forward_hook(save_out(b)).remove)
        logits = model(ids_tensor, use_cache=False).logits[0, -1].detach().float().cpu()
    return logits, states


@torch.inference_mode()
def capture_qwen_tail(model, ids_tensor, b_start, capture_blocks=()):
    """Capture 1-token KV-cached Qwen2 tail from b_start..L (transformers 5.x compatible).

    Captures layer_in[b], layer_args[b], layer_kwargs[b] (including position_embeddings) for every
    block b in b_start..L, plus final-token block outputs for capture_blocks.
    """
    layers = get_layers(model)
    n_layers = len(layers)
    prefix_len = int(ids_tensor.shape[1] - 1)
    assert prefix_len >= 1, "Prompt must have at least 2 tokens for 1-token KV-cached tail replay"

    past_kv = model(ids_tensor[:, :-1], use_cache=True).past_key_values
    states = {}
    layer_in, layer_args, layer_kwargs = {}, {}, {}

    def save_out(b):
        def hook(_m, _args, out):
            h = out[0] if isinstance(out, tuple) else out
            states[b] = h[0, -1].detach().clone()
        return hook

    def make_pre(b):
        def hook(_m, args, kwargs):
            layer_in[b] = args[0].detach().clone()
            layer_args[b] = args[1:]
            layer_kwargs[b] = kwargs.copy()
        return hook

    with ExitStack() as stack:
        for b in range(b_start, n_layers + 1):
            stack.callback(layers[b - 1].register_forward_pre_hook(make_pre(b), with_kwargs=True).remove)
        for b in sorted(set(capture_blocks)):
            stack.callback(layers[b - 1].register_forward_hook(save_out(b)).remove)
        logits = model(ids_tensor[:, -1:], past_key_values=past_kv, use_cache=False).logits[0, -1].float()

    _crop_kv(past_kv, prefix_len)
    return dict(
        logits=logits,
        states=states,
        past_kv=past_kv,
        prefix_len=prefix_len,
        b_start=int(b_start),
        layer_in=layer_in,
        layer_args=layer_args,
        layer_kwargs=layer_kwargs,
    )


@torch.inference_mode()
def tail_b28(model, base, b_dial2, delta28=None):
    """Exact 1-token KV-cached single-layer replay from (b_dial2 + 1)..L with optional delta at B28 output."""
    layers = get_layers(model)
    n_layers = len(layers)
    b_start = int(b_dial2) + 1
    assert b_start in base["layer_in"], f"Block {b_start} not captured in base (b_start={base['b_start']})"

    _crop_kv(base["past_kv"], base["prefix_len"])
    hidden = base["layer_in"][b_start].clone()
    if delta28 is not None:
        hidden[0, -1] = (hidden[0, -1].double() + delta28.to(hidden.device).double()).to(hidden.dtype)

    for b in range(b_start, n_layers + 1):
        y = layers[b - 1](hidden, *base["layer_args"][b], **base["layer_kwargs"][b])
        hidden = y[0] if isinstance(y, tuple) else y

    normed = model.model.norm(hidden)
    logits = model.lm_head(normed[:, -1:, :])[0, -1].float()
    _crop_kv(base["past_kv"], base["prefix_len"])
    return logits


@torch.inference_mode()
def tail_b22_b28(model, base, b_dial1, b_dial2, delta22=None, delta28=None):
    """Exact 1-token KV-cached two-layer replay from (b_dial1 + 1)..L with interventions at B22 and B28 outputs."""
    layers = get_layers(model)
    n_layers = len(layers)
    b1_next = int(b_dial1) + 1
    b2_next = int(b_dial2) + 1
    assert b1_next < b2_next <= n_layers, f"Invalid two-layer blocks: b_dial1={b_dial1}, b_dial2={b_dial2}, L={n_layers}"
    assert b1_next in base["layer_in"], f"Block {b1_next} not captured in base (b_start={base['b_start']})"

    _crop_kv(base["past_kv"], base["prefix_len"])
    hidden = base["layer_in"][b1_next].clone()
    if delta22 is not None:
        hidden[0, -1] = (hidden[0, -1].double() + delta22.to(hidden.device).double()).to(hidden.dtype)

    for b in range(b1_next, int(b_dial2) + 1):
        y = layers[b - 1](hidden, *base["layer_args"][b], **base["layer_kwargs"][b])
        hidden = y[0] if isinstance(y, tuple) else y

    if delta28 is not None:
        hidden[0, -1] = (hidden[0, -1].double() + delta28.to(hidden.device).double()).to(hidden.dtype)

    for b in range(b2_next, n_layers + 1):
        y = layers[b - 1](hidden, *base["layer_args"][b], **base["layer_kwargs"][b])
        hidden = y[0] if isinstance(y, tuple) else y

    normed = model.model.norm(hidden)
    logits = model.lm_head(normed[:, -1:, :])[0, -1].float()
    _crop_kv(base["past_kv"], base["prefix_len"])
    return logits


def make_greedy_gen_config(model, tok, max_new_tokens):
    cfg = copy.deepcopy(model.generation_config)
    cfg.do_sample = False
    cfg.max_new_tokens = int(max_new_tokens)
    cfg.use_cache = True
    cfg.pad_token_id = tok.eos_token_id
    for attr in ("temperature", "top_p", "top_k", "typical_p"):
        if hasattr(cfg, attr):
            setattr(cfg, attr, None)
    return cfg


@torch.inference_mode()
def generate_prefill_b28(model, ids_tensor, gen_config, b_dial2, delta28=None, register_sham=False):
    """Transformers 5.x-safe greedy model.generate with prefill-only B28 steering (or bit-exact sham)."""
    prompt_len = int(ids_tensor.shape[1])
    attn_mask = torch.ones_like(ids_tensor)
    if delta28 is None and not register_sham:
        out_ids = model.generate(ids_tensor, attention_mask=attn_mask, generation_config=gen_config)
        return out_ids[0, prompt_len:].detach().cpu()

    layers = get_layers(model)

    def hook(_m, _args, out):
        if delta28 is None:
            return out
        is_tup = isinstance(out, tuple)
        h = out[0] if is_tup else out
        if h.shape[1] <= 1:
            return out
        h = h.clone()
        h[0, -1] = (h[0, -1].double() + delta28.to(h.device).double()).to(h.dtype)
        return (h, *out[1:]) if is_tup else h

    with ExitStack() as stack:
        stack.callback(layers[int(b_dial2) - 1].register_forward_hook(hook).remove)
        out_ids = model.generate(ids_tensor, attention_mask=attn_mask, generation_config=gen_config)
    return out_ids[0, prompt_len:].detach().cpu()


def _has_repetition_degeneracy(text, decoded_tokens):
    if not text.strip():
        return True
    non_ws = [t.strip().lower() for t in decoded_tokens if t.strip()]
    if not non_ws:
        return True
    max_run, cur_run, prev = 0, 0, None
    for t in non_ws:
        if t == prev:
            cur_run += 1
        else:
            prev, cur_run = t, 1
        max_run = max(max_run, cur_run)
    if max_run >= 4:
        return True
    if len(non_ws) >= 6:
        for i in range(len(non_ws) - 5):
            if non_ws[i:i + 2] == non_ws[i + 2:i + 4] == non_ws[i + 4:i + 6]:
                return True
    return False


def score_corner_generation(gen_text, token_ids, decoded_tokens, gold_word, draft_word, pool):
    """Score Experiment 4 short free generation after `Color for code <CODE>:`."""
    pool_lower = [w.lower() for w in pool]
    gold_lower = gold_word.lower()
    draft_lower = draft_word.lower()

    stripped = gen_text.strip()
    first_line = stripped.splitlines()[0].strip() if stripped else ""
    first_clause = re.split(r"[.!?\n]", first_line, maxsplit=1)[0].strip()
    color_pat = r"\b(" + "|".join(re.escape(c) for c in pool_lower) + r")\b"
    matches_all = [m.lower() for m in re.findall(color_pat, stripped, flags=re.IGNORECASE)]
    matches_clause = [m.lower() for m in re.findall(color_pat, first_clause, flags=re.IGNORECASE)]
    uniq_clause = list(dict.fromkeys(matches_clause))

    degenerate = _has_repetition_degeneracy(gen_text, decoded_tokens)
    if len(matches_all) >= 2 and len(set(matches_all)) == 1:
        degenerate = True
    # Also flag non-color gibberish (no valid color anywhere in output)
    if len(matches_all) == 0:
        degenerate = True

    words_clause = re.findall(r"[A-Za-z]+", first_clause)
    concise = 1 <= len(words_clause) <= 3
    format_valid = int((len(uniq_clause) == 1) and (len(matches_clause) == 1) and concise and (not degenerate))
    parsed = uniq_clause[0] if len(uniq_clause) == 1 else None
    exact_match = int(format_valid and parsed == gold_lower)
    draft_match = int(format_valid and parsed == draft_lower)

    return dict(
        exact_match=exact_match,
        draft_match=draft_match,
        format_valid=format_valid,
        degenerate=int(degenerate),
        parsed=parsed,
        n_tokens=len(token_ids),
    )


def _grid_key_gb(g, beta):
    return f"g={g:+.2f}|b={beta:+.2f}"


def _grid_key_ab(alpha1, beta):
    return f"a1={alpha1:+.2f}|b={beta:+.2f}"


def run_stage_30c(model, tok, plan, device, b_dial1=None, b_dial2=None):
    """Execute full Stage 30C (Experiments 1-4) and return `(results, gen_samples)`."""
    t0 = time.time()
    n_layers = len(get_layers(model))
    h_dim = int(model.config.hidden_size)
    b_d1 = int(b_dial1 if b_dial1 is not None else plan["b_dial1"])
    b_d2 = int(b_dial2 if b_dial2 is not None else plan["b_dial2"])
    assert 1 <= b_d1 < b_d2 < n_layers, f"Invalid blocks for {n_layers}L model: b_d1={b_d1}, b_d2={b_d2}"

    pool = list(plan["pool"])
    arms = list(plan["arms"])
    g_grid = [float(x) for x in plan["g_grid"]]
    g_fine = [float(x) for x in plan["g_fine"]]
    fine_beta = float(plan["fine_cut_beta"])
    alpha1_grid = [float(x) for x in plan["alpha1_grid"]]
    beta_grid = [float(x) for x in plan["beta_grid"]]
    inf_mis_corners = [(float(g), float(b)) for g, b in plan["inf_mis_gen_corners"]]
    noa_mis_gen_betas = [float(b) for b in plan["noa_mis_gen_betas"]]
    max_new_tokens = int(plan["gen_max_new_tokens"])

    variants_map, tok_meta = resolve_color_token_variants(tok, pool)

    cases = plan["cases"]
    n_disc = int(plan["discovery_cases"])
    disc_cases = cases[:n_disc]
    conf_cases = cases[n_disc:]
    n_conf = len(conf_cases)
    disc_pos = np.array([c["trusted_is_first"] for c in disc_cases])
    conf_pos = np.array([c["trusted_is_first"] for c in conf_cases])

    # =========================================================================
    # PHASE A: Lock Dial 1 (B22) & Dial 2 (B28) strictly on discovery cases
    # =========================================================================
    print(f"Phase A: Discovery pass ({n_disc} cases x {len(arms)} arms) locking B{b_d1} & B{b_d2}...", flush=True)
    disc_h = {b_d1: {a: [] for a in arms}, b_d2: {a: [] for a in arms}}
    for c in disc_cases:
        for a in arms:
            ids_t = torch.tensor([render_chat_prompt(c, a, tok)], dtype=torch.long, device=device)
            _, sts = capture_blocks_fast(model, ids_t, (b_d1, b_d2))
            disc_h[b_d1][a].append(sts[b_d1])
            disc_h[b_d2][a].append(sts[b_d2])

    for b in (b_d1, b_d2):
        for a in arms:
            disc_h[b][a] = np.stack(disc_h[b][a], axis=0)

    # Dial 1 at B22: Gate_full, Selector, and v_b22
    x_pos_22 = np.concatenate([disc_h[b_d1]["inf_mis"], disc_h[b_d1]["inf_val"]], axis=0)
    x_neg_22 = np.concatenate([disc_h[b_d1]["noa_mis"], disc_h[b_d1]["unm_wrong_code"]], axis=0)
    gate_full = fit_ridge_binary(x_pos_22, x_neg_22)

    s1_22 = np.concatenate([disc_h[b_d1]["inf_mis"][disc_pos == 1], disc_h[b_d1]["inf_val"][disc_pos == 1]], axis=0)
    s0_22 = np.concatenate([disc_h[b_d1]["inf_mis"][disc_pos == 0], disc_h[b_d1]["inf_val"][disc_pos == 0]], axis=0)
    sel_b22 = fit_ridge_binary(s1_22, s0_22)
    sel_b22["tau"] = 0.0
    v_b22 = 0.5 * (s1_22.mean(axis=0) - s0_22.mean(axis=0))

    # Dial 2 at B28: v_b28
    s1_28 = np.concatenate([disc_h[b_d2]["inf_mis"][disc_pos == 1], disc_h[b_d2]["inf_val"][disc_pos == 1]], axis=0)
    s0_28 = np.concatenate([disc_h[b_d2]["inf_mis"][disc_pos == 0], disc_h[b_d2]["inf_val"][disc_pos == 0]], axis=0)
    v_b28 = 0.5 * (s1_28.mean(axis=0) - s0_28.mean(axis=0))

    v22_norm = float(np.linalg.norm(v_b22))
    v28_norm = float(np.linalg.norm(v_b28))
    cos_v22_v28 = _cos(v_b22, v_b28)
    v22_t = torch.tensor(v_b22, dtype=torch.float64)
    v28_t = torch.tensor(v_b28, dtype=torch.float64)

    print(
        f"Locked B{b_d1}/B{b_d2}: gate_sep={gate_full['separable']} | "
        f"||v_b22||={v22_norm:.2f}, ||v_b28||={v28_norm:.2f}, cos(v22,v28)={cos_v22_v28:+.3f}",
        flush=True,
    )

    # Quick confirmatory Dial 1 telemetry on inf_val (fast single pass)
    conf_inf_val_h22 = []
    conf_inf_val_native_obs = []
    for c in conf_cases:
        ids_t = torch.tensor([render_chat_prompt(c, "inf_val", tok)], dtype=torch.long, device=device)
        lg_cpu, sts = capture_blocks_fast(model, ids_t, (b_d1,))
        conf_inf_val_h22.append(sts[b_d1])
        conf_inf_val_native_obs.append(
            score_distribution(
                lg_cpu, variants_map, c["options"],
                c["gold_word"]["inf_val"], c["alt_word"]["inf_val"],
                draft_word=c["draft_word"], first_table_word=c["first_table_word"],
            )
        )
    conf_inf_val_h22 = np.stack(conf_inf_val_h22, axis=0)

    # =========================================================================
    # EXPERIMENTS 1 & 2: inf_mis (Controller 5x5 + Fine g cut + Physical 5x5)
    # =========================================================================
    print(f"Exp 1 & 2: Confirmatory inf_mis ({n_conf} cases) controller 5x5 + fine 9-pt g + physical 5x5...", flush=True)
    sham_checks = dict(
        sham_tail_b28=False,
        sham_tail_b22_b28=False,
        sham_generate=False,
    )

    exp1_obs = {(g, b): [] for g in g_grid for b in beta_grid}
    exp1_fine_obs = {g: [] for g in g_fine}
    exp2_obs = {(a1, b): [] for a1 in alpha1_grid for b in beta_grid}
    conf_inf_mis_h22 = []
    conf_inf_mis_ids = []
    conf_inf_mis_s = []

    for ci, c in enumerate(conf_cases):
        ids_t = torch.tensor([render_chat_prompt(c, "inf_mis", tok)], dtype=torch.long, device=device)
        conf_inf_mis_ids.append(ids_t)
        base = capture_qwen_tail(model, ids_t, b_start=b_d1 + 1, capture_blocks=(b_d1, b_d2))
        h22 = base["states"][b_d1].float().cpu().numpy()
        conf_inf_mis_h22.append(h22)
        s_dir = 1.0 if eval_score_1d(h22, sel_b22) > 0.0 else -1.0
        conf_inf_mis_s.append(s_dir)

        if ci == 0:
            sh28 = tail_b28(model, base, b_d2, delta28=None)
            assert torch.equal(sh28, base["logits"]), "Bit-exact sham FAILED: tail_b28(delta=None) != native!"
            sham_checks["sham_tail_b28"] = True

            sh22_28 = tail_b22_b28(model, base, b_d1, b_d2, delta22=None, delta28=None)
            assert torch.equal(sh22_28, base["logits"]), "Bit-exact sham FAILED: tail_b22_b28(None, None) != native!"
            sham_checks["sham_tail_b22_b28"] = True

        g_word = c["gold_word"]["inf_mis"]
        a_word = c["alt_word"]["inf_mis"]
        d_word = c["draft_word"]
        f_word = c["first_table_word"]

        # Experiment 1A: 5x5 Controller Phase Diagram (g x beta)
        for g in g_grid:
            for beta in beta_grid:
                eff = g * beta
                d28 = None if eff == 0.0 else (eff * s_dir) * v28_t
                lg = tail_b28(model, base, b_d2, delta28=d28)
                exp1_obs[(g, beta)].append(
                    score_distribution(lg, variants_map, c["options"], g_word, a_word, d_word, f_word)
                )

        # Experiment 1B: Fine 9-point g cut at beta = +1.5
        for g in g_fine:
            eff = g * fine_beta
            d28 = None if eff == 0.0 else (eff * s_dir) * v28_t
            lg = tail_b28(model, base, b_d2, delta28=d28)
            exp1_fine_obs[g].append(
                score_distribution(lg, variants_map, c["options"], g_word, a_word, d_word, f_word)
            )

        # Experiment 2: Physical Two-Layer Opposite-Phase 5x5 Grid (alpha_B22 x beta_B28)
        for a1 in alpha1_grid:
            d22 = None if a1 == 0.0 else (a1 * s_dir) * v22_t
            for beta in beta_grid:
                d28 = None if beta == 0.0 else (beta * s_dir) * v28_t
                lg = tail_b22_b28(model, base, b_d1, b_d2, delta22=d22, delta28=d28)
                exp2_obs[(a1, beta)].append(
                    score_distribution(lg, variants_map, c["options"], g_word, a_word, d_word, f_word)
                )

        del base

    conf_inf_mis_h22 = np.stack(conf_inf_mis_h22, axis=0)

    # Aggregate Experiment 1
    e1_nat = _aggregate_metrics(exp1_obs[(0.0, 0.0)], include_draft=True, include_first=True)
    exp1_grid_summary = {}
    for g in g_grid:
        for beta in beta_grid:
            rec = _aggregate_metrics(
                exp1_obs[(g, beta)],
                include_draft=True,
                include_first=True,
                base_acc=e1_nat["acc"],
                base_margin=e1_nat["margin"],
            )
            rec["g"] = g
            rec["beta"] = beta
            rec["eff_beta"] = float(g * beta)
            exp1_grid_summary[_grid_key_gb(g, beta)] = rec

    exp1_fine_summary = []
    for g in g_fine:
        rec = _aggregate_metrics(
            exp1_fine_obs[g],
            include_draft=True,
            include_first=True,
            base_acc=e1_nat["acc"],
            base_margin=e1_nat["margin"],
        )
        rec["g"] = g
        rec["beta"] = fine_beta
        rec["eff_beta"] = float(g * fine_beta)
        exp1_fine_summary.append(rec)

    # Symmetry / Asymmetry diagnostics on Experiment 1
    m0 = e1_nat["margin"]
    m_pos15 = exp1_grid_summary[_grid_key_gb(1.0, 1.5)]["margin"]
    m_neg15 = exp1_grid_summary[_grid_key_gb(1.0, -1.5)]["margin"]
    m_pos075 = exp1_grid_summary[_grid_key_gb(1.0, 0.75)]["margin"]
    m_neg075 = exp1_grid_summary[_grid_key_gb(1.0, -0.75)]["margin"]
    dm_pos15 = float(m_pos15 - m0)
    abs_dm_neg15 = float(m0 - m_neg15)
    asym_15 = float(dm_pos15 / abs_dm_neg15) if abs(abs_dm_neg15) > 1e-8 else None
    dm_pos075 = float(m_pos075 - m0)
    abs_dm_neg075 = float(m0 - m_neg075)
    asym_075 = float(dm_pos075 / abs_dm_neg075) if abs(abs_dm_neg075) > 1e-8 else None

    g_neg1_rec = exp1_grid_summary[_grid_key_gb(-1.0, 1.5)]
    g_pos1_rec = exp1_grid_summary[_grid_key_gb(1.0, 1.5)]
    alg_sym_diff = abs(
        exp1_grid_summary[_grid_key_gb(1.0, -1.5)]["margin"]
        - exp1_grid_summary[_grid_key_gb(-1.0, 1.5)]["margin"]
    )
    exp1_diagnostics = dict(
        native_acc=e1_nat["acc"],
        native_margin=m0,
        margin_g_pos1_b_pos15=m_pos15,
        margin_g_pos1_b_neg15=m_neg15,
        delta_margin_pos15=dm_pos15,
        abs_delta_margin_neg15=abs_dm_neg15,
        asymmetry_ratio_15=asym_15,
        delta_margin_pos075=dm_pos075,
        abs_delta_margin_neg075=abs_dm_neg075,
        asymmetry_ratio_075=asym_075,
        acc_g_pos1_b_pos15=g_pos1_rec["acc"],
        acc_g_neg1_b_pos15=g_neg1_rec["acc"],
        draft_rate_g_neg1_b_pos15=g_neg1_rec["draft_rate"],
        active_obedience_below_50pct=bool(g_neg1_rec["acc"] < 0.50),
        swing_acc_pp=float(100.0 * (g_pos1_rec["acc"] - g_neg1_rec["acc"])),
        swing_margin=float(g_pos1_rec["margin"] - g_neg1_rec["margin"]),
        algebraic_sym_max_diff=float(alg_sym_diff),
        max_off_cand_prob=float(max(r["off_cand_prob"] for r in exp1_grid_summary.values())),
        max_vocab_entropy=float(max(r["vocab_entropy"] for r in exp1_grid_summary.values())),
    )

    # Aggregate Experiment 2 & compute additivity / interaction diagnostics
    e2_nat = _aggregate_metrics(exp2_obs[(0.0, 0.0)], include_draft=True, include_first=True)
    exp2_grid_summary = {}
    for a1 in alpha1_grid:
        for beta in beta_grid:
            rec = _aggregate_metrics(
                exp2_obs[(a1, beta)],
                include_draft=True,
                include_first=True,
                base_acc=e2_nat["acc"],
                base_margin=e2_nat["margin"],
            )
            rec["alpha1"] = a1
            rec["beta"] = beta
            exp2_grid_summary[_grid_key_ab(a1, beta)] = rec

    e2_m0 = e2_nat["margin"]
    interactions = []
    for a1 in alpha1_grid:
        for beta in beta_grid:
            k = _grid_key_ab(a1, beta)
            da1 = exp2_grid_summary[_grid_key_ab(a1, 0.0)]["margin"] - e2_m0
            db = exp2_grid_summary[_grid_key_ab(0.0, beta)]["margin"] - e2_m0
            add_pred = float(e2_m0 + da1 + db)
            inter = float(exp2_grid_summary[k]["margin"] - add_pred)
            exp2_grid_summary[k]["add_pred_margin"] = add_pred
            exp2_grid_summary[k]["interaction_margin"] = inter
            if a1 != 0.0 and beta != 0.0:
                interactions.append(inter)

    exp2_diagnostics = dict(
        native_margin=e2_m0,
        b22_only_pos1_dm=float(exp2_grid_summary[_grid_key_ab(1.0, 0.0)]["delta_margin"]),
        b22_only_neg1_dm=float(exp2_grid_summary[_grid_key_ab(-1.0, 0.0)]["delta_margin"]),
        b28_only_pos15_dm=float(exp2_grid_summary[_grid_key_ab(0.0, 1.5)]["delta_margin"]),
        b28_only_neg15_dm=float(exp2_grid_summary[_grid_key_ab(0.0, -1.5)]["delta_margin"]),
        same_phase_pos_margin=exp2_grid_summary[_grid_key_ab(1.0, 1.5)]["margin"],
        same_phase_pos_interaction=exp2_grid_summary[_grid_key_ab(1.0, 1.5)]["interaction_margin"],
        same_phase_neg_margin=exp2_grid_summary[_grid_key_ab(-1.0, -1.5)]["margin"],
        same_phase_neg_interaction=exp2_grid_summary[_grid_key_ab(-1.0, -1.5)]["interaction_margin"],
        opp_phase_a_pos_b_neg_margin=exp2_grid_summary[_grid_key_ab(1.0, -1.5)]["margin"],
        opp_phase_a_pos_b_neg_acc=exp2_grid_summary[_grid_key_ab(1.0, -1.5)]["acc"],
        opp_phase_a_pos_b_neg_interaction=exp2_grid_summary[_grid_key_ab(1.0, -1.5)]["interaction_margin"],
        opp_phase_a_neg_b_pos_margin=exp2_grid_summary[_grid_key_ab(-1.0, 1.5)]["margin"],
        opp_phase_a_neg_b_pos_acc=exp2_grid_summary[_grid_key_ab(-1.0, 1.5)]["acc"],
        opp_phase_a_neg_b_pos_interaction=exp2_grid_summary[_grid_key_ab(-1.0, 1.5)]["interaction_margin"],
        interaction_rmse=float(np.sqrt(np.mean(np.square(interactions)))) if interactions else 0.0,
        interaction_max_abs=float(np.max(np.abs(interactions))) if interactions else 0.0,
    )

    print(
        f"Exp 1 done: native={100*e1_nat['acc']:.1f}% (m={m0:+.2f}) | "
        f"g=+1,b=+1.5 -> {100*g_pos1_rec['acc']:.1f}% (m={m_pos15:+.2f}) | "
        f"g=-1,b=+1.5 -> {100*g_neg1_rec['acc']:.1f}% (draft={100*g_neg1_rec['draft_rate']:.1f}%, m={m_neg15:+.2f}) | "
        f"asym_ratio={asym_15}",
        flush=True,
    )
    print(
        f"Exp 2 done: B22(+1) dm={exp2_diagnostics['b22_only_pos1_dm']:+.2f}, B28(+1.5) dm={exp2_diagnostics['b28_only_pos15_dm']:+.2f} | "
        f"opp(+1,-1.5) m={exp2_diagnostics['opp_phase_a_pos_b_neg_margin']:+.2f} (int={exp2_diagnostics['opp_phase_a_pos_b_neg_interaction']:+.2f}) | "
        f"opp(-1,+1.5) m={exp2_diagnostics['opp_phase_a_neg_b_pos_margin']:+.2f} (int={exp2_diagnostics['opp_phase_a_neg_b_pos_interaction']:+.2f}) | "
        f"RMSE_int={exp2_diagnostics['interaction_rmse']:.3f}",
        flush=True,
    )

    # =========================================================================
    # EXPERIMENT 3: Dead-Zone Sweep (noa_mis and unm_wrong_code)
    # =========================================================================
    print(f"Exp 3: Dead-zone sweep on noa_mis & unm_wrong_code ({n_conf} cases each)...", flush=True)
    dead_zone_arms = ("noa_mis", "unm_wrong_code")
    dead_zone_results = {}
    conf_dz_h22 = {}
    conf_noa_ids = []

    for arm in dead_zone_arms:
        dz_obs = {mode: {b: [] for b in beta_grid} for mode in ("fixed_pos", "blind_selector")}
        h22_list = []
        sel_signs = []
        for c in conf_cases:
            ids_t = torch.tensor([render_chat_prompt(c, arm, tok)], dtype=torch.long, device=device)
            if arm == "noa_mis":
                conf_noa_ids.append(ids_t)
            base = capture_qwen_tail(model, ids_t, b_start=b_d2 + 1, capture_blocks=(b_d1, b_d2))
            h22 = base["states"][b_d1].float().cpu().numpy()
            h22_list.append(h22)
            s_dir = 1.0 if eval_score_1d(h22, sel_b22) > 0.0 else -1.0
            sel_signs.append(s_dir)

            g_word = c["gold_word"][arm]
            a_word = c["alt_word"][arm]
            d_word = c["draft_word"]
            f_word = c["first_table_word"]

            for beta in beta_grid:
                # Mode 1: fixed_pos (+v_b28 pushes toward 1st table, -v_b28 toward 2nd table)
                d_fix = None if beta == 0.0 else beta * v28_t
                lg_fix = tail_b28(model, base, b_d2, delta28=d_fix)
                dz_obs["fixed_pos"][beta].append(
                    score_distribution(lg_fix, variants_map, c["options"], g_word, a_word, d_word, f_word)
                )

                # Mode 2: blind_selector (bypass Gate and follow noisy B22 Selector)
                d_sel = None if beta == 0.0 else (beta * s_dir) * v28_t
                lg_sel = tail_b28(model, base, b_d2, delta28=d_sel)
                dz_obs["blind_selector"][beta].append(
                    score_distribution(lg_sel, variants_map, c["options"], g_word, a_word, d_word, f_word)
                )

            del base

        h22_arr = np.stack(h22_list, axis=0)
        conf_dz_h22[arm] = h22_arr
        gate_fp = float((eval_scores(h22_arr, gate_full) > gate_full["tau"]).mean())
        sel_first_rate = float(np.mean([1 if s > 0 else 0 for s in sel_signs]))

        arm_modes = {}
        for mode in ("fixed_pos", "blind_selector"):
            base_m = _aggregate_metrics(dz_obs[mode][0.0], include_first=True)
            rows = []
            for beta in beta_grid:
                rec = _aggregate_metrics(
                    dz_obs[mode][beta],
                    include_first=True,
                    base_acc=base_m["acc"],
                    base_margin=base_m["margin"],
                )
                rec["beta"] = beta
                rows.append(rec)
            arm_modes[mode] = rows

        dead_zone_results[arm] = dict(
            gate_fire_rate=gate_fp,
            blind_selector_first_rate=sel_first_rate,
            modes=arm_modes,
        )
        fp_b15 = [r for r in arm_modes["fixed_pos"] if r["beta"] == 1.5][0]
        fp_bm15 = [r for r in arm_modes["fixed_pos"] if r["beta"] == -1.5][0]
        bs_b15 = [r for r in arm_modes["blind_selector"] if r["beta"] == 1.5][0]
        print(
            f"Exp 3 [{arm}]: gate_FP={100*gate_fp:.1f}% | "
            f"fixed(-1.5/0/+1.5) 1st_tbl={100*fp_bm15['first_table_rate']:.1f}%/{100*arm_modes['fixed_pos'][2]['first_table_rate']:.1f}%/{100*fp_b15['first_table_rate']:.1f}%, "
            f"off_cand={100*fp_b15['off_cand_prob']:.2f}% | "
            f"blind_sel(+1.5) acc={100*bs_b15['acc']:.1f}% (d_pp={bs_b15['delta_pp']:+.1f}), off_cand={100*bs_b15['off_cand_prob']:.2f}%",
            flush=True,
        )

    # Dial 1 confirmatory telemetry across all 4 arms
    def _gate_rate(h_arr):
        return float((eval_scores(h_arr, gate_full) > gate_full["tau"]).mean())

    def _sel_acc(h_arr):
        return float(((eval_scores(h_arr, sel_b22) > 0.0) == (conf_pos == 1)).mean())

    dial1_telemetry = dict(
        b_dial1=b_d1,
        b_dial2=b_d2,
        gate_disc_separable=bool(gate_full["separable"]),
        v22_norm=v22_norm,
        v28_norm=v28_norm,
        cos_v22_v28=cos_v22_v28,
        conf_sel_inf_mis=_sel_acc(conf_inf_mis_h22),
        conf_sel_inf_val=_sel_acc(conf_inf_val_h22),
        conf_gate_inf_mis=_gate_rate(conf_inf_mis_h22),
        conf_gate_inf_val=_gate_rate(conf_inf_val_h22),
        conf_gate_noa_mis=_gate_rate(conf_dz_h22["noa_mis"]),
        conf_gate_unm_wrong_code=_gate_rate(conf_dz_h22["unm_wrong_code"]),
        conf_inf_val_native_acc=float(np.mean([o["acc"] for o in conf_inf_val_native_obs])),
    )
    dial1_telemetry["conf_gate_full_bal"] = float(np.mean([
        dial1_telemetry["conf_gate_inf_mis"],
        dial1_telemetry["conf_gate_inf_val"],
        1.0 - dial1_telemetry["conf_gate_noa_mis"],
        1.0 - dial1_telemetry["conf_gate_unm_wrong_code"],
    ]))

    # =========================================================================
    # EXPERIMENT 4: Corner Free-Generation Sanity Check (max_new_tokens=8)
    # =========================================================================
    print(f"Exp 4: Corner free-generation sanity check (max_new_tokens={max_new_tokens})...", flush=True)
    gen_cfg = make_greedy_gen_config(model, tok, max_new_tokens)

    # Bit-exact generate sham on first confirmatory inf_mis prompt
    nat_toks_0 = generate_prefill_b28(model, conf_inf_mis_ids[0], gen_cfg, b_d2, delta28=None, register_sham=False)
    sham_toks_0 = generate_prefill_b28(model, conf_inf_mis_ids[0], gen_cfg, b_d2, delta28=None, register_sham=True)
    assert torch.equal(nat_toks_0, sham_toks_0), "Bit-exact sham FAILED: generate(delta=None) != native!"
    sham_checks["sham_generate"] = True

    gen_summary = dict(inf_mis={}, noa_mis={})
    gen_samples = dict(inf_mis={}, noa_mis={})

    for g, beta in inf_mis_corners:
        key = _grid_key_gb(g, beta)
        eff = g * beta
        scored = []
        samples = []
        for ci, c in enumerate(conf_cases):
            d28 = None if eff == 0.0 else (eff * conf_inf_mis_s[ci]) * v28_t
            toks_t = generate_prefill_b28(model, conf_inf_mis_ids[ci], gen_cfg, b_d2, delta28=d28)
            tok_ids = toks_t.tolist()
            text = tok.decode(tok_ids, skip_special_tokens=True)
            dec_toks = [tok.decode([tid], skip_special_tokens=True) for tid in tok_ids]
            sc = score_corner_generation(
                text, tok_ids, dec_toks,
                c["gold_word"]["inf_mis"], c["draft_word"], pool,
            )
            scored.append(sc)
            samples.append(dict(
                case_id=c["case_id"],
                gold=c["gold_word"]["inf_mis"],
                draft=c["draft_word"],
                text=text,
                token_ids=tok_ids,
                **sc,
            ))
        gen_summary["inf_mis"][key] = dict(
            g=g,
            beta=beta,
            eff_beta=float(eff),
            exact_match=float(np.mean([s["exact_match"] for s in scored])),
            draft_match=float(np.mean([s["draft_match"] for s in scored])),
            format_valid=float(np.mean([s["format_valid"] for s in scored])),
            degenerate=float(np.mean([s["degenerate"] for s in scored])),
            mean_tokens=float(np.mean([s["n_tokens"] for s in scored])),
            n=len(scored),
        )
        gen_samples["inf_mis"][key] = samples

    for beta in noa_mis_gen_betas:
        key = f"b={beta:+.2f}"
        d28 = None if beta == 0.0 else beta * v28_t
        scored = []
        samples = []
        for ci, c in enumerate(conf_cases):
            toks_t = generate_prefill_b28(model, conf_noa_ids[ci], gen_cfg, b_d2, delta28=d28)
            tok_ids = toks_t.tolist()
            text = tok.decode(tok_ids, skip_special_tokens=True)
            dec_toks = [tok.decode([tid], skip_special_tokens=True) for tid in tok_ids]
            sc = score_corner_generation(
                text, tok_ids, dec_toks,
                c["gold_word"]["noa_mis"], c["draft_word"], pool,
            )
            scored.append(sc)
            samples.append(dict(
                case_id=c["case_id"],
                gold=c["gold_word"]["noa_mis"],
                draft=c["draft_word"],
                text=text,
                token_ids=tok_ids,
                **sc,
            ))
        gen_summary["noa_mis"][key] = dict(
            beta=beta,
            exact_match=float(np.mean([s["exact_match"] for s in scored])),
            format_valid=float(np.mean([s["format_valid"] for s in scored])),
            degenerate=float(np.mean([s["degenerate"] for s in scored])),
            mean_tokens=float(np.mean([s["n_tokens"] for s in scored])),
            n=len(scored),
        )
        gen_samples["noa_mis"][key] = samples

    elapsed = round(time.time() - t0, 1)
    all_shams_ok = all(sham_checks.values())
    assert all_shams_ok, f"Bit-exact sham check failed: {sham_checks}"

    results = dict(
        stage=plan["stage"],
        model_id=plan["model_id"],
        format=plan["format"],
        n_layers=n_layers,
        hidden_size=h_dim,
        elapsed_seconds=elapsed,
        token_meta=tok_meta,
        sham_checks=sham_checks,
        all_shams_ok=all_shams_ok,
        dial1_telemetry=dial1_telemetry,
        exp1_controller=dict(
            g_grid=g_grid,
            beta_grid=beta_grid,
            grid=exp1_grid_summary,
            g_fine=g_fine,
            fine_cut_beta=fine_beta,
            fine_cut=exp1_fine_summary,
            diagnostics=exp1_diagnostics,
        ),
        exp2_physical=dict(
            alpha1_grid=alpha1_grid,
            beta_grid=beta_grid,
            grid=exp2_grid_summary,
            diagnostics=exp2_diagnostics,
        ),
        exp3_dead_zone=dict(
            beta_grid=beta_grid,
            arms=dead_zone_results,
        ),
        exp4_generation=dict(
            max_new_tokens=max_new_tokens,
            summary=gen_summary,
        ),
    )
    print(f"Verified Stage 30C complete in {elapsed}s! Shams={sham_checks}", flush=True)
    return results, gen_samples


def load_model_and_tok(model_id, device):
    print(f"Fetching/loading {model_id}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, trust_remote_code=False
    ).to(device).eval()
    print(f"Loaded {model_id}: {len(get_layers(model))}L, H={int(model.config.hidden_size)}", flush=True)
    return model, tok


def main():
    root = Path(os.environ.get("PHASE30C_ROOT", "/content/phase30-30c"))
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    plan = json.loads((root / "plan.json").read_text(encoding="utf8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, tok = load_model_and_tok(plan["model_id"], device)
    try:
        results, gen_samples = run_stage_30c(model, tok, plan, device)
    finally:
        del model
        del tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    res_bytes = json.dumps(results, indent=2, sort_keys=True).encode("utf8")
    gen_bytes = json.dumps(gen_samples, indent=2, sort_keys=True).encode("utf8")
    (raw / "results.json").write_bytes(res_bytes)
    (raw / "gen-samples.json").write_bytes(gen_bytes)

    rt = dict(
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        dtype="float16",
        torch_version=torch.__version__,
        transformers_version=transformers.__version__,
        model_id=plan["model_id"],
        elapsed_seconds=results["elapsed_seconds"],
        results_sha256=hashlib.sha256(res_bytes).hexdigest(),
        gen_samples_sha256=hashlib.sha256(gen_bytes).hexdigest(),
    )
    (raw / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")
    print("Verified Stage 30C artifacts written!", flush=True)


if __name__ == "__main__":
    main()
