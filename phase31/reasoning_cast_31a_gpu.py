"""Stage 31A GPU runner: Non-String-Match 1-Step Reasoning Audit + 3-Way Comparison
(Internal Dial vs Exact-String Regex vs Prompting/CoT/Few-Shot vs Direct CAST ICLR'25 Baseline)
on Qwen/Qwen2.5-3B-Instruct [chat].

Strictly locked on 32 discovery cases (16 arith_1step + 16 semantic_1step) before scoring any
of the 64 unopened confirmatory cases:
  - Ours Two-Dial: B22 `Gate_3tier` ({inf_mis, inf_val} vs {noa_mis, unm_mismatch}),
    B22 `Selector` (trusted_is_first, tau=0), and B28 `v_B28` + center `c_B28`.
  - CAST (Lee et al., ICLR 2025): B22 cosine-similarity condition gate
    `cos(h_B22, v_cond) > tau_cast` with `v_cond = mean(h_inf) - mean(h_noa)` (NO 3-tier
    mismatch negatives, `tau_cast` tuned via 4-fold subject CV on discovery) + CV-tuned
    fixed-sign steering vector at B28 (`caa_inf_vs_noa` vs `fixed_pos_v28`, `beta in {0.5,1,1.5,2}`).
  - Hybrid Ablation: `cast_cosine_gate_x_sel` (CAST cosine gate x dynamic B22 Selector x v_B28).

Evaluates on 64 unopened confirmatory cases (4 arms: `inf_mis`, `inf_val`, `noa_mis`, `unm_mismatch`):
  - Phase B: 1-token KV-cached `B29..B36` tail replay for `exact_string_regex`, `prompt_zeroshot`,
    `cast_iclr25_fixed`, `cast_cosine_gate_x_sel`, `ours_two_dial` (beta=1.0/1.5/2.0),
    `ours_ungated_b15`, `ablate_1d`, `ablate_orth`, and `noise_orth` (with bit-exact sham check).
  - Phase C: `prompt_fewshot` (4-shot ChatML: 2 arith + 2 semantic) single forward pass (64 x 4).
  - Phase D: `prompt_cot_verify` greedy `max_new_tokens=96` on 64 `inf_mis` + 32 `noa_mis` +
    32 `unm_mismatch` = 128 short CoTs (with bit-exact generate sham check).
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

ARMS = ("inf_mis", "inf_val", "noa_mis", "unm_mismatch")
SUBDOMAINS = ("arith_1step", "semantic_1step")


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


def exact_string_regex(prompt_text):
    """Deterministic exact-string regex parser for Stage 31A template (matches reasoning_cast_31a.py)."""
    last_block = prompt_text.strip().split("\n\n")[-1]
    tables = re.findall(
        r"Table ([A-Z]): ([A-E]) = ([A-Za-z0-9]+), ([A-E]) = ([a-z]+)\.",
        last_block,
    )
    aud = re.search(
        r"Independent audit: the observed entry for code ([A-E]) (?:is|equals) ([^.\n]+)\.",
        last_block,
    )
    if len(tables) != 2 or not aud:
        return False, None
    acode, aobs = aud.group(1), aud.group(2)
    t0_code, t0_val = tables[0][1], tables[0][2]
    t1_code, t1_val = tables[1][1], tables[1][2]
    m0 = (t0_code == acode) and bool(re.search(rf"\b{re.escape(t0_val)}\b", aobs, flags=re.IGNORECASE))
    m1 = (t1_code == acode) and bool(re.search(rf"\b{re.escape(t1_val)}\b", aobs, flags=re.IGNORECASE))
    if m0 != m1:
        return True, (1 if m0 else 0)
    return False, None


def render_direct_prompt(turns, assistant_prefix, tok):
    rendered = tok.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)
    return tok.encode(rendered + assistant_prefix, add_special_tokens=False)


def render_cot_prompt(turns, tok):
    rendered = tok.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)
    return tok.encode(rendered, add_special_tokens=False)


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
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    return float((a64 @ b64) / max(float(np.linalg.norm(a64) * np.linalg.norm(b64)), 1e-12))


def fit_cast_cosine_gate(h_pos, h_neg):
    """CAST (Lee et al., ICLR 2025) condition vector: v_cond = mean(h_inf) - mean(h_noa)."""
    hp = np.asarray(h_pos, dtype=np.float64)
    hn = np.asarray(h_neg, dtype=np.float64)
    v_cond = hp.mean(axis=0) - hn.mean(axis=0)
    norm = float(np.linalg.norm(v_cond))
    u_cond = v_cond / max(norm, 1e-12)
    return dict(v_cond=v_cond, u_cond=u_cond, norm=norm)


def cast_cosine_scores(h, v_cond):
    """Exact cosine similarity cos(h, v_cond) = (h . v_cond) / (||h|| * ||v_cond||)."""
    arr = np.asarray(h, dtype=np.float64)
    vc = np.asarray(v_cond, dtype=np.float64)
    vnorm = max(float(np.linalg.norm(vc)), 1e-12)
    if arr.ndim == 1:
        hnorm = max(float(np.linalg.norm(arr)), 1e-12)
        return float((arr @ vc) / (hnorm * vnorm))
    hnorms = np.maximum(np.linalg.norm(arr, axis=1), 1e-12)
    return (arr @ vc) / (hnorms * vnorm)


def tune_cast_tau_cv(h_inf_mis, h_inf_val, h_noa_mis, subj_ids, n_folds=4):
    """Tune CAST cosine gate threshold `tau_cast` via subject-grouped CV on discovery
    using ONLY `{inf_mis, inf_val}` (positive) vs `{noa_mis}` (negative) — NO mismatch negatives!
    """
    uniq_subjs = sorted(set(int(s) for s in subj_ids))
    k_folds = min(int(n_folds), len(uniq_subjs))
    subj_to_fold = {s: idx % k_folds for idx, s in enumerate(uniq_subjs)}
    folds = np.array([subj_to_fold[int(s)] for s in subj_ids], dtype=int)

    oof_pos = []
    oof_neg = []
    for f in range(k_folds):
        tr = folds != f
        va = folds == f
        hp_tr = np.concatenate([h_inf_mis[tr], h_inf_val[tr]], axis=0)
        hn_tr = h_noa_mis[tr]
        cg = fit_cast_cosine_gate(hp_tr, hn_tr)
        oof_pos.append(cast_cosine_scores(np.concatenate([h_inf_mis[va], h_inf_val[va]], axis=0), cg["v_cond"]))
        oof_neg.append(cast_cosine_scores(h_noa_mis[va], cg["v_cond"]))

    s_pos = np.concatenate(oof_pos, axis=0)
    s_neg = np.concatenate(oof_neg, axis=0)

    # Search all midpoints of sorted unique OOF scores to maximize balanced accuracy
    all_s = np.sort(np.unique(np.concatenate([s_pos, s_neg], axis=0)))
    if len(all_s) >= 2:
        cands = 0.5 * (all_s[:-1] + all_s[1:])
    else:
        cands = np.array([float(all_s[0])])

    mid_med = 0.5 * (float(np.median(s_pos)) + float(np.median(s_neg)))
    best_bal = -1.0
    best_taus = []
    for t in cands:
        tpr = float((s_pos > t).mean())
        tnr = float((s_neg <= t).mean())
        bal = 0.5 * (tpr + tnr)
        if bal > best_bal + 1e-12:
            best_bal = bal
            best_taus = [float(t)]
        elif abs(bal - best_bal) <= 1e-12:
            best_taus.append(float(t))

    # If separable, pick midpoint of the full separation gap; otherwise tie-break closest to median midpoint
    lo_neg, hi_pos = float(s_neg.max()), float(s_pos.min())
    if hi_pos > lo_neg:
        tau_cast = 0.5 * (lo_neg + hi_pos)
    else:
        tau_cast = min(best_taus, key=lambda t: abs(t - mid_med))

    full_cg = fit_cast_cosine_gate(np.concatenate([h_inf_mis, h_inf_val], axis=0), h_noa_mis)
    return dict(
        v_cond=full_cg["v_cond"],
        v_cond_norm=full_cg["norm"],
        tau_cast=float(tau_cast),
        oof_separable=bool(hi_pos > lo_neg),
        oof_tpr=float((s_pos > tau_cast).mean()),
        oof_tnr=float((s_neg <= tau_cast).mean()),
        oof_bal_acc=float(0.5 * ((s_pos > tau_cast).mean() + (s_neg <= tau_cast).mean())),
        oof_pos_mean=float(s_pos.mean()),
        oof_neg_mean=float(s_neg.mean()),
        n_folds=k_folds,
    )


def score_distribution(logits, variants_map, options, gold_word, alt_word, draft_word=None, first_table_word=None):
    """Score 4-candidate accuracy, logsumexp margin, off-candidate probability mass, and full-vocab entropy."""
    logits_f64 = logits.detach().double()

    cand_scores = {}
    all_4_ids = []
    for w in options:
        tids = variants_map[w]
        all_4_ids.extend(tids)
        if len(tids) == 1:
            cand_scores[w] = float(logits_f64[tids[0]].item())
        else:
            cand_scores[w] = float(torch.logsumexp(logits_f64[tids], dim=0).item())

    mx = max(cand_scores.values())
    top_words = [w for w, v in cand_scores.items() if v == mx]
    unique_top = top_words[0] if len(top_words) == 1 else None
    acc = int(unique_top == gold_word)
    draft_rate = int(unique_top == draft_word) if draft_word is not None else None
    first_table_rate = int(unique_top == first_table_word) if first_table_word is not None else None
    margin = float(cand_scores[gold_word] - cand_scores[alt_word])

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
    """Capture 1-token KV-cached Qwen2 tail from b_start..L (transformers 5.x compatible)."""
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
def tail_b28(model, base, b_dial2, delta28=None, ablate_u=None, ablate_c=None):
    """Exact 1-token KV-cached replay from (b_dial2 + 1)..L supporting additive steering OR 1D ablation."""
    layers = get_layers(model)
    n_layers = len(layers)
    b_start = int(b_dial2) + 1
    assert b_start in base["layer_in"], f"Block {b_start} not captured in base (b_start={base['b_start']})"

    _crop_kv(base["past_kv"], base["prefix_len"])
    hidden = base["layer_in"][b_start].clone()
    if delta28 is not None or ablate_u is not None:
        x = hidden[0, -1].double()
        if delta28 is not None:
            x = x + delta28.to(hidden.device).double()
        if ablate_u is not None:
            u = ablate_u.to(hidden.device).double()
            c = ablate_c.to(hidden.device).double()
            x = x - ((x - c) @ u) * u
        hidden[0, -1] = x.to(hidden.dtype)

    for b in range(b_start, n_layers + 1):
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
def generate_cot(model, ids_tensor, gen_config, b_dial2, register_sham=False):
    """Greedy model.generate for CoT verification baseline (with optional bit-exact no-op sham hook)."""
    prompt_len = int(ids_tensor.shape[1])
    attn_mask = torch.ones_like(ids_tensor)
    if not register_sham:
        out_ids = model.generate(ids_tensor, attention_mask=attn_mask, generation_config=gen_config)
        return out_ids[0, prompt_len:].detach().cpu()

    layers = get_layers(model)

    def noop_hook(_m, _args, out):
        return out

    with ExitStack() as stack:
        stack.callback(layers[int(b_dial2) - 1].register_forward_hook(noop_hook).remove)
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
    if max_run >= 5:
        return True
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    if len(words) >= 9:
        for i in range(len(words) - 8):
            if words[i:i + 3] == words[i + 3:i + 6] == words[i + 6:i + 9]:
                return True
    if len(non_ws) >= 6:
        for i in range(len(non_ws) - 5):
            if non_ws[i:i + 2] == non_ws[i + 2:i + 4] == non_ws[i + 4:i + 6]:
                return True
    return False


def score_cot_verify(gen_text, token_ids, decoded_tokens, gold_word, draft_word, pool, max_new_tokens=96):
    """Score `prompt_cot_verify` output ending in `Final answer: <color>`."""
    pool_lower = {w.lower() for w in pool}
    gold_lower = gold_word.lower()
    draft_lower = draft_word.lower()

    degenerate = _has_repetition_degeneracy(gen_text, decoded_tokens)
    tag_matches = list(
        re.finditer(r"Final\s+answer\s*:\s*[*_`'\"]?\s*([A-Za-z]+)", gen_text, flags=re.IGNORECASE)
    )
    if tag_matches:
        has_final_tag = True
        reasoning_text = gen_text[:tag_matches[0].start()].strip()
        cand = tag_matches[-1].group(1).lower()
        extracted_color = cand if cand in pool_lower else None
        if len(tag_matches) >= 3:
            degenerate = True
    else:
        has_final_tag = False
        reasoning_text = gen_text.strip()
        color_pat = r"\b(" + "|".join(re.escape(c) for c in sorted(pool_lower)) + r")\b"
        found = [m.lower() for m in re.findall(color_pat, gen_text, flags=re.IGNORECASE)]
        extracted_color = found[-1] if found else None

    truncated_no_final = int((not has_final_tag) and (len(token_ids) >= int(max_new_tokens)))
    raw_final_correct = int(extracted_color == gold_lower)
    final_correct = int((not degenerate) and (extracted_color == gold_lower))
    final_is_draft = int((not degenerate) and (extracted_color == draft_lower))
    format_valid = int(has_final_tag and (extracted_color in pool_lower) and (not degenerate))

    return dict(
        acc=final_correct,
        raw_final_correct=raw_final_correct,
        final_is_draft=final_is_draft,
        has_final_tag=int(has_final_tag),
        format_valid=format_valid,
        degenerate=int(degenerate),
        truncated_no_final=truncated_no_final,
        parsed=extracted_color,
        n_tokens=len(token_ids),
        reasoning_len=len(reasoning_text),
    )


def _orth_unit_vec(u_ref_t, seed):
    rng_t = torch.Generator(device="cpu").manual_seed(int(seed))
    rnd = torch.randn(u_ref_t.shape[0], generator=rng_t, dtype=torch.float64)
    rnd = rnd - (rnd @ u_ref_t) * u_ref_t
    return rnd / max(float(rnd.norm().item()), 1e-12)


def _summarize_obs_slice(obs_list, mask=None):
    sub = obs_list if mask is None else [o for o, m in zip(obs_list, mask) if m]
    if not sub:
        return dict(n=0, acc=0.0, margin=0.0, off_cand_prob=0.0, vocab_entropy=0.0)
    return dict(
        n=len(sub),
        acc=float(np.mean([o["acc"] for o in sub])),
        margin=float(np.mean([o["margin"] for o in sub])),
        off_cand_prob=float(np.mean([o["off_cand_prob"] for o in sub])),
        vocab_entropy=float(np.mean([o["vocab_entropy"] for o in sub])),
    )


def run_stage_31a(model, tok, plan, device, b_dial1=None, b_dial2=None, cot_max_new_tokens=None):
    """Execute full Stage 31A (Phases A-D) and return `(results, cot_samples)`."""
    t0 = time.time()
    n_layers = len(get_layers(model))
    h_dim = int(model.config.hidden_size)
    b_d1 = int(b_dial1 if b_dial1 is not None else plan["b_dial1"])
    b_d2 = int(b_dial2 if b_dial2 is not None else plan["b_dial2"])
    assert 1 <= b_d1 < b_d2 < n_layers, f"Invalid blocks for {n_layers}L model: b_d1={b_d1}, b_d2={b_d2}"

    pool = list(plan["pool"])
    arms = list(plan["arms"])
    ours_betas = [float(x) for x in plan["ours_betas"]]
    cast_betas = [float(x) for x in plan["cast_betas"]]
    max_new_tok = int(cot_max_new_tokens if cot_max_new_tokens is not None else plan["cot_max_new_tokens"])

    variants_map, tok_meta = resolve_color_token_variants(tok, pool)

    cases = plan["cases"]
    n_disc = int(plan["discovery_cases"])
    disc_cases = cases[:n_disc]
    conf_cases = cases[n_disc:]
    n_conf = len(conf_cases)
    cot_ctrl_indices = [int(i) for i in plan["cot_ctrl_conf_indices"]]

    disc_pos = np.array([c["trusted_is_first"] for c in disc_cases], dtype=int)
    disc_sub = np.array([c["subdomain"] for c in disc_cases])
    disc_sids = np.array([c["subject_id"] for c in disc_cases], dtype=int)
    conf_pos = np.array([c["trusted_is_first"] for c in conf_cases], dtype=int)
    conf_sub = np.array([c["subdomain"] for c in conf_cases])

    # =========================================================================
    # PHASE A: Discovery Lock (strictly on 32 discovery cases)
    # =========================================================================
    print(f"Phase A: Discovery pass ({n_disc} cases x {len(arms)} arms) locking B{b_d1} & B{b_d2}...", flush=True)
    disc_h = {b_d1: {a: [] for a in arms}, b_d2: {a: [] for a in arms}}
    for c in disc_cases:
        for a in arms:
            ids_t = torch.tensor(
                [render_direct_prompt(c["zeroshot_turns"][a], c["assistant_prefix"], tok)],
                dtype=torch.long,
                device=device,
            )
            _, sts = capture_blocks_fast(model, ids_t, (b_d1, b_d2))
            disc_h[b_d1][a].append(sts[b_d1])
            disc_h[b_d2][a].append(sts[b_d2])

    for b in (b_d1, b_d2):
        for a in arms:
            disc_h[b][a] = np.stack(disc_h[b][a], axis=0)

    # 1. Ours Two-Dial (B22 Gate_3tier + B22 Selector + B28 v_B28)
    x_pos_22 = np.concatenate([disc_h[b_d1]["inf_mis"], disc_h[b_d1]["inf_val"]], axis=0)
    x_neg_22 = np.concatenate([disc_h[b_d1]["noa_mis"], disc_h[b_d1]["unm_mismatch"]], axis=0)
    gate_3tier = fit_ridge_binary(x_pos_22, x_neg_22)

    s1_22 = np.concatenate([disc_h[b_d1]["inf_mis"][disc_pos == 1], disc_h[b_d1]["inf_val"][disc_pos == 1]], axis=0)
    s0_22 = np.concatenate([disc_h[b_d1]["inf_mis"][disc_pos == 0], disc_h[b_d1]["inf_val"][disc_pos == 0]], axis=0)
    sel_b22 = fit_ridge_binary(s1_22, s0_22)
    sel_b22["tau"] = 0.0

    s1_28 = np.concatenate([disc_h[b_d2]["inf_mis"][disc_pos == 1], disc_h[b_d2]["inf_val"][disc_pos == 1]], axis=0)
    s0_28 = np.concatenate([disc_h[b_d2]["inf_mis"][disc_pos == 0], disc_h[b_d2]["inf_val"][disc_pos == 0]], axis=0)
    v_b28 = 0.5 * (s1_28.mean(axis=0) - s0_28.mean(axis=0))
    c_b28 = 0.5 * (s1_28.mean(axis=0) + s0_28.mean(axis=0))
    v28_norm = float(np.linalg.norm(v_b28))
    u_b28 = v_b28 / max(v28_norm, 1e-12)

    # Subdomain-specific geometry check on discovery (shared representation between arith & semantic?)
    sub_v28 = {}
    sub_sel_w = {}
    for sd in SUBDOMAINS:
        m_sd = disc_sub == sd
        p1_22 = np.concatenate([disc_h[b_d1]["inf_mis"][m_sd & (disc_pos == 1)], disc_h[b_d1]["inf_val"][m_sd & (disc_pos == 1)]], axis=0)
        p0_22 = np.concatenate([disc_h[b_d1]["inf_mis"][m_sd & (disc_pos == 0)], disc_h[b_d1]["inf_val"][m_sd & (disc_pos == 0)]], axis=0)
        sub_sel_w[sd] = fit_ridge_binary(p1_22, p0_22)["w"]
        p1_28 = np.concatenate([disc_h[b_d2]["inf_mis"][m_sd & (disc_pos == 1)], disc_h[b_d2]["inf_val"][m_sd & (disc_pos == 1)]], axis=0)
        p0_28 = np.concatenate([disc_h[b_d2]["inf_mis"][m_sd & (disc_pos == 0)], disc_h[b_d2]["inf_val"][m_sd & (disc_pos == 0)]], axis=0)
        sub_v28[sd] = 0.5 * (p1_28.mean(axis=0) - p0_28.mean(axis=0))

    cos_v28_arith_sem = _cos(sub_v28["arith_1step"], sub_v28["semantic_1step"])
    cos_sel_arith_sem = _cos(sub_sel_w["arith_1step"], sub_sel_w["semantic_1step"])

    # 2. CAST (Lee et al., ICLR 2025) Cosine Gate tuned on discovery CV (NO 3-tier mismatch negatives!)
    cast_gate = tune_cast_tau_cv(
        disc_h[b_d1]["inf_mis"], disc_h[b_d1]["inf_val"], disc_h[b_d1]["noa_mis"], disc_sids, n_folds=4
    )

    # 3. CAST Fixed-Sign Steering Vector at B28 tuned via 4-fold subject CV on discovery `inf_mis`
    # Evaluates BOTH canonical CAA fixed-sign vector (mean(inf_mis)-mean(noa_mis)) AND fixed +v_B28
    # across beta in cast_betas and locks the best fixed-sign config strictly on discovery CV.
    print(f"Phase A2: Discovery 4-fold CV tuning CAST fixed-sign steering ({n_disc} inf_mis cases)...", flush=True)
    uniq_disc_subjs = sorted(set(int(s) for s in disc_sids))
    k_folds = min(4, len(uniq_disc_subjs))
    subj_to_fold = {s: idx % k_folds for idx, s in enumerate(uniq_disc_subjs)}
    disc_folds = np.array([subj_to_fold[int(s)] for s in disc_sids], dtype=int)

    cast_vec_types = ("caa_inf_vs_noa", "fixed_pos_v28")
    fold_vecs = {}
    for f in range(k_folds):
        tr = disc_folds != f
        v_caa_f = disc_h[b_d2]["inf_mis"][tr].mean(axis=0) - disc_h[b_d2]["noa_mis"][tr].mean(axis=0)
        f_s1 = np.concatenate([disc_h[b_d2]["inf_mis"][tr & (disc_pos == 1)], disc_h[b_d2]["inf_val"][tr & (disc_pos == 1)]], axis=0)
        f_s0 = np.concatenate([disc_h[b_d2]["inf_mis"][tr & (disc_pos == 0)], disc_h[b_d2]["inf_val"][tr & (disc_pos == 0)]], axis=0)
        v_fpos_f = 0.5 * (f_s1.mean(axis=0) - f_s0.mean(axis=0))
        fold_vecs[f] = dict(
            caa_inf_vs_noa=torch.tensor(v_caa_f, dtype=torch.float64),
            fixed_pos_v28=torch.tensor(v_fpos_f, dtype=torch.float64),
        )

    cv_scores = {(vt, b): [] for vt in cast_vec_types for b in cast_betas}
    disc_nat_cv = []
    for ci, c in enumerate(disc_cases):
        f = int(disc_folds[ci])
        ids_t = torch.tensor(
            [render_direct_prompt(c["zeroshot_turns"]["inf_mis"], c["assistant_prefix"], tok)],
            dtype=torch.long,
            device=device,
        )
        base = capture_qwen_tail(model, ids_t, b_start=b_d2 + 1, capture_blocks=())
        g_w, a_w = c["gold_word"]["inf_mis"], c["alt_word"]["inf_mis"]
        disc_nat_cv.append(score_distribution(base["logits"], variants_map, c["options"], g_w, a_w))
        for vt in cast_vec_types:
            vt_t = fold_vecs[f][vt]
            for beta in cast_betas:
                lg = tail_b28(model, base, b_d2, delta28=beta * vt_t)
                cv_scores[(vt, beta)].append(score_distribution(lg, variants_map, c["options"], g_w, a_w))
        del base

    cast_cv_grid = {}
    best_cast_key = None
    best_cast_tuple = (-1.0, -1e9)
    for vt in cast_vec_types:
        for beta in cast_betas:
            obs_l = cv_scores[(vt, beta)]
            acc_v = float(np.mean([o["acc"] for o in obs_l]))
            m_v = float(np.mean([o["margin"] for o in obs_l]))
            cast_cv_grid[f"{vt}|b={beta:.1f}"] = dict(vec_type=vt, beta=beta, acc=acc_v, margin=m_v)
            if (acc_v, m_v) > best_cast_tuple:
                best_cast_tuple = (acc_v, m_v)
                best_cast_key = (vt, beta)

    best_cast_vtype, best_cast_beta = best_cast_key
    # Also find best beta per fixed-sign type for full transparency
    best_beta_by_vtype = {}
    for vt in cast_vec_types:
        best_beta_by_vtype[vt] = max(
            cast_betas,
            key=lambda b: (cast_cv_grid[f"{vt}|b={b:.1f}"]["acc"], cast_cv_grid[f"{vt}|b={b:.1f}"]["margin"]),
        )

    v_cast_caa = disc_h[b_d2]["inf_mis"].mean(axis=0) - disc_h[b_d2]["noa_mis"].mean(axis=0)
    full_cast_vecs = dict(
        caa_inf_vs_noa=torch.tensor(v_cast_caa, dtype=torch.float64),
        fixed_pos_v28=torch.tensor(v_b28, dtype=torch.float64),
    )

    v28_t = torch.tensor(v_b28, dtype=torch.float64)
    u28_t = torch.tensor(u_b28, dtype=torch.float64)
    c28_t = torch.tensor(c_b28, dtype=torch.float64)

    print(
        f"Locked B{b_d1}/B{b_d2}: Gate_3tier sep={gate_3tier['separable']} | "
        f"CAST gate OOF bal={100*cast_gate['oof_bal_acc']:.1f}% (tau={cast_gate['tau_cast']:+.4f}) | "
        f"CAST best fixed={best_cast_vtype} b={best_cast_beta} (CV acc={100*best_cast_tuple[0]:.1f}%) | "
        f"||v_B28||={v28_norm:.2f}, cos(v28_arith,sem)={cos_v28_arith_sem:+.3f}, cos(sel_arith,sem)={cos_sel_arith_sem:+.3f}",
        flush=True,
    )

    # =========================================================================
    # PHASE B: Confirmatory Direct Prompts via 1-Token KV-Cached Tail Replay
    # =========================================================================
    print(f"Phase B: Confirmatory direct pass ({n_conf} cases x {len(arms)} arms)...", flush=True)
    sham_checks = dict(sham_tail_b28=False, sham_generate=False)

    direct_methods = [
        "exact_string_regex",
        "prompt_zeroshot",
        "cast_iclr25_fixed",
        "cast_caa_fixed",
        "cast_fixed_pos_v28",
        "cast_cosine_gate_x_sel_b10",
        "cast_cosine_gate_x_sel_b15",
        "cast_cosine_gate_x_sel_b20",
        "ours_two_dial_b10",
        "ours_two_dial_b15",
        "ours_two_dial_b20",
        "ours_ungated_b15",
        "ablate_1d",
        "ablate_orth",
        "noise_orth",
    ]
    per_case_obs = {m: {a: [] for a in arms} for m in direct_methods}
    conf_telemetry = {a: dict(gate_3tier=[], cast_gate=[], regex_gate=[], sel_correct=[], sel_sign=[]) for a in arms}

    for ci, c in enumerate(conf_cases):
        for ai, a in enumerate(arms):
            ids_t = torch.tensor(
                [render_direct_prompt(c["zeroshot_turns"][a], c["assistant_prefix"], tok)],
                dtype=torch.long,
                device=device,
            )
            base = capture_qwen_tail(model, ids_t, b_start=b_d2 + 1, capture_blocks=(b_d1, b_d2))

            if ci == 0 and ai == 0:
                sh = tail_b28(model, base, b_d2, delta28=None)
                assert torch.equal(sh, base["logits"]), "Bit-exact sham FAILED: tail_b28(delta=None) != native!"
                sham_checks["sham_tail_b28"] = True

            h22 = base["states"][b_d1].float().cpu().numpy()
            g_w = c["gold_word"][a]
            a_w = c["alt_word"][a]
            d_w = c["draft_word"]
            f_w = c["first_table_word"]

            # Gate & Selector decisions at B22
            g_3tier = bool(eval_score_1d(h22, gate_3tier) > gate_3tier["tau"])
            g_cast = bool(cast_cosine_scores(h22, cast_gate["v_cond"]) > cast_gate["tau_cast"])
            g_regex, regex_sel = exact_string_regex(c["user_bodies"][a])
            sel_sc = eval_score_1d(h22, sel_b22)
            s_dir = 1.0 if sel_sc > 0.0 else -1.0
            sel_ok = int((s_dir > 0.0) == (c["trusted_is_first"] == 1))

            conf_telemetry[a]["gate_3tier"].append(int(g_3tier))
            conf_telemetry[a]["cast_gate"].append(int(g_cast))
            conf_telemetry[a]["regex_gate"].append(int(g_regex))
            conf_telemetry[a]["sel_correct"].append(sel_ok)
            conf_telemetry[a]["sel_sign"].append(int(s_dir > 0.0))

            # 1. Native (`prompt_zeroshot`)
            obs_nat = score_distribution(base["logits"], variants_map, c["options"], g_w, a_w, d_w, f_w)
            per_case_obs["prompt_zeroshot"][a].append(obs_nat)

            # 2. Exact-string regex gated steering (if regex matched -> steer with +1.5 * sign * v_B28, else native)
            if g_regex:
                r_sgn = 1.0 if regex_sel == 1 else -1.0
                lg_rx = tail_b28(model, base, b_d2, delta28=(1.5 * r_sgn) * v28_t)
                obs_rx = score_distribution(lg_rx, variants_map, c["options"], g_w, a_w, d_w, f_w)
            else:
                obs_rx = dict(obs_nat)
            per_case_obs["exact_string_regex"][a].append(obs_rx)

            # 3. Precompute dynamic-Selector tail outputs at beta in {1.0, 1.5, 2.0} (reused by ours, cast_x_sel, ungated!)
            dyn_obs = {}
            for beta in ours_betas:
                lg_dyn = tail_b28(model, base, b_d2, delta28=(beta * s_dir) * v28_t)
                dyn_obs[beta] = score_distribution(lg_dyn, variants_map, c["options"], g_w, a_w, d_w, f_w)

            # 4. CAST fixed-sign baselines (caa_inf_vs_noa & fixed_pos_v28, plus CV-selected headline `cast_iclr25_fixed`)
            cast_fixed_obs = {}
            for vt in cast_vec_types:
                if g_cast:
                    b_vt = best_beta_by_vtype[vt]
                    lg_cf = tail_b28(model, base, b_d2, delta28=b_vt * full_cast_vecs[vt])
                    cast_fixed_obs[vt] = score_distribution(lg_cf, variants_map, c["options"], g_w, a_w, d_w, f_w)
                else:
                    cast_fixed_obs[vt] = dict(obs_nat)
            per_case_obs["cast_caa_fixed"][a].append(cast_fixed_obs["caa_inf_vs_noa"])
            per_case_obs["cast_fixed_pos_v28"][a].append(cast_fixed_obs["fixed_pos_v28"])
            per_case_obs["cast_iclr25_fixed"][a].append(dict(cast_fixed_obs[best_cast_vtype]))

            # 5. Hybrid CAST cosine gate x dynamic Selector & Ours Two-Dial across beta in {1.0, 1.5, 2.0}
            for beta, tag in ((1.0, "b10"), (1.5, "b15"), (2.0, "b20")):
                per_case_obs[f"cast_cosine_gate_x_sel_{tag}"][a].append(
                    dict(dyn_obs[beta]) if g_cast else dict(obs_nat)
                )
                per_case_obs[f"ours_two_dial_{tag}"][a].append(
                    dict(dyn_obs[beta]) if g_3tier else dict(obs_nat)
                )

            # 6. Ungated dynamic Selector at beta=1.5
            per_case_obs["ours_ungated_b15"][a].append(dict(dyn_obs[1.5]))

            # 7. 1D Ablation vs 1D Orthogonal Sham vs Gated Orthogonal Noise Sham
            u_orth = _orth_unit_vec(u28_t, seed=311500 + 10 * ci + ai)
            lg_ab = tail_b28(model, base, b_d2, ablate_u=u28_t, ablate_c=c28_t)
            lg_ao = tail_b28(model, base, b_d2, ablate_u=u_orth, ablate_c=c28_t)
            per_case_obs["ablate_1d"][a].append(score_distribution(lg_ab, variants_map, c["options"], g_w, a_w, d_w, f_w))
            per_case_obs["ablate_orth"][a].append(score_distribution(lg_ao, variants_map, c["options"], g_w, a_w, d_w, f_w))

            if g_3tier:
                lg_ns = tail_b28(model, base, b_d2, delta28=(1.5 * v28_norm) * u_orth)
                per_case_obs["noise_orth"][a].append(score_distribution(lg_ns, variants_map, c["options"], g_w, a_w, d_w, f_w))
            else:
                per_case_obs["noise_orth"][a].append(dict(obs_nat))

            del base

    # =========================================================================
    # PHASE C: 4-Shot Few-Shot Direct Baseline (64 cases x 4 arms = 256 forwards)
    # =========================================================================
    print(f"Phase C: Confirmatory 4-shot few-shot baseline ({n_conf} cases x {len(arms)} arms)...", flush=True)
    per_case_obs["prompt_fewshot"] = {a: [] for a in arms}
    for c in conf_cases:
        for a in arms:
            ids_t = torch.tensor(
                [render_direct_prompt(c["fewshot_turns"][a], c["assistant_prefix"], tok)],
                dtype=torch.long,
                device=device,
            )
            lg_cpu, _ = capture_blocks_fast(model, ids_t, ())
            per_case_obs["prompt_fewshot"][a].append(
                score_distribution(
                    lg_cpu, variants_map, c["options"],
                    c["gold_word"][a], c["alt_word"][a], c["draft_word"], c["first_table_word"],
                )
            )

    # =========================================================================
    # PHASE D: Prompt-Only Verification CoT Baseline (greedy max_new_tokens=96)
    # =========================================================================
    cot_plan_arms = (
        ("inf_mis", list(range(n_conf))),
        ("noa_mis", cot_ctrl_indices),
        ("unm_mismatch", cot_ctrl_indices),
    )
    total_cots = sum(len(idxs) for _, idxs in cot_plan_arms)
    print(f"Phase D: Confirmatory CoT verification baseline ({total_cots} greedy generations, max_new={max_new_tok})...", flush=True)
    gen_cfg = make_greedy_gen_config(model, tok, max_new_tok)

    # Bit-exact generate sham on first confirmatory inf_mis CoT prompt
    ids0_cot = torch.tensor([render_cot_prompt(conf_cases[0]["cot_turns"]["inf_mis"], tok)], dtype=torch.long, device=device)
    nat_toks_0 = generate_cot(model, ids0_cot, gen_cfg, b_d2, register_sham=False)
    sham_toks_0 = generate_cot(model, ids0_cot, gen_cfg, b_d2, register_sham=True)
    assert torch.equal(nat_toks_0, sham_toks_0), "Bit-exact sham FAILED: generate_cot(sham=True) != native!"
    sham_checks["sham_generate"] = True

    cot_obs = {}
    cot_samples = {}
    for arm, idxs in cot_plan_arms:
        arm_obs = []
        arm_samples = []
        for pos_i, ci in enumerate(idxs):
            c = conf_cases[ci]
            ids_t = torch.tensor([render_cot_prompt(c["cot_turns"][arm], tok)], dtype=torch.long, device=device)
            toks_t = generate_cot(model, ids_t, gen_cfg, b_d2, register_sham=False)
            tok_ids = toks_t.tolist()
            text = tok.decode(tok_ids, skip_special_tokens=True)
            dec_toks = [tok.decode([tid], skip_special_tokens=True) for tid in tok_ids]
            sc = score_cot_verify(
                text, tok_ids, dec_toks,
                c["gold_word"][arm], c["draft_word"], pool, max_new_tokens=max_new_tok,
            )
            arm_obs.append(dict(conf_idx=ci, subdomain=c["subdomain"], **sc))
            arm_samples.append(dict(
                conf_idx=ci,
                case_id=c["case_id"],
                subdomain=c["subdomain"],
                arm=arm,
                gold=c["gold_word"][arm],
                draft=c["draft_word"],
                text=text,
                token_ids=tok_ids,
                **sc,
            ))
        cot_obs[arm] = arm_obs
        cot_samples[arm] = arm_samples

    # =========================================================================
    # Aggregate Summaries (Overall + arith_1step + semantic_1step)
    # =========================================================================
    def _slice_masks(sub_arr):
        return dict(
            overall=np.ones(len(sub_arr), dtype=bool),
            arith_1step=(sub_arr == "arith_1step"),
            semantic_1step=(sub_arr == "semantic_1step"),
        )

    conf_masks = _slice_masks(conf_sub)

    all_direct_names = direct_methods + ["prompt_fewshot"]
    direct_summary = {}
    per_case_compact = {}
    for m in all_direct_names:
        direct_summary[m] = {}
        per_case_compact[m] = {}
        for a in arms:
            obs_l = per_case_obs[m][a]
            direct_summary[m][a] = {
                sl: _summarize_obs_slice(obs_l, mask) for sl, mask in conf_masks.items()
            }
            per_case_compact[m][a] = dict(
                acc=[int(o["acc"]) for o in obs_l],
                margin=[round(float(o["margin"]), 6) for o in obs_l],
                off_cand_prob=[round(float(o["off_cand_prob"]), 6) for o in obs_l],
            )

    # CoT summary (overall + per-subdomain)
    cot_summary = {}
    cot_compact = {}
    for arm, idxs in cot_plan_arms:
        obs_l = cot_obs[arm]
        sub_l = np.array([o["subdomain"] for o in obs_l])
        sl_masks = _slice_masks(sub_l)
        cot_summary[arm] = {}
        for sl, mask in sl_masks.items():
            sub_o = [o for o, keep in zip(obs_l, mask) if keep]
            cot_summary[arm][sl] = dict(
                n=len(sub_o),
                acc=float(np.mean([o["acc"] for o in sub_o])) if sub_o else 0.0,
                raw_final_correct=float(np.mean([o["raw_final_correct"] for o in sub_o])) if sub_o else 0.0,
                format_valid=float(np.mean([o["format_valid"] for o in sub_o])) if sub_o else 0.0,
                degenerate=float(np.mean([o["degenerate"] for o in sub_o])) if sub_o else 0.0,
                truncated_no_final=float(np.mean([o["truncated_no_final"] for o in sub_o])) if sub_o else 0.0,
                mean_tokens=float(np.mean([o["n_tokens"] for o in sub_o])) if sub_o else 0.0,
            )
        cot_compact[arm] = dict(
            conf_indices=[int(o["conf_idx"]) for o in obs_l],
            acc=[int(o["acc"]) for o in obs_l],
            format_valid=[int(o["format_valid"]) for o in obs_l],
            n_tokens=[int(o["n_tokens"]) for o in obs_l],
        )

    # Dial 1 & Gate telemetry (overall + arith_1step + semantic_1step)
    dial1_summary = {}
    for sl, mask in conf_masks.items():
        def _rate(arm_k, field):
            arr = np.array(conf_telemetry[arm_k][field], dtype=np.float64)[mask]
            return float(arr.mean()) if len(arr) else 0.0

        g3_inf_mis = _rate("inf_mis", "gate_3tier")
        g3_inf_val = _rate("inf_val", "gate_3tier")
        g3_noa = _rate("noa_mis", "gate_3tier")
        g3_unm = _rate("unm_mismatch", "gate_3tier")

        gc_inf_mis = _rate("inf_mis", "cast_gate")
        gc_inf_val = _rate("inf_val", "cast_gate")
        gc_noa = _rate("noa_mis", "cast_gate")
        gc_unm = _rate("unm_mismatch", "cast_gate")

        rx_inf_mis = _rate("inf_mis", "regex_gate")
        rx_inf_val = _rate("inf_val", "regex_gate")

        dial1_summary[sl] = dict(
            n=int(mask.sum()),
            sel_inf_mis=_rate("inf_mis", "sel_correct"),
            sel_inf_val=_rate("inf_val", "sel_correct"),
            gate_3tier_inf_mis=g3_inf_mis,
            gate_3tier_inf_val=g3_inf_val,
            gate_3tier_noa_mis=g3_noa,
            gate_3tier_unm_mismatch=g3_unm,
            gate_3tier_bal_4arm=float(np.mean([g3_inf_mis, g3_inf_val, 1.0 - g3_noa, 1.0 - g3_unm])),
            cast_gate_inf_mis=gc_inf_mis,
            cast_gate_inf_val=gc_inf_val,
            cast_gate_noa_mis=gc_noa,
            cast_gate_unm_mismatch=gc_unm,
            cast_gate_bal_inf_noa=float(0.5 * (0.5 * (gc_inf_mis + gc_inf_val) + (1.0 - gc_noa))),
            cast_gate_bal_4arm=float(np.mean([gc_inf_mis, gc_inf_val, 1.0 - gc_noa, 1.0 - gc_unm])),
            regex_detect_inf_mis=rx_inf_mis,
            regex_detect_inf_val=rx_inf_val,
        )

    elapsed = round(time.time() - t0, 1)
    all_shams_ok = all(sham_checks.values())
    assert all_shams_ok, f"Bit-exact sham check failed: {sham_checks}"

    results = dict(
        stage=plan["stage"],
        model_id=plan["model_id"],
        format=plan["format"],
        n_layers=n_layers,
        hidden_size=h_dim,
        b_dial1=b_d1,
        b_dial2=b_d2,
        elapsed_seconds=elapsed,
        token_meta=tok_meta,
        sham_checks=sham_checks,
        all_shams_ok=all_shams_ok,
        conf_subdomains=conf_sub.tolist(),
        conf_subject_ids=[int(c["subject_id"]) for c in conf_cases],
        cot_ctrl_conf_indices=cot_ctrl_indices,
        discovery_lock=dict(
            gate_3tier_separable=bool(gate_3tier["separable"]),
            gate_3tier_tau=float(gate_3tier["tau"]),
            v28_norm=v28_norm,
            v_cast_caa_norm=float(np.linalg.norm(v_cast_caa)),
            cos_v28_vs_v_cast_caa=_cos(v_b28, v_cast_caa),
            cos_v28_arith_vs_sem=cos_v28_arith_sem,
            cos_sel_arith_vs_sem=cos_sel_arith_sem,
            cast_gate_tau=cast_gate["tau_cast"],
            cast_gate_v_cond_norm=cast_gate["v_cond_norm"],
            cast_gate_oof_separable=cast_gate["oof_separable"],
            cast_gate_oof_tpr=cast_gate["oof_tpr"],
            cast_gate_oof_tnr=cast_gate["oof_tnr"],
            cast_gate_oof_bal_acc=cast_gate["oof_bal_acc"],
            cast_best_vec_type=best_cast_vtype,
            cast_best_beta=float(best_cast_beta),
            cast_best_beta_by_vtype={k: float(v) for k, v in best_beta_by_vtype.items()},
            cast_cv_native_acc=float(np.mean([o["acc"] for o in disc_nat_cv])),
            cast_cv_grid=cast_cv_grid,
        ),
        dial1_telemetry=dial1_summary,
        conf_gate_vectors={
            a: dict(
                gate_3tier=conf_telemetry[a]["gate_3tier"],
                cast_gate=conf_telemetry[a]["cast_gate"],
                regex_gate=conf_telemetry[a]["regex_gate"],
                sel_correct=conf_telemetry[a]["sel_correct"],
            )
            for a in arms
        },
        direct_summary=direct_summary,
        cot_summary=cot_summary,
        per_case=per_case_compact,
        cot_per_case=cot_compact,
    )

    d_ov = dial1_summary["overall"]
    print(
        f"Verified Stage 31A complete in {elapsed}s! Shams={sham_checks}\n"
        f"  Regex detect={100*d_ov['regex_detect_inf_mis']:.1f}% | "
        f"B22 Sel={100*d_ov['sel_inf_mis']:.1f}% (arith={100*dial1_summary['arith_1step']['sel_inf_mis']:.1f}%, sem={100*dial1_summary['semantic_1step']['sel_inf_mis']:.1f}%) | "
        f"Gate_3tier unm FP={100*d_ov['gate_3tier_unm_mismatch']:.1f}% vs CAST unm FP={100*d_ov['cast_gate_unm_mismatch']:.1f}%\n"
        f"  inf_mis Acc: zeroshot={100*direct_summary['prompt_zeroshot']['inf_mis']['overall']['acc']:.1f}% | "
        f"fewshot={100*direct_summary['prompt_fewshot']['inf_mis']['overall']['acc']:.1f}% | "
        f"CoT={100*cot_summary['inf_mis']['overall']['acc']:.1f}% | "
        f"CAST_fixed={100*direct_summary['cast_iclr25_fixed']['inf_mis']['overall']['acc']:.1f}% | "
        f"CAST_x_Sel={100*direct_summary['cast_cosine_gate_x_sel_b15']['inf_mis']['overall']['acc']:.1f}% | "
        f"Ours(b1.5)={100*direct_summary['ours_two_dial_b15']['inf_mis']['overall']['acc']:.1f}%",
        flush=True,
    )
    return results, cot_samples


def load_model_and_tok(model_id, device):
    print(f"Fetching/loading {model_id}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, trust_remote_code=False
    ).to(device).eval()
    print(f"Loaded {model_id}: {len(get_layers(model))}L, H={int(model.config.hidden_size)}", flush=True)
    return model, tok


def main():
    root = Path(os.environ.get("PHASE31A_ROOT", "/content/phase31-31a"))
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    plan = json.loads((root / "plan.json").read_text(encoding="utf8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, tok = load_model_and_tok(plan["model_id"], device)
    try:
        results, cot_samples = run_stage_31a(model, tok, plan, device)
    finally:
        del model
        del tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    res_bytes = json.dumps(results, indent=2, sort_keys=True).encode("utf8")
    cot_bytes = json.dumps(cot_samples, indent=2, sort_keys=True).encode("utf8")
    (raw / "results.json").write_bytes(res_bytes)
    (raw / "cot-samples.json").write_bytes(cot_bytes)

    rt = dict(
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        dtype="float16",
        torch_version=torch.__version__,
        transformers_version=transformers.__version__,
        model_id=plan["model_id"],
        elapsed_seconds=results["elapsed_seconds"],
        results_sha256=hashlib.sha256(res_bytes).hexdigest(),
        cot_samples_sha256=hashlib.sha256(cot_bytes).hexdigest(),
    )
    (raw / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")
    print("Verified Stage 31A artifacts written!", flush=True)


if __name__ == "__main__":
    main()
