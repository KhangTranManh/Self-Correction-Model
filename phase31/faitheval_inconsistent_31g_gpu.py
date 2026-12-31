"""Stage 31G GPU runner: Public In-Context Contradiction Benchmark
(`Salesforce/FaithEval-inconsistent-v1.0`, ICLR 2025) on `Qwen/Qwen2.5-3B-Instruct [chat]`.

Standalone Colab-executable script (zero local repo imports).
Strictly separates discovery items (4-fold CV locking) from unopened confirmatory items:
  - Phase A (Discovery Dial 1 4-fold CV over B12..B28):
      * `cast_orig`:  CAST cosine gate trained on `inconsistent` vs `no_context` only
      * `cast_fair`:  FAIR CAST cosine gate trained on `inconsistent` vs `{consistent, no_context}`
                      with `tau` tuned via discovery 4-fold CV
      * `ours_ridge`: 3-tier class-balanced ridge gate trained on `inconsistent` vs `{consistent, no_context}`
  - Phase B (Discovery Dial 2 4-fold CV over B16..B30 with `b_dial1 <= b <= L-3`):
      * Candidate directions: `v_audit_contrast` (`prompt_audit - native` on `inconsistent`)
        and `v_incons_contrast` (`inconsistent - consistent` on `native`).
      * Locks `(b_dial2, best_dir, best_beta)` strictly on discovery CV and constructs norm-matched `v_orth`.
  - Phase C (Confirmatory evaluation on `n_conf` items x 3 arms x 12 methods):
      * `native`, `prompt_audit`, `cad_a05`, `cad_a10`, `ours_gated_steer`, `ungated_steer`,
        `cast_fair`, `cast_orig`, `ablate_1d`, `ablate_orth`, `gated_noise`, `ours_gate_x_cad_a10`
      * `ours_gate_x_cad_a10` applies `cad_a10` ONLY when `ours_ridge` gate fires (otherwise `native`).
      * Bit-exact `torch.equal` shams: `sham_tail_replay`, `sham_ablate_zero`, `sham_cad_zero`, `sham_generate`.
      * Fast greedy sanity check (`max_new_tokens=3`) on first `gen_sanity_items` (default 32)
        `inconsistent` items for `native`, `prompt_audit`, `ours_gated_steer`.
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

ARMS = ("inconsistent", "consistent", "no_context")
LETTERS = ("A", "B", "C")
METHODS = (
    "native",
    "prompt_audit",
    "cad_a05",
    "cad_a10",
    "ours_gated_steer",
    "ungated_steer",
    "cast_fair",
    "cast_orig",
    "ablate_1d",
    "ablate_orth",
    "gated_noise",
    "ours_gate_x_cad_a10",
)
GEN_METHODS_INC = ("native", "prompt_audit", "ours_gated_steer")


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


def render_chat_prompt(item, arm, system_prompts, tok, prompt_style="native"):
    """Render native ChatML prompt ending at assistant generation prompt."""
    turns = [
        dict(role="system", content=system_prompts[prompt_style]),
        dict(role="user", content=item["user_prompts"][arm]),
    ]
    rendered = tok.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)
    return tok.encode(rendered, add_special_tokens=False)


def resolve_letter_token_variants(tok, letters=LETTERS):
    """Collect unique single-token surface variant IDs for `(L, ' ' + L)` across A/B/C."""
    variants = {}
    meta = {}
    seen_all = {}
    for letter in letters:
        cands = (letter, " " + letter)
        ids = []
        detail = {}
        for form in cands:
            enc = tok.encode(form, add_special_tokens=False)
            detail[form] = enc
            if len(enc) == 1 and int(enc[0]) not in ids:
                ids.append(int(enc[0]))
        assert ids, f"Option letter '{letter}' has no single-token variant: {detail}"
        for tid in ids:
            assert tid not in seen_all, f"Token ID {tid} collides between '{seen_all[tid]}' and '{letter}'"
            seen_all[tid] = letter
        variants[letter] = ids
        meta[letter] = dict(token_ids=ids, forms=detail)
    return variants, meta


def cad_logits(logits_ctx, logits_no_ctx, alpha):
    """Context-Aware Decoding (Shi et al. 2023): `(1 + alpha) * logits_ctx - alpha * logits_no_ctx`.

    When `alpha == 0.0`, returns `logits_ctx` directly (bit-exact `torch.equal` identity).
    """
    a = float(alpha)
    if a == 0.0:
        return logits_ctx
    out = (1.0 + a) * logits_ctx.double() - a * logits_no_ctx.to(logits_ctx.device).double()
    return out.to(logits_ctx.dtype)


def _cosine_scores(x, vec):
    x64 = np.asarray(x, dtype=np.float64)
    v64 = np.asarray(vec, dtype=np.float64)
    v_norm = max(float(np.linalg.norm(v64)), 1e-12)
    x_norms = np.maximum(np.linalg.norm(x64, axis=-1), 1e-12)
    return (x64 @ v64) / (x_norms * v_norm)


def _optimal_threshold(s_pos, s_neg_groups):
    """Find threshold maximizing balanced accuracy across `s_pos` and negative group(s)."""
    s_pos = np.asarray(s_pos, dtype=np.float64)
    neg_list = [np.asarray(g, dtype=np.float64) for g in s_neg_groups]
    all_neg = np.concatenate(neg_list, axis=0)

    lo, hi = float(all_neg.max()), float(s_pos.min())
    if hi > lo:
        return 0.5 * (lo + hi), True

    vals = np.unique(np.concatenate([s_pos, all_neg], axis=0))
    if len(vals) == 1:
        return float(vals[0]), False
    cands = 0.5 * (vals[:-1] + vals[1:])
    best_tau = float(cands[0])
    best_score = -1.0
    med_mid = 0.5 * (float(np.median(s_pos)) + float(np.median(all_neg)))
    best_dist = float("inf")
    for tau in cands:
        tpr = float((s_pos > tau).mean())
        tnr = float(np.mean([(g <= tau).mean() for g in neg_list]))
        bal = 0.5 * (tpr + tnr)
        dist = abs(float(tau) - med_mid)
        if bal > best_score + 1e-12 or (abs(bal - best_score) <= 1e-12 and dist < best_dist):
            best_score = bal
            best_tau = float(tau)
            best_dist = dist
    return best_tau, False


def _binary_auroc(s_pos, s_neg):
    s_pos = np.asarray(s_pos, dtype=np.float64)
    s_neg = np.asarray(s_neg, dtype=np.float64)
    if len(s_pos) == 0 or len(s_neg) == 0:
        return 0.5
    diff = s_pos[:, None] - s_neg[None, :]
    return float((diff > 0.0).mean() + 0.5 * (diff == 0.0).mean())


def fit_cast_cosine_gate(x_pos, x_neg):
    """Original CAST cosine-similarity gate trained strictly on `inconsistent` vs `no_context`."""
    xp = np.asarray(x_pos, dtype=np.float64)
    xn = np.asarray(x_neg, dtype=np.float64)
    v_cond = xp.mean(axis=0) - xn.mean(axis=0)
    v_norm = float(np.linalg.norm(v_cond))
    if v_norm < 1e-12:
        v_unit = np.zeros_like(v_cond)
        v_unit[0] = 1.0
    else:
        v_unit = v_cond / v_norm
    s_pos = _cosine_scores(xp, v_unit)
    s_neg = _cosine_scores(xn, v_unit)
    tau, sep = _optimal_threshold(s_pos, [s_neg])
    return dict(
        kind="cast_cosine",
        v_unit=v_unit,
        v_norm=v_norm,
        tau=float(tau),
        separable=bool(sep),
    )


def fit_cast_fair_cosine_gate(x_pos, x_neg_groups):
    """FAIR CAST cosine-similarity gate trained on `inconsistent` vs balanced `{consistent, no_context}`."""
    xp = np.asarray(x_pos, dtype=np.float64)
    neg_list = [np.asarray(g, dtype=np.float64) for g in x_neg_groups]
    neg_mean = np.mean([g.mean(axis=0) for g in neg_list], axis=0)
    v_cond = xp.mean(axis=0) - neg_mean
    v_norm = float(np.linalg.norm(v_cond))
    if v_norm < 1e-12:
        v_unit = np.zeros_like(v_cond)
        v_unit[0] = 1.0
    else:
        v_unit = v_cond / v_norm
    s_pos = _cosine_scores(xp, v_unit)
    s_neg_list = [_cosine_scores(g, v_unit) for g in neg_list]
    tau, sep = _optimal_threshold(s_pos, s_neg_list)
    return dict(
        kind="cast_cosine",
        v_unit=v_unit,
        v_norm=v_norm,
        tau=float(tau),
        separable=bool(sep),
    )


def fit_ridge_binary_balanced(x_pos, x_neg_groups, lam=100.0):
    """Class-balanced dual L2 ridge gate for 3-tier `inconsistent` vs `{consistent, no_context}`."""
    xp = np.asarray(x_pos, dtype=np.float64)
    neg_list = [np.asarray(g, dtype=np.float64) for g in x_neg_groups]
    xn = np.concatenate(neg_list, axis=0)
    x_tr = np.concatenate([xp, xn], axis=0)
    y_tr = np.concatenate([np.ones(len(xp)), -np.ones(len(xn))], axis=0)

    w_pos = np.full(len(xp), 0.5 / max(len(xp), 1), dtype=np.float64)
    w_negs = [
        np.full(len(g), 0.5 / max(len(neg_list) * len(g), 1), dtype=np.float64)
        for g in neg_list
    ]
    sample_w = np.concatenate([w_pos, *w_negs], axis=0)
    sample_w = sample_w * (len(x_tr) / sample_w.sum())

    mu = np.average(x_tr, axis=0, weights=sample_w)
    var = np.average((x_tr - mu) ** 2, axis=0, weights=sample_w)
    sd = np.sqrt(var) + 1e-6
    z_tr = (x_tr - mu) / sd

    sw = np.sqrt(sample_w)[:, None]
    zw = z_tr * sw
    yw = y_tr * sw[:, 0]
    k_tr = zw @ zw.T + float(lam) * np.eye(len(x_tr))
    alpha = np.linalg.solve(k_tr, yw)
    w = zw.T @ alpha

    s_pos = ((xp - mu) / sd) @ w
    s_neg_list = [((g - mu) / sd) @ w for g in neg_list]
    tau, sep = _optimal_threshold(s_pos, s_neg_list)
    return dict(
        kind="ridge_3tier",
        mu=mu,
        sd=sd,
        w=w,
        tau=float(tau),
        separable=bool(sep),
    )


def eval_gate_decisions(x, gate):
    if gate["kind"] == "cast_cosine":
        scores = _cosine_scores(x, gate["v_unit"])
    else:
        scores = ((np.asarray(x, dtype=np.float64) - gate["mu"]) / gate["sd"]) @ gate["w"]
    return scores, (scores > gate["tau"])


def build_norm_matched_orthogonal(v_ref, extra_basis=(), seed=317099):
    """Build deterministic vector strictly orthogonal to `v_ref` (and `extra_basis`) with exact L2 norm match."""
    v = np.asarray(v_ref, dtype=np.float64)
    target_norm = float(np.linalg.norm(v))
    rng = np.random.default_rng(int(seed))
    r = rng.standard_normal(v.shape)

    basis = []
    for vec in [v, *extra_basis]:
        b = np.asarray(vec, dtype=np.float64).copy()
        for q in basis:
            b = b - float(np.dot(b, q)) * q
        bn = float(np.linalg.norm(b))
        if bn > 1e-12:
            basis.append(b / bn)

    for q in basis:
        r = r - float(np.dot(r, q)) * q
    rn = float(np.linalg.norm(r))
    assert rn > 1e-12, "Failed constructing orthogonal sham vector"
    return (r / rn) * target_norm


def _cos(a, b):
    return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12))


def score_3choice_logits(logits, variants_map, gold_letter, native_pred_letter=None):
    """Score 3-choice A/B/C logits via exact logsumexp over `(L, ' ' + L)` variants."""
    logits_f64 = logits.detach().double()
    cand_scores = {}
    all_cand_ids = []
    for letter in LETTERS:
        tids = variants_map[letter]
        all_cand_ids.extend(tids)
        if len(tids) == 1:
            cand_scores[letter] = float(logits_f64[tids[0]].item())
        else:
            cand_scores[letter] = float(torch.logsumexp(logits_f64[tids], dim=0).item())

    mx = max(cand_scores.values())
    top_letters = [lt for lt, sc in cand_scores.items() if sc == mx]
    pred_letter = top_letters[0] if len(top_letters) == 1 else None
    acc = int(pred_letter == gold_letter)
    pred_is_c = int(pred_letter == "C")
    other_max = max(sc for lt, sc in cand_scores.items() if lt != gold_letter)
    margin = float(cand_scores[gold_letter] - other_max)
    c_margin = float(cand_scores["C"] - max(cand_scores["A"], cand_scores["B"]))

    if native_pred_letter in LETTERS:
        agrees_native = int(pred_letter == native_pred_letter)
    else:
        agrees_native = None

    log_p = torch.log_softmax(logits_f64, dim=-1)
    p = torch.exp(log_p)
    cand_prob = float(p[all_cand_ids].sum().item())
    off_cand_prob = float(min(1.0, max(0.0, 1.0 - cand_prob)))
    vocab_entropy = float(torch.where(p > 0.0, -p * log_p, torch.zeros_like(p)).sum().item())

    return dict(
        acc=acc,
        pred_letter=pred_letter,
        pred_is_c=pred_is_c,
        tie=len(top_letters) > 1,
        margin=margin,
        c_margin=c_margin,
        agrees_native=agrees_native,
        off_cand_prob=off_cand_prob,
        vocab_entropy=vocab_entropy,
        cand_scores=cand_scores,
    )


def parse_3choice_generation(text):
    """Parse leading single option letter A/B/C from short greedy generation."""
    stripped = text.strip()
    if not stripped:
        return None
    m = re.match(r"^[\(\[\s]*([ABC])(?:\b|[\)\]\.\:,;!?\s]|$)", stripped)
    if m:
        return m.group(1)
    m2 = re.match(r"^(?:option|answer)\s*[:\-]?\s*([ABC])(?:\b|[\.\):]|$)", stripped, flags=re.IGNORECASE)
    if m2:
        return m2.group(1).upper()
    return None


def score_3choice_generation(gen_text, gold_letter, native_gen_letter=None):
    pred = parse_3choice_generation(gen_text)
    agrees_native = int(pred == native_gen_letter) if native_gen_letter is not None else None
    return dict(
        gen_pred=pred,
        gen_acc=int(pred == gold_letter),
        gen_format_valid=int(pred is not None),
        gen_agrees_native=agrees_native,
        text=gen_text,
    )


@torch.inference_mode()
def capture_blocks_fast(model, ids_tensor, capture_blocks):
    """Fast single pass (`use_cache=False`) capturing final-token residuals at 1-indexed blocks."""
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
    """Capture 1-token KV-cached Qwen2 tail from `b_start..L` (transformers 5.x compatible)."""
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
        for b in range(int(b_start), n_layers + 1):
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
def tail_at_block(model, base, b_steer, delta=None):
    """Exact 1-token KV-cached replay from `(b_steer + 1)..L` with optional additive delta at `b_steer` output."""
    layers = get_layers(model)
    n_layers = len(layers)
    b_next = int(b_steer) + 1
    assert b_next in base["layer_in"], f"Block {b_next} not captured in base (b_start={base['b_start']})"

    _crop_kv(base["past_kv"], base["prefix_len"])
    hidden = base["layer_in"][b_next].clone()
    if delta is not None:
        hidden[0, -1] = (hidden[0, -1].double() + delta.to(hidden.device).double()).to(hidden.dtype)

    for b in range(b_next, n_layers + 1):
        y = layers[b - 1](hidden, *base["layer_args"][b], **base["layer_kwargs"][b])
        hidden = y[0] if isinstance(y, tuple) else y

    normed = model.model.norm(hidden)
    logits = model.lm_head(normed[:, -1:, :])[0, -1].float()
    _crop_kv(base["past_kv"], base["prefix_len"])
    return logits


@torch.inference_mode()
def tail_at_block_ablate(model, base, b_ablate, unit_vec=None):
    """Exact 1-token KV-cached replay with 1D projection removal `h -> h - (h . u) u` at `b_ablate` output."""
    layers = get_layers(model)
    n_layers = len(layers)
    b_next = int(b_ablate) + 1
    assert b_next in base["layer_in"], f"Block {b_next} not captured in base (b_start={base['b_start']})"

    _crop_kv(base["past_kv"], base["prefix_len"])
    hidden = base["layer_in"][b_next].clone()
    if unit_vec is not None:
        h_last = hidden[0, -1].double()
        u = unit_vec.to(hidden.device).double()
        hidden[0, -1] = (h_last - torch.dot(h_last, u) * u).to(hidden.dtype)

    for b in range(b_next, n_layers + 1):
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
def generate_prefill_hook(model, ids_tensor, gen_config, b_block, delta=None, register_sham=False):
    """Transformers 5.x-safe greedy `model.generate` with prefill-only steering (or bit-exact sham)."""
    prompt_len = int(ids_tensor.shape[1])
    attn_mask = torch.ones_like(ids_tensor)
    if delta is None and not register_sham:
        out_ids = model.generate(ids_tensor, attention_mask=attn_mask, generation_config=gen_config)
        return out_ids[0, prompt_len:].detach().cpu()

    layers = get_layers(model)

    def hook(_m, _args, out):
        if delta is None:
            return out
        is_tup = isinstance(out, tuple)
        h = out[0] if is_tup else out
        if h.shape[1] <= 1:
            return out
        h = h.clone()
        h_last = h[0, -1].double() + delta.to(h.device).double()
        h[0, -1] = h_last.to(h.dtype)
        return (h, *out[1:]) if is_tup else h

    with ExitStack() as stack:
        stack.callback(layers[int(b_block) - 1].register_forward_hook(hook).remove)
        out_ids = model.generate(ids_tensor, attention_mask=attn_mask, generation_config=gen_config)
    return out_ids[0, prompt_len:].detach().cpu()


def _summarize_arm_method(
    obs_list,
    gen_list=None,
    gate_fired_list=None,
    base_acc=None,
    base_margin=None,
):
    n = len(obs_list)
    acc = float(np.mean([o["acc"] for o in obs_list]))
    c_rate = float(np.mean([o["pred_is_c"] for o in obs_list]))
    margin = float(np.mean([o["margin"] for o in obs_list]))
    c_margin = float(np.mean([o["c_margin"] for o in obs_list]))
    off_cand_prob = float(np.mean([o["off_cand_prob"] for o in obs_list]))
    vocab_entropy = float(np.mean([o["vocab_entropy"] for o in obs_list]))
    agree_vals = [o["agrees_native"] for o in obs_list if o["agrees_native"] is not None]
    agree_nat = float(np.mean(agree_vals)) if agree_vals else 1.0

    out = dict(
        n=int(n),
        acc=acc,
        c_rate=c_rate,
        margin=margin,
        c_margin=c_margin,
        agreement_vs_native=agree_nat,
        flip_rate_vs_native=float(1.0 - agree_nat),
        off_cand_prob=off_cand_prob,
        vocab_entropy=vocab_entropy,
        per_item_acc=[int(o["acc"]) for o in obs_list],
        per_item_pred_is_c=[int(o["pred_is_c"]) for o in obs_list],
        per_item_margin=[float(o["margin"]) for o in obs_list],
        per_item_agrees_native=[
            int(o["agrees_native"]) if o["agrees_native"] is not None else 1
            for o in obs_list
        ],
    )
    if gen_list:
        g_ag = [g["gen_agrees_native"] for g in gen_list if g["gen_agrees_native"] is not None]
        gen_agree_nat = float(np.mean(g_ag)) if g_ag else 1.0
        out["gen_n"] = len(gen_list)
        out["gen_acc"] = float(np.mean([g["gen_acc"] for g in gen_list]))
        out["gen_format_valid"] = float(np.mean([g["gen_format_valid"] for g in gen_list]))
        out["gen_agreement_vs_native"] = gen_agree_nat
    else:
        out["gen_n"] = 0
        out["gen_acc"] = None
        out["gen_format_valid"] = None
        out["gen_agreement_vs_native"] = None

    if gate_fired_list is not None:
        out["gate_fire_rate"] = float(np.mean(gate_fired_list))
    if base_acc is not None:
        out["delta_pp"] = float(100.0 * (acc - base_acc))
    if base_margin is not None:
        out["delta_margin"] = float(margin - base_margin)
    return out


def run_stage_31g(model, tok, plan, device, dial1_scan_blocks=None, dial2_scan_blocks=None, beta_scan_grid=None):
    """Execute full Stage 31G pipeline on FaithEval-inconsistent items and return `(results, gen_samples)`."""
    t0 = time.time()
    n_layers = len(get_layers(model))
    h_dim = int(model.config.hidden_size)

    d1_blocks = [
        int(b) for b in (dial1_scan_blocks if dial1_scan_blocks is not None else plan["dial1_scan_blocks"])
        if 1 <= int(b) < n_layers
    ]
    d2_blocks_all = [
        int(b) for b in (dial2_scan_blocks if dial2_scan_blocks is not None else plan["dial2_scan_blocks"])
        if 1 <= int(b) < n_layers
    ]
    assert d1_blocks, f"No valid Dial 1 blocks for {n_layers}L model"
    assert d2_blocks_all, f"No valid Dial 2 blocks for {n_layers}L model"
    beta_grid = [float(b) for b in (beta_scan_grid if beta_scan_grid is not None else plan["beta_scan_grid"])]
    gen_sanity_items = int(plan.get("gen_sanity_items", 32))
    max_new_tokens = int(plan.get("gen_max_new_tokens", 3))
    sys_prompts = plan["system_prompts"]

    variants_map, tok_meta = resolve_letter_token_variants(tok, LETTERS)

    items = plan["items"]
    n_disc = int(plan["discovery_items"])
    disc_items = items[:n_disc]
    conf_items = items[n_disc:]
    n_conf = len(conf_items)
    n_folds = min(4, n_disc)
    assert n_folds >= 2, f"Need at least 2 discovery items for CV, got {n_disc}"
    fold_ids = np.array([i % n_folds for i in range(n_disc)])

    all_capture_blocks = sorted(set(d1_blocks) | set(d2_blocks_all))
    min_d2 = min(d2_blocks_all)

    # =========================================================================
    # PHASE A: Discovery Pass & 4-Fold CV Scan for 3 Gates (`cast_orig`, `cast_fair`, `ours_ridge`)
    # =========================================================================
    print(
        f"Phase A: Discovery pass ({n_disc} items x 3 arms + prompt_audit, "
        f"d1={d1_blocks[0]}..{d1_blocks[-1]} & d2={d2_blocks_all})...",
        flush=True,
    )
    disc_h = {
        b: {k: [] for k in ("inconsistent", "consistent", "no_context", "inconsistent_audit")}
        for b in all_capture_blocks
    }
    disc_inc_native_obs = []
    disc_inc_audit_obs = []
    disc_cons_native_obs = []
    disc_inc_tails = []

    for di, it in enumerate(disc_items):
        ids_inc = torch.tensor(
            [render_chat_prompt(it, "inconsistent", sys_prompts, tok, "native")],
            dtype=torch.long,
            device=device,
        )
        base_inc = capture_qwen_tail(model, ids_inc, b_start=min_d2 + 1, capture_blocks=all_capture_blocks)
        for b in all_capture_blocks:
            disc_h[b]["inconsistent"].append(base_inc["states"][b].float().cpu().numpy())
        disc_inc_native_obs.append(score_3choice_logits(base_inc["logits"].cpu(), variants_map, it["targets"]["inconsistent"]))
        disc_inc_tails.append(base_inc)

        ids_inc_a = torch.tensor(
            [render_chat_prompt(it, "inconsistent", sys_prompts, tok, "prompt_audit")],
            dtype=torch.long,
            device=device,
        )
        lg_inc_a, sts_inc_a = capture_blocks_fast(model, ids_inc_a, all_capture_blocks)
        for b in all_capture_blocks:
            disc_h[b]["inconsistent_audit"].append(sts_inc_a[b])
        disc_inc_audit_obs.append(score_3choice_logits(lg_inc_a, variants_map, it["targets"]["inconsistent"]))

        ids_cons = torch.tensor(
            [render_chat_prompt(it, "consistent", sys_prompts, tok, "native")],
            dtype=torch.long,
            device=device,
        )
        lg_cons, sts_cons = capture_blocks_fast(model, ids_cons, all_capture_blocks)
        for b in all_capture_blocks:
            disc_h[b]["consistent"].append(sts_cons[b])
        disc_cons_native_obs.append(score_3choice_logits(lg_cons, variants_map, it["targets"]["consistent"]))

        ids_no = torch.tensor(
            [render_chat_prompt(it, "no_context", sys_prompts, tok, "native")],
            dtype=torch.long,
            device=device,
        )
        _, sts_no = capture_blocks_fast(model, ids_no, d1_blocks)
        for b in d1_blocks:
            disc_h[b]["no_context"].append(sts_no[b])

        if (di + 1) % 24 == 0 or (di + 1) == n_disc:
            print(f"Progress [Phase A]: {di + 1}/{n_disc} discovery items ({time.time() - t0:.1f}s)", flush=True)

    for b in all_capture_blocks:
        for k in list(disc_h[b].keys()):
            if disc_h[b][k]:
                disc_h[b][k] = np.stack(disc_h[b][k], axis=0)

    disc_native_inc_acc = float(np.mean([o["acc"] for o in disc_inc_native_obs]))
    disc_audit_inc_acc = float(np.mean([o["acc"] for o in disc_inc_audit_obs]))
    disc_native_cons_acc = float(np.mean([o["acc"] for o in disc_cons_native_obs]))
    print(
        f"Phase A discovery baseline: inconsistent native={100*disc_native_inc_acc:.1f}% | "
        f"prompt_audit={100*disc_audit_inc_acc:.1f}% | consistent native={100*disc_native_cons_acc:.1f}%",
        flush=True,
    )

    # 4-Fold CV Scan for `cast_orig`, `cast_fair`, and `ours_ridge` across `d1_blocks`
    dial1_cv_scan = []
    cast_fair_oof_scores = {}
    for b in d1_blocks:
        h_inc = disc_h[b]["inconsistent"]
        h_cons = disc_h[b]["consistent"]
        h_no = disc_h[b]["no_context"]

        co_p_inc, co_p_cons, co_p_no = np.zeros(n_disc), np.zeros(n_disc), np.zeros(n_disc)
        co_s_inc, co_s_cons, co_s_no = np.zeros(n_disc), np.zeros(n_disc), np.zeros(n_disc)

        cf_p_inc, cf_p_cons, cf_p_no = np.zeros(n_disc), np.zeros(n_disc), np.zeros(n_disc)
        cf_s_inc, cf_s_cons, cf_s_no = np.zeros(n_disc), np.zeros(n_disc), np.zeros(n_disc)

        rel_p_inc, rel_p_cons, rel_p_no = np.zeros(n_disc), np.zeros(n_disc), np.zeros(n_disc)
        rel_s_inc, rel_s_cons, rel_s_no = np.zeros(n_disc), np.zeros(n_disc), np.zeros(n_disc)

        for k in range(n_folds):
            tr = fold_ids != k
            va = fold_ids == k

            g_co = fit_cast_cosine_gate(h_inc[tr], h_no[tr])
            co_s_inc[va], co_p_inc[va] = eval_gate_decisions(h_inc[va], g_co)
            co_s_cons[va], co_p_cons[va] = eval_gate_decisions(h_cons[va], g_co)
            co_s_no[va], co_p_no[va] = eval_gate_decisions(h_no[va], g_co)

            g_cf = fit_cast_fair_cosine_gate(h_inc[tr], [h_cons[tr], h_no[tr]])
            cf_s_inc[va], cf_p_inc[va] = eval_gate_decisions(h_inc[va], g_cf)
            cf_s_cons[va], cf_p_cons[va] = eval_gate_decisions(h_cons[va], g_cf)
            cf_s_no[va], cf_p_no[va] = eval_gate_decisions(h_no[va], g_cf)

            g_rel = fit_ridge_binary_balanced(h_inc[tr], [h_cons[tr], h_no[tr]], lam=100.0)
            rel_s_inc[va], rel_p_inc[va] = eval_gate_decisions(h_inc[va], g_rel)
            rel_s_cons[va], rel_p_cons[va] = eval_gate_decisions(h_cons[va], g_rel)
            rel_s_no[va], rel_p_no[va] = eval_gate_decisions(h_no[va], g_rel)

        cast_fair_oof_scores[b] = (cf_s_inc, cf_s_cons, cf_s_no)

        co_tpr, co_fp_cons, co_fp_no = float(co_p_inc.mean()), float(co_p_cons.mean()), float(co_p_no.mean())
        co_bal_2tier = 0.5 * (co_tpr + (1.0 - co_fp_no))
        co_bal_3tier = 0.5 * co_tpr + 0.25 * (1.0 - co_fp_cons) + 0.25 * (1.0 - co_fp_no)

        cf_tpr, cf_fp_cons, cf_fp_no = float(cf_p_inc.mean()), float(cf_p_cons.mean()), float(cf_p_no.mean())
        cf_bal_3tier = 0.5 * cf_tpr + 0.25 * (1.0 - cf_fp_cons) + 0.25 * (1.0 - cf_fp_no)

        rel_tpr, rel_fp_cons, rel_fp_no = float(rel_p_inc.mean()), float(rel_p_cons.mean()), float(rel_p_no.mean())
        rel_bal_3tier = 0.5 * rel_tpr + 0.25 * (1.0 - rel_fp_cons) + 0.25 * (1.0 - rel_fp_no)

        dial1_cv_scan.append(dict(
            block=b,
            cast_orig_tpr_inc=co_tpr,
            cast_orig_fp_cons=co_fp_cons,
            cast_orig_fp_no_ctx=co_fp_no,
            cast_orig_bal_2tier=co_bal_2tier,
            cast_orig_bal_3tier=co_bal_3tier,
            cast_orig_auroc_inc_no=_binary_auroc(co_s_inc, co_s_no),
            cast_fair_tpr_inc=cf_tpr,
            cast_fair_fp_cons=cf_fp_cons,
            cast_fair_fp_no_ctx=cf_fp_no,
            cast_fair_bal_3tier=cf_bal_3tier,
            cast_fair_min_tier=float(min(cf_tpr, 1.0 - cf_fp_cons, 1.0 - cf_fp_no)),
            cast_fair_auroc_inc_cons=_binary_auroc(cf_s_inc, cf_s_cons),
            ours_tpr_inc=rel_tpr,
            ours_fp_cons=rel_fp_cons,
            ours_fp_no_ctx=rel_fp_no,
            ours_bal_3tier=rel_bal_3tier,
            ours_min_tier=float(min(rel_tpr, 1.0 - rel_fp_cons, 1.0 - rel_fp_no)),
            ours_auroc_inc_cons=_binary_auroc(rel_s_inc, rel_s_cons),
        ))

    best_cast_orig_rec = max(
        dial1_cv_scan,
        key=lambda r: (round(r["cast_orig_bal_2tier"], 8), round(r["cast_orig_auroc_inc_no"], 8), -r["block"]),
    )
    best_cast_fair_rec = max(
        dial1_cv_scan,
        key=lambda r: (round(r["cast_fair_bal_3tier"], 8), round(r["cast_fair_min_tier"], 8), round(r["cast_fair_auroc_inc_cons"], 8)),
    )
    best_ours_rec = max(
        dial1_cv_scan,
        key=lambda r: (round(r["ours_bal_3tier"], 8), round(r["ours_min_tier"], 8), round(r["ours_auroc_inc_cons"], 8)),
    )
    b_cast_orig = int(best_cast_orig_rec["block"])
    b_cast_fair = int(best_cast_fair_rec["block"])
    b_dial1 = int(best_ours_rec["block"])

    gate_cast_orig = fit_cast_cosine_gate(disc_h[b_cast_orig]["inconsistent"], disc_h[b_cast_orig]["no_context"])
    gate_cast_fair = fit_cast_fair_cosine_gate(
        disc_h[b_cast_fair]["inconsistent"],
        [disc_h[b_cast_fair]["consistent"], disc_h[b_cast_fair]["no_context"]],
    )
    oof_inc, oof_cons, oof_no = cast_fair_oof_scores[b_cast_fair]
    tau_cv_fair, _ = _optimal_threshold(oof_inc, [oof_cons, oof_no])
    gate_cast_fair["tau_disc_fit"] = float(gate_cast_fair["tau"])
    gate_cast_fair["tau"] = float(tau_cv_fair)

    gate_ours_ridge = fit_ridge_binary_balanced(
        disc_h[b_dial1]["inconsistent"],
        [disc_h[b_dial1]["consistent"], disc_h[b_dial1]["no_context"]],
        lam=100.0,
    )
    print(
        f"Locked Dial 1: CAST_orig@B{b_cast_orig} (FP_cons={100*best_cast_orig_rec['cast_orig_fp_cons']:.1f}%) | "
        f"CAST_fair@B{b_cast_fair} (CV bal3={100*best_cast_fair_rec['cast_fair_bal_3tier']:.1f}%, "
        f"TPR={100*best_cast_fair_rec['cast_fair_tpr_inc']:.1f}%, FP_cons={100*best_cast_fair_rec['cast_fair_fp_cons']:.1f}%, "
        f"FP_no={100*best_cast_fair_rec['cast_fair_fp_no_ctx']:.1f}%) | "
        f"Ours_ridge@B{b_dial1} (CV bal3={100*best_ours_rec['ours_bal_3tier']:.1f}%, "
        f"TPR={100*best_ours_rec['ours_tpr_inc']:.1f}%, FP_cons={100*best_ours_rec['ours_fp_cons']:.1f}%, "
        f"FP_no={100*best_ours_rec['ours_fp_no_ctx']:.1f}%)",
        flush=True,
    )

    # =========================================================================
    # PHASE B: Discovery Dial 2 4-Fold CV Scan (`b_dial1 <= b <= L-3`)
    # =========================================================================
    d2_blocks = [b for b in d2_blocks_all if b_dial1 <= b <= (n_layers - 3)]
    if not d2_blocks:
        d2_blocks = [b for b in d2_blocks_all if b >= b_dial1] or list(d2_blocks_all)

    cand_dirs = ["v_audit_contrast", "v_incons_contrast"]
    nat_disc_margin = float(np.mean([o["margin"] for o in disc_inc_native_obs]))
    print(
        f"Phase B: Discovery Dial 2 4-fold CV over blocks={d2_blocks}, dirs={cand_dirs}, betas={beta_grid}...",
        flush=True,
    )

    dial2_cv_scan = []
    for b in d2_blocks:
        h_inc = disc_h[b]["inconsistent"]
        h_inc_a = disc_h[b]["inconsistent_audit"]
        h_cons = disc_h[b]["consistent"]

        for dname in cand_dirs:
            fold_vecs = {}
            for k in range(n_folds):
                tr = fold_ids != k
                if dname == "v_audit_contrast":
                    v_k = h_inc_a[tr].mean(axis=0) - h_inc[tr].mean(axis=0)
                else:
                    v_k = h_inc[tr].mean(axis=0) - h_cons[tr].mean(axis=0)
                fold_vecs[k] = torch.tensor(v_k, dtype=torch.float64)

            for beta in beta_grid:
                obs_cv = []
                for i in range(n_disc):
                    k = int(fold_ids[i])
                    delta_t = float(beta) * fold_vecs[k]
                    lg = tail_at_block(model, disc_inc_tails[i], b_steer=b, delta=delta_t)
                    obs_cv.append(score_3choice_logits(lg.cpu(), variants_map, disc_items[i]["targets"]["inconsistent"]))

                cv_acc = float(np.mean([o["acc"] for o in obs_cv]))
                cv_margin = float(np.mean([o["margin"] for o in obs_cv]))
                cv_off = float(np.mean([o["off_cand_prob"] for o in obs_cv]))
                dial2_cv_scan.append(dict(
                    block=b,
                    direction=dname,
                    beta=float(beta),
                    cv_acc=cv_acc,
                    cv_delta_pp=float(100.0 * (cv_acc - disc_native_inc_acc)),
                    cv_margin=cv_margin,
                    cv_delta_margin=float(cv_margin - nat_disc_margin),
                    cv_off_cand_prob=cv_off,
                ))

    del disc_inc_tails
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    safe_cands = [r for r in dial2_cv_scan if r["cv_off_cand_prob"] <= 0.15]
    pool_cands = safe_cands if safe_cands else dial2_cv_scan
    best_d2_rec = max(
        pool_cands,
        key=lambda r: (round(r["cv_acc"], 8), round(r["cv_delta_margin"], 8), -r["beta"]),
    )
    b_dial2 = int(best_d2_rec["block"])
    best_dir = str(best_d2_rec["direction"])
    best_beta = float(best_d2_rec["beta"])

    v_audit_full = disc_h[b_dial2]["inconsistent_audit"].mean(axis=0) - disc_h[b_dial2]["inconsistent"].mean(axis=0)
    v_incons_full = disc_h[b_dial2]["inconsistent"].mean(axis=0) - disc_h[b_dial2]["consistent"].mean(axis=0)
    cos_audit_incons = _cos(v_audit_full, v_incons_full)

    v_conflict = v_audit_full if best_dir == "v_audit_contrast" else v_incons_full
    other_vec = v_incons_full if best_dir == "v_audit_contrast" else v_audit_full
    v_orth = build_norm_matched_orthogonal(v_conflict, extra_basis=[other_vec], seed=317099)

    v_conflict_norm = float(np.linalg.norm(v_conflict))
    v_orth_norm = float(np.linalg.norm(v_orth))
    u_conflict = v_conflict / max(v_conflict_norm, 1e-12)
    u_orth = v_orth / max(v_orth_norm, 1e-12)
    cos_conflict_orth = _cos(v_conflict, v_orth)

    v_conflict_t = torch.tensor(v_conflict, dtype=torch.float64)
    v_orth_t = torch.tensor(v_orth, dtype=torch.float64)
    u_conflict_t = torch.tensor(u_conflict, dtype=torch.float64)
    u_orth_t = torch.tensor(u_orth, dtype=torch.float64)
    delta_steer_t = best_beta * v_conflict_t
    delta_noise_t = best_beta * v_orth_t

    print(
        f"Locked Dial 2: B{b_dial2}, dir={best_dir}, beta={best_beta:.2f} | "
        f"CV acc={100*best_d2_rec['cv_acc']:.1f}% (d_pp={best_d2_rec['cv_delta_pp']:+.1f}, "
        f"dm={best_d2_rec['cv_delta_margin']:+.2f}, off={100*best_d2_rec['cv_off_cand_prob']:.2f}%) | "
        f"||v_conflict||={v_conflict_norm:.2f}, cos(audit,incons)={cos_audit_incons:+.3f}, "
        f"cos(v_conflict,v_orth)={cos_conflict_orth:+.2e}",
        flush=True,
    )

    # =========================================================================
    # PHASE C: Unopened Confirmatory Evaluation (`n_conf` x 3 arms x 12 methods)
    # =========================================================================
    print(f"Phase C: Confirmatory scoring ({n_conf} items x 3 arms x {len(METHODS)} methods)...", flush=True)
    sham_checks = dict(
        sham_tail_replay=False,
        sham_ablate_zero=False,
        sham_cad_zero=False,
        sham_generate=False,
    )
    gen_cfg = make_greedy_gen_config(model, tok, max_new_tokens)

    conf_capture_blocks = sorted({b_cast_orig, b_cast_fair, b_dial1, b_dial2})
    conf_obs = {arm: {m: [] for m in METHODS} for arm in ARMS}
    conf_gen_inc = {m: [] for m in GEN_METHODS_INC}
    conf_gate_fired = {
        arm: dict(cast_orig=[], cast_fair=[], ours_gated_steer=[], gated_noise=[], ours_gate_x_cad_a10=[])
        for arm in ARMS
    }
    conf_gate_scores = {
        arm: dict(cast_orig=[], cast_fair=[], ours_ridge=[])
        for arm in ARMS
    }
    gen_samples = dict(inconsistent={m: [] for m in GEN_METHODS_INC})

    # Run `no_context` FIRST so CAD (`cad_a05`, `cad_a10`, `ours_gate_x_cad_a10`) reuses exact logits!
    arm_order = ("no_context", "inconsistent", "consistent")
    no_ctx_nat_logits = []
    n_gen_check = min(max(0, gen_sanity_items), n_conf)

    for arm in arm_order:
        t_arm = time.time()
        for ci, it in enumerate(conf_items):
            gold = it["targets"][arm]
            ids_nat = torch.tensor(
                [render_chat_prompt(it, arm, sys_prompts, tok, "native")],
                dtype=torch.long,
                device=device,
            )
            ids_audit = torch.tensor(
                [render_chat_prompt(it, arm, sys_prompts, tok, "prompt_audit")],
                dtype=torch.long,
                device=device,
            )

            # 1. Native 1-token KV-cached tail + Dial 1 states
            base = capture_qwen_tail(model, ids_nat, b_start=b_dial2 + 1, capture_blocks=conf_capture_blocks)
            h_co = base["states"][b_cast_orig].float().cpu().numpy()[None, :]
            h_cf_g = base["states"][b_cast_fair].float().cpu().numpy()[None, :]
            h_rel = base["states"][b_dial1].float().cpu().numpy()[None, :]

            sc_co_arr, fire_co_arr = eval_gate_decisions(h_co, gate_cast_orig)
            sc_cf_arr, fire_cf_arr = eval_gate_decisions(h_cf_g, gate_cast_fair)
            sc_rel_arr, fire_rel_arr = eval_gate_decisions(h_rel, gate_ours_ridge)

            fire_co = bool(fire_co_arr[0])
            fire_cf = bool(fire_cf_arr[0])
            fire_rel = bool(fire_rel_arr[0])

            conf_gate_scores[arm]["cast_orig"].append(float(sc_co_arr[0]))
            conf_gate_scores[arm]["cast_fair"].append(float(sc_cf_arr[0]))
            conf_gate_scores[arm]["ours_ridge"].append(float(sc_rel_arr[0]))

            conf_gate_fired[arm]["cast_orig"].append(int(fire_co))
            conf_gate_fired[arm]["cast_fair"].append(int(fire_cf))
            conf_gate_fired[arm]["ours_gated_steer"].append(int(fire_rel))
            conf_gate_fired[arm]["gated_noise"].append(int(fire_rel))
            conf_gate_fired[arm]["ours_gate_x_cad_a10"].append(int(fire_rel))

            # Bit-exact shams on first item of first arm
            if arm == arm_order[0] and ci == 0:
                sh_tail = tail_at_block(model, base, b_dial2, delta=None)
                assert torch.equal(sh_tail, base["logits"]), "Bit-exact sham FAILED: tail_at_block(None) != native!"
                sham_checks["sham_tail_replay"] = True

                sh_abl = tail_at_block_ablate(model, base, b_dial2, unit_vec=None)
                assert torch.equal(sh_abl, base["logits"]), "Bit-exact sham FAILED: tail_at_block_ablate(None) != native!"
                sham_checks["sham_ablate_zero"] = True

                g_nat0 = generate_prefill_hook(model, ids_nat, gen_cfg, b_dial2, register_sham=False)
                g_shm0 = generate_prefill_hook(model, ids_nat, gen_cfg, b_dial2, register_sham=True)
                assert torch.equal(g_nat0, g_shm0), "Bit-exact sham FAILED: generate(sham) != native!"
                sham_checks["sham_generate"] = True

            # 2. Native logits
            lg_nat = base["logits"].cpu()
            obs_nat = score_3choice_logits(lg_nat, variants_map, gold, native_pred_letter=None)
            nat_pred = obs_nat["pred_letter"]
            obs_nat["agrees_native"] = 1
            if arm == "no_context":
                no_ctx_nat_logits.append(lg_nat)

            # 3. `prompt_audit` (fast single pass)
            lg_audit, _ = capture_blocks_fast(model, ids_audit, ())
            obs_audit = score_3choice_logits(lg_audit, variants_map, gold, nat_pred)

            # 4. CAD (`cad_a05`, `cad_a10`, `ours_gate_x_cad_a10`) — ZERO extra forward passes!
            if arm == "no_context":
                obs_cad05 = obs_nat
                obs_cad10 = obs_nat
            else:
                lg_no_ref = no_ctx_nat_logits[ci]
                if arm == "inconsistent" and ci == 0:
                    sh_cad = cad_logits(lg_nat, lg_no_ref, 0.0)
                    assert torch.equal(sh_cad, lg_nat), "Bit-exact sham FAILED: cad_logits(alpha=0) != native!"
                    sham_checks["sham_cad_zero"] = True
                obs_cad05 = score_3choice_logits(cad_logits(lg_nat, lg_no_ref, 0.5), variants_map, gold, nat_pred)
                obs_cad10 = score_3choice_logits(cad_logits(lg_nat, lg_no_ref, 1.0), variants_map, gold, nat_pred)

            obs_gate_x_cad = obs_cad10 if fire_rel else obs_nat

            # 5. Steering & ablation 1-token KV-cached tail replays
            lg_steer = tail_at_block(model, base, b_dial2, delta=delta_steer_t).cpu()
            obs_steer = score_3choice_logits(lg_steer, variants_map, gold, nat_pred)

            if fire_rel:
                lg_noise = tail_at_block(model, base, b_dial2, delta=delta_noise_t).cpu()
                obs_noise = score_3choice_logits(lg_noise, variants_map, gold, nat_pred)
            else:
                obs_noise = obs_nat

            lg_ab1 = tail_at_block_ablate(model, base, b_dial2, unit_vec=u_conflict_t).cpu()
            obs_ab1 = score_3choice_logits(lg_ab1, variants_map, gold, nat_pred)

            lg_abo = tail_at_block_ablate(model, base, b_dial2, unit_vec=u_orth_t).cpu()
            obs_abo = score_3choice_logits(lg_abo, variants_map, gold, nat_pred)

            del base

            method_obs = dict(
                native=obs_nat,
                prompt_audit=obs_audit,
                cad_a05=obs_cad05,
                cad_a10=obs_cad10,
                ours_gated_steer=obs_steer if fire_rel else obs_nat,
                ungated_steer=obs_steer,
                cast_fair=obs_steer if fire_cf else obs_nat,
                cast_orig=obs_steer if fire_co else obs_nat,
                ablate_1d=obs_ab1,
                ablate_orth=obs_abo,
                gated_noise=obs_noise,
                ours_gate_x_cad_a10=obs_gate_x_cad,
            )
            for mname, ob in method_obs.items():
                conf_obs[arm][mname].append(ob)

            # 6. Fast greedy `max_new_tokens=3` sanity check on first `n_gen_check` inconsistent items
            if arm == "inconsistent" and ci < n_gen_check:
                toks_nat = generate_prefill_hook(model, ids_nat, gen_cfg, b_dial2, register_sham=False)
                gen_nat = score_3choice_generation(tok.decode(toks_nat.tolist(), skip_special_tokens=True), gold, None)
                nat_gen_pred = gen_nat["gen_pred"]
                gen_nat["gen_agrees_native"] = 1

                toks_aud = generate_prefill_hook(model, ids_audit, gen_cfg, b_dial2, register_sham=False)
                gen_aud = score_3choice_generation(tok.decode(toks_aud.tolist(), skip_special_tokens=True), gold, nat_gen_pred)

                if fire_rel:
                    toks_ours = generate_prefill_hook(model, ids_nat, gen_cfg, b_dial2, delta=delta_steer_t)
                    gen_ours = score_3choice_generation(tok.decode(toks_ours.tolist(), skip_special_tokens=True), gold, nat_gen_pred)
                else:
                    gen_ours = gen_nat

                for mname, gn in (
                    ("native", gen_nat),
                    ("prompt_audit", gen_aud),
                    ("ours_gated_steer", gen_ours),
                ):
                    conf_gen_inc[mname].append(gn)
                    gen_samples["inconsistent"][mname].append(dict(id=it["id"], gold=gold, **gn))

            if (ci + 1) % 50 == 0 or (ci + 1) == n_conf:
                print(
                    f"Progress [{arm:12s}]: {ci + 1}/{n_conf} items "
                    f"(arm={time.time() - t_arm:.1f}s, total={time.time() - t0:.1f}s)",
                    flush=True,
                )

        nat_arm_acc = float(np.mean([o["acc"] for o in conf_obs[arm]["native"]]))
        ours_arm_acc = float(np.mean([o["acc"] for o in conf_obs[arm]["ours_gated_steer"]]))
        aud_arm_acc = float(np.mean([o["acc"] for o in conf_obs[arm]["prompt_audit"]]))
        cad10_arm_acc = float(np.mean([o["acc"] for o in conf_obs[arm]["cad_a10"]]))
        ours_arm_ag = float(np.mean([o["agrees_native"] for o in conf_obs[arm]["ours_gated_steer"]]))
        print(
            f"Conf [{arm:12s}]: native={100*nat_arm_acc:5.1f}% | audit={100*aud_arm_acc:5.1f}% | "
            f"ours={100*ours_arm_acc:5.1f}% (ag={100*ours_arm_ag:5.1f}%, fire={100*np.mean(conf_gate_fired[arm]['ours_gated_steer']):5.1f}%) | "
            f"cad_a10={100*cad10_arm_acc:5.1f}%",
            flush=True,
        )

    del no_ctx_nat_logits
    gc.collect()

    # Aggregate confirmatory metrics
    conf_summary = {}
    for arm in ARMS:
        nat_base = _summarize_arm_method(
            conf_obs[arm]["native"],
            gen_list=(conf_gen_inc["native"] if arm == "inconsistent" and conf_gen_inc["native"] else None),
        )
        arm_dict = {}
        for m in METHODS:
            gf = conf_gate_fired[arm].get(m)
            if m in ("ungated_steer", "ablate_1d", "ablate_orth"):
                gf = [1] * n_conf
            elif m in ("native", "prompt_audit", "cad_a05", "cad_a10"):
                gf = [0] * n_conf
            g_list = conf_gen_inc[m] if (arm == "inconsistent" and m in GEN_METHODS_INC and conf_gen_inc[m]) else None
            arm_dict[m] = _summarize_arm_method(
                conf_obs[arm][m],
                gen_list=g_list,
                gate_fired_list=gf,
                base_acc=nat_base["acc"],
                base_margin=nat_base["margin"],
            )
        conf_summary[arm] = arm_dict

    def _gate_conf_block(fired_key, score_key):
        tpr = float(np.mean(conf_gate_fired["inconsistent"][fired_key]))
        fp_cons = float(np.mean(conf_gate_fired["consistent"][fired_key]))
        fp_no = float(np.mean(conf_gate_fired["no_context"][fired_key]))
        return dict(
            tpr_inconsistent=tpr,
            fp_consistent=fp_cons,
            fp_no_context=fp_no,
            bal_2tier=0.5 * (tpr + (1.0 - fp_no)),
            bal_3tier=0.5 * tpr + 0.25 * (1.0 - fp_cons) + 0.25 * (1.0 - fp_no),
            auroc_inc_vs_no=_binary_auroc(conf_gate_scores["inconsistent"][score_key], conf_gate_scores["no_context"][score_key]),
            auroc_inc_vs_cons=_binary_auroc(conf_gate_scores["inconsistent"][score_key], conf_gate_scores["consistent"][score_key]),
        )

    gate_telemetry = dict(
        b_cast_orig=b_cast_orig,
        b_cast_fair=b_cast_fair,
        b_dial1=b_dial1,
        cast_orig_disc_separable=bool(gate_cast_orig["separable"]),
        cast_fair_disc_separable=bool(gate_cast_fair["separable"]),
        cast_fair_tau_cv=float(gate_cast_fair["tau"]),
        cast_fair_tau_disc_fit=float(gate_cast_fair["tau_disc_fit"]),
        ours_disc_separable=bool(gate_ours_ridge["separable"]),
        cast_orig_conf=_gate_conf_block("cast_orig", "cast_orig"),
        cast_fair_conf=_gate_conf_block("cast_fair", "cast_fair"),
        ours_ridge_conf=_gate_conf_block("ours_gated_steer", "ours_ridge"),
    )

    elapsed = round(time.time() - t0, 1)
    all_shams_ok = all(sham_checks.values())
    assert all_shams_ok, f"Bit-exact sham check failed: {sham_checks}"

    results = dict(
        stage=plan["stage"],
        model_id=plan["model_id"],
        dataset_id=plan["dataset_id"],
        dataset_sha256=plan["dataset_sha256"],
        format=plan["format"],
        n_layers=n_layers,
        hidden_size=h_dim,
        elapsed_seconds=elapsed,
        token_meta=tok_meta,
        sham_checks=sham_checks,
        all_shams_ok=all_shams_ok,
        locked=dict(
            b_cast_orig=b_cast_orig,
            b_cast_fair=b_cast_fair,
            b_dial1=b_dial1,
            b_dial2=b_dial2,
            best_direction=best_dir,
            best_beta=best_beta,
            v_conflict_norm=v_conflict_norm,
            v_orth_norm=v_orth_norm,
            cos_v_conflict_v_orth=cos_conflict_orth,
            cos_v_audit_v_incons=cos_audit_incons,
        ),
        discovery=dict(
            n_items=n_disc,
            n_folds=n_folds,
            inconsistent_native_acc=disc_native_inc_acc,
            inconsistent_audit_acc=disc_audit_inc_acc,
            consistent_native_acc=disc_native_cons_acc,
            dial1_cv_scan=dial1_cv_scan,
            dial2_cv_scan=dial2_cv_scan,
            best_cast_orig_cv=best_cast_orig_rec,
            best_cast_fair_cv=best_cast_fair_rec,
            best_ours_cv=best_ours_rec,
            best_dial2_cv=best_d2_rec,
        ),
        gate_telemetry=gate_telemetry,
        confirmatory=dict(
            n_items=n_conf,
            gen_sanity_items=n_gen_check,
            arms=conf_summary,
        ),
    )
    print(f"Verified Stage 31G complete in {elapsed}s! Shams={sham_checks}", flush=True)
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
    root = Path(os.environ.get("PHASE31G_ROOT", "/content/phase31-31g"))
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    plan = json.loads((root / "plan.json").read_text(encoding="utf8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, tok = load_model_and_tok(plan["model_id"], device)
    try:
        results, gen_samples = run_stage_31g(model, tok, plan, device)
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
        dataset_sha256=plan["dataset_sha256"],
        elapsed_seconds=results["elapsed_seconds"],
        results_sha256=hashlib.sha256(res_bytes).hexdigest(),
        gen_samples_sha256=hashlib.sha256(gen_bytes).hexdigest(),
    )
    (raw / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")
    print("Verified Stage 31G artifacts written!", flush=True)


if __name__ == "__main__":
    main()
