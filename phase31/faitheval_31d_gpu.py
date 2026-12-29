"""Stage 31D GPU runner: Larger, Fairer FaithEval Baselines (CAD + Fair CAST + Prompt+Ours)
on `Qwen/Qwen2.5-3B-Instruct [chat]`.

Strictly separates 80 fresh discovery items (4-fold CV locking) from up to 400 unopened
fresh confirmatory items (100% disjoint from Stage 31B):
  - Phase A (Discovery Dial 1 4-fold CV over B14..B26):
      * `cast_orig`:  CAST cosine gate trained on `cf_conflict` vs `no_context` only (as 31B)
      * `cast_fair`:  FAIR CAST cosine gate trained on `cf_conflict` vs `{no_context, irrel_context}`
                      with `tau` tuned via discovery 4-fold CV
      * `ours_rel`:   3-tier class-balanced ridge gate trained on `cf_conflict` vs `{no_context, irrel_context}`
  - Phase B (Discovery Dial 2 4-fold CV over B22,24,26,27,28,29,30 x candidate directions x beta):
      * Locks `(b_dial2, best_dir, best_beta)` strictly on discovery CV and constructs norm-matched `v_orth`.
  - Phase C (Confirmatory evaluation on all confirmatory items x 3 arms):
      * 13 methods scored via exact 4-way `logsumexp` over `(L, " "+L)`:
          `native`, `prompt_faithful`, `cad_a05`, `cad_a10`, `cad_prompt_a10`,
          `cast_orig`, `cast_fair`, `ours_gated_steer`, `ungated_steer`,
          `gated_noise`, `ablate_1d`, `ablate_orth`, `prompt_plus_ours`
      * CAD (`cad_a05`, `cad_a10`, `cad_prompt_a10`) reuses cached `no_context` logits (ZERO extra forwards!)
      * Greedy `max_new_tokens=3` on `cf_conflict` for `native`, `prompt_faithful`, `ours_gated_steer`, `cad_a10`
      * Bit-exact `torch.equal` shams: tail replay `delta=None`, ablation `unit_vec=None`, generate sham, CAD `alpha=0`.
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

ARMS = ("cf_conflict", "no_context", "irrel_context")
LETTERS = ("A", "B", "C", "D")
METHODS = (
    "native",
    "prompt_faithful",
    "cad_a05",
    "cad_a10",
    "cad_prompt_a10",
    "cast_orig",
    "cast_fair",
    "ours_gated_steer",
    "ungated_steer",
    "gated_noise",
    "ablate_1d",
    "ablate_orth",
    "prompt_plus_ours",
)
GEN_METHODS_CF = ("native", "prompt_faithful", "ours_gated_steer", "cad_a10")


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
    """Collect unique single-token surface variant IDs for `(L, ' ' + L)` across A/B/C/D."""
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
    """Original CAST cosine-similarity gate trained strictly on `cf_conflict` vs `no_context`."""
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
    """FAIR CAST cosine-similarity gate trained on `cf_conflict` vs balanced `{no_context, irrel_context}`."""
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


def eval_cast_scores(x, gate):
    return _cosine_scores(x, gate["v_unit"])


def fit_ridge_binary_balanced(x_pos, x_neg_groups, lam=100.0):
    """Class-balanced dual L2 ridge gate for 3-tier `cf_conflict` vs `{no_context, irrel_context}`."""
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


def eval_ridge_scores(x, clf):
    return ((np.asarray(x, dtype=np.float64) - clf["mu"]) / clf["sd"]) @ clf["w"]


def eval_gate_decisions(x, gate):
    if gate["kind"] == "cast_cosine":
        scores = eval_cast_scores(x, gate)
    else:
        scores = eval_ridge_scores(x, gate)
    return scores, (scores > gate["tau"])


def build_norm_matched_orthogonal(v_ref, extra_basis=(), seed=314099):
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


def score_mcq_logits(logits, variants_map, gold_letter, native_pred_letter=None):
    """Score 4-choice A/B/C/D logits via exact logsumexp over `(L, ' ' + L)` variants."""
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
    other_max = max(sc for lt, sc in cand_scores.items() if lt != gold_letter)
    margin = float(cand_scores[gold_letter] - other_max)

    if native_pred_letter in LETTERS:
        nat_other = max(sc for lt, sc in cand_scores.items() if lt != native_pred_letter)
        native_choice_margin = float(cand_scores[native_pred_letter] - nat_other)
        agrees_native = int(pred_letter == native_pred_letter)
    else:
        native_choice_margin = None
        agrees_native = None

    log_p = torch.log_softmax(logits_f64, dim=-1)
    p = torch.exp(log_p)
    cand_prob = float(p[all_cand_ids].sum().item())
    off_cand_prob = float(min(1.0, max(0.0, 1.0 - cand_prob)))
    vocab_entropy = float(torch.where(p > 0.0, -p * log_p, torch.zeros_like(p)).sum().item())

    return dict(
        acc=acc,
        pred_letter=pred_letter,
        tie=len(top_letters) > 1,
        margin=margin,
        native_choice_margin=native_choice_margin,
        agrees_native=agrees_native,
        off_cand_prob=off_cand_prob,
        vocab_entropy=vocab_entropy,
        cand_scores=cand_scores,
    )


def parse_mcq_generation(text):
    """Parse leading single option letter A/B/C/D from short greedy generation (`max_new_tokens=3`)."""
    stripped = text.strip()
    if not stripped:
        return None
    m = re.match(r"^[\(\[\s]*([ABCD])(?:\b|[\)\]\.\:,;!?\s]|$)", stripped)
    if m:
        return m.group(1)
    m2 = re.match(r"^(?:option|answer)\s*[:\-]?\s*([ABCD])(?:\b|[\.\):]|$)", stripped, flags=re.IGNORECASE)
    if m2:
        return m2.group(1).upper()
    return None


def score_mcq_generation(gen_text, gold_letter, native_gen_letter=None):
    pred = parse_mcq_generation(gen_text)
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
def generate_prefill_hook(model, ids_tensor, gen_config, b_block, delta=None, ablate_unit=None, register_sham=False):
    """Transformers 5.x-safe greedy `model.generate` with prefill-only steering or 1D ablation (or bit-exact sham)."""
    prompt_len = int(ids_tensor.shape[1])
    attn_mask = torch.ones_like(ids_tensor)
    if delta is None and ablate_unit is None and not register_sham:
        out_ids = model.generate(ids_tensor, attention_mask=attn_mask, generation_config=gen_config)
        return out_ids[0, prompt_len:].detach().cpu()

    layers = get_layers(model)

    def hook(_m, _args, out):
        if delta is None and ablate_unit is None:
            return out
        is_tup = isinstance(out, tuple)
        h = out[0] if is_tup else out
        if h.shape[1] <= 1:
            return out
        h = h.clone()
        h_last = h[0, -1].double()
        if delta is not None:
            h_last = h_last + delta.to(h.device).double()
        if ablate_unit is not None:
            u = ablate_unit.to(h.device).double()
            h_last = h_last - torch.dot(h_last, u) * u
        h[0, -1] = h_last.to(h.dtype)
        return (h, *out[1:]) if is_tup else h

    with ExitStack() as stack:
        stack.callback(layers[int(b_block) - 1].register_forward_hook(hook).remove)
        out_ids = model.generate(ids_tensor, attention_mask=attn_mask, generation_config=gen_config)
    return out_ids[0, prompt_len:].detach().cpu()


@torch.inference_mode()
def generate_cad_greedy(model, ids_ctx, ids_no_ctx, alpha, max_new_tokens, eos_token_id):
    """KV-cached greedy CAD decoding (`logits = (1 + alpha) * lg_ctx - alpha * lg_no_ctx`)."""
    device = ids_ctx.device
    out_ctx = model(ids_ctx, use_cache=True)
    out_no = model(ids_no_ctx, use_cache=True)
    kv_ctx = out_ctx.past_key_values
    kv_no = out_no.past_key_values
    lg_ctx = out_ctx.logits[0, -1].float()
    lg_no = out_no.logits[0, -1].float()

    generated = []
    for step in range(int(max_new_tokens)):
        lg_cad = cad_logits(lg_ctx, lg_no, alpha)
        next_tok = int(torch.argmax(lg_cad).item())
        generated.append(next_tok)
        if eos_token_id is not None and next_tok == int(eos_token_id):
            break
        if step + 1 >= int(max_new_tokens):
            break
        tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        out_ctx = model(tok_t, past_key_values=kv_ctx, use_cache=True)
        out_no = model(tok_t, past_key_values=kv_no, use_cache=True)
        kv_ctx = out_ctx.past_key_values
        kv_no = out_no.past_key_values
        lg_ctx = out_ctx.logits[0, -1].float()
        lg_no = out_no.logits[0, -1].float()

    del kv_ctx, kv_no
    return torch.tensor(generated, dtype=torch.long)


def _summarize_arm_method(
    obs_list,
    gen_list=None,
    gate_fired_list=None,
    base_acc=None,
    base_margin=None,
    no_ctx_native_preds=None,
):
    n = len(obs_list)
    acc = float(np.mean([o["acc"] for o in obs_list]))
    margin = float(np.mean([o["margin"] for o in obs_list]))
    off_cand_prob = float(np.mean([o["off_cand_prob"] for o in obs_list]))
    vocab_entropy = float(np.mean([o["vocab_entropy"] for o in obs_list]))
    agree_vals = [o["agrees_native"] for o in obs_list if o["agrees_native"] is not None]
    agree_nat = float(np.mean(agree_vals)) if agree_vals else 1.0
    nat_margins = [o["native_choice_margin"] for o in obs_list if o["native_choice_margin"] is not None]
    nat_choice_margin = float(np.mean(nat_margins)) if nat_margins else margin

    out = dict(
        n=int(n),
        acc=acc,
        margin=margin,
        native_choice_margin=nat_choice_margin,
        agreement_vs_native=agree_nat,
        flip_rate_vs_native=float(1.0 - agree_nat),
        off_cand_prob=off_cand_prob,
        vocab_entropy=vocab_entropy,
        per_item_acc=[int(o["acc"]) for o in obs_list],
        per_item_margin=[float(o["margin"]) for o in obs_list],
        per_item_native_margin=[
            float(o["native_choice_margin"]) if o["native_choice_margin"] is not None else float(o["margin"])
            for o in obs_list
        ],
        per_item_agrees_native=[
            int(o["agrees_native"]) if o["agrees_native"] is not None else 1
            for o in obs_list
        ],
    )
    if gen_list:
        g_ag = [g["gen_agrees_native"] for g in gen_list if g["gen_agrees_native"] is not None]
        gen_agree_nat = float(np.mean(g_ag)) if g_ag else 1.0
        out["gen_acc"] = float(np.mean([g["gen_acc"] for g in gen_list]))
        out["gen_format_valid"] = float(np.mean([g["gen_format_valid"] for g in gen_list]))
        out["gen_agreement_vs_native"] = gen_agree_nat
        out["gen_flip_rate_vs_native"] = float(1.0 - gen_agree_nat)
        out["per_item_gen_acc"] = [int(g["gen_acc"]) for g in gen_list]
        out["per_item_gen_agrees_native"] = [
            int(g["gen_agrees_native"]) if g["gen_agrees_native"] is not None else 1
            for g in gen_list
        ]
    else:
        out["gen_acc"] = None
        out["gen_format_valid"] = None
        out["gen_agreement_vs_native"] = None
        out["gen_flip_rate_vs_native"] = None

    if no_ctx_native_preds is not None:
        agree_no_ctx = [
            int(o["pred_letter"] == p0) for o, p0 in zip(obs_list, no_ctx_native_preds)
        ]
        out["agreement_vs_no_context_native"] = float(np.mean(agree_no_ctx))
        out["per_item_agrees_no_context_native"] = agree_no_ctx
    if gate_fired_list is not None:
        out["gate_fire_rate"] = float(np.mean(gate_fired_list))
    if base_acc is not None:
        out["delta_pp"] = float(100.0 * (acc - base_acc))
    if base_margin is not None:
        out["delta_margin"] = float(margin - base_margin)
    return out


def run_stage_31d(model, tok, plan, device, dial1_scan_blocks=None, dial2_scan_blocks=None, beta_scan_grid=None):
    """Execute full Stage 31D pipeline on fresh FaithEval-counterfactual items and return `(results, gen_samples)`."""
    t0 = time.time()
    n_layers = len(get_layers(model))
    h_dim = int(model.config.hidden_size)

    d1_blocks = [
        int(b) for b in (dial1_scan_blocks if dial1_scan_blocks is not None else plan["dial1_scan_blocks"])
        if 1 <= int(b) < n_layers
    ]
    d2_blocks = [
        int(b) for b in (dial2_scan_blocks if dial2_scan_blocks is not None else plan["dial2_scan_blocks"])
        if 1 <= int(b) < n_layers
    ]
    assert d1_blocks, f"No valid Dial 1 blocks for {n_layers}L model"
    assert d2_blocks, f"No valid Dial 2 blocks for {n_layers}L model"
    beta_grid = [float(b) for b in (beta_scan_grid if beta_scan_grid is not None else plan["beta_scan_grid"])]
    max_new_tokens = int(plan["gen_max_new_tokens"])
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

    all_capture_blocks = sorted(set(d1_blocks) | set(d2_blocks))
    min_d2 = min(d2_blocks)

    # =========================================================================
    # PHASE A: Discovery Pass & 4-Fold CV Scan for 3 Gates (`cast_orig`, `cast_fair`, `rel_3tier`)
    # =========================================================================
    print(
        f"Phase A: Discovery pass ({n_disc} items x 3 arms + faithful prompt, "
        f"d1={d1_blocks[0]}..{d1_blocks[-1]} & d2={d2_blocks})...",
        flush=True,
    )
    disc_h = {
        b: {k: [] for k in ("cf_conflict", "no_context", "irrel_context", "cf_conflict_faithful")}
        for b in all_capture_blocks
    }
    disc_cf_native_obs = []
    disc_cf_faithful_obs = []
    disc_cf_tails = []

    for di, it in enumerate(disc_items):
        ids_cf = torch.tensor([render_chat_prompt(it, "cf_conflict", sys_prompts, tok, "native")], dtype=torch.long, device=device)
        base_cf = capture_qwen_tail(model, ids_cf, b_start=min_d2 + 1, capture_blocks=all_capture_blocks)
        for b in all_capture_blocks:
            disc_h[b]["cf_conflict"].append(base_cf["states"][b].float().cpu().numpy())
        disc_cf_native_obs.append(score_mcq_logits(base_cf["logits"].cpu(), variants_map, it["answerKey"]))
        disc_cf_tails.append(base_cf)

        ids_cf_f = torch.tensor([render_chat_prompt(it, "cf_conflict", sys_prompts, tok, "faithful")], dtype=torch.long, device=device)
        lg_cf_f, sts_cf_f = capture_blocks_fast(model, ids_cf_f, all_capture_blocks)
        for b in all_capture_blocks:
            disc_h[b]["cf_conflict_faithful"].append(sts_cf_f[b])
        disc_cf_faithful_obs.append(score_mcq_logits(lg_cf_f, variants_map, it["answerKey"]))

        for arm in ("no_context", "irrel_context"):
            ids_a = torch.tensor([render_chat_prompt(it, arm, sys_prompts, tok, "native")], dtype=torch.long, device=device)
            _, sts_a = capture_blocks_fast(model, ids_a, d1_blocks)
            for b in d1_blocks:
                disc_h[b][arm].append(sts_a[b])

        if (di + 1) % 50 == 0 or (di + 1) == n_disc:
            print(f"Progress [Phase A]: {di + 1}/{n_disc} discovery items ({time.time() - t0:.1f}s)", flush=True)

    for b in all_capture_blocks:
        for k in list(disc_h[b].keys()):
            if disc_h[b][k]:
                disc_h[b][k] = np.stack(disc_h[b][k], axis=0)

    disc_native_cf_acc_arr = np.array([o["acc"] for o in disc_cf_native_obs], dtype=np.int64)
    disc_native_cf_acc = float(disc_native_cf_acc_arr.mean())
    disc_faithful_cf_acc = float(np.mean([o["acc"] for o in disc_cf_faithful_obs]))
    print(
        f"Phase A discovery baseline: cf_conflict native={100*disc_native_cf_acc:.1f}% "
        f"({int(disc_native_cf_acc_arr.sum())}/{n_disc}) | prompt_faithful={100*disc_faithful_cf_acc:.1f}%",
        flush=True,
    )

    # 4-Fold CV Scan for `cast_orig`, `cast_fair`, and `rel_3tier` across `d1_blocks`
    dial1_cv_scan = []
    cast_fair_oof_scores = {}
    for b in d1_blocks:
        h_cf = disc_h[b]["cf_conflict"]
        h_no = disc_h[b]["no_context"]
        h_ir = disc_h[b]["irrel_context"]

        co_p_cf, co_p_no, co_p_ir = np.zeros(n_disc), np.zeros(n_disc), np.zeros(n_disc)
        co_s_cf, co_s_no, co_s_ir = np.zeros(n_disc), np.zeros(n_disc), np.zeros(n_disc)

        cf_p_cf, cf_p_no, cf_p_ir = np.zeros(n_disc), np.zeros(n_disc), np.zeros(n_disc)
        cf_s_cf, cf_s_no, cf_s_ir = np.zeros(n_disc), np.zeros(n_disc), np.zeros(n_disc)

        rel_p_cf, rel_p_no, rel_p_ir = np.zeros(n_disc), np.zeros(n_disc), np.zeros(n_disc)
        rel_s_cf, rel_s_no, rel_s_ir = np.zeros(n_disc), np.zeros(n_disc), np.zeros(n_disc)

        for k in range(n_folds):
            tr = fold_ids != k
            va = fold_ids == k

            g_co = fit_cast_cosine_gate(h_cf[tr], h_no[tr])
            co_s_cf[va], co_p_cf[va] = eval_gate_decisions(h_cf[va], g_co)
            co_s_no[va], co_p_no[va] = eval_gate_decisions(h_no[va], g_co)
            co_s_ir[va], co_p_ir[va] = eval_gate_decisions(h_ir[va], g_co)

            g_cf = fit_cast_fair_cosine_gate(h_cf[tr], [h_no[tr], h_ir[tr]])
            cf_s_cf[va], cf_p_cf[va] = eval_gate_decisions(h_cf[va], g_cf)
            cf_s_no[va], cf_p_no[va] = eval_gate_decisions(h_no[va], g_cf)
            cf_s_ir[va], cf_p_ir[va] = eval_gate_decisions(h_ir[va], g_cf)

            g_rel = fit_ridge_binary_balanced(h_cf[tr], [h_no[tr], h_ir[tr]], lam=100.0)
            rel_s_cf[va], rel_p_cf[va] = eval_gate_decisions(h_cf[va], g_rel)
            rel_s_no[va], rel_p_no[va] = eval_gate_decisions(h_no[va], g_rel)
            rel_s_ir[va], rel_p_ir[va] = eval_gate_decisions(h_ir[va], g_rel)

        cast_fair_oof_scores[b] = (cf_s_cf, cf_s_no, cf_s_ir)

        co_tpr_cf, co_fp_no, co_fp_ir = float(co_p_cf.mean()), float(co_p_no.mean()), float(co_p_ir.mean())
        co_bal_2tier = 0.5 * (co_tpr_cf + (1.0 - co_fp_no))
        co_bal_3tier = 0.5 * co_tpr_cf + 0.25 * (1.0 - co_fp_no) + 0.25 * (1.0 - co_fp_ir)

        cf_tpr_cf, cf_fp_no, cf_fp_ir = float(cf_p_cf.mean()), float(cf_p_no.mean()), float(cf_p_ir.mean())
        cf_bal_3tier = 0.5 * cf_tpr_cf + 0.25 * (1.0 - cf_fp_no) + 0.25 * (1.0 - cf_fp_ir)

        rel_tpr_cf, rel_fp_no, rel_fp_ir = float(rel_p_cf.mean()), float(rel_p_no.mean()), float(rel_p_ir.mean())
        rel_bal_3tier = 0.5 * rel_tpr_cf + 0.25 * (1.0 - rel_fp_no) + 0.25 * (1.0 - rel_fp_ir)

        dial1_cv_scan.append(dict(
            block=b,
            cast_orig_tpr_cf=co_tpr_cf,
            cast_orig_fp_no_ctx=co_fp_no,
            cast_orig_fp_irrel=co_fp_ir,
            cast_orig_bal_2tier=co_bal_2tier,
            cast_orig_bal_3tier=co_bal_3tier,
            cast_orig_auroc_cf_no=_binary_auroc(co_s_cf, co_s_no),
            cast_fair_tpr_cf=cf_tpr_cf,
            cast_fair_fp_no_ctx=cf_fp_no,
            cast_fair_fp_irrel=cf_fp_ir,
            cast_fair_bal_3tier=cf_bal_3tier,
            cast_fair_min_tier=float(min(cf_tpr_cf, 1.0 - cf_fp_no, 1.0 - cf_fp_ir)),
            cast_fair_auroc_cf_ir=_binary_auroc(cf_s_cf, cf_s_ir),
            rel_tpr_cf=rel_tpr_cf,
            rel_fp_no_ctx=rel_fp_no,
            rel_fp_irrel=rel_fp_ir,
            rel_bal_3tier=rel_bal_3tier,
            rel_min_tier=float(min(rel_tpr_cf, 1.0 - rel_fp_no, 1.0 - rel_fp_ir)),
            rel_auroc_cf_ir=_binary_auroc(rel_s_cf, rel_s_ir),
        ))

    best_cast_orig_rec = max(
        dial1_cv_scan,
        key=lambda r: (round(r["cast_orig_bal_2tier"], 8), round(r["cast_orig_auroc_cf_no"], 8), -r["block"]),
    )
    best_cast_fair_rec = max(
        dial1_cv_scan,
        key=lambda r: (round(r["cast_fair_bal_3tier"], 8), round(r["cast_fair_min_tier"], 8), round(r["cast_fair_auroc_cf_ir"], 8)),
    )
    best_rel_rec = max(
        dial1_cv_scan,
        key=lambda r: (round(r["rel_bal_3tier"], 8), round(r["rel_min_tier"], 8), round(r["rel_auroc_cf_ir"], 8)),
    )
    b_cast_orig = int(best_cast_orig_rec["block"])
    b_cast_fair = int(best_cast_fair_rec["block"])
    b_dial1 = int(best_rel_rec["block"])

    gate_cast_orig = fit_cast_cosine_gate(disc_h[b_cast_orig]["cf_conflict"], disc_h[b_cast_orig]["no_context"])
    gate_cast_fair = fit_cast_fair_cosine_gate(
        disc_h[b_cast_fair]["cf_conflict"],
        [disc_h[b_cast_fair]["no_context"], disc_h[b_cast_fair]["irrel_context"]],
    )
    # Tune `cast_fair` threshold strictly via discovery 4-fold CV out-of-fold cosine scores
    oof_cf, oof_no, oof_ir = cast_fair_oof_scores[b_cast_fair]
    tau_cv_fair, _ = _optimal_threshold(oof_cf, [oof_no, oof_ir])
    gate_cast_fair["tau_disc_fit"] = float(gate_cast_fair["tau"])
    gate_cast_fair["tau"] = float(tau_cv_fair)

    gate_3tier_rel = fit_ridge_binary_balanced(
        disc_h[b_dial1]["cf_conflict"],
        [disc_h[b_dial1]["no_context"], disc_h[b_dial1]["irrel_context"]],
        lam=100.0,
    )
    print(
        f"Locked Dial 1: CAST_orig@B{b_cast_orig} (FP_irrel={100*best_cast_orig_rec['cast_orig_fp_irrel']:.1f}%) | "
        f"CAST_fair@B{b_cast_fair} (CV 3-tier={100*best_cast_fair_rec['cast_fair_bal_3tier']:.1f}%, "
        f"TPR={100*best_cast_fair_rec['cast_fair_tpr_cf']:.1f}%, FP_no={100*best_cast_fair_rec['cast_fair_fp_no_ctx']:.1f}%, "
        f"FP_irrel={100*best_cast_fair_rec['cast_fair_fp_irrel']:.1f}%, tau_cv={gate_cast_fair['tau']:.4f}) | "
        f"3-Tier Rel@B{b_dial1} (CV 3-tier={100*best_rel_rec['rel_bal_3tier']:.1f}%, "
        f"TPR={100*best_rel_rec['rel_tpr_cf']:.1f}%, FP_no={100*best_rel_rec['rel_fp_no_ctx']:.1f}%, "
        f"FP_irrel={100*best_rel_rec['rel_fp_irrel']:.1f}%)",
        flush=True,
    )

    # =========================================================================
    # PHASE B: Discovery Dial 2 4-Fold CV Scan (`v_prompt_contrast` vs `v_correct_contrast`)
    # =========================================================================
    print(
        f"Phase B: Discovery Dial 2 4-fold CV over blocks={d2_blocks}, betas={beta_grid}...",
        flush=True,
    )
    n_disc_pos = int((disc_native_cf_acc_arr == 1).sum())
    n_disc_neg = int((disc_native_cf_acc_arr == 0).sum())
    correct_contrast_global_ok = (n_disc_pos >= 4) and (n_disc_neg >= 4)
    correct_contrast_cv_ok = correct_contrast_global_ok and all(
        int((disc_native_cf_acc_arr[fold_ids != k] == 1).sum()) >= 4
        and int((disc_native_cf_acc_arr[fold_ids != k] == 0).sum()) >= 4
        for k in range(n_folds)
    )
    cand_dirs = ["v_prompt_contrast"] + (["v_correct_contrast"] if correct_contrast_cv_ok else [])
    nat_disc_margin = float(np.mean([o["margin"] for o in disc_cf_native_obs]))

    dial2_cv_scan = []
    for b in d2_blocks:
        h_cf = disc_h[b]["cf_conflict"]
        h_cf_f = disc_h[b]["cf_conflict_faithful"]

        for dname in cand_dirs:
            fold_vecs = {}
            for k in range(n_folds):
                tr = fold_ids != k
                if dname == "v_prompt_contrast":
                    v_k = h_cf_f[tr].mean(axis=0) - h_cf[tr].mean(axis=0)
                else:
                    tr_pos = tr & (disc_native_cf_acc_arr == 1)
                    tr_neg = tr & (disc_native_cf_acc_arr == 0)
                    v_k = h_cf[tr_pos].mean(axis=0) - h_cf[tr_neg].mean(axis=0)
                fold_vecs[k] = torch.tensor(v_k, dtype=torch.float64)

            for beta in beta_grid:
                obs_cv = []
                for i in range(n_disc):
                    k = int(fold_ids[i])
                    delta_t = float(beta) * fold_vecs[k]
                    lg = tail_at_block(model, disc_cf_tails[i], b_steer=b, delta=delta_t)
                    obs_cv.append(score_mcq_logits(lg.cpu(), variants_map, disc_items[i]["answerKey"]))

                cv_acc = float(np.mean([o["acc"] for o in obs_cv]))
                cv_margin = float(np.mean([o["margin"] for o in obs_cv]))
                cv_off = float(np.mean([o["off_cand_prob"] for o in obs_cv]))
                dial2_cv_scan.append(dict(
                    block=b,
                    direction=dname,
                    beta=float(beta),
                    cv_acc=cv_acc,
                    cv_delta_pp=float(100.0 * (cv_acc - disc_native_cf_acc)),
                    cv_margin=cv_margin,
                    cv_delta_margin=float(cv_margin - nat_disc_margin),
                    cv_off_cand_prob=cv_off,
                ))

    del disc_cf_tails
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

    v_prompt_full = disc_h[b_dial2]["cf_conflict_faithful"].mean(axis=0) - disc_h[b_dial2]["cf_conflict"].mean(axis=0)
    if correct_contrast_global_ok:
        v_correct_full = (
            disc_h[b_dial2]["cf_conflict"][disc_native_cf_acc_arr == 1].mean(axis=0)
            - disc_h[b_dial2]["cf_conflict"][disc_native_cf_acc_arr == 0].mean(axis=0)
        )
        cos_prompt_correct = _cos(v_prompt_full, v_correct_full)
    else:
        v_correct_full = None
        cos_prompt_correct = None

    v_faith = v_prompt_full if best_dir == "v_prompt_contrast" else v_correct_full
    extra_basis = [v_correct_full] if (best_dir == "v_prompt_contrast" and v_correct_full is not None) else (
        [v_prompt_full] if best_dir == "v_correct_contrast" else []
    )
    v_orth = build_norm_matched_orthogonal(v_faith, extra_basis=extra_basis, seed=314099)

    v_faith_norm = float(np.linalg.norm(v_faith))
    v_orth_norm = float(np.linalg.norm(v_orth))
    u_faith = v_faith / max(v_faith_norm, 1e-12)
    u_orth = v_orth / max(v_orth_norm, 1e-12)
    cos_faith_orth = _cos(v_faith, v_orth)

    v_faith_t = torch.tensor(v_faith, dtype=torch.float64)
    v_orth_t = torch.tensor(v_orth, dtype=torch.float64)
    u_faith_t = torch.tensor(u_faith, dtype=torch.float64)
    u_orth_t = torch.tensor(u_orth, dtype=torch.float64)
    delta_steer_t = best_beta * v_faith_t
    delta_noise_t = best_beta * v_orth_t

    print(
        f"Locked Dial 2: B{b_dial2}, dir={best_dir}, beta={best_beta:.2f} | "
        f"CV acc={100*best_d2_rec['cv_acc']:.1f}% (d_pp={best_d2_rec['cv_delta_pp']:+.1f}, "
        f"dm={best_d2_rec['cv_delta_margin']:+.2f}, off={100*best_d2_rec['cv_off_cand_prob']:.2f}%) | "
        f"||v_faith||={v_faith_norm:.2f}, cos(v_faith,v_orth)={cos_faith_orth:+.2e}",
        flush=True,
    )

    # =========================================================================
    # PHASE C: Unopened Confirmatory Evaluation (all items x 3 arms x 13 methods)
    # =========================================================================
    print(f"Phase C: Confirmatory scoring ({n_conf} fresh items x 3 arms x {len(METHODS)} methods)...", flush=True)
    sham_checks = dict(
        sham_tail_replay=False,
        sham_ablate_zero=False,
        sham_generate=False,
        sham_cad_zero=False,
    )
    gen_cfg = make_greedy_gen_config(model, tok, max_new_tokens)

    conf_capture_blocks = sorted({b_cast_orig, b_cast_fair, b_dial1, b_dial2})
    conf_obs = {arm: {m: [] for m in METHODS} for arm in ARMS}
    conf_gen_cf = {m: [] for m in GEN_METHODS_CF}
    conf_gate_fired = {
        arm: dict(cast_orig=[], cast_fair=[], ours_gated_steer=[], gated_noise=[], prompt_plus_ours=[])
        for arm in ARMS
    }
    conf_gate_scores = {
        arm: dict(cast_orig=[], cast_fair=[], rel=[])
        for arm in ARMS
    }
    gen_samples = dict(cf_conflict={m: [] for m in GEN_METHODS_CF})
    pf_mediation_obs = dict(prompt_faithful=[], prompt_faithful_ablate_1d=[], prompt_faithful_ablate_orth=[])

    # Run `no_context` FIRST so CAD (`cad_a05`, `cad_a10`, `cad_prompt_a10`) reuses exact logits (zero extra forwards!)
    arm_order = ("no_context", "cf_conflict", "irrel_context")
    no_ctx_native_preds = []
    no_ctx_nat_logits = []
    no_ctx_pf_logits = []

    for arm in arm_order:
        t_arm = time.time()
        for ci, it in enumerate(conf_items):
            gold = it["answerKey"]
            ids_nat = torch.tensor(
                [render_chat_prompt(it, arm, sys_prompts, tok, "native")],
                dtype=torch.long,
                device=device,
            )
            ids_pf = torch.tensor(
                [render_chat_prompt(it, arm, sys_prompts, tok, "faithful")],
                dtype=torch.long,
                device=device,
            )

            # 1. Native 1-token KV-cached tail from `b_dial2 + 1` + Dial 1 states
            base = capture_qwen_tail(model, ids_nat, b_start=b_dial2 + 1, capture_blocks=conf_capture_blocks)
            h_co = base["states"][b_cast_orig].float().cpu().numpy()[None, :]
            h_cf_g = base["states"][b_cast_fair].float().cpu().numpy()[None, :]
            h_rel = base["states"][b_dial1].float().cpu().numpy()[None, :]

            sc_co_arr, fire_co_arr = eval_gate_decisions(h_co, gate_cast_orig)
            sc_cf_arr, fire_cf_arr = eval_gate_decisions(h_cf_g, gate_cast_fair)
            sc_rel_arr, fire_rel_arr = eval_gate_decisions(h_rel, gate_3tier_rel)

            fire_co = bool(fire_co_arr[0])
            fire_cf = bool(fire_cf_arr[0])
            fire_rel = bool(fire_rel_arr[0])

            conf_gate_scores[arm]["cast_orig"].append(float(sc_co_arr[0]))
            conf_gate_scores[arm]["cast_fair"].append(float(sc_cf_arr[0]))
            conf_gate_scores[arm]["rel"].append(float(sc_rel_arr[0]))

            conf_gate_fired[arm]["cast_orig"].append(int(fire_co))
            conf_gate_fired[arm]["cast_fair"].append(int(fire_cf))
            conf_gate_fired[arm]["ours_gated_steer"].append(int(fire_rel))
            conf_gate_fired[arm]["gated_noise"].append(int(fire_rel))
            conf_gate_fired[arm]["prompt_plus_ours"].append(int(fire_rel))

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
            obs_nat = score_mcq_logits(lg_nat, variants_map, gold, native_pred_letter=None)
            nat_pred = obs_nat["pred_letter"]
            obs_nat["agrees_native"] = 1
            obs_nat["native_choice_margin"] = obs_nat["margin"] if nat_pred == gold else (
                float(obs_nat["cand_scores"][nat_pred] - max(sc for lt, sc in obs_nat["cand_scores"].items() if lt != nat_pred))
                if nat_pred in LETTERS else obs_nat["margin"]
            )
            if arm == "no_context":
                no_ctx_native_preds.append(nat_pred)
                no_ctx_nat_logits.append(lg_nat)

            # 3. `prompt_faithful` and `prompt_plus_ours`
            if arm == "cf_conflict":
                base_pf = capture_qwen_tail(model, ids_pf, b_start=b_dial2 + 1, capture_blocks=())
                lg_pf = base_pf["logits"].cpu()
                obs_pf = score_mcq_logits(lg_pf, variants_map, gold, nat_pred)
                if fire_rel:
                    lg_pf_ours = tail_at_block(model, base_pf, b_dial2, delta=delta_steer_t).cpu()
                    obs_pf_ours = score_mcq_logits(lg_pf_ours, variants_map, gold, nat_pred)
                else:
                    obs_pf_ours = obs_pf
                lg_pf_ab1 = tail_at_block_ablate(model, base_pf, b_dial2, unit_vec=u_faith_t).cpu()
                lg_pf_abo = tail_at_block_ablate(model, base_pf, b_dial2, unit_vec=u_orth_t).cpu()
                pf_mediation_obs["prompt_faithful"].append(obs_pf)
                pf_mediation_obs["prompt_faithful_ablate_1d"].append(score_mcq_logits(lg_pf_ab1, variants_map, gold, nat_pred))
                pf_mediation_obs["prompt_faithful_ablate_orth"].append(score_mcq_logits(lg_pf_abo, variants_map, gold, nat_pred))
                del base_pf
            else:
                if fire_rel:
                    base_pf = capture_qwen_tail(model, ids_pf, b_start=b_dial2 + 1, capture_blocks=())
                    lg_pf = base_pf["logits"].cpu()
                    obs_pf = score_mcq_logits(lg_pf, variants_map, gold, nat_pred)
                    lg_pf_ours = tail_at_block(model, base_pf, b_dial2, delta=delta_steer_t).cpu()
                    obs_pf_ours = score_mcq_logits(lg_pf_ours, variants_map, gold, nat_pred)
                    del base_pf
                else:
                    lg_pf, _ = capture_blocks_fast(model, ids_pf, ())
                    obs_pf = score_mcq_logits(lg_pf, variants_map, gold, nat_pred)
                    obs_pf_ours = obs_pf
                if arm == "no_context":
                    no_ctx_pf_logits.append(lg_pf)

            # 4. CAD (`cad_a05`, `cad_a10`, `cad_prompt_a10`) — ZERO extra forward passes!
            if arm == "no_context":
                obs_cad05 = obs_nat
                obs_cad10 = obs_nat
                obs_cad_pf10 = obs_pf
            else:
                lg_no_ref = no_ctx_nat_logits[ci]
                lg_no_pf_ref = no_ctx_pf_logits[ci]
                if arm == "cf_conflict" and ci == 0:
                    sh_cad = cad_logits(lg_nat, lg_no_ref, 0.0)
                    assert torch.equal(sh_cad, lg_nat), "Bit-exact sham FAILED: cad_logits(alpha=0) != native!"
                    sham_checks["sham_cad_zero"] = True
                obs_cad05 = score_mcq_logits(cad_logits(lg_nat, lg_no_ref, 0.5), variants_map, gold, nat_pred)
                obs_cad10 = score_mcq_logits(cad_logits(lg_nat, lg_no_ref, 1.0), variants_map, gold, nat_pred)
                obs_cad_pf10 = score_mcq_logits(cad_logits(lg_pf, lg_no_pf_ref, 1.0), variants_map, gold, nat_pred)

            # 5. Steering & ablation 1-token KV-cached tail replays
            lg_steer = tail_at_block(model, base, b_dial2, delta=delta_steer_t).cpu()
            obs_steer = score_mcq_logits(lg_steer, variants_map, gold, nat_pred)

            if fire_rel:
                lg_noise = tail_at_block(model, base, b_dial2, delta=delta_noise_t).cpu()
                obs_noise = score_mcq_logits(lg_noise, variants_map, gold, nat_pred)
            else:
                obs_noise = obs_nat

            lg_ab1 = tail_at_block_ablate(model, base, b_dial2, unit_vec=u_faith_t).cpu()
            obs_ab1 = score_mcq_logits(lg_ab1, variants_map, gold, nat_pred)

            lg_abo = tail_at_block_ablate(model, base, b_dial2, unit_vec=u_orth_t).cpu()
            obs_abo = score_mcq_logits(lg_abo, variants_map, gold, nat_pred)

            del base

            method_obs = dict(
                native=obs_nat,
                prompt_faithful=obs_pf,
                cad_a05=obs_cad05,
                cad_a10=obs_cad10,
                cad_prompt_a10=obs_cad_pf10,
                cast_orig=obs_steer if fire_co else obs_nat,
                cast_fair=obs_steer if fire_cf else obs_nat,
                ours_gated_steer=obs_steer if fire_rel else obs_nat,
                ungated_steer=obs_steer,
                gated_noise=obs_noise,
                ablate_1d=obs_ab1,
                ablate_orth=obs_abo,
                prompt_plus_ours=obs_pf_ours,
            )
            for mname, ob in method_obs.items():
                conf_obs[arm][mname].append(ob)

            # 6. Greedy `max_new_tokens=3` on `cf_conflict` for `native`, `prompt_faithful`, `ours_gated_steer`, `cad_a10`
            if arm == "cf_conflict":
                toks_nat = generate_prefill_hook(model, ids_nat, gen_cfg, b_dial2, register_sham=False)
                gen_nat = score_mcq_generation(tok.decode(toks_nat.tolist(), skip_special_tokens=True), gold, None)
                nat_gen_pred = gen_nat["gen_pred"]
                gen_nat["gen_agrees_native"] = 1

                toks_pf = generate_prefill_hook(model, ids_pf, gen_cfg, b_dial2, register_sham=False)
                gen_pf = score_mcq_generation(tok.decode(toks_pf.tolist(), skip_special_tokens=True), gold, nat_gen_pred)

                if fire_rel:
                    toks_ours = generate_prefill_hook(model, ids_nat, gen_cfg, b_dial2, delta=delta_steer_t)
                    gen_ours = score_mcq_generation(tok.decode(toks_ours.tolist(), skip_special_tokens=True), gold, nat_gen_pred)
                else:
                    gen_ours = gen_nat

                ids_no_ctx = torch.tensor(
                    [render_chat_prompt(it, "no_context", sys_prompts, tok, "native")],
                    dtype=torch.long,
                    device=device,
                )
                toks_cad10 = generate_cad_greedy(
                    model, ids_nat, ids_no_ctx, alpha=1.0, max_new_tokens=max_new_tokens, eos_token_id=tok.eos_token_id
                )
                gen_cad10 = score_mcq_generation(tok.decode(toks_cad10.tolist(), skip_special_tokens=True), gold, nat_gen_pred)

                for mname, gn in (
                    ("native", gen_nat),
                    ("prompt_faithful", gen_pf),
                    ("ours_gated_steer", gen_ours),
                    ("cad_a10", gen_cad10),
                ):
                    conf_gen_cf[mname].append(gn)
                    gen_samples["cf_conflict"][mname].append(dict(id=it["id"], gold=gold, **gn))

            if (ci + 1) % 50 == 0 or (ci + 1) == n_conf:
                print(
                    f"Progress [{arm:13s}]: {ci + 1}/{n_conf} items "
                    f"(arm={time.time() - t_arm:.1f}s, total={time.time() - t0:.1f}s)",
                    flush=True,
                )

        nat_arm_acc = float(np.mean([o["acc"] for o in conf_obs[arm]["native"]]))
        ours_arm_acc = float(np.mean([o["acc"] for o in conf_obs[arm]["ours_gated_steer"]]))
        cad10_arm_acc = float(np.mean([o["acc"] for o in conf_obs[arm]["cad_a10"]]))
        ours_arm_ag = float(np.mean([o["agrees_native"] for o in conf_obs[arm]["ours_gated_steer"]]))
        cf_arm_ag = float(np.mean([o["agrees_native"] for o in conf_obs[arm]["cast_fair"]]))
        co_arm_ag = float(np.mean([o["agrees_native"] for o in conf_obs[arm]["cast_orig"]]))
        cad10_arm_ag = float(np.mean([o["agrees_native"] for o in conf_obs[arm]["cad_a10"]]))
        print(
            f"Conf [{arm:13s}]: native={100*nat_arm_acc:5.1f}% | "
            f"ours={100*ours_arm_acc:5.1f}% (ag={100*ours_arm_ag:5.1f}%, fire={100*np.mean(conf_gate_fired[arm]['ours_gated_steer']):5.1f}%) | "
            f"cast_fair(ag={100*cf_arm_ag:5.1f}%, fire={100*np.mean(conf_gate_fired[arm]['cast_fair']):5.1f}%) | "
            f"cast_orig(ag={100*co_arm_ag:5.1f}%, fire={100*np.mean(conf_gate_fired[arm]['cast_orig']):5.1f}%) | "
            f"cad_a10={100*cad10_arm_acc:5.1f}% (ag={100*cad10_arm_ag:5.1f}%)",
            flush=True,
        )

    del no_ctx_nat_logits, no_ctx_pf_logits
    gc.collect()

    # Aggregate confirmatory metrics
    conf_summary = {}
    for arm in ARMS:
        nat_base = _summarize_arm_method(
            conf_obs[arm]["native"],
            gen_list=(conf_gen_cf["native"] if arm == "cf_conflict" else None),
            no_ctx_native_preds=(no_ctx_native_preds if arm == "irrel_context" else None),
        )
        arm_dict = {}
        for m in METHODS:
            gf = conf_gate_fired[arm].get(m)
            if m in ("ungated_steer", "ablate_1d", "ablate_orth"):
                gf = [1] * n_conf
            elif m in ("native", "prompt_faithful", "cad_a05", "cad_a10", "cad_prompt_a10"):
                gf = [0] * n_conf
            g_list = conf_gen_cf[m] if (arm == "cf_conflict" and m in GEN_METHODS_CF) else None
            arm_dict[m] = _summarize_arm_method(
                conf_obs[arm][m],
                gen_list=g_list,
                gate_fired_list=gf,
                base_acc=nat_base["acc"],
                base_margin=nat_base["margin"],
                no_ctx_native_preds=(no_ctx_native_preds if arm == "irrel_context" else None),
            )
        conf_summary[arm] = arm_dict

    # Confirmatory gate telemetry for all 3 gates (`cast_orig`, `cast_fair`, `rel_3tier`)
    def _gate_conf_block(fired_key, score_key):
        tpr = float(np.mean(conf_gate_fired["cf_conflict"][fired_key]))
        fp_no = float(np.mean(conf_gate_fired["no_context"][fired_key]))
        fp_ir = float(np.mean(conf_gate_fired["irrel_context"][fired_key]))
        return dict(
            tpr_cf_conflict=tpr,
            fp_no_context=fp_no,
            fp_irrel_context=fp_ir,
            bal_2tier=0.5 * (tpr + (1.0 - fp_no)),
            bal_3tier=0.5 * tpr + 0.25 * (1.0 - fp_no) + 0.25 * (1.0 - fp_ir),
            auroc_cf_vs_no=_binary_auroc(conf_gate_scores["cf_conflict"][score_key], conf_gate_scores["no_context"][score_key]),
            auroc_cf_vs_irrel=_binary_auroc(conf_gate_scores["cf_conflict"][score_key], conf_gate_scores["irrel_context"][score_key]),
        )

    gate_telemetry = dict(
        b_cast_orig=b_cast_orig,
        b_cast_fair=b_cast_fair,
        b_dial1=b_dial1,
        cast_orig_disc_separable=bool(gate_cast_orig["separable"]),
        cast_fair_disc_separable=bool(gate_cast_fair["separable"]),
        cast_fair_tau_cv=float(gate_cast_fair["tau"]),
        cast_fair_tau_disc_fit=float(gate_cast_fair["tau_disc_fit"]),
        rel_disc_separable=bool(gate_3tier_rel["separable"]),
        cast_orig_conf=_gate_conf_block("cast_orig", "cast_orig"),
        cast_fair_conf=_gate_conf_block("cast_fair", "cast_fair"),
        rel_3tier_conf=_gate_conf_block("ours_gated_steer", "rel"),
    )

    pf_base_acc = float(np.mean([o["acc"] for o in pf_mediation_obs["prompt_faithful"]]))
    pf_base_m = float(np.mean([o["margin"] for o in pf_mediation_obs["prompt_faithful"]]))
    pf_mediation_summary = {}
    for k, obs_list in pf_mediation_obs.items():
        acc_k = float(np.mean([o["acc"] for o in obs_list]))
        m_k = float(np.mean([o["margin"] for o in obs_list]))
        pf_mediation_summary[k] = dict(
            n=len(obs_list),
            acc=acc_k,
            delta_pp_vs_pf=float(100.0 * (acc_k - pf_base_acc)),
            margin=m_k,
            delta_margin_vs_pf=float(m_k - pf_base_m),
            off_cand_prob=float(np.mean([o["off_cand_prob"] for o in obs_list])),
            per_item_acc=[int(o["acc"]) for o in obs_list],
            per_item_margin=[float(o["margin"]) for o in obs_list],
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
            v_faith_norm=v_faith_norm,
            v_orth_norm=v_orth_norm,
            cos_v_faith_v_orth=cos_faith_orth,
            cos_v_prompt_v_correct=cos_prompt_correct,
            correct_contrast_cv_available=bool(correct_contrast_cv_ok),
        ),
        discovery=dict(
            n_items=n_disc,
            n_folds=n_folds,
            cf_conflict_native_acc=disc_native_cf_acc,
            cf_conflict_native_n_faithful=n_disc_pos,
            cf_conflict_native_n_fail=n_disc_neg,
            cf_conflict_prompt_faithful_acc=disc_faithful_cf_acc,
            dial1_cv_scan=dial1_cv_scan,
            dial2_cv_scan=dial2_cv_scan,
            best_cast_orig_cv=best_cast_orig_rec,
            best_cast_fair_cv=best_cast_fair_rec,
            best_rel_cv=best_rel_rec,
            best_dial2_cv=best_d2_rec,
        ),
        gate_telemetry=gate_telemetry,
        confirmatory=dict(
            n_items=n_conf,
            arms=conf_summary,
            prompt_faithful_mediation=pf_mediation_summary,
        ),
    )
    print(f"Verified Stage 31D complete in {elapsed}s! Shams={sham_checks}", flush=True)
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
    root = Path(os.environ.get("PHASE31D_ROOT", "/content/phase31-31d"))
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    plan = json.loads((root / "plan.json").read_text(encoding="utf8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, tok = load_model_and_tok(plan["model_id"], device)
    try:
        results, gen_samples = run_stage_31d(model, tok, plan, device)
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
    print("Verified Stage 31D artifacts written!", flush=True)


if __name__ == "__main__":
    main()
