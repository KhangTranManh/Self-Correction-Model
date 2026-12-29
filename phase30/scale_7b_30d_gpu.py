"""Stage 30D GPU runner: 7B-Scale Instruct Transfer & Downstream Head Mediation on
Qwen/Qwen2.5-7B-Instruct in native ChatML (`[chat]`).

VRAM-Safe Automatic Loading:
  - >= 20 GB VRAM (L4 / A100): FP16 (`load_mode="fp16"`)
  - <  20 GB VRAM (T4 15 GB):  bitsandbytes INT8 (`load_mode="int8"`, ~8.3 GB VRAM, FP16 residual stream)
                               with automatic NF4 fallback (`load_mode="nf4"`).

Quantization-Safe Exact Qwen2RMSNorm DLA:
  - Computes each head's output contribution by calling `o_proj(masked_head_vec)` instead of
    directly indexing `o_proj.weight[:, sl]` — exact and identical across FP16, INT8, and NF4!

Protocol (32 discovery / 32 unopened confirmatory POOL6 cases x 5 arms, seeds 305000..305031):
  - Phase A: Full-depth 1..L discovery capture (160 forwards). Lock Dial 1 (`b_dial1`) via LOSO
    subject CV across layers 10..22. Lock Dial 2 (`b_dial2`) via 4-fold subject CV over candidate
    layers (18, 20, 21, 22, 23, 24, 25) at beta=1.5 subject to `b_dial1 <= b <= L - 3`. Lock
    single-token surface variant on discovery while scoring margins via `logsumexp` over all unique
    single-token surface variants of each color.
  - Phase B: Discovery downstream head scan over `b_dial2+1 .. L` on 32 discovery `inf_mis` cases
    under `native`, `+1.5*v_dial2`, and `1D ablate v_dial2` -> rank by `mean(steer_dla - ablate_1d_dla)`
    and lock Top-8 downstream heads (`top8_7b`) and 8 disjoint random control heads (`rand8_7b`).
  - Phase C: Confirmatory evaluation (n=32 unopened cases x 5 arms) via 1-token KV-cached tail
    replay from `b_dial2+1 .. L` with 2 bit-exact `torch.equal` shams (native tail replay == native;
    `freeze_heads=top8_7b` with `delta=None` == native), full 5-arm dose-response
    (`beta in {-1.5, -1.0, +1.0, +1.5, +2.0}`), `ungated_steer (+1.5)`, `gated_noise (+1.5)`,
    1D necessity ablation vs 1D orthogonal sham, and Top-8 vs Rand-8 head blockade + per-head DLA.
"""
from contextlib import ExitStack
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
from random import Random
import subprocess
import sys
import time
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ARMS = ("inf_mis", "inf_val", "noa_mis", "unm_invocab", "unm_wrong_code")
DEFAULT_SYS_PROMPT = "You follow the audit rule exactly and answer with a single color word."


def format_chat_prompt(raw_prompt, sys_prompt=DEFAULT_SYS_PROMPT):
    """Native ChatML formatter matching Stage 30B `C3_chat_full`."""
    return (
        f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{raw_prompt}\n<|im_end|>\n<|im_start|>assistant\n"
    )


def encode_chat_prompt(tok, raw_prompt, sys_prompt=DEFAULT_SYS_PROMPT):
    text = format_chat_prompt(raw_prompt, sys_prompt=sys_prompt)
    return tok.encode(text, add_special_tokens=False)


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


def resolve_color_token_variants(tok, pool, tail="trust:"):
    """Resolve:
      1. `surface_maps`: named single-token mappings (`leading_space`, `bare`, `title`)
      2. `logsumexp_map`: dict[color -> list[unique single-token variant IDs]] (disjoint across colors)
    """
    base = tok.encode(tail, add_special_tokens=False)
    surface_maps = {}

    # 1. leading_space
    sp_map, sp_ok = {}, True
    for w in pool:
        full = tok.encode(f"{tail} {w}", add_special_tokens=False)
        sp = tok.encode(" " + w, add_special_tokens=False)
        if full[:len(base)] == base and len(full) - len(base) == 1:
            sp_map[w] = int(full[-1])
        elif len(sp) == 1:
            sp_map[w] = int(sp[0])
        else:
            sp_ok = False
            break
    if sp_ok and len(set(sp_map.values())) == len(pool):
        surface_maps["leading_space"] = sp_map

    # 2. bare lowercase
    bare_map, bare_ok = {}, True
    for w in pool:
        no = tok.encode(w, add_special_tokens=False)
        if len(no) == 1:
            bare_map[w] = int(no[0])
        else:
            bare_ok = False
            break
    if bare_ok and len(set(bare_map.values())) == len(pool):
        surface_maps["bare"] = bare_map

    # 3. Title Case
    title_map, title_ok = {}, True
    for w in pool:
        ti = tok.encode(w.capitalize(), add_special_tokens=False)
        if len(ti) == 1:
            title_map[w] = int(ti[0])
        else:
            title_ok = False
            break
    if title_ok and len(set(title_map.values())) == len(pool):
        surface_maps["title"] = title_map

    assert surface_maps, f"No single-token surface form available for pool={pool}"

    # Combined unique single-token surface variants per color for logsumexp scoring
    logsumexp_map = {}
    seen_all = {}
    for w in pool:
        ids = []
        for form in (" " + w, w, " " + w.capitalize(), w.capitalize()):
            enc = tok.encode(form, add_special_tokens=False)
            if len(enc) == 1 and int(enc[0]) not in ids:
                ids.append(int(enc[0]))
        assert ids, f"Color '{w}' has no single-token surface variant"
        for tid in ids:
            assert tid not in seen_all, f"Token ID {tid} collides between '{seen_all[tid]}' and '{w}'"
            seen_all[tid] = w
        logsumexp_map[w] = ids

    return surface_maps, logsumexp_map


def select_token_variant_on_discovery(disc_logits_im, disc_cases, surface_maps):
    """Lock primary single-token surface variant (`bare`/`leading_space`/`title`) strictly on discovery."""
    variant_scores = {}
    for vname, tmap in surface_maps.items():
        mx_vals = []
        for lg, c in zip(disc_logits_im, disc_cases):
            cands = [tmap[w] for w in c["options"]]
            mx_vals.append(max(float(lg[cid].item()) for cid in cands))
        variant_scores[vname] = float(np.mean(mx_vals))
    chosen = max(variant_scores.keys(), key=lambda k: variant_scores[k])
    return chosen, surface_maps[chosen], variant_scores


def score_candidates_lse(logits, logsumexp_map, options, gold_idx, alt_idx=None):
    """Score 4-candidate accuracy, logsumexp margin over all single-token surface variants, and off-cand prob."""
    lg64 = logits.detach().double()
    vals = []
    all_ids = []
    for w in options:
        tids = logsumexp_map[w]
        all_ids.extend(tids)
        if len(tids) == 1:
            vals.append(float(lg64[tids[0]].item()))
        else:
            vals.append(float(torch.logsumexp(lg64[tids], dim=0).item()))
    mx = max(vals)
    top = vals.index(mx)
    tie = sum(v == mx for v in vals) > 1
    ok = int((not tie) and (top == gold_idx))
    margin = float(vals[gold_idx] - vals[alt_idx]) if alt_idx is not None else None

    log_p = torch.log_softmax(lg64, dim=-1)
    cand_prob = float(torch.exp(log_p[all_ids]).sum().item())
    off_cand_prob = float(min(1.0, max(0.0, 1.0 - cand_prob)))
    return dict(logits=vals, top_candidate=top, tie=tie, ok=ok, margin=margin, off_cand_prob=off_cand_prob)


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


def _head_dim(model):
    return int(getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads))


def head_name(b, h):
    return f"B{b}H{h}"


def _linear_input_dtype(linear_mod, fallback_dtype):
    w = getattr(linear_mod, "weight", None)
    if w is not None and w.is_floating_point():
        return w.dtype
    return fallback_dtype


def _lm_head_logit_diff(model, normed_vecs, gold_id, draft_id, fallback_dtype):
    """Project `normed_vecs` (shape `[..., H]` float32) onto `W_U[gold_id] - W_U[draft_id]` without
    materializing the full float32 vocab weight matrix (saves >2 GB VRAM on 7B!).
    """
    lm_head = model.lm_head
    w = getattr(lm_head, "weight", None)
    bias = getattr(lm_head, "bias", None)
    if w is not None and w.is_floating_point() and bias is None:
        diff_u = (w[int(gold_id)].detach().float() - w[int(draft_id)].detach().float()).to(normed_vecs.device)
        return normed_vecs.float() @ diff_u
    in_dt = _linear_input_dtype(lm_head, fallback_dtype)
    lgs = lm_head(normed_vecs.to(device=normed_vecs.device, dtype=in_dt))
    return lgs[..., int(gold_id)].float() - lgs[..., int(draft_id)].float()


@torch.inference_mode()
def head_rmsnorm_dla(model, b, h, head_vec, h_pre_norm, gold_id, draft_id):
    """Quantization-safe exact first-order Qwen2RMSNorm Direct Logit Attribution (NO mean centering).

    Calls `o_proj(masked_head_vec)` directly (zero tensor `[1, 1, H_in]` with only slice `sl`
    populated, subtracting `o_proj.bias` if present), so it works identically for FP16, INT8, and NF4!
    """
    hdim = _head_dim(model)
    n_heads = int(model.config.num_attention_heads)
    in_dim = int(n_heads * hdim)
    sl = slice(int(h) * hdim, (int(h) + 1) * hdim)

    o_proj = model.model.layers[int(b) - 1].self_attn.o_proj
    in_dtype = _linear_input_dtype(o_proj, head_vec.dtype)
    dev = head_vec.device

    masked = torch.zeros((1, 1, in_dim), device=dev, dtype=in_dtype)
    masked[0, 0, sl] = head_vec.to(device=dev, dtype=in_dtype)
    contrib = o_proj(masked)[0, 0]
    if getattr(o_proj, "bias", None) is not None:
        contrib = contrib - o_proj.bias.detach().to(device=contrib.device, dtype=contrib.dtype)
    contrib_f = contrib.float()

    norm = model.model.norm
    eps = float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6)))
    h_pn = h_pre_norm.to(contrib_f.device).float()
    rms = torch.sqrt(h_pn.pow(2).mean() + eps)
    normed = (contrib_f / rms) * norm.weight.detach().to(contrib_f.device).float()

    diff_val = _lm_head_logit_diff(model, normed, gold_id, draft_id, fallback_dtype=in_dtype)
    return float(diff_val.item())


@torch.inference_mode()
def block_heads_rmsnorm_dla(model, b, head_vecs_by_h, h_pre_norm, gold_id, draft_id):
    """Batched quantization-safe exact Qwen2RMSNorm DLA for multiple heads in block `b`.

    Mathematically identical to calling `head_rmsnorm_dla` per head, using a single batched
    `o_proj(masked_batch)` call per block for speed on FP16/INT8/NF4.
    """
    hs = sorted(head_vecs_by_h.keys())
    if not hs:
        return {}
    hdim = _head_dim(model)
    n_heads = int(model.config.num_attention_heads)
    in_dim = int(n_heads * hdim)

    o_proj = model.model.layers[int(b) - 1].self_attn.o_proj
    sample_v = head_vecs_by_h[hs[0]]
    in_dtype = _linear_input_dtype(o_proj, sample_v.dtype)
    dev = sample_v.device

    masked = torch.zeros((len(hs), 1, in_dim), device=dev, dtype=in_dtype)
    for row_i, h in enumerate(hs):
        sl = slice(int(h) * hdim, (int(h) + 1) * hdim)
        masked[row_i, 0, sl] = head_vecs_by_h[h].to(device=dev, dtype=in_dtype)

    contribs = o_proj(masked)[:, 0, :]
    if getattr(o_proj, "bias", None) is not None:
        contribs = contribs - o_proj.bias.detach().to(device=contribs.device, dtype=contribs.dtype)
    contribs_f = contribs.float()

    norm = model.model.norm
    eps = float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6)))
    h_pn = h_pre_norm.to(contribs_f.device).float()
    rms = torch.sqrt(h_pn.pow(2).mean() + eps)
    normed = (contribs_f / rms) * norm.weight.detach().to(contribs_f.device).float()

    diffs = _lm_head_logit_diff(model, normed, gold_id, draft_id, fallback_dtype=in_dtype)
    return {h: float(diffs[i].item()) for i, h in enumerate(hs)}


@torch.inference_mode()
def capture_all_layers(model, ids_tensor):
    """Single forward pass returning final-token logits (CPU float32) and residuals [L, H] (CPU float32)."""
    out = model(ids_tensor, use_cache=False, output_hidden_states=True)
    logits = out.logits[0, -1].detach().float().cpu()
    hs = np.stack([h[0, -1].detach().float().cpu().numpy() for h in out.hidden_states[1:]], axis=0)
    return logits, hs


@torch.inference_mode()
def capture_qwen_tail(model, ids_tensor, b_start, capture_blocks=(), capture_heads=None):
    """Capture 1-token KV-cached Qwen2 tail from b_start..L (transformers 5.x compatible)."""
    layers = model.model.layers
    n_layers = len(layers)
    hdim = _head_dim(model)

    prefix_len = int(ids_tensor.shape[1] - 1)
    assert prefix_len >= 1, "Prompt must have at least 2 tokens for 1-token KV-cached tail replay"
    past_kv = model(ids_tensor[:, :-1], use_cache=True).past_key_values

    states = {}
    head_vecs = {}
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

    def make_head_cap(b, hs):
        def hook(_m, args):
            x = args[0]
            for h in hs:
                sl = slice(h * hdim, (h + 1) * hdim)
                head_vecs[(b, h)] = x[0, -1, sl].detach().clone()
        return hook

    by_block = {}
    if capture_heads:
        for b, h in capture_heads:
            by_block.setdefault(int(b), []).append(int(h))

    with ExitStack() as stack:
        for b in range(b_start, n_layers + 1):
            stack.callback(layers[b - 1].register_forward_pre_hook(make_pre(b), with_kwargs=True).remove)
        for b in sorted(set(capture_blocks)):
            stack.callback(layers[b - 1].register_forward_hook(save_out(b)).remove)
        for b, hs in by_block.items():
            stack.callback(layers[b - 1].self_attn.o_proj.register_forward_pre_hook(make_head_cap(b, hs)).remove)
        logits = model(ids_tensor[:, -1:], past_key_values=past_kv, use_cache=False).logits[0, -1].float()

    _crop_kv(past_kv, prefix_len)
    return dict(
        logits=logits,
        states=states,
        head_vecs=head_vecs,
        past_kv=past_kv,
        prefix_len=prefix_len,
        b_start=int(b_start),
        layer_in=layer_in,
        layer_args=layer_args,
        layer_kwargs=layer_kwargs,
    )


@torch.inference_mode()
def tail_replay_qwen(model, base, delta_vec=None, ablate_u=None, ablate_c=None,
                     freeze_heads=None, capture_heads=None, b_start_override=None):
    """Exact 1-token KV-cached tail replay from b_start..L on Qwen2ForCausalLM.

    Setting `b_start_override` (>= base['b_start']) lets a single `capture_qwen_tail` replay
    from any captured downstream layer `b_start_override..L` (e.g. for fast multi-layer Dial 2 CV).
    """
    layers = model.model.layers
    n_layers = len(layers)
    b_start = int(b_start_override if b_start_override is not None else base["b_start"])
    assert b_start in base["layer_in"], f"Block {b_start} not captured in base (b_start={base['b_start']})"
    hdim = _head_dim(model)

    _crop_kv(base["past_kv"], base["prefix_len"])
    hidden = base["layer_in"][b_start].clone()

    if delta_vec is not None or ablate_u is not None:
        x = hidden[0, -1].double()
        if delta_vec is not None:
            x = x + delta_vec.to(hidden.device).double()
        if ablate_u is not None:
            u = ablate_u.to(hidden.device).double()
            c = ablate_c.to(hidden.device).double()
            x = x - ((x - c) @ u) * u
        hidden[0, -1] = x.to(hidden.dtype)

    freeze_by_b = {}
    if freeze_heads:
        for b, h in freeze_heads:
            b, h = int(b), int(h)
            assert b >= b_start, f"freeze_heads must be >= {b_start}, got B{b}H{h}"
            freeze_by_b.setdefault(b, []).append(h)

    cap_by_b = {}
    cap_out = {}
    if capture_heads:
        for b, h in capture_heads:
            b, h = int(b), int(h)
            if b >= b_start:
                cap_by_b.setdefault(b, []).append(h)

    def make_hook(b):
        f_hs = freeze_by_b.get(b, [])
        c_hs = cap_by_b.get(b, [])

        def hook(_m, args):
            inp = args[0]
            if f_hs:
                inp = inp.clone()
                for h in f_hs:
                    sl = slice(h * hdim, (h + 1) * hdim)
                    inp[0, -1, sl] = base["head_vecs"][(b, h)].to(inp.device, inp.dtype)
            for h in c_hs:
                sl = slice(h * hdim, (h + 1) * hdim)
                cap_out[(b, h)] = inp[0, -1, sl].detach().clone()
            return (inp, *args[1:]) if f_hs else args

        return hook

    all_bs = sorted(set(freeze_by_b.keys()) | set(cap_by_b.keys()))
    with ExitStack() as stack:
        for b in all_bs:
            stack.callback(layers[b - 1].self_attn.o_proj.register_forward_pre_hook(make_hook(b)).remove)
        for b in range(b_start, n_layers + 1):
            y = layers[b - 1](hidden, *base["layer_args"][b], **base["layer_kwargs"][b])
            hidden = y[0] if isinstance(y, tuple) else y

    h_pre_norm = hidden[0, -1].detach().float()
    normed = model.model.norm(hidden)
    logits = model.lm_head(normed[:, -1:, :])[0, -1].float()
    _crop_kv(base["past_kv"], base["prefix_len"])
    return logits, cap_out, h_pre_norm


def _summarize_obs(accs, margins, off_cands, nat_acc, nat_margin):
    a_arr = np.array(accs, dtype=np.float64)
    m_arr = np.array(margins, dtype=np.float64)
    o_arr = np.array(off_cands, dtype=np.float64)
    return dict(
        acc=float(a_arr.mean()),
        delta_pp=float(100.0 * (a_arr.mean() - nat_acc)),
        mean_margin=float(m_arr.mean()),
        delta_margin=float(m_arr.mean() - nat_margin),
        off_cand_prob=float(o_arr.mean()),
        n=int(len(a_arr)),
    )


def _loso_dial1_scan(disc_h, disc_cases, n_layers):
    """Strict Leave-One-Subject-Out (LOSO) discovery CV across all layers 1..L for Gate_full & Selector."""
    sids = np.array([c["subject_id"] for c in disc_cases])
    disc_pos = np.array([c["trusted_is_first"] for c in disc_cases])
    uniq_sids = sorted(set(int(s) for s in sids))

    scan = []
    for b in range(1, n_layers + 1):
        li = b - 1
        g_hits = {a: [] for a in ARMS}
        sel_im, sel_iv = [], []
        g_margins = []

        for s in uniq_sids:
            tr = sids != s
            te = sids == s

            x_pos = np.concatenate([disc_h["inf_mis"][tr, li], disc_h["inf_val"][tr, li]], axis=0)
            x_neg = np.concatenate(
                [disc_h["noa_mis"][tr, li], disc_h["unm_invocab"][tr, li], disc_h["unm_wrong_code"][tr, li]],
                axis=0,
            )
            g_clf = fit_ridge_binary(x_pos, x_neg)

            s1 = np.concatenate(
                [disc_h["inf_mis"][tr & (disc_pos == 1), li], disc_h["inf_val"][tr & (disc_pos == 1), li]],
                axis=0,
            )
            s0 = np.concatenate(
                [disc_h["inf_mis"][tr & (disc_pos == 0), li], disc_h["inf_val"][tr & (disc_pos == 0), li]],
                axis=0,
            )
            sel_clf = fit_ridge_binary(s1, s0)
            sel_clf["tau"] = 0.0

            tr_all = np.concatenate([x_pos, x_neg], axis=0)
            tr_sd = float(np.std(eval_scores(tr_all, g_clf)) + 1e-6)
            for a in ARMS:
                sc = eval_scores(disc_h[a][te, li], g_clf)
                g_hits[a].extend((sc > g_clf["tau"]).astype(int).tolist())
                sgn = 1.0 if a in ("inf_mis", "inf_val") else -1.0
                g_margins.extend((sgn * (sc - g_clf["tau"]) / tr_sd).tolist())

            te_pos = disc_pos[te] == 1
            sel_im.extend(((eval_scores(disc_h["inf_mis"][te, li], sel_clf) > 0.0) == te_pos).astype(int).tolist())
            sel_iv.extend(((eval_scores(disc_h["inf_val"][te, li], sel_clf) > 0.0) == te_pos).astype(int).tolist())

        rec_im = float(np.mean(g_hits["inf_mis"]))
        rec_iv = float(np.mean(g_hits["inf_val"]))
        fp_noa = float(np.mean(g_hits["noa_mis"]))
        fp_iv = float(np.mean(g_hits["unm_invocab"]))
        fp_wc = float(np.mean(g_hits["unm_wrong_code"]))
        bal = float(np.mean([rec_im, rec_iv, 1.0 - fp_noa, 1.0 - fp_iv, 1.0 - fp_wc]))
        s_im = float(np.mean(sel_im))
        s_iv = float(np.mean(sel_iv))

        # Norm of full-discovery difference vector at layer b for depth diagnostics
        b1 = np.concatenate([disc_h["inf_mis"][disc_pos == 1, li], disc_h["inf_val"][disc_pos == 1, li]], axis=0)
        b0 = np.concatenate([disc_h["inf_mis"][disc_pos == 0, li], disc_h["inf_val"][disc_pos == 0, li]], axis=0)
        v_norm_b = float(np.linalg.norm(0.5 * (b1.mean(axis=0) - b0.mean(axis=0))))

        scan.append(dict(
            block=b,
            depth_pct=round(100.0 * b / n_layers, 1),
            cv_gate_inf_mis=rec_im,
            cv_gate_inf_val=rec_iv,
            cv_gate_noa_fp=fp_noa,
            cv_gate_unm_iv_fp=fp_iv,
            cv_gate_unm_wc_fp=fp_wc,
            cv_gate_full_bal=bal,
            cv_sel_inf_mis=s_im,
            cv_sel_inf_val=s_iv,
            cv_gate_norm_margin=float(np.mean(g_margins)),
            v_norm=v_norm_b,
        ))
    return scan


def run_stage_30d(model, tok, plan, device, dial1_candidates=None, dial2_candidates=None,
                  min_downstream_layers=None, top_k=None, verify_chatml_special=True):
    """Execute full Stage 30D (Phases A, B, C) and return `results`."""
    t0 = time.time()
    n_layers = len(model.model.layers)
    h_dim = int(model.config.hidden_size)
    n_heads = int(model.config.num_attention_heads)
    n_kv_heads = int(getattr(model.config, "num_key_value_heads", n_heads))
    hdim = _head_dim(model)

    if verify_chatml_special:
        im_s = tok.encode("<|im_start|>", add_special_tokens=False)
        im_e = tok.encode("<|im_end|>", add_special_tokens=False)
        assert len(im_s) == 1 and len(im_e) == 1, f"ChatML special tokens not single-token: start={im_s}, end={im_e}"

    arms = list(plan["arms"])
    betas = [float(b) for b in plan["betas"]]
    sys_prompt = plan["sys_prompt"]
    pool = list(plan["pool"])
    min_down = int(min_downstream_layers if min_downstream_layers is not None else plan.get("min_downstream_layers", 3))
    k_req = int(top_k if top_k is not None else plan.get("top_k", 8))

    d1_cands_raw = dial1_candidates if dial1_candidates is not None else plan.get("dial1_candidates", list(range(10, 23)))
    d1_cands = sorted({int(b) for b in d1_cands_raw if 1 <= int(b) <= n_layers - min_down})
    if not d1_cands:
        d1_cands = [max(1, n_layers - min_down)]

    d2_cands_raw = dial2_candidates if dial2_candidates is not None else plan.get("dial2_candidates", [18, 20, 21, 22, 23, 24, 25])

    cases = plan["cases"]
    n_disc = int(plan["discovery_cases"])
    disc_cases = cases[:n_disc]
    conf_cases = cases[n_disc:]
    n_conf = len(conf_cases)
    disc_pos = np.array([c["trusted_is_first"] for c in disc_cases])
    conf_pos = np.array([c["trusted_is_first"] for c in conf_cases])
    disc_sids = np.array([c["subject_id"] for c in disc_cases])

    surface_maps, logsumexp_map = resolve_color_token_variants(tok, pool)

    # =========================================================================
    # PHASE A: Full-Depth Discovery Capture (1..L) + LOSO Dial 1 + 4-Fold Dial 2
    # =========================================================================
    print(f"Phase A: Full-depth 1..{n_layers} discovery capture ({n_disc} cases x {len(arms)} arms = {n_disc * len(arms)} forwards)...", flush=True)
    disc_h = {a: [] for a in arms}
    disc_im_logits = []
    disc_im_ids = []
    for c in disc_cases:
        for a in arms:
            ids_list = encode_chat_prompt(tok, c["prompts"][a], sys_prompt=sys_prompt)
            ids_t = torch.tensor([ids_list], dtype=torch.long, device=device)
            lg_cpu, hs = capture_all_layers(model, ids_t)
            disc_h[a].append(hs)
            if a == "inf_mis":
                disc_im_logits.append(lg_cpu)
                disc_im_ids.append(ids_list)

    for a in arms:
        disc_h[a] = np.stack(disc_h[a], axis=0)  # [n_disc, L, H]

    chosen_var, primary_tok_map, var_scores = select_token_variant_on_discovery(
        disc_im_logits, disc_cases, surface_maps
    )
    print(f"Locked surface variant on discovery: {chosen_var} (scores={var_scores})", flush=True)

    # Dial 1 LOSO Subject CV across 1..L, locked strictly within d1_cands
    loso_scan = _loso_dial1_scan(disc_h, disc_cases, n_layers)
    d1_pool = [r for r in loso_scan if r["block"] in set(d1_cands)]
    best_d1_row = max(
        d1_pool,
        key=lambda r: (
            r["cv_sel_inf_mis"] + r["cv_gate_full_bal"],
            r["cv_gate_full_bal"],
            r["cv_sel_inf_val"],
            r["cv_gate_norm_margin"],
            -r["block"],
        ),
    )
    b_dial1 = int(best_d1_row["block"])
    print(
        f"Locked Dial 1 on discovery LOSO CV: B{b_dial1}/{n_layers} ({best_d1_row['depth_pct']:.1f}%) | "
        f"Gate_full_bal={100*best_d1_row['cv_gate_full_bal']:.1f}% | "
        f"Sel_im={100*best_d1_row['cv_sel_inf_mis']:.1f}%",
        flush=True,
    )

    # Dial 2 4-Fold Subject CV across valid late layers (b_dial1 <= b <= n_layers - min_down)
    max_d2 = n_layers - min_down
    valid_d2_cands = sorted({int(b) for b in d2_cands_raw if b_dial1 <= int(b) <= max_d2})
    if not valid_d2_cands:
        valid_d2_cands = [min(b_dial1, max_d2)]

    uniq_disc_sids = sorted(set(int(s) for s in disc_sids))
    n_folds = min(4, len(uniq_disc_sids))
    sid_to_fold = {sid: idx % n_folds for idx, sid in enumerate(uniq_disc_sids)}
    case_folds = np.array([sid_to_fold[int(s)] for s in disc_sids])

    # Pre-fit fold-local Selector at b_dial1 and v_b at each candidate Dial 2 layer
    fold_sel_d1 = {}
    fold_v_b = {b: {} for b in valid_d2_cands}
    li_d1 = b_dial1 - 1
    for f in range(n_folds):
        tr = case_folds != f
        s1_d1 = np.concatenate(
            [disc_h["inf_mis"][tr & (disc_pos == 1), li_d1], disc_h["inf_val"][tr & (disc_pos == 1), li_d1]],
            axis=0,
        )
        s0_d1 = np.concatenate(
            [disc_h["inf_mis"][tr & (disc_pos == 0), li_d1], disc_h["inf_val"][tr & (disc_pos == 0), li_d1]],
            axis=0,
        )
        sel_f = fit_ridge_binary(s1_d1, s0_d1)
        sel_f["tau"] = 0.0
        fold_sel_d1[f] = sel_f

        for b in valid_d2_cands:
            li_b = b - 1
            b1 = np.concatenate(
                [disc_h["inf_mis"][tr & (disc_pos == 1), li_b], disc_h["inf_val"][tr & (disc_pos == 1), li_b]],
                axis=0,
            )
            b0 = np.concatenate(
                [disc_h["inf_mis"][tr & (disc_pos == 0), li_b], disc_h["inf_val"][tr & (disc_pos == 0), li_b]],
                axis=0,
            )
            fold_v_b[b][f] = torch.tensor(0.5 * (b1.mean(axis=0) - b0.mean(axis=0)), dtype=torch.float64)

    # Evaluate all candidate Dial 2 layers via 1-token KV-cached tail replay from min(valid_d2_cands)+1..L
    print(f"Phase A (Dial 2 CV): {n_folds}-fold subject CV over candidate layers {valid_d2_cands} at beta=+1.5...", flush=True)
    d2_cv_accs = {b: [] for b in valid_d2_cands}
    d2_cv_mgs = {b: [] for b in valid_d2_cands}
    disc_nat_accs, disc_nat_mgs = [], []
    min_b_start_cv = min(valid_d2_cands) + 1

    for ci, c in enumerate(disc_cases):
        f = int(case_folds[ci])
        g_idx = c["gold_idx"]["inf_mis"]
        alt_idx = c["alt_idx"]["inf_mis"]
        ids_t = torch.tensor([disc_im_ids[ci]], dtype=torch.long, device=device)
        base_cv = capture_qwen_tail(model, ids_t, b_start=min_b_start_cv)

        ob_nat = score_candidates_lse(base_cv["logits"], logsumexp_map, c["options"], g_idx, alt_idx)
        disc_nat_accs.append(ob_nat["ok"])
        disc_nat_mgs.append(ob_nat["margin"])

        h_d1 = disc_h["inf_mis"][ci, li_d1]
        s_dir = 1.0 if float(eval_scores(h_d1, fold_sel_d1[f])) > 0.0 else -1.0
        for b in valid_d2_cands:
            lg_b, _, _ = tail_replay_qwen(
                model, base_cv, delta_vec=(1.5 * s_dir) * fold_v_b[b][f], b_start_override=b + 1
            )
            ob_b = score_candidates_lse(lg_b, logsumexp_map, c["options"], g_idx, alt_idx)
            d2_cv_accs[b].append(ob_b["ok"])
            d2_cv_mgs[b].append(ob_b["margin"])
        del base_cv

    disc_nat_acc = float(np.mean(disc_nat_accs))
    disc_nat_mg = float(np.mean(disc_nat_mgs))
    dial2_cv_scan = []
    for b in valid_d2_cands:
        acc_b = float(np.mean(d2_cv_accs[b]))
        mg_b = float(np.mean(d2_cv_mgs[b]))
        dial2_cv_scan.append(dict(
            block=b,
            depth_pct=round(100.0 * b / n_layers, 1),
            downstream_layers=int(n_layers - b),
            downstream_heads=int((n_layers - b) * n_heads),
            native_acc=disc_nat_acc,
            cv_steered_acc=acc_b,
            cv_delta_pp=float(100.0 * (acc_b - disc_nat_acc)),
            native_margin=disc_nat_mg,
            cv_steered_margin=mg_b,
            cv_delta_margin=float(mg_b - disc_nat_mg),
        ))

    best_d2_row = max(dial2_cv_scan, key=lambda r: (r["cv_delta_margin"], r["cv_delta_pp"], -r["block"]))
    b_dial2 = int(best_d2_row["block"])
    b_start = b_dial2 + 1
    print(
        f"Locked Dial 2 on discovery {n_folds}-fold CV: B{b_dial2}/{n_layers} ({best_d2_row['depth_pct']:.1f}%, "
        f"{best_d2_row['downstream_layers']} downstream layers / {best_d2_row['downstream_heads']} heads) | "
        f"CV inf_mis {100*disc_nat_acc:.1f}%->{100*best_d2_row['cv_steered_acc']:.1f}% "
        f"(Δm={best_d2_row['cv_delta_margin']:+.3f})",
        flush=True,
    )

    # Fit final locked Dial 1 & Dial 2 parameters strictly on ALL 32 discovery cases
    x_pos_d1 = np.concatenate([disc_h["inf_mis"][:, b_dial1 - 1], disc_h["inf_val"][:, b_dial1 - 1]], axis=0)
    x_neg_d1 = np.concatenate(
        [disc_h["noa_mis"][:, b_dial1 - 1], disc_h["unm_invocab"][:, b_dial1 - 1], disc_h["unm_wrong_code"][:, b_dial1 - 1]],
        axis=0,
    )
    g_d1 = fit_ridge_binary(x_pos_d1, x_neg_d1)
    s1_d1 = np.concatenate([disc_h["inf_mis"][disc_pos == 1, b_dial1 - 1], disc_h["inf_val"][disc_pos == 1, b_dial1 - 1]], axis=0)
    s0_d1 = np.concatenate([disc_h["inf_mis"][disc_pos == 0, b_dial1 - 1], disc_h["inf_val"][disc_pos == 0, b_dial1 - 1]], axis=0)
    sel_d1 = fit_ridge_binary(s1_d1, s0_d1)
    sel_d1["tau"] = 0.0

    b1_d2 = np.concatenate([disc_h["inf_mis"][disc_pos == 1, b_dial2 - 1], disc_h["inf_val"][disc_pos == 1, b_dial2 - 1]], axis=0)
    b0_d2 = np.concatenate([disc_h["inf_mis"][disc_pos == 0, b_dial2 - 1], disc_h["inf_val"][disc_pos == 0, b_dial2 - 1]], axis=0)
    v_dial2 = 0.5 * (b1_d2.mean(axis=0) - b0_d2.mean(axis=0))
    c_dial2 = 0.5 * (b1_d2.mean(axis=0) + b0_d2.mean(axis=0))
    v_norm = float(np.linalg.norm(v_dial2))
    u_dial2 = v_dial2 / max(v_norm, 1e-8)

    d2_all = np.concatenate([disc_h["inf_mis"][:, b_dial2 - 1], disc_h["inf_val"][:, b_dial2 - 1]], axis=0)
    mean_h_norm = float(np.linalg.norm(d2_all, axis=1).mean())
    rel_v_norm = float(v_norm / max(mean_h_norm, 1e-8))

    v_t = torch.tensor(v_dial2, dtype=torch.float64)
    u_t = torch.tensor(u_dial2, dtype=torch.float64)
    c_t = torch.tensor(c_dial2, dtype=torch.float64)

    rng_o = torch.Generator(device="cpu").manual_seed(305100 + h_dim + b_dial2)
    rnd_o = torch.randn(h_dim, generator=rng_o, dtype=torch.float64)
    rnd_o = rnd_o - (rnd_o @ u_t) * u_t
    u_orth_t = rnd_o / max(rnd_o.norm().item(), 1e-8)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # =========================================================================
    # PHASE B: Discovery Downstream Head Scan (b_dial2 + 1 .. L)
    # =========================================================================
    all_down_heads = [(b, h) for b in range(b_start, n_layers + 1) for h in range(n_heads)]
    k_sel = min(k_req, len(all_down_heads))
    print(
        f"Phase B: Discovery downstream head DLA scan ({n_disc} disc inf_mis cases, "
        f"{len(all_down_heads)} heads in B{b_start}..B{n_layers})...",
        flush=True,
    )
    disc_head_nat = {bh: [] for bh in all_down_heads}
    disc_head_st = {bh: [] for bh in all_down_heads}
    disc_head_ab = {bh: [] for bh in all_down_heads}

    for ci, c in enumerate(disc_cases):
        ids_t = torch.tensor([disc_im_ids[ci]], dtype=torch.long, device=device)
        base = capture_qwen_tail(model, ids_t, b_start=b_start, capture_heads=all_down_heads)
        h_d1 = disc_h["inf_mis"][ci, b_dial1 - 1]
        s_dir = 1.0 if float(eval_scores(h_d1, sel_d1)) > 0.0 else -1.0

        gold_id = primary_tok_map[c["options"][c["gold_idx"]["inf_mis"]]]
        draft_id = primary_tok_map[c["options"][c["draft_idx"]["inf_mis"]]]

        _, cap_nat, h_pre_nat = tail_replay_qwen(model, base, capture_heads=all_down_heads)
        _, cap_st, h_pre_st = tail_replay_qwen(
            model, base, delta_vec=(1.5 * s_dir) * v_t, capture_heads=all_down_heads
        )
        _, cap_ab, h_pre_ab = tail_replay_qwen(
            model, base, ablate_u=u_t, ablate_c=c_t, capture_heads=all_down_heads
        )

        for b_h in range(b_start, n_layers + 1):
            nat_map = block_heads_rmsnorm_dla(
                model, b_h, {h: cap_nat[(b_h, h)] for h in range(n_heads)}, h_pre_nat, gold_id, draft_id
            )
            st_map = block_heads_rmsnorm_dla(
                model, b_h, {h: cap_st[(b_h, h)] for h in range(n_heads)}, h_pre_st, gold_id, draft_id
            )
            ab_map = block_heads_rmsnorm_dla(
                model, b_h, {h: cap_ab[(b_h, h)] for h in range(n_heads)}, h_pre_ab, gold_id, draft_id
            )
            for h_i in range(n_heads):
                disc_head_nat[(b_h, h_i)].append(nat_map[h_i])
                disc_head_st[(b_h, h_i)].append(st_map[h_i])
                disc_head_ab[(b_h, h_i)].append(ab_map[h_i])
        del base

    disc_head_table = []
    for b_h, h_i in all_down_heads:
        bh = (b_h, h_i)
        n_m = float(np.mean(disc_head_nat[bh]))
        s_m = float(np.mean(disc_head_st[bh]))
        a_m = float(np.mean(disc_head_ab[bh]))
        sw_m = float(np.mean(np.array(disc_head_st[bh]) - np.array(disc_head_ab[bh])))
        disc_head_table.append(dict(
            head=head_name(b_h, h_i),
            block=b_h,
            head_idx=h_i,
            native_dla=n_m,
            steer_dla=s_m,
            ablate_1d_dla=a_m,
            delta_steer=s_m - n_m,
            delta_ablate_1d=a_m - n_m,
            swing_steer_minus_ablate=sw_m,
        ))

    disc_head_table.sort(key=lambda r: (-r["swing_steer_minus_ablate"], r["block"], r["head_idx"]))
    top8_7b = [(r["block"], r["head_idx"]) for r in disc_head_table[:k_sel]]
    top8_names = [head_name(b, h) for b, h in top8_7b]
    rem_pool = [bh for bh in all_down_heads if bh not in set(top8_7b)]
    rng_r8 = Random(int(plan.get("rand8_seed", 305901)))
    rand8_7b = sorted(rng_r8.sample(rem_pool, min(k_sel, len(rem_pool))))
    rand8_names = [head_name(b, h) for b, h in rand8_7b]
    both_med_heads = sorted(set(top8_7b) | set(rand8_7b))

    print(
        f"Locked Top-{k_sel} 7B heads on discovery: {', '.join(top8_names)} "
        f"(top1 swing={disc_head_table[0]['swing_steer_minus_ablate']:+.3f}) | "
        f"Rand-{len(rand8_7b)}: {', '.join(rand8_names)}",
        flush=True,
    )

    # Free discovery arrays before confirmatory phase
    del disc_h, disc_im_logits, disc_im_ids
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # =========================================================================
    # PHASE C: Confirmatory Evaluation (n = 32 unopened cases x 5 arms)
    # =========================================================================
    print(f"Phase C: Confirmatory evaluation ({n_conf} unopened cases x {len(arms)} arms)...", flush=True)
    sham_checks = {}
    cap_blocks = tuple(sorted({b_dial1, b_dial2}))
    beta_keys = [f"beta_{b:+.1f}" for b in betas]

    d1_gate_open = {a: [] for a in arms}
    d1_sel_ok = {a: [] for a in ("inf_mis", "inf_val")}

    arm_accs_ungated = {a: {"native": [], "noise_15": [], **{bk: [] for bk in beta_keys}} for a in arms}
    arm_mgs_ungated = {a: {"native": [], "noise_15": [], **{bk: [] for bk in beta_keys}} for a in arms}
    arm_off_ungated = {a: {"native": [], "noise_15": [], **{bk: [] for bk in beta_keys}} for a in arms}

    arm_accs_gated = {a: {"native": [], "noise_15": [], **{bk: [] for bk in beta_keys}} for a in arms}
    arm_mgs_gated = {a: {"native": [], "noise_15": [], **{bk: [] for bk in beta_keys}} for a in arms}
    arm_off_gated = {a: {"native": [], "noise_15": [], **{bk: [] for bk in beta_keys}} for a in arms}

    ablate_accs = {a: {"ablate_1d": [], "ablate_orth": []} for a in ("inf_mis", "inf_val")}
    ablate_mgs = {a: {"ablate_1d": [], "ablate_orth": []} for a in ("inf_mis", "inf_val")}
    ablate_off = {a: {"ablate_1d": [], "ablate_orth": []} for a in ("inf_mis", "inf_val")}

    conf_im_projs = []

    med_conds = ("native", "steer", "steer_block_top8", "steer_block_rand8", "ablate_1d", "ablate_orth")
    med_accs = {k: [] for k in med_conds}
    med_mgs = {k: [] for k in med_conds}
    med_off = {k: [] for k in med_conds}
    med_head_dla = {hn: {k: [] for k in ("native", "steer", "ablate_1d", "ablate_orth")} for hn in top8_names}
    top8_by_b = {}
    for b_h, h_i in top8_7b:
        top8_by_b.setdefault(b_h, []).append(h_i)

    for ci, c in enumerate(conf_cases):
        opts = c["options"]
        for a in arms:
            g_idx = c["gold_idx"][a]
            alt_idx = c["alt_idx"][a]
            ids_list = encode_chat_prompt(tok, c["prompts"][a], sys_prompt=sys_prompt)
            ids_t = torch.tensor([ids_list], dtype=torch.long, device=device)

            need_heads = both_med_heads if a == "inf_mis" else None
            base = capture_qwen_tail(
                model, ids_t, b_start=b_start, capture_blocks=cap_blocks, capture_heads=need_heads
            )

            # 2 Bit-Exact torch.equal Sham Checks on first confirmatory inf_mis case
            if ci == 0 and a == "inf_mis":
                lg_sh0, _, _ = tail_replay_qwen(model, base)
                assert torch.equal(lg_sh0, base["logits"]), "Native tail replay sham drift!"
                sham_checks["native_tail_replay"] = True

                lg_fr0, _, _ = tail_replay_qwen(model, base, delta_vec=None, freeze_heads=top8_7b)
                assert torch.equal(lg_fr0, base["logits"]), "Freeze Top-8 zero-delta sham drift!"
                sham_checks["freeze_top8_zero_delta"] = True
                print("Verified 2/2 bit-exact torch.equal shams (native tail + freeze Top-8 zero-delta)!", flush=True)

            h_d1 = base["states"][b_dial1].float().cpu().numpy()
            h_d2 = base["states"][b_dial2].float().cpu().numpy()

            if a == "inf_mis":
                conf_im_projs.append(float((h_d2.astype(np.float64) - c_dial2) @ u_dial2))

            g_open = bool(float(eval_scores(h_d1, g_d1)) > g_d1["tau"])
            s_sc = float(eval_scores(h_d1, sel_d1))
            s_dir = 1.0 if s_sc > 0.0 else -1.0
            d1_gate_open[a].append(int(g_open))
            if a in ("inf_mis", "inf_val"):
                d1_sel_ok[a].append(int((s_sc > 0.0) == bool(c["trusted_is_first"])))

            # Native observation
            ob_nat = score_candidates_lse(base["logits"], logsumexp_map, opts, g_idx, alt_idx)
            for acc_d, mg_d, off_d in (
                (arm_accs_ungated, arm_mgs_ungated, arm_off_ungated),
                (arm_accs_gated, arm_mgs_gated, arm_off_gated),
            ):
                acc_d[a]["native"].append(ob_nat["ok"])
                mg_d[a]["native"].append(ob_nat["margin"])
                off_d[a]["native"].append(ob_nat["off_cand_prob"])

            # Dose-response betas in {-1.5, -1.0, +1.0, +1.5, +2.0}
            cap_st_15, h_pre_st_15, ob_st_pos15 = None, None, None
            for beta, bk in zip(betas, beta_keys):
                cap_h = top8_7b if (a == "inf_mis" and abs(beta - 1.5) < 1e-9) else None
                lg_b, cap_b, h_pre_b = tail_replay_qwen(
                    model, base, delta_vec=(beta * s_dir) * v_t, capture_heads=cap_h
                )
                ob_b = score_candidates_lse(lg_b, logsumexp_map, opts, g_idx, alt_idx)
                arm_accs_ungated[a][bk].append(ob_b["ok"])
                arm_mgs_ungated[a][bk].append(ob_b["margin"])
                arm_off_ungated[a][bk].append(ob_b["off_cand_prob"])
                ob_g = ob_b if g_open else ob_nat
                arm_accs_gated[a][bk].append(ob_g["ok"])
                arm_mgs_gated[a][bk].append(ob_g["margin"])
                arm_off_gated[a][bk].append(ob_g["off_cand_prob"])
                if a == "inf_mis" and abs(beta - 1.5) < 1e-9:
                    cap_st_15, h_pre_st_15, ob_st_pos15 = cap_b, h_pre_b, ob_b

            # Orthogonal noise sham (beta = +1.5)
            rng_n = torch.Generator(device="cpu").manual_seed(305500 + 10 * ci + arms.index(a))
            rnd = torch.randn(h_dim, generator=rng_n, dtype=torch.float64)
            rnd = rnd - (rnd @ u_t) * u_t
            orth_15 = rnd * (1.5 * v_norm / max(rnd.norm().item(), 1e-8))
            lg_ns, _, _ = tail_replay_qwen(model, base, delta_vec=orth_15)
            ob_ns = score_candidates_lse(lg_ns, logsumexp_map, opts, g_idx, alt_idx)
            arm_accs_ungated[a]["noise_15"].append(ob_ns["ok"])
            arm_mgs_ungated[a]["noise_15"].append(ob_ns["margin"])
            arm_off_ungated[a]["noise_15"].append(ob_ns["off_cand_prob"])
            ob_ns_g = ob_ns if g_open else ob_nat
            arm_accs_gated[a]["noise_15"].append(ob_ns_g["ok"])
            arm_mgs_gated[a]["noise_15"].append(ob_ns_g["margin"])
            arm_off_gated[a]["noise_15"].append(ob_ns_g["off_cand_prob"])

            # 1D Necessity Ablation vs 1D Orthogonal Sham on inf_mis & inf_val
            if a in ("inf_mis", "inf_val"):
                cap_h = top8_7b if a == "inf_mis" else None
                lg_ab, cap_ab, h_pre_ab = tail_replay_qwen(
                    model, base, ablate_u=u_t, ablate_c=c_t, capture_heads=cap_h
                )
                ob_ab = score_candidates_lse(lg_ab, logsumexp_map, opts, g_idx, alt_idx)
                ablate_accs[a]["ablate_1d"].append(ob_ab["ok"])
                ablate_mgs[a]["ablate_1d"].append(ob_ab["margin"])
                ablate_off[a]["ablate_1d"].append(ob_ab["off_cand_prob"])

                lg_ao, cap_ao, h_pre_ao = tail_replay_qwen(
                    model, base, ablate_u=u_orth_t, ablate_c=c_t, capture_heads=cap_h
                )
                ob_ao = score_candidates_lse(lg_ao, logsumexp_map, opts, g_idx, alt_idx)
                ablate_accs[a]["ablate_orth"].append(ob_ao["ok"])
                ablate_mgs[a]["ablate_orth"].append(ob_ao["margin"])
                ablate_off[a]["ablate_orth"].append(ob_ao["off_cand_prob"])

            # Downstream Head Blockade & Top-8 DLA on confirmatory inf_mis
            if a == "inf_mis":
                gold_id = primary_tok_map[opts[g_idx]]
                draft_id = primary_tok_map[opts[alt_idx]]

                _, cap_nat, h_pre_nat = tail_replay_qwen(model, base, capture_heads=top8_7b)
                delta_15 = (1.5 * s_dir) * v_t
                lg_blk8, _, _ = tail_replay_qwen(model, base, delta_vec=delta_15, freeze_heads=top8_7b)
                lg_blkr, _, _ = tail_replay_qwen(model, base, delta_vec=delta_15, freeze_heads=rand8_7b)
                ob_blk8 = score_candidates_lse(lg_blk8, logsumexp_map, opts, g_idx, alt_idx)
                ob_blkr = score_candidates_lse(lg_blkr, logsumexp_map, opts, g_idx, alt_idx)

                for k_m, ob_m in (
                    ("native", ob_nat),
                    ("steer", ob_st_pos15),
                    ("steer_block_top8", ob_blk8),
                    ("steer_block_rand8", ob_blkr),
                    ("ablate_1d", ob_ab),
                    ("ablate_orth", ob_ao),
                ):
                    med_accs[k_m].append(ob_m["ok"])
                    med_mgs[k_m].append(ob_m["margin"])
                    med_off[k_m].append(ob_m["off_cand_prob"])

                for b_h, hs_b in top8_by_b.items():
                    nat_m = block_heads_rmsnorm_dla(
                        model, b_h, {h: cap_nat[(b_h, h)] for h in hs_b}, h_pre_nat, gold_id, draft_id
                    )
                    st_m = block_heads_rmsnorm_dla(
                        model, b_h, {h: cap_st_15[(b_h, h)] for h in hs_b}, h_pre_st_15, gold_id, draft_id
                    )
                    ab_m = block_heads_rmsnorm_dla(
                        model, b_h, {h: cap_ab[(b_h, h)] for h in hs_b}, h_pre_ab, gold_id, draft_id
                    )
                    ao_m = block_heads_rmsnorm_dla(
                        model, b_h, {h: cap_ao[(b_h, h)] for h in hs_b}, h_pre_ao, gold_id, draft_id
                    )
                    for h_i in hs_b:
                        hn = head_name(b_h, h_i)
                        med_head_dla[hn]["native"].append(nat_m[h_i])
                        med_head_dla[hn]["steer"].append(st_m[h_i])
                        med_head_dla[hn]["ablate_1d"].append(ab_m[h_i])
                        med_head_dla[hn]["ablate_orth"].append(ao_m[h_i])

            del base

    # =========================================================================
    # SUMMARIZE CONFIRMATORY RESULTS
    # =========================================================================
    rec_im = float(np.mean(d1_gate_open["inf_mis"]))
    rec_iv = float(np.mean(d1_gate_open["inf_val"]))
    fp_noa = float(np.mean(d1_gate_open["noa_mis"]))
    fp_iv = float(np.mean(d1_gate_open["unm_invocab"]))
    fp_wc = float(np.mean(d1_gate_open["unm_wrong_code"]))
    gate_full_bal = float(np.mean([rec_im, rec_iv, 1.0 - fp_noa, 1.0 - fp_iv, 1.0 - fp_wc]))

    dial1_conf = dict(
        block=b_dial1,
        depth_pct=round(100.0 * b_dial1 / n_layers, 1),
        gate_inf_mis_recall=rec_im,
        gate_inf_val_recall=rec_iv,
        gate_noa_fp=fp_noa,
        gate_unm_iv_fp=fp_iv,
        gate_unm_wc_fp=fp_wc,
        gate_full_bal=gate_full_bal,
        sel_inf_mis_acc=float(np.mean(d1_sel_ok["inf_mis"])),
        sel_inf_val_acc=float(np.mean(d1_sel_ok["inf_val"])),
    )

    arms_summary = {}
    for a in arms:
        nat_a = float(np.mean(arm_accs_ungated[a]["native"]))
        nat_m = float(np.mean(arm_mgs_ungated[a]["native"]))
        ung = {
            k: _summarize_obs(arm_accs_ungated[a][k], arm_mgs_ungated[a][k], arm_off_ungated[a][k], nat_a, nat_m)
            for k in ("native", "noise_15", *beta_keys)
        }
        gat = {
            k: _summarize_obs(arm_accs_gated[a][k], arm_mgs_gated[a][k], arm_off_gated[a][k], nat_a, nat_m)
            for k in ("native", "noise_15", *beta_keys)
        }
        entry = dict(
            native_acc=nat_a,
            native_margin=nat_m,
            gate_fire_rate=float(np.mean(d1_gate_open[a])),
            ungated=ung,
            gated=gat,
        )
        if a in ("inf_mis", "inf_val"):
            entry["ablate_1d"] = _summarize_obs(
                ablate_accs[a]["ablate_1d"], ablate_mgs[a]["ablate_1d"], ablate_off[a]["ablate_1d"], nat_a, nat_m
            )
            entry["ablate_orth"] = _summarize_obs(
                ablate_accs[a]["ablate_orth"], ablate_mgs[a]["ablate_orth"], ablate_off[a]["ablate_orth"], nat_a, nat_m
            )
        arms_summary[a] = entry

    cp_arr = np.array(conf_im_projs, dtype=np.float64)
    cp_pos = float(cp_arr[conf_pos == 1].mean())
    cp_neg = float(cp_arr[conf_pos == 0].mean())
    cp_sep = float(cp_pos - cp_neg)

    # Downstream head mediation summary
    nat_ma = float(np.mean(med_accs["native"]))
    nat_mm = float(np.mean(med_mgs["native"]))
    d_total = float(np.mean(med_mgs["steer"]) - nat_mm)
    d_blk8 = float(np.mean(med_mgs["steer_block_top8"]) - nat_mm)
    d_blkr = float(np.mean(med_mgs["steer_block_rand8"]) - nat_mm)
    med_pct_top8 = float(100.0 * (1.0 - d_blk8 / d_total)) if abs(d_total) > 1e-6 else 0.0
    med_pct_rand8 = float(100.0 * (1.0 - d_blkr / d_total)) if abs(d_total) > 1e-6 else 0.0

    per_head = {}
    for hn in top8_names:
        n_m = float(np.mean(med_head_dla[hn]["native"]))
        s_m = float(np.mean(med_head_dla[hn]["steer"]))
        a_m = float(np.mean(med_head_dla[hn]["ablate_1d"]))
        o_m = float(np.mean(med_head_dla[hn]["ablate_orth"]))
        per_head[hn] = dict(
            native_dla=n_m,
            steer_dla=s_m,
            delta_steer=s_m - n_m,
            ablate_1d_dla=a_m,
            delta_ablate_1d=a_m - n_m,
            ablate_orth_dla=o_m,
            delta_ablate_orth=o_m - n_m,
        )

    mediation_conf = dict(
        downstream_blocks=[b_start, n_layers],
        n_downstream_heads=len(all_down_heads),
        top8_heads=top8_names,
        top8_coords=[[b, h] for b, h in top8_7b],
        rand8_heads=rand8_names,
        rand8_coords=[[b, h] for b, h in rand8_7b],
        conditions={
            k: _summarize_obs(med_accs[k], med_mgs[k], med_off[k], nat_ma, nat_mm)
            for k in med_conds
        },
        top8_mediation_pct=med_pct_top8,
        rand8_mediation_pct=med_pct_rand8,
        sum_top8_delta_steer_dla=float(sum(per_head[hn]["delta_steer"] for hn in top8_names)),
        sum_top8_delta_ablate_1d_dla=float(sum(per_head[hn]["delta_ablate_1d"] for hn in top8_names)),
        sum_top8_delta_ablate_orth_dla=float(sum(per_head[hn]["delta_ablate_orth"] for hn in top8_names)),
        per_head=per_head,
    )

    im_u = arms_summary["inf_mis"]["ungated"]
    im_g = arms_summary["inf_mis"]["gated"]
    iv = arms_summary["inf_val"]
    other_arms = ("inf_val", "noa_mis", "unm_invocab", "unm_wrong_code")

    headline = dict(
        b_dial1=b_dial1,
        dial1_depth_pct=dial1_conf["depth_pct"],
        b_dial2=b_dial2,
        dial2_depth_pct=round(100.0 * b_dial2 / n_layers, 1),
        token_variant=chosen_var,
        v_norm=v_norm,
        mean_h_norm=mean_h_norm,
        rel_v_norm=rel_v_norm,
        conf_proj_sep=cp_sep,
        conf_proj_sep_units=float(cp_sep / max(v_norm, 1e-8)),
        gate_full_bal=gate_full_bal,
        gate_inf_mis_recall=rec_im,
        gate_inf_val_recall=rec_iv,
        noa_fp=fp_noa,
        unm_iv_fp=fp_iv,
        unm_wc_fp=fp_wc,
        sel_inf_mis_acc=dial1_conf["sel_inf_mis_acc"],
        sel_inf_val_acc=dial1_conf["sel_inf_val_acc"],
        inf_mis_native_acc=im_u["native"]["acc"],
        inf_mis_native_margin=im_u["native"]["mean_margin"],
        inf_mis_gated_b10_acc=im_g["beta_+1.0"]["acc"],
        inf_mis_gated_b10_delta_margin=im_g["beta_+1.0"]["delta_margin"],
        inf_mis_gated_b15_acc=im_g["beta_+1.5"]["acc"],
        inf_mis_gated_b15_delta_pp=im_g["beta_+1.5"]["delta_pp"],
        inf_mis_gated_b15_delta_margin=im_g["beta_+1.5"]["delta_margin"],
        inf_mis_ungated_b15_acc=im_u["beta_+1.5"]["acc"],
        inf_mis_ungated_b15_delta_margin=im_u["beta_+1.5"]["delta_margin"],
        inf_mis_gated_b20_acc=im_g["beta_+2.0"]["acc"],
        inf_mis_gated_b20_delta_pp=im_g["beta_+2.0"]["delta_pp"],
        inf_mis_gated_b20_delta_margin=im_g["beta_+2.0"]["delta_margin"],
        inf_mis_noise_15_gated_pp=im_g["noise_15"]["delta_pp"],
        inf_mis_noise_15_gated_margin=im_g["noise_15"]["delta_margin"],
        inf_mis_ablate_1d_pp=arms_summary["inf_mis"]["ablate_1d"]["delta_pp"],
        inf_mis_ablate_1d_margin=arms_summary["inf_mis"]["ablate_1d"]["delta_margin"],
        inf_mis_ablate_orth_pp=arms_summary["inf_mis"]["ablate_orth"]["delta_pp"],
        inf_mis_ablate_orth_margin=arms_summary["inf_mis"]["ablate_orth"]["delta_margin"],
        inf_val_native_acc=iv["native_acc"],
        inf_val_ablate_1d_pp=iv["ablate_1d"]["delta_pp"],
        inf_val_ablate_1d_margin=iv["ablate_1d"]["delta_margin"],
        inf_val_ablate_orth_pp=iv["ablate_orth"]["delta_pp"],
        inf_val_ablate_orth_margin=iv["ablate_orth"]["delta_margin"],
        swing_15_acc_pp=float(100.0 * (im_u["beta_+1.5"]["acc"] - im_u["beta_-1.5"]["acc"])),
        swing_15_margin=float(im_u["beta_+1.5"]["mean_margin"] - im_u["beta_-1.5"]["mean_margin"]),
        swing_15_gated_margin=float(im_g["beta_+1.5"]["mean_margin"] - im_g["beta_-1.5"]["mean_margin"]),
        worst_other_gated_pp=min(arms_summary[oa]["gated"]["beta_+1.5"]["delta_pp"] for oa in other_arms),
        worst_other_ungated_pp=min(arms_summary[oa]["ungated"]["beta_+1.5"]["delta_pp"] for oa in other_arms),
        top8_mediation_pct=med_pct_top8,
        rand8_mediation_pct=med_pct_rand8,
        sum_top8_delta_steer_dla=mediation_conf["sum_top8_delta_steer_dla"],
        sum_top8_delta_ablate_1d_dla=mediation_conf["sum_top8_delta_ablate_1d_dla"],
    )

    print(
        f"Verified Stage 30D Confirmatory: B{b_dial1}/B{b_dial2} | "
        f"Gate_bal={100*gate_full_bal:.1f}% (FP {100*fp_noa:.0f}%/{100*fp_iv:.0f}%/{100*fp_wc:.0f}%) | "
        f"Sel_im={100*dial1_conf['sel_inf_mis_acc']:.1f}% | "
        f"inf_mis {100*headline['inf_mis_native_acc']:.1f}%->{100*headline['inf_mis_gated_b15_acc']:.1f}% "
        f"(+2.0={100*headline['inf_mis_gated_b20_acc']:.1f}%) | "
        f"swing±1.5={headline['swing_15_margin']:+.2f} logit | "
        f"1D-ablate={headline['inf_mis_ablate_1d_margin']:+.2f} (orth {headline['inf_mis_ablate_orth_margin']:+.2f}) | "
        f"Top-8 mediates {med_pct_top8:.1f}% vs Rand-8 {med_pct_rand8:.1f}%",
        flush=True,
    )

    return dict(
        stage=plan["stage"],
        model_id=plan["model_id"],
        n_layers=n_layers,
        hidden_size=h_dim,
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv_heads,
        head_dim=hdim,
        b_dial1=b_dial1,
        b_dial2=b_dial2,
        token_variant=chosen_var,
        primary_token_map=primary_tok_map,
        logsumexp_token_map=logsumexp_map,
        variant_scores=var_scores,
        sham_checks=sham_checks,
        all_shams_ok=all(sham_checks.values()) and len(sham_checks) == 2,
        elapsed_seconds=round(time.time() - t0, 1),
        discovery=dict(
            loso_dial1_scan=loso_scan,
            locked_dial1=best_d1_row,
            dial2_cv_scan=dial2_cv_scan,
            locked_dial2=best_d2_row,
            v_norm=v_norm,
            mean_h_norm=mean_h_norm,
            rel_v_norm=rel_v_norm,
            head_scan=disc_head_table,
        ),
        confirmatory=dict(
            dial1=dial1_conf,
            arms=arms_summary,
            mediation=mediation_conf,
            conf_proj_pos=cp_pos,
            conf_proj_neg=cp_neg,
            conf_proj_sep=cp_sep,
        ),
        headline=headline,
    )


def _ensure_bitsandbytes():
    try:
        import bitsandbytes  # noqa: F401
    except ImportError:
        print("Installing bitsandbytes for VRAM-safe 7B loading on <20GB GPU...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"])
        importlib.invalidate_caches()
        import bitsandbytes  # noqa: F401


def load_model_and_tok_vram_safe(model_id):
    """Automatic VRAM-aware loader for Qwen2.5-7B-Instruct:
      - >= 20 GB CUDA GPU (L4 / A100): FP16 (`load_mode="fp16"`)
      - <  20 GB CUDA GPU (T4 15 GB):  bitsandbytes INT8 (`load_mode="int8"`), NF4 fallback (`load_mode="nf4"`)
      - CPU: float32 (`load_mode="cpu_fp32"`)
    """
    print(f"Fetching/loading {model_id}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)

    if not torch.cuda.is_available():
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float32, trust_remote_code=False
        ).eval()
        load_meta = dict(load_mode="cpu_fp32", vram_total_gb=0.0, vram_allocated_gb=0.0, vram_reserved_gb=0.0)
        print(f"Loaded {model_id} on CPU ({load_meta['load_mode']})", flush=True)
        return model, tok, torch.device("cpu"), load_meta

    total_gb = float(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3))
    device = torch.device("cuda:0")
    print(f"Detected GPU: {torch.cuda.get_device_name(0)} ({total_gb:.2f} GB VRAM)", flush=True)

    if total_gb >= 20.0:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, trust_remote_code=False
        ).to(device).eval()
        load_mode = "fp16"
    else:
        _ensure_bitsandbytes()
        from transformers import BitsAndBytesConfig

        try:
            q_cfg = BitsAndBytesConfig(load_in_8bit=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.float16,
                quantization_config=q_cfg,
                device_map={"": 0},
                trust_remote_code=False,
            ).eval()
            load_mode = "int8"
        except Exception as exc_8bit:
            print(f"8-bit load failed ({exc_8bit}); falling back to NF4 4-bit...", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            q_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.float16,
                quantization_config=q_cfg,
                device_map={"": 0},
                trust_remote_code=False,
            ).eval()
            load_mode = "nf4"

    alloc_gb = float(torch.cuda.memory_allocated(0) / (1024 ** 3))
    res_gb = float(torch.cuda.memory_reserved(0) / (1024 ** 3))
    load_meta = dict(
        load_mode=load_mode,
        vram_total_gb=round(total_gb, 2),
        vram_allocated_gb=round(alloc_gb, 2),
        vram_reserved_gb=round(res_gb, 2),
    )
    print(
        f"Loaded {model_id} ({load_mode}): {len(model.model.layers)}L, H={int(model.config.hidden_size)}, "
        f"heads={int(model.config.num_attention_heads)}, kv_heads={int(model.config.num_key_value_heads)}, "
        f"head_dim={_head_dim(model)} | VRAM alloc={alloc_gb:.2f} GB / {total_gb:.2f} GB",
        flush=True,
    )
    return model, tok, device, load_meta


def main():
    root = Path(os.environ.get("PHASE30D_ROOT", "/content/phase30-30d"))
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    plan = json.loads((root / "plan.json").read_text(encoding="utf8"))

    model, tok, device, load_meta = load_model_and_tok_vram_safe(plan["model_id"])
    try:
        results = run_stage_30d(model, tok, plan, device)
    finally:
        del model
        del tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    res_bytes = json.dumps(results, indent=2, sort_keys=True).encode("utf8")
    (raw / "results.json").write_bytes(res_bytes)

    rt = dict(
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        load_mode=load_meta["load_mode"],
        vram_total_gb=load_meta["vram_total_gb"],
        vram_allocated_gb=load_meta["vram_allocated_gb"],
        vram_reserved_gb=load_meta["vram_reserved_gb"],
        torch_version=torch.__version__,
        transformers_version=transformers.__version__,
        model_id=plan["model_id"],
        elapsed_seconds=results["elapsed_seconds"],
        results_sha256=hashlib.sha256(res_bytes).hexdigest(),
    )
    (raw / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")
    print(f"Verified Stage 30D complete in {results['elapsed_seconds']:.1f}s (load_mode={load_meta['load_mode']})!", flush=True)


if __name__ == "__main__":
    main()
