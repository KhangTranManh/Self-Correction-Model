"""Stage 30B GPU runner: Dissecting ChatML amplification on Qwen/Qwen2.5-3B-Instruct
and B29..B36 downstream head mediation.

Part 1: 4-Condition ChatML Component Ablation (C0_raw -> C1_raw_plus_marker -> C2_chat_no_sys -> C3_chat_full)
  - Locks Dial 1 (Gate_full + Selector at B22, plus B23 check) and Dial 2 (v_B28, c_B28 at B28)
    strictly on the 32 discovery cases per condition.
  - Computes 4x4 cross-condition vector geometry (`geom-meta.json`).
  - Evaluates 32 unopened confirmatory cases across all 5 arms using fast 1-token KV-cached tail
    replay from B29..B36 (only 8 layers): native, gated/ungated beta in {-1.5, +1.5, +2.0},
    orthogonal noise sham (beta=1.5), 1D necessity ablation vs 1D orthogonal sham.

Part 2: Downstream Head Mediation (B29..B36, 8 x 16 = 128 heads) & 2x2 Cross-Vector Transfer
  - Discovery head scan strictly on 32 discovery `inf_mis` cases of `C3_chat_full`: exact first-order
    Qwen2RMSNorm DLA (NO mean centering) under native, +1.5*v_B28 steer, and 1D ablation -> locks
    Top-8 downstream heads (`top8_qwen`) and 8 disjoint random control heads (`rand8_qwen`).
  - Confirmatory blockade & Top-8 DLA on `C3_chat_full` AND `C0_raw` (`n=32` `inf_mis`):
    native, steer (+1.5), steer_block_top8, steer_block_rand8, ablate_1d, ablate_orth.
  - 2x2 Cross-Condition Vector Transfer on confirmatory `inf_mis`:
    v_B28[C0] inside C3_chat_full AND v_B28[C3] inside C0_raw (both raw scale and norm-matched).
"""
from contextlib import ExitStack
import gc
import hashlib
import json
import os
from pathlib import Path
from random import Random
import time
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ARMS = ("inf_mis", "inf_val", "noa_mis", "unm_invocab", "unm_wrong_code")
CONDITIONS = ("C0_raw", "C1_raw_plus_marker", "C2_chat_no_sys", "C3_chat_full")
DEFAULT_SYS_PROMPT = "You follow the audit rule exactly and answer with a single color word."


def format_condition_prompt(raw_prompt, cond_name, sys_prompt=DEFAULT_SYS_PROMPT):
    """Strictly nested 4-condition ChatML component ablation formatter."""
    if cond_name == "C0_raw":
        return raw_prompt
    if cond_name == "C1_raw_plus_marker":
        return f"{raw_prompt}\n<|im_end|>\n<|im_start|>assistant\n"
    if cond_name == "C2_chat_no_sys":
        return f"<|im_start|>user\n{raw_prompt}\n<|im_end|>\n<|im_start|>assistant\n"
    if cond_name == "C3_chat_full":
        return (
            f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{raw_prompt}\n<|im_end|>\n<|im_start|>assistant\n"
        )
    raise ValueError(f"Unsupported condition: {cond_name}")


def encode_condition_prompt(tok, raw_prompt, cond_name, sys_prompt=DEFAULT_SYS_PROMPT):
    text = format_condition_prompt(raw_prompt, cond_name, sys_prompt=sys_prompt)
    add_spec = cond_name == "C0_raw"
    return tok.encode(text, add_special_tokens=add_spec)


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
    """Resolve all valid single-token surface-form mappings (leading_space, bare, title) for pool."""
    base = tok.encode(tail, add_special_tokens=False)
    variants = {}

    # 1. leading_space (after_colon fallback to " " + w)
    sp_map = {}
    sp_ok = True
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
        variants["leading_space"] = sp_map

    # 2. bare lowercase (e.g. "red")
    bare_map = {}
    bare_ok = True
    for w in pool:
        no = tok.encode(w, add_special_tokens=False)
        if len(no) == 1:
            bare_map[w] = int(no[0])
        else:
            bare_ok = False
            break
    if bare_ok and len(set(bare_map.values())) == len(pool):
        variants["bare"] = bare_map

    # 3. Title Case (e.g. "Red")
    title_map = {}
    title_ok = True
    for w in pool:
        ti = tok.encode(w.capitalize(), add_special_tokens=False)
        if len(ti) == 1:
            title_map[w] = int(ti[0])
        else:
            title_ok = False
            break
    if title_ok and len(set(title_map.values())) == len(pool):
        variants["title"] = title_map

    assert variants, f"No single-token surface form available for pool={pool}"
    return variants


def select_token_variant_on_discovery(cond_name, disc_logits_im, disc_cases, variants):
    """Lock candidate color token surface form strictly on discovery inf_mis logits."""
    variant_scores = {}
    for vname, tmap in variants.items():
        mx_vals = []
        for lg, c in zip(disc_logits_im, disc_cases):
            cands = [tmap[w] for w in c["options"]]
            mx_vals.append(max(float(lg[cid].item()) for cid in cands))
        variant_scores[vname] = float(np.mean(mx_vals))

    if cond_name == "C0_raw" and "leading_space" in variants:
        chosen = "leading_space"
    else:
        chosen = max(variant_scores.keys(), key=lambda k: variant_scores[k])
    return chosen, variants[chosen], variant_scores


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


def score_candidates(logits, cand_ids, gold_idx, alt_idx=None):
    vals = [float(logits[cid].item()) for cid in cand_ids]
    mx = max(vals)
    top = vals.index(mx)
    tie = sum(v == mx for v in vals) > 1
    ok = int((not tie) and (top == gold_idx))
    margin = float(vals[gold_idx] - vals[alt_idx]) if alt_idx is not None else None
    return dict(logits=vals, top_candidate=top, tie=tie, ok=ok, margin=margin)


def _cos(a, b):
    return float((a @ b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-8))


def _head_dim(model):
    return int(getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads))


def head_name(b, h):
    return f"B{b}H{h}"


@torch.inference_mode()
def capture_disc_states(model, ids_tensor, capture_blocks):
    """Fast discovery forward pass (use_cache=False) capturing final-token residuals at specific blocks."""
    layers = model.model.layers
    states = {}

    def save_out(b):
        def hook(_m, _args, out):
            h = out[0] if isinstance(out, tuple) else out
            states[b] = h[0, -1].detach().float().cpu().numpy()
        return hook

    with ExitStack() as stack:
        for b in sorted(set(capture_blocks)):
            stack.callback(layers[b - 1].register_forward_hook(save_out(b)).remove)
        out = model(ids_tensor, use_cache=False)
        logits = out.logits[0, -1].detach().float().cpu()
    return logits, states


@torch.inference_mode()
def capture_qwen_tail(model, ids_tensor, b_start, capture_blocks=(), capture_heads=None):
    """Capture 1-token KV-cached Qwen2 tail from b_start..L (transformers 5.x compatible).

    Captures:
      - `logits`: final-token float32 logits on device
      - `states`: dict[b -> final-token tensor on device] for `capture_blocks`
      - `head_vecs`: dict[(b, h) -> pre-o_proj final-token slice] for `capture_heads`
      - `past_kv`, `prefix_len`, `b_start`, `layer_in`, `layer_args`, `layer_kwargs` (with position_embeddings!)
    """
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
        b_start=b_start,
        layer_in=layer_in,
        layer_args=layer_args,
        layer_kwargs=layer_kwargs,
    )


@torch.inference_mode()
def tail_replay_qwen(model, base, delta_vec=None, ablate_u=None, ablate_c=None,
                     freeze_heads=None, capture_heads=None):
    """Exact 1-token KV-cached tail replay from base['b_start']..L on Qwen2ForCausalLM.

    Supports:
      - Additive steering at input of b_start (i.e. output of b_start - 1 = B28)
      - Centered 1D projection ablation at input of b_start
      - Freezing selected downstream heads `(b, h)` in `b_start..L` to `base['head_vecs']`
      - Capturing post-intervention pre-o_proj slices for `capture_heads`
      - Returns `(logits, cap_out, h_pre_norm)`
    """
    layers = model.model.layers
    n_layers = len(layers)
    b_start = int(base["b_start"])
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


def head_rmsnorm_dla(model, b, h, head_vec, h_pre_norm, gold_id, draft_id):
    """Exact first-order Qwen2RMSNorm Direct Logit Attribution (NO mean centering)."""
    hdim = _head_dim(model)
    sl = slice(int(h) * hdim, (int(h) + 1) * hdim)
    o_proj = model.model.layers[int(b) - 1].self_attn.o_proj
    w_o = o_proj.weight[:, sl].detach().float()
    contrib = w_o @ head_vec.to(w_o.device).float()

    norm = model.model.norm
    eps = float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6)))
    h_pn = h_pre_norm.to(w_o.device).float()
    rms = torch.sqrt(h_pn.pow(2).mean() + eps)
    normed = (contrib / rms) * norm.weight.detach().to(w_o.device).float()

    w_u = model.lm_head.weight.detach().to(w_o.device).float()
    diff_u = w_u[int(gold_id)] - w_u[int(draft_id)]
    return float((normed @ diff_u).item())


def _summarize_binary_and_margin(accs, margins, nat_acc, nat_margin):
    a_arr = np.array(accs, dtype=np.float64)
    m_arr = np.array(margins, dtype=np.float64)
    return dict(
        acc=float(a_arr.mean()),
        delta_pp=float(100.0 * (a_arr.mean() - nat_acc)),
        mean_margin=float(m_arr.mean()),
        delta_margin=float(m_arr.mean() - nat_margin),
        n=int(len(a_arr)),
    )


def run_stage_30b(model, tok, plan, device, b_dial1=None, b_dial1_alt=None, b_dial2=None,
                  top_k=8, verify_chatml_special=True):
    """Execute full Stage 30B (Part 1 + Part 2) on `model` and return `(results, geom_meta)`."""
    t0 = time.time()
    n_layers = len(model.model.layers)
    h_dim = int(model.config.hidden_size)
    n_heads = int(model.config.num_attention_heads)
    hdim = _head_dim(model)

    b_d1 = int(b_dial1 if b_dial1 is not None else plan["b_dial1"])
    b_d1_alt = int(b_dial1_alt if b_dial1_alt is not None else plan["b_dial1_alt"])
    b_d2 = int(b_dial2 if b_dial2 is not None else plan["b_dial2"])
    b_start = b_d2 + 1
    assert 1 <= b_d1 <= n_layers and 1 <= b_d1_alt <= n_layers and 1 <= b_d2 < n_layers, (
        f"Invalid blocks for {n_layers}L model: b_d1={b_d1}, b_d1_alt={b_d1_alt}, b_d2={b_d2}"
    )

    if verify_chatml_special:
        im_s = tok.encode("<|im_start|>", add_special_tokens=False)
        im_e = tok.encode("<|im_end|>", add_special_tokens=False)
        assert len(im_s) == 1 and len(im_e) == 1, f"ChatML special tokens not single-token: start={im_s}, end={im_e}"

    conditions = list(plan["conditions"])
    arms = list(plan["arms"])
    betas = [float(b) for b in plan["betas"]]
    sys_prompt = plan["sys_prompt"]
    pool = list(plan["pool"])

    cases = plan["cases"]
    n_disc = int(plan["discovery_cases"])
    disc_cases = cases[:n_disc]
    conf_cases = cases[n_disc:]
    n_conf = len(conf_cases)
    disc_pos = np.array([c["trusted_is_first"] for c in disc_cases])
    conf_pos = np.array([c["trusted_is_first"] for c in conf_cases])

    tok_variants = resolve_color_token_variants(tok, pool)
    cap_blocks = tuple(sorted({b_d1, b_d1_alt, b_d2}))

    # =========================================================================
    # PHASE A: Discovery pass across all 4 conditions -> lock B22, B23, B28
    # =========================================================================
    print(f"Phase A: Discovery pass across {len(conditions)} conditions ({n_disc} cases x {len(arms)} arms)...", flush=True)
    locked = {}
    disc_meta = {}
    for cond in conditions:
        disc_h = {b: {a: [] for a in arms} for b in cap_blocks}
        disc_im_logits = []
        for c in disc_cases:
            for a in arms:
                ids_list = encode_condition_prompt(tok, c["prompts"][a], cond, sys_prompt=sys_prompt)
                ids_t = torch.tensor([ids_list], dtype=torch.long, device=device)
                lg_cpu, sts = capture_disc_states(model, ids_t, cap_blocks)
                for b in cap_blocks:
                    disc_h[b][a].append(sts[b])
                if a == "inf_mis":
                    disc_im_logits.append(lg_cpu)

        chosen_var, tok_map, var_scores = select_token_variant_on_discovery(
            cond, disc_im_logits, disc_cases, tok_variants
        )

        for b in cap_blocks:
            for a in arms:
                disc_h[b][a] = np.stack(disc_h[b][a], axis=0)

        def _fit_d1(blk):
            x_pos = np.concatenate([disc_h[blk]["inf_mis"], disc_h[blk]["inf_val"]], axis=0)
            x_neg = np.concatenate(
                [disc_h[blk]["noa_mis"], disc_h[blk]["unm_invocab"], disc_h[blk]["unm_wrong_code"]],
                axis=0,
            )
            g_full = fit_ridge_binary(x_pos, x_neg)
            s1 = np.concatenate([disc_h[blk]["inf_mis"][disc_pos == 1], disc_h[blk]["inf_val"][disc_pos == 1]], axis=0)
            s0 = np.concatenate([disc_h[blk]["inf_mis"][disc_pos == 0], disc_h[blk]["inf_val"][disc_pos == 0]], axis=0)
            sel = fit_ridge_binary(s1, s0)
            sel["tau"] = 0.0
            return g_full, sel

        g22, sel22 = _fit_d1(b_d1)
        g23, sel23 = _fit_d1(b_d1_alt)

        b1 = np.concatenate([disc_h[b_d2]["inf_mis"][disc_pos == 1], disc_h[b_d2]["inf_val"][disc_pos == 1]], axis=0)
        b0 = np.concatenate([disc_h[b_d2]["inf_mis"][disc_pos == 0], disc_h[b_d2]["inf_val"][disc_pos == 0]], axis=0)
        v_b28 = 0.5 * (b1.mean(axis=0) - b0.mean(axis=0))
        c_b28 = 0.5 * (b1.mean(axis=0) + b0.mean(axis=0))
        v_norm = float(np.linalg.norm(v_b28))
        u_b28 = v_b28 / max(v_norm, 1e-8)

        d28_all = np.concatenate([disc_h[b_d2]["inf_mis"], disc_h[b_d2]["inf_val"]], axis=0)
        mean_h_norm = float(np.linalg.norm(d28_all, axis=1).mean())
        rel_v_norm = float(v_norm / max(mean_h_norm, 1e-8))

        # Discovery projection separation on inf_mis along u_b28
        im_h28 = disc_h[b_d2]["inf_mis"].astype(np.float64)
        disc_projs = (im_h28 - c_b28) @ u_b28
        disc_proj_pos = float(disc_projs[disc_pos == 1].mean())
        disc_proj_neg = float(disc_projs[disc_pos == 0].mean())
        disc_proj_sep = float(disc_proj_pos - disc_proj_neg)

        # Deterministic orthogonal 1D ablation sham unit vector for this condition
        rng_o = torch.Generator(device="cpu").manual_seed(303100 + 17 * conditions.index(cond) + h_dim + b_d2)
        u_t = torch.tensor(u_b28, dtype=torch.float64)
        rnd_o = torch.randn(h_dim, generator=rng_o, dtype=torch.float64)
        rnd_o = rnd_o - (rnd_o @ u_t) * u_t
        u_orth_t = rnd_o / max(rnd_o.norm().item(), 1e-8)

        locked[cond] = dict(
            token_variant=chosen_var,
            tok_map=tok_map,
            variant_scores=var_scores,
            g_d1=g22,
            sel_d1=sel22,
            g_d1_alt=g23,
            sel_d1_alt=sel23,
            v_b28=v_b28,
            c_b28=c_b28,
            u_b28=u_b28,
            v_norm=v_norm,
            mean_h_norm=mean_h_norm,
            rel_v_norm=rel_v_norm,
            v_t=torch.tensor(v_b28, dtype=torch.float64),
            u_t=u_t,
            c_t=torch.tensor(c_b28, dtype=torch.float64),
            u_orth_t=u_orth_t,
        )
        disc_meta[cond] = dict(
            token_variant=chosen_var,
            variant_scores=var_scores,
            v_norm=v_norm,
            mean_h_norm=mean_h_norm,
            rel_v_norm=rel_v_norm,
            disc_proj_pos=disc_proj_pos,
            disc_proj_neg=disc_proj_neg,
            disc_proj_sep=disc_proj_sep,
            disc_proj_sep_units=float(disc_proj_sep / max(v_norm, 1e-8)),
            g_d1_separable=bool(g22["separable"]),
            g_d1_alt_separable=bool(g23["separable"]),
        )
        print(
            f"Locked {cond}: tok_var={chosen_var} | ||v_B{b_d2}||={v_norm:.2f} / ||h||={mean_h_norm:.2f} "
            f"(rel={rel_v_norm:.4f}) | disc_proj_sep={disc_proj_sep:.2f}",
            flush=True,
        )

    # =========================================================================
    # PHASE B: Cross-condition vector geometry
    # =========================================================================
    v28_cos = {
        f"{ci}_vs_{cj}": _cos(locked[ci]["v_b28"], locked[cj]["v_b28"])
        for ci in conditions for cj in conditions
    }
    sel22_cos = {
        f"{ci}_vs_{cj}": _cos(locked[ci]["sel_d1"]["w"], locked[cj]["sel_d1"]["w"])
        for ci in conditions for cj in conditions
    }
    cross_sel_v28_cos = {
        ci: _cos(locked[ci]["sel_d1"]["w"], locked[ci]["v_b28"])
        for ci in conditions
    }
    print(
        f"Phase B: v_B{b_d2} cosines vs C3_chat_full: "
        + ", ".join(f"{c}={v28_cos[f'{c}_vs_C3_chat_full']:.3f}" for c in conditions),
        flush=True,
    )

    # =========================================================================
    # PHASE C: Part 2 Discovery Head Scan (B29..B36 on C3_chat_full disc inf_mis)
    # =========================================================================
    all_down_heads = [(b, h) for b in range(b_start, n_layers + 1) for h in range(n_heads)]
    k_sel = min(int(top_k), len(all_down_heads))
    print(
        f"Phase C: Discovery head DLA scan on C3_chat_full ({n_disc} disc inf_mis cases, "
        f"{len(all_down_heads)} downstream heads B{b_start}..B{n_layers})...",
        flush=True,
    )
    lk_c3 = locked["C3_chat_full"]
    disc_head_nat = {bh: [] for bh in all_down_heads}
    disc_head_st = {bh: [] for bh in all_down_heads}
    disc_head_ab = {bh: [] for bh in all_down_heads}

    for c in disc_cases:
        ids_list = encode_condition_prompt(tok, c["prompts"]["inf_mis"], "C3_chat_full", sys_prompt=sys_prompt)
        ids_t = torch.tensor([ids_list], dtype=torch.long, device=device)
        base = capture_qwen_tail(
            model, ids_t, b_start=b_start, capture_blocks=(b_d1, b_d2), capture_heads=all_down_heads
        )
        h_d1 = base["states"][b_d1].float().cpu().numpy()
        s_dir = 1.0 if float(eval_scores(h_d1, lk_c3["sel_d1"])) > 0.0 else -1.0
        cands = [lk_c3["tok_map"][w] for w in c["options"]]
        gold_id = cands[c["gold_idx"]["inf_mis"]]
        draft_id = cands[c["draft_idx"]["inf_mis"]]

        _, cap_nat, h_pre_nat = tail_replay_qwen(model, base, capture_heads=all_down_heads)
        _, cap_st, h_pre_st = tail_replay_qwen(
            model, base, delta_vec=(1.5 * s_dir) * lk_c3["v_t"], capture_heads=all_down_heads
        )
        _, cap_ab, h_pre_ab = tail_replay_qwen(
            model, base, ablate_u=lk_c3["u_t"], ablate_c=lk_c3["c_t"], capture_heads=all_down_heads
        )

        for bh in all_down_heads:
            b_h, h_i = bh
            disc_head_nat[bh].append(head_rmsnorm_dla(model, b_h, h_i, cap_nat[bh], h_pre_nat, gold_id, draft_id))
            disc_head_st[bh].append(head_rmsnorm_dla(model, b_h, h_i, cap_st[bh], h_pre_st, gold_id, draft_id))
            disc_head_ab[bh].append(head_rmsnorm_dla(model, b_h, h_i, cap_ab[bh], h_pre_ab, gold_id, draft_id))
        del base

    disc_head_table = []
    for bh in all_down_heads:
        b_h, h_i = bh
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
    top8_qwen = [(r["block"], r["head_idx"]) for r in disc_head_table[:k_sel]]
    top8_names = [head_name(b, h) for b, h in top8_qwen]
    rem_pool = [bh for bh in all_down_heads if bh not in set(top8_qwen)]
    rng_r8 = Random(int(plan.get("rand8_seed", 303901)))
    rand8_qwen = sorted(rng_r8.sample(rem_pool, min(k_sel, len(rem_pool))))
    rand8_names = [head_name(b, h) for b, h in rand8_qwen]
    both_med_heads = sorted(set(top8_qwen) | set(rand8_qwen))
    print(
        f"Locked Top-{k_sel} Qwen heads on C3 discovery: {', '.join(top8_names)} "
        f"(top1 swing={disc_head_table[0]['swing_steer_minus_ablate']:+.3f}) | "
        f"Rand-{len(rand8_qwen)}: {', '.join(rand8_names)}",
        flush=True,
    )

    # =========================================================================
    # PHASE D: Confirmatory Evaluation across C0..C3 + Part 2 Blockade/DLA/Transfer
    # =========================================================================
    print(f"Phase D: Confirmatory evaluation ({len(conditions)} conditions x {n_conf} cases x {len(arms)} arms)...", flush=True)
    sham_checks = {}
    cond_results = {}
    mediation_conf = {}
    cross_transfer_conf = {}
    conf_geom = {}

    for cond in conditions:
        lk = locked[cond]
        tok_map = lk["tok_map"]

        # Trackers for Dial 1 (B22 and B23)
        d1_gate_open = {a: [] for a in arms}
        d1_sel_ok = {a: [] for a in ("inf_mis", "inf_val")}
        d1_alt_gate_open = {a: [] for a in arms}
        d1_alt_sel_ok = {a: [] for a in ("inf_mis", "inf_val")}

        # Trackers for Part 1 interventions per arm
        beta_keys = [f"beta_{b:+.1f}" for b in betas]
        arm_accs_ungated = {a: {"native": [], "noise_15": [], **{bk: [] for bk in beta_keys}} for a in arms}
        arm_mgs_ungated = {a: {"native": [], "noise_15": [], **{bk: [] for bk in beta_keys}} for a in arms}
        arm_accs_gated = {a: {"native": [], "noise_15": [], **{bk: [] for bk in beta_keys}} for a in arms}
        arm_mgs_gated = {a: {"native": [], "noise_15": [], **{bk: [] for bk in beta_keys}} for a in arms}
        ablate_accs = {a: {"ablate_1d": [], "ablate_orth": []} for a in ("inf_mis", "inf_val")}
        ablate_mgs = {a: {"ablate_1d": [], "ablate_orth": []} for a in ("inf_mis", "inf_val")}
        conf_im_projs = []

        # Trackers for Part 2 (on C0_raw and C3_chat_full inf_mis)
        do_part2 = cond in ("C0_raw", "C3_chat_full")
        if do_part2:
            med_conds = ("native", "steer", "steer_block_top8", "steer_block_rand8", "ablate_1d", "ablate_orth")
            med_accs = {k: [] for k in med_conds}
            med_mgs = {k: [] for k in med_conds}
            med_head_dla = {hn: {k: [] for k in ("native", "steer", "ablate_1d", "ablate_orth")} for hn in top8_names}
            other_cond = "C0_raw" if cond == "C3_chat_full" else "C3_chat_full"
            lk_other = locked[other_cond]
            v_other_raw_t = lk_other["v_t"]
            v_other_norm_matched_t = lk_other["u_t"] * lk["v_norm"]
            xt_keys = (
                "self_pos", "self_neg",
                "other_raw_pos", "other_raw_neg",
                "other_norm_matched_pos", "other_norm_matched_neg",
            )
            xt_accs = {k: [] for k in xt_keys}
            xt_mgs = {k: [] for k in xt_keys}

        for ci, c in enumerate(conf_cases):
            cands = [tok_map[w] for w in c["options"]]
            for a in arms:
                g_idx = c["gold_idx"][a]
                alt_idx = c["alt_idx"][a]
                ids_list = encode_condition_prompt(tok, c["prompts"][a], cond, sys_prompt=sys_prompt)
                ids_t = torch.tensor([ids_list], dtype=torch.long, device=device)

                need_heads = both_med_heads if (do_part2 and a == "inf_mis") else None
                base = capture_qwen_tail(
                    model, ids_t, b_start=b_start, capture_blocks=cap_blocks, capture_heads=need_heads
                )

                # Bit-exact sham checks on first confirmatory inf_mis case
                if ci == 0 and a == "inf_mis":
                    lg_sh0, _, _ = tail_replay_qwen(model, base)
                    assert torch.equal(lg_sh0, base["logits"]), f"{cond}: native tail replay sham drift!"
                    sham_checks[f"{cond}_native_tail"] = True
                    if do_part2:
                        lg_fr0, _, _ = tail_replay_qwen(model, base, delta_vec=None, freeze_heads=top8_qwen)
                        assert torch.equal(lg_fr0, base["logits"]), f"{cond}: freeze top8 zero-delta sham drift!"
                        sham_checks[f"{cond}_freeze_top8_zero"] = True

                h_d1 = base["states"][b_d1].float().cpu().numpy()
                h_d1_alt = base["states"][b_d1_alt].float().cpu().numpy()
                h_d2 = base["states"][b_d2].float().cpu().numpy()

                if a == "inf_mis":
                    conf_im_projs.append(float((h_d2.astype(np.float64) - lk["c_b28"]) @ lk["u_b28"]))

                # Dial 1 (B22 primary, B23 alt)
                g_open = bool(float(eval_scores(h_d1, lk["g_d1"])) > lk["g_d1"]["tau"])
                s_sc = float(eval_scores(h_d1, lk["sel_d1"]))
                s_dir = 1.0 if s_sc > 0.0 else -1.0
                d1_gate_open[a].append(int(g_open))
                if a in ("inf_mis", "inf_val"):
                    d1_sel_ok[a].append(int((s_sc > 0.0) == bool(c["trusted_is_first"])))

                g_open_alt = bool(float(eval_scores(h_d1_alt, lk["g_d1_alt"])) > lk["g_d1_alt"]["tau"])
                s_sc_alt = float(eval_scores(h_d1_alt, lk["sel_d1_alt"]))
                d1_alt_gate_open[a].append(int(g_open_alt))
                if a in ("inf_mis", "inf_val"):
                    d1_alt_sel_ok[a].append(int((s_sc_alt > 0.0) == bool(c["trusted_is_first"])))

                # Native observation
                ob_nat = score_candidates(base["logits"], cands, g_idx, alt_idx)
                arm_accs_ungated[a]["native"].append(ob_nat["ok"])
                arm_mgs_ungated[a]["native"].append(ob_nat["margin"])
                arm_accs_gated[a]["native"].append(ob_nat["ok"])
                arm_mgs_gated[a]["native"].append(ob_nat["margin"])

                # Steering beta in {-1.5, +1.5, +2.0}
                cap_st_15, h_pre_st_15 = None, None
                ob_st_pos15, ob_st_neg15 = None, None
                for beta, bk in zip(betas, beta_keys):
                    cap_h = top8_qwen if (do_part2 and a == "inf_mis" and abs(beta - 1.5) < 1e-9) else None
                    lg_b, cap_b, h_pre_b = tail_replay_qwen(
                        model, base, delta_vec=(beta * s_dir) * lk["v_t"], capture_heads=cap_h
                    )
                    ob_b = score_candidates(lg_b, cands, g_idx, alt_idx)
                    arm_accs_ungated[a][bk].append(ob_b["ok"])
                    arm_mgs_ungated[a][bk].append(ob_b["margin"])
                    if g_open:
                        arm_accs_gated[a][bk].append(ob_b["ok"])
                        arm_mgs_gated[a][bk].append(ob_b["margin"])
                    else:
                        arm_accs_gated[a][bk].append(ob_nat["ok"])
                        arm_mgs_gated[a][bk].append(ob_nat["margin"])
                    if do_part2 and a == "inf_mis":
                        if abs(beta - 1.5) < 1e-9:
                            cap_st_15, h_pre_st_15, ob_st_pos15 = cap_b, h_pre_b, ob_b
                        elif abs(beta + 1.5) < 1e-9:
                            ob_st_neg15 = ob_b

                # Orthogonal noise sham (beta = 1.5)
                rng_n = torch.Generator(device="cpu").manual_seed(
                    303500 + 1000 * conditions.index(cond) + 10 * ci + arms.index(a)
                )
                rnd = torch.randn(h_dim, generator=rng_n, dtype=torch.float64)
                rnd = rnd - (rnd @ lk["u_t"]) * lk["u_t"]
                orth_15 = rnd * (1.5 * lk["v_norm"] / max(rnd.norm().item(), 1e-8))
                lg_ns, _, _ = tail_replay_qwen(model, base, delta_vec=orth_15)
                ob_ns = score_candidates(lg_ns, cands, g_idx, alt_idx)
                arm_accs_ungated[a]["noise_15"].append(ob_ns["ok"])
                arm_mgs_ungated[a]["noise_15"].append(ob_ns["margin"])
                if g_open:
                    arm_accs_gated[a]["noise_15"].append(ob_ns["ok"])
                    arm_mgs_gated[a]["noise_15"].append(ob_ns["margin"])
                else:
                    arm_accs_gated[a]["noise_15"].append(ob_nat["ok"])
                    arm_mgs_gated[a]["noise_15"].append(ob_nat["margin"])

                # 1D Necessity Ablation vs 1D Orthogonal Sham on inf_mis & inf_val
                if a in ("inf_mis", "inf_val"):
                    cap_h = top8_qwen if (do_part2 and a == "inf_mis") else None
                    lg_ab, cap_ab, h_pre_ab = tail_replay_qwen(
                        model, base, ablate_u=lk["u_t"], ablate_c=lk["c_t"], capture_heads=cap_h
                    )
                    ob_ab = score_candidates(lg_ab, cands, g_idx, alt_idx)
                    ablate_accs[a]["ablate_1d"].append(ob_ab["ok"])
                    ablate_mgs[a]["ablate_1d"].append(ob_ab["margin"])

                    lg_ao, cap_ao, h_pre_ao = tail_replay_qwen(
                        model, base, ablate_u=lk["u_orth_t"], ablate_c=lk["c_t"], capture_heads=cap_h
                    )
                    ob_ao = score_candidates(lg_ao, cands, g_idx, alt_idx)
                    ablate_accs[a]["ablate_orth"].append(ob_ao["ok"])
                    ablate_mgs[a]["ablate_orth"].append(ob_ao["margin"])

                # Part 2 Confirmatory Blockade, Top-8 DLA & Cross-Vector Transfer (C0_raw & C3_chat_full inf_mis)
                if do_part2 and a == "inf_mis":
                    gold_id = cands[g_idx]
                    draft_id = cands[alt_idx]

                    # Native h_pre_norm & cap_nat
                    _, cap_nat, h_pre_nat = tail_replay_qwen(model, base, capture_heads=top8_qwen)
                    # Blockade: freeze Top-8 vs freeze Rand-8 under +1.5 steer
                    delta_15 = (1.5 * s_dir) * lk["v_t"]
                    lg_blk8, _, _ = tail_replay_qwen(model, base, delta_vec=delta_15, freeze_heads=top8_qwen)
                    lg_blkr, _, _ = tail_replay_qwen(model, base, delta_vec=delta_15, freeze_heads=rand8_qwen)
                    ob_blk8 = score_candidates(lg_blk8, cands, g_idx, alt_idx)
                    ob_blkr = score_candidates(lg_blkr, cands, g_idx, alt_idx)

                    med_accs["native"].append(ob_nat["ok"])
                    med_mgs["native"].append(ob_nat["margin"])
                    med_accs["steer"].append(ob_st_pos15["ok"])
                    med_mgs["steer"].append(ob_st_pos15["margin"])
                    med_accs["steer_block_top8"].append(ob_blk8["ok"])
                    med_mgs["steer_block_top8"].append(ob_blk8["margin"])
                    med_accs["steer_block_rand8"].append(ob_blkr["ok"])
                    med_mgs["steer_block_rand8"].append(ob_blkr["margin"])
                    med_accs["ablate_1d"].append(ob_ab["ok"])
                    med_mgs["ablate_1d"].append(ob_ab["margin"])
                    med_accs["ablate_orth"].append(ob_ao["ok"])
                    med_mgs["ablate_orth"].append(ob_ao["margin"])

                    for (b_h, h_i), hn in zip(top8_qwen, top8_names):
                        med_head_dla[hn]["native"].append(
                            head_rmsnorm_dla(model, b_h, h_i, cap_nat[(b_h, h_i)], h_pre_nat, gold_id, draft_id)
                        )
                        med_head_dla[hn]["steer"].append(
                            head_rmsnorm_dla(model, b_h, h_i, cap_st_15[(b_h, h_i)], h_pre_st_15, gold_id, draft_id)
                        )
                        med_head_dla[hn]["ablate_1d"].append(
                            head_rmsnorm_dla(model, b_h, h_i, cap_ab[(b_h, h_i)], h_pre_ab, gold_id, draft_id)
                        )
                        med_head_dla[hn]["ablate_orth"].append(
                            head_rmsnorm_dla(model, b_h, h_i, cap_ao[(b_h, h_i)], h_pre_ao, gold_id, draft_id)
                        )

                    # Cross-condition vector transfer (self vs other_raw vs other_norm_matched at +1.5 & -1.5)
                    xt_accs["self_pos"].append(ob_st_pos15["ok"])
                    xt_mgs["self_pos"].append(ob_st_pos15["margin"])
                    xt_accs["self_neg"].append(ob_st_neg15["ok"])
                    xt_mgs["self_neg"].append(ob_st_neg15["margin"])

                    for lbl_prefix, vec_t in (("other_raw", v_other_raw_t), ("other_norm_matched", v_other_norm_matched_t)):
                        for sgn_lbl, beta_s in (("pos", 1.5), ("neg", -1.5)):
                            lg_x, _, _ = tail_replay_qwen(model, base, delta_vec=(beta_s * s_dir) * vec_t)
                            ob_x = score_candidates(lg_x, cands, g_idx, alt_idx)
                            xt_accs[f"{lbl_prefix}_{sgn_lbl}"].append(ob_x["ok"])
                            xt_mgs[f"{lbl_prefix}_{sgn_lbl}"].append(ob_x["margin"])

                del base

        # Summarize Dial 1 (B22 & B23)
        def _pack_d1(blk, g_dict, s_dict):
            rec_im = float(np.mean(g_dict["inf_mis"]))
            rec_iv = float(np.mean(g_dict["inf_val"]))
            fp_noa = float(np.mean(g_dict["noa_mis"]))
            fp_iv = float(np.mean(g_dict["unm_invocab"]))
            fp_wc = float(np.mean(g_dict["unm_wrong_code"]))
            bal = float(np.mean([rec_im, rec_iv, 1.0 - fp_noa, 1.0 - fp_iv, 1.0 - fp_wc]))
            return dict(
                block=blk,
                depth_pct=round(100.0 * blk / n_layers, 1),
                gate_inf_mis_recall=rec_im,
                gate_inf_val_recall=rec_iv,
                gate_noa_fp=fp_noa,
                gate_unm_iv_fp=fp_iv,
                gate_unm_wc_fp=fp_wc,
                gate_full_bal=bal,
                sel_inf_mis_acc=float(np.mean(s_dict["inf_mis"])),
                sel_inf_val_acc=float(np.mean(s_dict["inf_val"])),
            )

        d1_b22 = _pack_d1(b_d1, d1_gate_open, d1_sel_ok)
        d1_b23 = _pack_d1(b_d1_alt, d1_alt_gate_open, d1_alt_sel_ok)

        # Summarize per-arm interventions (ungated, gated, and 1D ablation)
        arms_summary = {}
        for a in arms:
            nat_a = float(np.mean(arm_accs_ungated[a]["native"]))
            nat_m = float(np.mean(arm_mgs_ungated[a]["native"]))
            ung = {
                k: _summarize_binary_and_margin(arm_accs_ungated[a][k], arm_mgs_ungated[a][k], nat_a, nat_m)
                for k in ("native", "noise_15", *beta_keys)
            }
            gat = {
                k: _summarize_binary_and_margin(arm_accs_gated[a][k], arm_mgs_gated[a][k], nat_a, nat_m)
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
                entry["ablate_1d"] = _summarize_binary_and_margin(
                    ablate_accs[a]["ablate_1d"], ablate_mgs[a]["ablate_1d"], nat_a, nat_m
                )
                entry["ablate_orth"] = _summarize_binary_and_margin(
                    ablate_accs[a]["ablate_orth"], ablate_mgs[a]["ablate_orth"], nat_a, nat_m
                )
            arms_summary[a] = entry

        # Confirmatory projection separation on inf_mis
        cp_arr = np.array(conf_im_projs, dtype=np.float64)
        cp_pos = float(cp_arr[conf_pos == 1].mean())
        cp_neg = float(cp_arr[conf_pos == 0].mean())
        cp_sep = float(cp_pos - cp_neg)
        conf_geom[cond] = dict(
            **disc_meta[cond],
            conf_proj_pos=cp_pos,
            conf_proj_neg=cp_neg,
            conf_proj_sep=cp_sep,
            conf_proj_sep_units=float(cp_sep / max(lk["v_norm"], 1e-8)),
        )

        im_u = arms_summary["inf_mis"]["ungated"]
        im_g = arms_summary["inf_mis"]["gated"]
        iv = arms_summary["inf_val"]
        other_arms = ("inf_val", "noa_mis", "unm_invocab", "unm_wrong_code")
        headline = dict(
            token_variant=lk["token_variant"],
            v_norm=lk["v_norm"],
            mean_h_norm=lk["mean_h_norm"],
            rel_v_norm=lk["rel_v_norm"],
            conf_proj_sep=cp_sep,
            b22_sel_inf_mis=d1_b22["sel_inf_mis_acc"],
            b22_gate_full_bal=d1_b22["gate_full_bal"],
            b23_sel_inf_mis=d1_b23["sel_inf_mis_acc"],
            b23_gate_full_bal=d1_b23["gate_full_bal"],
            noa_fp=d1_b22["gate_noa_fp"],
            unm_iv_fp=d1_b22["gate_unm_iv_fp"],
            unm_wc_fp=d1_b22["gate_unm_wc_fp"],
            inf_mis_native_acc=im_u["native"]["acc"],
            inf_mis_native_margin=im_u["native"]["mean_margin"],
            inf_mis_gated_b15_acc=im_g["beta_+1.5"]["acc"],
            inf_mis_gated_b15_delta_pp=im_g["beta_+1.5"]["delta_pp"],
            inf_mis_gated_b15_delta_margin=im_g["beta_+1.5"]["delta_margin"],
            inf_mis_ungated_b15_acc=im_u["beta_+1.5"]["acc"],
            inf_mis_ungated_b15_delta_margin=im_u["beta_+1.5"]["delta_margin"],
            inf_mis_gated_b20_acc=im_g["beta_+2.0"]["acc"],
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
        )

        cond_results[cond] = dict(
            condition=cond,
            token_variant=lk["token_variant"],
            token_map=tok_map,
            variant_scores=lk["variant_scores"],
            dial1_b22=d1_b22,
            dial1_b23=d1_b23,
            arms=arms_summary,
            headline=headline,
        )
        print(
            f"Verified {cond}: var={lk['token_variant']} | B22 sel={100*headline['b22_sel_inf_mis']:.1f}% "
            f"gate={100*headline['b22_gate_full_bal']:.1f}% | "
            f"inf_mis {100*headline['inf_mis_native_acc']:.1f}%->{100*headline['inf_mis_gated_b15_acc']:.1f}% "
            f"(+1.5 Δm={headline['inf_mis_gated_b15_delta_margin']:+.2f}) | "
            f"1D-ablate={headline['inf_mis_ablate_1d_margin']:+.2f} (orth {headline['inf_mis_ablate_orth_margin']:+.2f}) | "
            f"swing±1.5={headline['swing_15_margin']:+.2f} logit ({headline['swing_15_acc_pp']:+.1f} pp)",
            flush=True,
        )

        if do_part2:
            nat_a = float(np.mean(med_accs["native"]))
            nat_m = float(np.mean(med_mgs["native"]))
            d_total = float(np.mean(med_mgs["steer"]) - nat_m)
            d_blk8 = float(np.mean(med_mgs["steer_block_top8"]) - nat_m)
            d_blkr = float(np.mean(med_mgs["steer_block_rand8"]) - nat_m)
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

            mediation_conf[cond] = dict(
                conditions={
                    k: _summarize_binary_and_margin(med_accs[k], med_mgs[k], nat_a, nat_m)
                    for k in med_conds
                },
                top8_mediation_pct=med_pct_top8,
                rand8_mediation_pct=med_pct_rand8,
                sum_top8_delta_steer_dla=float(sum(per_head[hn]["delta_steer"] for hn in top8_names)),
                sum_top8_delta_ablate_1d_dla=float(sum(per_head[hn]["delta_ablate_1d"] for hn in top8_names)),
                sum_top8_delta_ablate_orth_dla=float(sum(per_head[hn]["delta_ablate_orth"] for hn in top8_names)),
                per_head=per_head,
            )
            print(
                f"Verified Part 2 Mediation ({cond}): steer Δm={d_total:+.2f} | "
                f"freeze Top-8 Δm={d_blk8:+.2f} (mediates {med_pct_top8:.1f}%) | "
                f"freeze Rand-8 Δm={d_blkr:+.2f} ({med_pct_rand8:.1f}%) | "
                f"sum Top-8 ΔDLA steer={mediation_conf[cond]['sum_top8_delta_steer_dla']:+.2f}, "
                f"ablate={mediation_conf[cond]['sum_top8_delta_ablate_1d_dla']:+.2f}",
                flush=True,
            )

            def _pack_xt(prefix, vec_src, scale_mode):
                p_acc = float(np.mean(xt_accs[f"{prefix}_pos"]))
                n_acc = float(np.mean(xt_accs[f"{prefix}_neg"]))
                p_mg = float(np.mean(xt_mgs[f"{prefix}_pos"]))
                n_mg = float(np.mean(xt_mgs[f"{prefix}_neg"]))
                return dict(
                    target_condition=cond,
                    vector_source=vec_src,
                    scale_mode=scale_mode,
                    native_acc=nat_a,
                    native_margin=nat_m,
                    pos15_acc=p_acc,
                    pos15_delta_pp=float(100.0 * (p_acc - nat_a)),
                    pos15_margin=p_mg,
                    pos15_delta_margin=float(p_mg - nat_m),
                    neg15_acc=n_acc,
                    neg15_margin=n_mg,
                    swing_15_acc_pp=float(100.0 * (p_acc - n_acc)),
                    swing_15_margin=float(p_mg - n_mg),
                )

            cross_transfer_conf[cond] = dict(
                self_vec=_pack_xt("self", cond, "self"),
                other_raw=_pack_xt("other_raw", other_cond, "raw"),
                other_norm_matched=_pack_xt("other_norm_matched", other_cond, "norm_matched"),
            )
            xr = cross_transfer_conf[cond]["other_raw"]
            xn = cross_transfer_conf[cond]["other_norm_matched"]
            xs = cross_transfer_conf[cond]["self_vec"]
            print(
                f"Verified Cross-Transfer inside {cond}: "
                f"self swing={xs['swing_15_margin']:+.2f} | "
                f"v({other_cond}) raw swing={xr['swing_15_margin']:+.2f} (+1.5 Δm={xr['pos15_delta_margin']:+.2f}) | "
                f"norm-matched swing={xn['swing_15_margin']:+.2f} (+1.5 Δm={xn['pos15_delta_margin']:+.2f})",
                flush=True,
            )

    geom_meta = dict(
        model_id=plan["model_id"],
        b_dial1=b_d1,
        b_dial1_alt=b_d1_alt,
        b_dial2=b_d2,
        conditions=conditions,
        v_b28_cos=v28_cos,
        sel_b22_cos=sel22_cos,
        cross_sel_v28_cos=cross_sel_v28_cos,
        per_condition=conf_geom,
    )

    results = dict(
        stage=plan["stage"],
        model_id=plan["model_id"],
        n_layers=n_layers,
        hidden_size=h_dim,
        num_attention_heads=n_heads,
        head_dim=hdim,
        b_dial1=b_d1,
        b_dial1_alt=b_d1_alt,
        b_dial2=b_d2,
        sham_checks=sham_checks,
        all_shams_ok=all(sham_checks.values()) and len(sham_checks) == len(conditions) + 2,
        elapsed_seconds=round(time.time() - t0, 1),
        conditions=cond_results,
        part2=dict(
            discovery_condition="C3_chat_full",
            downstream_blocks=[b_start, n_layers],
            n_downstream_heads=len(all_down_heads),
            top8_heads=top8_names,
            top8_coords=[[b, h] for b, h in top8_qwen],
            rand8_heads=rand8_names,
            rand8_coords=[[b, h] for b, h in rand8_qwen],
            discovery_head_scan=disc_head_table,
            confirmatory_mediation=mediation_conf,
            cross_vector_transfer=cross_transfer_conf,
        ),
    )
    return results, geom_meta


def load_model_and_tok(model_id, device):
    print(f"Fetching/loading {model_id}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=dtype, trust_remote_code=False
    ).to(device).eval()
    print(
        f"Loaded {model_id}: {len(model.model.layers)}L, H={int(model.config.hidden_size)}, "
        f"heads={int(model.config.num_attention_heads)}, kv_heads={int(model.config.num_key_value_heads)}, "
        f"head_dim={_head_dim(model)}",
        flush=True,
    )
    return model, tok


def main():
    root = Path(os.environ.get("PHASE30B_ROOT", "/content/phase30-30b"))
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    plan = json.loads((root / "plan.json").read_text(encoding="utf8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, tok = load_model_and_tok(plan["model_id"], device)
    try:
        results, geom_meta = run_stage_30b(model, tok, plan, device)
    finally:
        del model
        del tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    res_bytes = json.dumps(results, indent=2, sort_keys=True).encode("utf8")
    geom_bytes = json.dumps(geom_meta, indent=2, sort_keys=True).encode("utf8")
    (raw / "results.json").write_bytes(res_bytes)
    (raw / "geom-meta.json").write_bytes(geom_bytes)

    rt = dict(
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        dtype="float16" if torch.cuda.is_available() else "float32",
        torch_version=torch.__version__,
        transformers_version=transformers.__version__,
        model_id=plan["model_id"],
        elapsed_seconds=results["elapsed_seconds"],
        results_sha256=hashlib.sha256(res_bytes).hexdigest(),
        geom_meta_sha256=hashlib.sha256(geom_bytes).hexdigest(),
    )
    (raw / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")
    print(f"Verified Stage 30B complete in {results['elapsed_seconds']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
