"""Stage 31C GPU runner: High-N (n = 128) Mediation Power + Exact Q vs. K vs. V
Sub-Circuit Dissection on BOTH:
  1. Qwen/Qwen2.5-3B-Instruct [chat] (C3_chat_full, B22 -> B28, locked Top-8 GQA heads)
  2. EleutherAI/pythia-6.9b step 143,000 (T1_orig 4-shot, B12 -> B14, locked Top-7 MHA heads)

Executed sequentially in a single Colab T4 session (~6-7 min total), freeing VRAM
between models.

For each model, strictly on 24 discovery cases (12 subjects x 2 trusted orders,
inf_mis + inf_val):
  - Locks Selector at B_dial1 and v_dial2 / c_dial2 at B_dial2
  - Locks color token surface form (bare/leading_space/title for Qwen; leading_space for Pythia)

Then on 128 unopened confirmatory inf_mis cases (64 subjects x 2 trusted orders),
keeping prefix KV-cache fixed, evaluates all 10 conditions via exact 1-token tail replay:
  1. native
  2. steer           (+1.5 * s_dir * v_dial2, free)
  3. freeze_out_top  (+1.5 steer, freeze entire pre-dense/o_proj output of Top-7/8 to native)
  4. freeze_Q_top    (+1.5 steer, freeze ONLY Q_last of Top-7/8 to native)
  5. freeze_K_top    (+1.5 steer, freeze ONLY K_last of Top-7/8 [or GQA KV heads] to native)
  6. freeze_V_top    (+1.5 steer, freeze ONLY V_last of Top-7/8 [or GQA KV heads] to native)
  7. freeze_out_rand (+1.5 steer, freeze entire output of disjoint Rand-7/8 to native)
  8. freeze_Q_rand   (+1.5 steer, freeze ONLY Q_last of disjoint Rand-7/8 to native)
  9. ablate_1d       (centered 1D projection ablation of u_dial2 at B_dial2)
 10. ablate_orth     (centered 1D projection ablation of orthogonal unit sham u_orth)

Verifies 5 bit-exact `torch.equal` shams per model (tail_zero, freeze_out_top_zero,
freeze_Q_top_zero, freeze_K_top_zero, freeze_V_top_zero) and stores full per-case
ok & logit-margin arrays for exact subject-clustered bootstrap CIs and permutation p-values.
"""
from contextlib import ExitStack, nullcontext
import gc
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_SYS_PROMPT = "You follow the audit rule exactly and answer with a single color word."
INTERVENTIONS = (
    "native",
    "steer",
    "freeze_out_top",
    "freeze_Q_top",
    "freeze_K_top",
    "freeze_V_top",
    "freeze_out_rand",
    "freeze_Q_rand",
    "ablate_1d",
    "ablate_orth",
)
QKV_COMP_INDEX = {"Q": 0, "K": 1, "V": 2}


def format_qwen_chat_prompt(raw_prompt, sys_prompt=DEFAULT_SYS_PROMPT):
    return (
        f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{raw_prompt}\n<|im_end|>\n<|im_start|>assistant\n"
    )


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


def _math_sdpa_ctx():
    try:
        return sdpa_kernel(SDPBackend.MATH)
    except Exception:
        return nullcontext()


def resolve_color_token_variants(tok, pool, tail="trust:"):
    """Resolve all valid single-token surface-form mappings (leading_space, bare, title)."""
    base = tok.encode(tail, add_special_tokens=False)
    variants = {}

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


def select_token_variant_on_discovery(disc_logits_im, disc_cases, variants, force_leading_space=False):
    variant_scores = {}
    for vname, tmap in variants.items():
        mx_vals = []
        for lg, c in zip(disc_logits_im, disc_cases):
            cands = [tmap[w] for w in c["options"]]
            mx_vals.append(max(float(lg[cid].item()) for cid in cands))
        variant_scores[vname] = float(np.mean(mx_vals))

    if force_leading_space and "leading_space" in variants:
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
    return dict(mu=mu[0], sd=sd[0], w=w, tau=0.0)


def eval_score(x, clf):
    return float(((x.astype(np.float64) - clf["mu"]) / clf["sd"]) @ clf["w"])


def score_candidates(logits, cand_ids, gold_idx, draft_idx):
    vals = [float(logits[cid].item()) for cid in cand_ids]
    mx = max(vals)
    top = vals.index(mx)
    tie = sum(v == mx for v in vals) > 1
    ok = int((not tie) and (top == gold_idx))
    margin = float(vals[gold_idx] - vals[draft_idx])
    return dict(ok=ok, margin=margin, top=top, tie=tie)


def _qwen_head_dim(model):
    return int(getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads))


def _pythia_head_size(model):
    return int(model.config.hidden_size // model.config.num_attention_heads)


def _qwen_gqa_info(model, top_coords):
    n_q = int(model.config.num_attention_heads)
    n_kv = int(getattr(model.config, "num_key_value_heads", n_q))
    group_size = n_q // n_kv
    by_block = {}
    for b, h in top_coords:
        by_block.setdefault(int(b), set()).add(int(h) // group_size)
    by_block_sorted = {str(b): sorted(kvs) for b, kvs in sorted(by_block.items())}
    kv_labels = [f"B{b}KV{kv}" for b, kvs in sorted(by_block.items()) for kv in sorted(kvs)]
    return dict(
        architecture="GQA",
        num_q_heads=n_q,
        num_kv_heads=n_kv,
        gqa_group_size=group_size,
        qwen_kv_heads_touched=kv_labels,
        qwen_kv_heads_by_block=by_block_sorted,
        note=(
            f"Qwen2 uses GQA ({n_q} Q-heads sharing {n_kv} KV-heads; {group_size} Q-heads per KV-head). "
            "freeze_Q_top on self_attn.q_proj is 100% head-specific to the locked Top-8 Q-heads. "
            "freeze_K_top and freeze_V_top on k_proj/v_proj freeze ONLY the KV-head(s) belonging to "
            f"Top-8 ({', '.join(kv_labels)}), which are shared with sibling Q-heads in the same GQA group "
            "(thus providing an upper bound on Top-8's own K/V contribution). Furthermore, in 1-token "
            "replay with prefix KV-cache fixed, K_last and V_last affect only the single self-attention "
            "entry (last -> last), whereas Q_last controls all ~200 prefix table/audit attention weights."
        ),
    )


def _pythia_mha_info(model, top_coords):
    n_h = int(model.config.num_attention_heads)
    return dict(
        architecture="MHA",
        num_q_heads=n_h,
        num_kv_heads=n_h,
        gqa_group_size=1,
        qkv_layout="interleaved [B, T, num_heads, 3, head_size] on attention.query_key_value",
        note=(
            f"Pythia-6.9B (GPTNeoX) uses full MHA ({n_h} Q = {n_h} K = {n_h} V heads), so freeze_Q_top, "
            "freeze_K_top, freeze_V_top, and freeze_out_top are ALL 100% head-specific to the locked "
            "Top-7 heads. In 1-token replay with prefix KV-cache fixed, K_last and V_last affect only "
            "the single self-attention entry (last -> last), whereas Q_last controls all prefix table/audit "
            "attention weights."
        ),
    )


# =============================================================================
# PYTHIA (GPT-NeoX) CAPTURE & EXACT Q / K / V / OUT TAIL REPLAY
# =============================================================================

@torch.inference_mode()
def capture_pythia_disc(model, ids_tensor, capture_blocks):
    layers = model.gpt_neox.layers
    states = {}

    def save_out(b):
        def hook(_m, _args, out):
            h = out[0] if isinstance(out, tuple) else out
            states[b] = h[0, -1].detach().float().cpu().numpy()
        return hook

    with _math_sdpa_ctx(), ExitStack() as stack:
        for b in sorted(set(capture_blocks)):
            stack.callback(layers[b - 1].register_forward_hook(save_out(b)).remove)
        logits = model(ids_tensor, use_cache=False).logits[0, -1].detach().float().cpu()
    return logits, states


@torch.inference_mode()
def capture_pythia_tail(model, ids_tensor, b_start, capture_blocks=(), capture_heads=None):
    """Capture 1-token KV-cached GPT-NeoX tail from b_start..L plus exact per-head
    pre-dense outputs (`out_vecs`) and interleaved pre-RoPE Q/K/V slices (`qkv_vecs`)."""
    layers = model.gpt_neox.layers
    n_layers = len(layers)
    n_heads = int(model.config.num_attention_heads)
    hsize = _pythia_head_size(model)

    prefix_len = int(ids_tensor.shape[1] - 1)
    assert prefix_len >= 1, "Prompt must have at least 2 tokens"

    states = {}
    out_vecs = {}
    qkv_vecs = {}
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

    def make_out_cap(b, hs):
        def hook(_m, args):
            x = args[0]
            for h in hs:
                sl = slice(h * hsize, (h + 1) * hsize)
                out_vecs[(b, h)] = x[0, -1, sl].detach().clone()
        return hook

    def make_qkv_cap(b, hs):
        def hook(_m, _args, out):
            # Verified GPTNeoXAttention layout: [B, T, n_heads, 3, head_size]
            qkv = out.view(*out.shape[:-1], n_heads, 3, hsize)
            for h in hs:
                qkv_vecs[(b, h, "Q")] = qkv[0, -1, h, 0, :].detach().clone()
                qkv_vecs[(b, h, "K")] = qkv[0, -1, h, 1, :].detach().clone()
                qkv_vecs[(b, h, "V")] = qkv[0, -1, h, 2, :].detach().clone()
        return hook

    by_block = {}
    if capture_heads:
        for b, h in capture_heads:
            by_block.setdefault(int(b), []).append(int(h))

    with _math_sdpa_ctx():
        past_kv = model(ids_tensor[:, :-1], use_cache=True).past_key_values
        with ExitStack() as stack:
            for b in range(b_start, n_layers + 1):
                stack.callback(layers[b - 1].register_forward_pre_hook(make_pre(b), with_kwargs=True).remove)
            for b in sorted(set(capture_blocks)):
                stack.callback(layers[b - 1].register_forward_hook(save_out(b)).remove)
            for b, hs in by_block.items():
                stack.callback(layers[b - 1].attention.dense.register_forward_pre_hook(make_out_cap(b, hs)).remove)
                stack.callback(layers[b - 1].attention.query_key_value.register_forward_hook(make_qkv_cap(b, hs)).remove)
            logits = model(ids_tensor[:, -1:], past_key_values=past_kv, use_cache=False).logits[0, -1].float()

    _crop_kv(past_kv, prefix_len)
    return dict(
        logits=logits,
        states=states,
        out_vecs=out_vecs,
        qkv_vecs=qkv_vecs,
        past_kv=past_kv,
        prefix_len=prefix_len,
        b_start=b_start,
        layer_in=layer_in,
        layer_args=layer_args,
        layer_kwargs=layer_kwargs,
    )


@torch.inference_mode()
def tail_replay_pythia(model, base, delta_vec=None, ablate_u=None, ablate_c=None,
                       freeze_heads=None, freeze_mode=None):
    """Exact 1-token KV-cached GPT-NeoX tail replay from base['b_start']..L.

    `freeze_mode`: None | 'out' | 'Q' | 'K' | 'V'
    """
    net = model.gpt_neox
    layers = net.layers
    n_layers = len(layers)
    n_heads = int(model.config.num_attention_heads)
    hsize = _pythia_head_size(model)
    b_start = int(base["b_start"])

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
    if freeze_heads and freeze_mode is not None:
        assert freeze_mode in ("out", "Q", "K", "V"), f"Unsupported freeze_mode={freeze_mode}"
        for b, h in freeze_heads:
            b, h = int(b), int(h)
            assert b >= b_start, f"freeze_heads must be >= {b_start}, got B{b}H{h}"
            freeze_by_b.setdefault(b, []).append(h)

    def make_out_freeze(b, hs):
        def hook(_m, args):
            inp = args[0].clone()
            for h in hs:
                sl = slice(h * hsize, (h + 1) * hsize)
                inp[0, -1, sl] = base["out_vecs"][(b, h)].to(inp.device, inp.dtype)
            return (inp, *args[1:])
        return hook

    def make_qkv_freeze(b, hs, comp_name):
        comp_idx = QKV_COMP_INDEX[comp_name]
        def hook(_m, _args, out):
            y = out.clone()
            qkv = y.view(*y.shape[:-1], n_heads, 3, hsize)
            for h in hs:
                qkv[0, -1, h, comp_idx, :] = base["qkv_vecs"][(b, h, comp_name)].to(y.device, y.dtype)
            return y
        return hook

    with _math_sdpa_ctx(), ExitStack() as stack:
        for b, hs in sorted(freeze_by_b.items()):
            if freeze_mode == "out":
                stack.callback(layers[b - 1].attention.dense.register_forward_pre_hook(make_out_freeze(b, hs)).remove)
            else:
                stack.callback(
                    layers[b - 1].attention.query_key_value.register_forward_hook(
                        make_qkv_freeze(b, hs, freeze_mode)
                    ).remove
                )
        for b in range(b_start, n_layers + 1):
            y = layers[b - 1](hidden, *base["layer_args"][b], **base["layer_kwargs"][b])
            hidden = y[0] if isinstance(y, tuple) else y

        ln_final = net.final_layer_norm(hidden)
        out_head = model.get_output_embeddings()
        logits = out_head(ln_final[:, -1:, :])[0, -1].float()

    _crop_kv(base["past_kv"], base["prefix_len"])
    return logits


# =============================================================================
# QWEN2 (GQA) CAPTURE & EXACT Q / K / V / OUT TAIL REPLAY
# =============================================================================

@torch.inference_mode()
def capture_qwen_disc(model, ids_tensor, capture_blocks):
    layers = model.model.layers
    states = {}

    def save_out(b):
        def hook(_m, _args, out):
            h = out[0] if isinstance(out, tuple) else out
            states[b] = h[0, -1].detach().float().cpu().numpy()
        return hook

    with _math_sdpa_ctx(), ExitStack() as stack:
        for b in sorted(set(capture_blocks)):
            stack.callback(layers[b - 1].register_forward_hook(save_out(b)).remove)
        logits = model(ids_tensor, use_cache=False).logits[0, -1].detach().float().cpu()
    return logits, states


@torch.inference_mode()
def capture_qwen_tail(model, ids_tensor, b_start, capture_blocks=(), capture_heads=None):
    """Capture 1-token KV-cached Qwen2 tail from b_start..L plus exact per-head
    pre-o_proj outputs (`out_vecs`), head-specific Q slices (`q_vecs`), and GQA
    KV-head slices (`k_vecs`, `v_vecs`)."""
    layers = model.model.layers
    n_layers = len(layers)
    n_q = int(model.config.num_attention_heads)
    n_kv = int(getattr(model.config, "num_key_value_heads", n_q))
    gqa_group = n_q // n_kv
    hdim = _qwen_head_dim(model)

    prefix_len = int(ids_tensor.shape[1] - 1)
    assert prefix_len >= 1, "Prompt must have at least 2 tokens"

    states = {}
    out_vecs = {}
    q_vecs = {}
    k_vecs = {}
    v_vecs = {}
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

    def make_out_cap(b, hs):
        def hook(_m, args):
            x = args[0]
            for h in hs:
                sl = slice(h * hdim, (h + 1) * hdim)
                out_vecs[(b, h)] = x[0, -1, sl].detach().clone()
        return hook

    def make_q_cap(b, hs):
        def hook(_m, _args, out):
            for h in hs:
                sl = slice(h * hdim, (h + 1) * hdim)
                q_vecs[(b, h)] = out[0, -1, sl].detach().clone()
        return hook

    def make_kv_cap(store, b, kv_hs):
        def hook(_m, _args, out):
            for kvh in kv_hs:
                sl = slice(kvh * hdim, (kvh + 1) * hdim)
                store[(b, kvh)] = out[0, -1, sl].detach().clone()
        return hook

    by_block = {}
    if capture_heads:
        for b, h in capture_heads:
            by_block.setdefault(int(b), []).append(int(h))

    with _math_sdpa_ctx():
        past_kv = model(ids_tensor[:, :-1], use_cache=True).past_key_values
        with ExitStack() as stack:
            for b in range(b_start, n_layers + 1):
                stack.callback(layers[b - 1].register_forward_pre_hook(make_pre(b), with_kwargs=True).remove)
            for b in sorted(set(capture_blocks)):
                stack.callback(layers[b - 1].register_forward_hook(save_out(b)).remove)
            for b, hs in by_block.items():
                kv_hs = sorted({h // gqa_group for h in hs})
                attn = layers[b - 1].self_attn
                stack.callback(attn.o_proj.register_forward_pre_hook(make_out_cap(b, hs)).remove)
                stack.callback(attn.q_proj.register_forward_hook(make_q_cap(b, hs)).remove)
                stack.callback(attn.k_proj.register_forward_hook(make_kv_cap(k_vecs, b, kv_hs)).remove)
                stack.callback(attn.v_proj.register_forward_hook(make_kv_cap(v_vecs, b, kv_hs)).remove)
            logits = model(ids_tensor[:, -1:], past_key_values=past_kv, use_cache=False).logits[0, -1].float()

    _crop_kv(past_kv, prefix_len)
    return dict(
        logits=logits,
        states=states,
        out_vecs=out_vecs,
        q_vecs=q_vecs,
        k_vecs=k_vecs,
        v_vecs=v_vecs,
        past_kv=past_kv,
        prefix_len=prefix_len,
        b_start=b_start,
        layer_in=layer_in,
        layer_args=layer_args,
        layer_kwargs=layer_kwargs,
    )


@torch.inference_mode()
def tail_replay_qwen(model, base, delta_vec=None, ablate_u=None, ablate_c=None,
                     freeze_heads=None, freeze_mode=None):
    """Exact 1-token KV-cached Qwen2 tail replay from base['b_start']..L.

    `freeze_mode`: None | 'out' | 'Q' | 'K' | 'V'
      - 'out' and 'Q' are 100% head-specific to `freeze_heads`
      - 'K' and 'V' freeze the unique GQA KV head(s) `h // gqa_group` belonging to `freeze_heads`
    """
    layers = model.model.layers
    n_layers = len(layers)
    n_q = int(model.config.num_attention_heads)
    n_kv = int(getattr(model.config, "num_key_value_heads", n_q))
    gqa_group = n_q // n_kv
    hdim = _qwen_head_dim(model)
    b_start = int(base["b_start"])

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
    if freeze_heads and freeze_mode is not None:
        assert freeze_mode in ("out", "Q", "K", "V"), f"Unsupported freeze_mode={freeze_mode}"
        for b, h in freeze_heads:
            b, h = int(b), int(h)
            assert b >= b_start, f"freeze_heads must be >= {b_start}, got B{b}H{h}"
            freeze_by_b.setdefault(b, []).append(h)

    def make_out_freeze(b, hs):
        def hook(_m, args):
            inp = args[0].clone()
            for h in hs:
                sl = slice(h * hdim, (h + 1) * hdim)
                inp[0, -1, sl] = base["out_vecs"][(b, h)].to(inp.device, inp.dtype)
            return (inp, *args[1:])
        return hook

    def make_q_freeze(b, hs):
        def hook(_m, _args, out):
            y = out.clone()
            for h in hs:
                sl = slice(h * hdim, (h + 1) * hdim)
                y[0, -1, sl] = base["q_vecs"][(b, h)].to(y.device, y.dtype)
            return y
        return hook

    def make_kv_freeze(store, b, kv_hs):
        def hook(_m, _args, out):
            y = out.clone()
            for kvh in kv_hs:
                sl = slice(kvh * hdim, (kvh + 1) * hdim)
                y[0, -1, sl] = store[(b, kvh)].to(y.device, y.dtype)
            return y
        return hook

    with _math_sdpa_ctx(), ExitStack() as stack:
        for b, hs in sorted(freeze_by_b.items()):
            attn = layers[b - 1].self_attn
            if freeze_mode == "out":
                stack.callback(attn.o_proj.register_forward_pre_hook(make_out_freeze(b, hs)).remove)
            elif freeze_mode == "Q":
                stack.callback(attn.q_proj.register_forward_hook(make_q_freeze(b, hs)).remove)
            elif freeze_mode == "K":
                kv_hs = sorted({h // gqa_group for h in hs})
                stack.callback(attn.k_proj.register_forward_hook(make_kv_freeze(base["k_vecs"], b, kv_hs)).remove)
            elif freeze_mode == "V":
                kv_hs = sorted({h // gqa_group for h in hs})
                stack.callback(attn.v_proj.register_forward_hook(make_kv_freeze(base["v_vecs"], b, kv_hs)).remove)
        for b in range(b_start, n_layers + 1):
            y = layers[b - 1](hidden, *base["layer_args"][b], **base["layer_kwargs"][b])
            hidden = y[0] if isinstance(y, tuple) else y

        normed = model.model.norm(hidden)
        logits = model.lm_head(normed[:, -1:, :])[0, -1].float()

    _crop_kv(base["past_kv"], base["prefix_len"])
    return logits


# =============================================================================
# SHARED HIGH-N (n = 128) Q / K / V MEDIATION ENGINE
# =============================================================================

def _run_model_31c(
    *,
    arch_name,
    model,
    tok,
    plan,
    device,
    b_dial1,
    b_dial2,
    top_coords,
    rand_coords,
    top_names,
    rand_names,
    encode_fn,
    capture_disc_fn,
    capture_tail_fn,
    tail_replay_fn,
    force_leading_space,
    arch_info,
    orth_seed,
):
    t0 = time.time()
    h_dim = int(model.config.hidden_size)
    b_d1 = int(b_dial1)
    b_d2 = int(b_dial2)
    b_start = b_d2 + 1
    beta = float(plan["beta"])
    pool = list(plan["pool"])

    top_coords = [(int(b), int(h)) for b, h in top_coords]
    rand_coords = [(int(b), int(h)) for b, h in rand_coords]
    all_cap_heads = sorted(set(top_coords) | set(rand_coords))
    assert set(top_coords).isdisjoint(set(rand_coords)), f"{arch_name}: top and rand heads must be disjoint"

    cases = plan["cases"]
    n_disc = int(plan["discovery_cases"])
    disc_cases = cases[:n_disc]
    conf_cases = cases[n_disc:]
    n_conf = len(conf_cases)
    disc_pos = np.array([c["trusted_is_first"] for c in disc_cases])

    tok_variants = resolve_color_token_variants(tok, pool)
    cap_blocks = (b_d1, b_d2)

    # 1. Discovery lock (24 cases x 2 arms = 48 forwards)
    disc_h = {b: {"inf_mis": [], "inf_val": []} for b in cap_blocks}
    disc_im_logits = []
    for c in disc_cases:
        for arm in ("inf_mis", "inf_val"):
            ids_t = torch.tensor([encode_fn(c["prompts"][arm])], dtype=torch.long, device=device)
            lg_cpu, sts = capture_disc_fn(model, ids_t, cap_blocks)
            for b in cap_blocks:
                disc_h[b][arm].append(sts[b])
            if arm == "inf_mis":
                disc_im_logits.append(lg_cpu)

    chosen_var, tok_map, var_scores = select_token_variant_on_discovery(
        disc_im_logits, disc_cases, tok_variants, force_leading_space=force_leading_space
    )
    for b in cap_blocks:
        for arm in ("inf_mis", "inf_val"):
            disc_h[b][arm] = np.stack(disc_h[b][arm], axis=0)

    s1 = np.concatenate([disc_h[b_d1]["inf_mis"][disc_pos == 1], disc_h[b_d1]["inf_val"][disc_pos == 1]], axis=0)
    s0 = np.concatenate([disc_h[b_d1]["inf_mis"][disc_pos == 0], disc_h[b_d1]["inf_val"][disc_pos == 0]], axis=0)
    sel_d1 = fit_ridge_binary(s1, s0)

    b1 = np.concatenate([disc_h[b_d2]["inf_mis"][disc_pos == 1], disc_h[b_d2]["inf_val"][disc_pos == 1]], axis=0)
    b0 = np.concatenate([disc_h[b_d2]["inf_mis"][disc_pos == 0], disc_h[b_d2]["inf_val"][disc_pos == 0]], axis=0)
    v_d2 = 0.5 * (b1.mean(axis=0) - b0.mean(axis=0))
    c_d2 = 0.5 * (b1.mean(axis=0) + b0.mean(axis=0))
    v_norm = float(np.linalg.norm(v_d2))
    u_d2 = v_d2 / max(v_norm, 1e-8)

    v_t = torch.tensor(v_d2, dtype=torch.float64)
    u_t = torch.tensor(u_d2, dtype=torch.float64)
    c_t = torch.tensor(c_d2, dtype=torch.float64)

    rng_o = torch.Generator(device="cpu").manual_seed(int(orth_seed) + h_dim + b_d2)
    rnd_o = torch.randn(h_dim, generator=rng_o, dtype=torch.float64)
    rnd_o = rnd_o - (rnd_o @ u_t) * u_t
    u_orth_t = rnd_o / max(rnd_o.norm().item(), 1e-8)

    print(
        f"Locked {arch_name}: tok_var={chosen_var} | B{b_d1}->B{b_d2} | "
        f"||v_B{b_d2}||={v_norm:.3f} | Top-{len(top_coords)}={','.join(top_names)}",
        flush=True,
    )

    # 2. Confirmatory evaluation across n = 128 inf_mis cases
    sham_checks = {}
    ok_by_cond = {k: [] for k in INTERVENTIONS}
    margin_by_cond = {k: [] for k in INTERVENTIONS}
    sel_ok_list = []
    subject_ids = []
    trusted_is_first_list = []

    for ci, c in enumerate(conf_cases):
        cands = [tok_map[w] for w in c["options"]]
        g_idx = int(c["gold_idx"])
        d_idx = int(c["draft_idx"])
        ids_t = torch.tensor([encode_fn(c["prompts"]["inf_mis"])], dtype=torch.long, device=device)

        base = capture_tail_fn(
            model, ids_t, b_start=b_start, capture_blocks=cap_blocks, capture_heads=all_cap_heads
        )

        # Verify ALL 5 bit-exact torch.equal shams on first confirmatory case!
        if ci == 0:
            lg_sh_tail = tail_replay_fn(model, base)
            assert torch.equal(lg_sh_tail, base["logits"]), f"{arch_name}: tail_zero sham drift!"
            sham_checks["tail_zero"] = True

            for mode_lbl in ("out", "Q", "K", "V"):
                lg_sh = tail_replay_fn(model, base, delta_vec=None, freeze_heads=top_coords, freeze_mode=mode_lbl)
                assert torch.equal(lg_sh, base["logits"]), f"{arch_name}: freeze_{mode_lbl}_top zero-delta sham drift!"
                sham_checks[f"freeze_{mode_lbl}_top_zero"] = True

        h_d1 = base["states"][b_d1].float().cpu().numpy()
        s_sc = eval_score(h_d1, sel_d1)
        s_dir = 1.0 if s_sc > 0.0 else -1.0
        sel_ok_list.append(int((s_sc > 0.0) == bool(c["trusted_is_first"])))
        subject_ids.append(int(c["subject_id"]))
        trusted_is_first_list.append(int(c["trusted_is_first"]))

        delta = (beta * s_dir) * v_t

        logits_map = dict(
            native=base["logits"],
            steer=tail_replay_fn(model, base, delta_vec=delta),
            freeze_out_top=tail_replay_fn(model, base, delta_vec=delta, freeze_heads=top_coords, freeze_mode="out"),
            freeze_Q_top=tail_replay_fn(model, base, delta_vec=delta, freeze_heads=top_coords, freeze_mode="Q"),
            freeze_K_top=tail_replay_fn(model, base, delta_vec=delta, freeze_heads=top_coords, freeze_mode="K"),
            freeze_V_top=tail_replay_fn(model, base, delta_vec=delta, freeze_heads=top_coords, freeze_mode="V"),
            freeze_out_rand=tail_replay_fn(model, base, delta_vec=delta, freeze_heads=rand_coords, freeze_mode="out"),
            freeze_Q_rand=tail_replay_fn(model, base, delta_vec=delta, freeze_heads=rand_coords, freeze_mode="Q"),
            ablate_1d=tail_replay_fn(model, base, ablate_u=u_t, ablate_c=c_t),
            ablate_orth=tail_replay_fn(model, base, ablate_u=u_orth_t, ablate_c=c_t),
        )

        for k in INTERVENTIONS:
            ob = score_candidates(logits_map[k], cands, g_idx, d_idx)
            ok_by_cond[k].append(ob["ok"])
            margin_by_cond[k].append(ob["margin"])

        del base
        if (ci + 1) % 32 == 0 or (ci + 1) == n_conf:
            print(f"Progress {arch_name}: {ci + 1}/{n_conf} confirmatory cases ({time.time() - t0:.1f}s)", flush=True)

    # Quick inline summary for logs
    nat_m = float(np.mean(margin_by_cond["native"]))
    d_st = float(np.mean(margin_by_cond["steer"]) - nat_m)

    def _med_pct(k):
        dk = float(np.mean(margin_by_cond[k]) - nat_m)
        return float(100.0 * (1.0 - dk / d_st)) if abs(d_st) > 1e-6 else 0.0

    elapsed = round(time.time() - t0, 1)
    print(
        f"Verified {arch_name} (n={n_conf}, {elapsed:.1f}s): sel={100*np.mean(sel_ok_list):.1f}% | "
        f"native={100*np.mean(ok_by_cond['native']):.1f}% -> steer={100*np.mean(ok_by_cond['steer']):.1f}% "
        f"(Δm={d_st:+.3f}) | Med% Out={_med_pct('freeze_out_top'):.1f}% "
        f"Q={_med_pct('freeze_Q_top'):.1f}% K={_med_pct('freeze_K_top'):.1f}% V={_med_pct('freeze_V_top'):.1f}% | "
        f"Rand Out={_med_pct('freeze_out_rand'):.1f}% Q={_med_pct('freeze_Q_rand'):.1f}% | "
        f"1D-abl Δm={float(np.mean(margin_by_cond['ablate_1d']) - nat_m):+.3f} "
        f"(orth {float(np.mean(margin_by_cond['ablate_orth']) - nat_m):+.3f})",
        flush=True,
    )

    return dict(
        arch_name=arch_name,
        b_dial1=b_d1,
        b_dial2=b_d2,
        beta=beta,
        token_variant=chosen_var,
        token_map=tok_map,
        variant_scores=var_scores,
        v_norm=v_norm,
        top_heads=list(top_names),
        top_coords=[[b, h] for b, h in top_coords],
        rand_heads=list(rand_names),
        rand_coords=[[b, h] for b, h in rand_coords],
        arch_info=arch_info,
        sham_checks=sham_checks,
        all_shams_ok=all(sham_checks.values()) and len(sham_checks) == 5,
        n_discovery=n_disc,
        n_confirmatory=n_conf,
        n_subjects=n_conf // 2,
        sel_inf_mis_acc=float(np.mean(sel_ok_list)),
        elapsed_seconds=elapsed,
        per_case=dict(
            subject_ids=subject_ids,
            trusted_is_first=trusted_is_first_list,
            sel_ok=sel_ok_list,
            ok=ok_by_cond,
            margin=margin_by_cond,
        ),
    )


def run_stage_31c_qwen(model, tok, plan, device, b_dial1=None, b_dial2=None,
                       top_coords=None, rand_coords=None, top_names=None, rand_names=None):
    qcfg = plan["qwen"]
    b_d1 = int(b_dial1 if b_dial1 is not None else qcfg["b_dial1"])
    b_d2 = int(b_dial2 if b_dial2 is not None else qcfg["b_dial2"])
    t_coords = top_coords if top_coords is not None else qcfg["top_coords"]
    r_coords = rand_coords if rand_coords is not None else qcfg["rand_coords"]
    t_names = top_names if top_names is not None else qcfg["top_heads"]
    r_names = rand_names if rand_names is not None else qcfg["rand_heads"]
    sys_prompt = plan["sys_prompt"]

    def encode_qwen(raw_prompt):
        text = format_qwen_chat_prompt(raw_prompt, sys_prompt=sys_prompt)
        return tok.encode(text, add_special_tokens=False)

    arch_info = _qwen_gqa_info(model, t_coords)
    res = _run_model_31c(
        arch_name="qwen",
        model=model,
        tok=tok,
        plan=plan,
        device=device,
        b_dial1=b_d1,
        b_dial2=b_d2,
        top_coords=t_coords,
        rand_coords=r_coords,
        top_names=t_names,
        rand_names=r_names,
        encode_fn=encode_qwen,
        capture_disc_fn=capture_qwen_disc,
        capture_tail_fn=capture_qwen_tail,
        tail_replay_fn=tail_replay_qwen,
        force_leading_space=False,
        arch_info=arch_info,
        orth_seed=313701,
    )
    res["model_id"] = qcfg["model_id"]
    res["prompt_format"] = qcfg["prompt_format"]
    return res


def run_stage_31c_pythia(model, tok, plan, device, b_dial1=None, b_dial2=None,
                         top_coords=None, rand_coords=None, top_names=None, rand_names=None):
    pcfg = plan["pythia"]
    b_d1 = int(b_dial1 if b_dial1 is not None else pcfg["b_dial1"])
    b_d2 = int(b_dial2 if b_dial2 is not None else pcfg["b_dial2"])
    t_coords = top_coords if top_coords is not None else pcfg["top_coords"]
    r_coords = rand_coords if rand_coords is not None else pcfg["rand_coords"]
    t_names = top_names if top_names is not None else pcfg["top_heads"]
    r_names = rand_names if rand_names is not None else pcfg["rand_heads"]

    def encode_pythia(raw_prompt):
        return tok.encode(raw_prompt, add_special_tokens=False)

    arch_info = _pythia_mha_info(model, t_coords)
    res = _run_model_31c(
        arch_name="pythia",
        model=model,
        tok=tok,
        plan=plan,
        device=device,
        b_dial1=b_d1,
        b_dial2=b_d2,
        top_coords=t_coords,
        rand_coords=r_coords,
        top_names=t_names,
        rand_names=r_names,
        encode_fn=encode_pythia,
        capture_disc_fn=capture_pythia_disc,
        capture_tail_fn=capture_pythia_tail,
        tail_replay_fn=tail_replay_pythia,
        force_leading_space=True,
        arch_info=arch_info,
        orth_seed=313702,
    )
    res["model_id"] = pcfg["model_id"]
    res["revision"] = pcfg["revision"]
    res["commit"] = pcfg["commit"]
    res["prompt_format"] = pcfg["prompt_format"]
    return res


def _free_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def load_qwen(qcfg, device):
    model_id = qcfg["model_id"]
    print(f"Fetching/loading {model_id}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    kw = dict(torch_dtype=dtype, low_cpu_mem_usage=True, attn_implementation="sdpa", trust_remote_code=False)
    if device.type == "cuda":
        model = AutoModelForCausalLM.from_pretrained(model_id, device_map={"": 0}, **kw).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kw).to(device).eval()
    print(
        f"Loaded {model_id}: {len(model.model.layers)}L, H={int(model.config.hidden_size)}, "
        f"Q={int(model.config.num_attention_heads)}, KV={int(model.config.num_key_value_heads)}",
        flush=True,
    )
    return model, tok


def load_pythia(pcfg, device):
    model_id = pcfg["model_id"]
    rev = pcfg.get("commit") or pcfg["revision"]
    print(f"Fetching/loading {model_id} (rev={pcfg['revision']})...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, revision=rev, trust_remote_code=False)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    kw = dict(
        revision=rev, torch_dtype=dtype, low_cpu_mem_usage=True,
        attn_implementation="sdpa", trust_remote_code=False,
    )
    if device.type == "cuda":
        model = AutoModelForCausalLM.from_pretrained(model_id, device_map={"": 0}, **kw).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kw).to(device).eval()
    print(
        f"Loaded {model_id} ({pcfg['revision']}): {len(model.gpt_neox.layers)}L, "
        f"H={int(model.config.hidden_size)}, heads={int(model.config.num_attention_heads)}",
        flush=True,
    )
    return model, tok


def main():
    t_total = time.time()
    root = Path(os.environ.get("PHASE31C_ROOT", "/content/phase31-31c"))
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    plan = json.loads((root / "plan.json").read_text(encoding="utf8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Run Qwen2.5-3B-Instruct [chat] first (~1.5-2 min on T4), then free VRAM completely
    model_q, tok_q = load_qwen(plan["qwen"], device)
    try:
        qwen_res = run_stage_31c_qwen(model_q, tok_q, plan, device)
    finally:
        del model_q, tok_q
        _free_vram()

    # 2. Run Pythia-6.9B step 143,000 second (~4-4.5 min on T4)
    model_p, tok_p = load_pythia(plan["pythia"], device)
    try:
        pythia_res = run_stage_31c_pythia(model_p, tok_p, plan, device)
    finally:
        del model_p, tok_p
        _free_vram()

    elapsed_total = round(time.time() - t_total, 1)
    results = dict(
        stage=plan["stage"],
        interventions=list(INTERVENTIONS),
        models=dict(
            pythia=pythia_res,
            qwen=qwen_res,
        ),
        all_shams_ok=bool(pythia_res["all_shams_ok"] and qwen_res["all_shams_ok"]),
        elapsed_seconds=elapsed_total,
    )

    res_bytes = json.dumps(results, indent=2, sort_keys=True).encode("utf8")
    (raw / "results.json").write_bytes(res_bytes)

    rt = dict(
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        dtype="float16" if torch.cuda.is_available() else "float32",
        torch_version=torch.__version__,
        transformers_version=transformers.__version__,
        elapsed_seconds=elapsed_total,
        pythia_elapsed_seconds=pythia_res["elapsed_seconds"],
        qwen_elapsed_seconds=qwen_res["elapsed_seconds"],
        results_sha256=hashlib.sha256(res_bytes).hexdigest(),
    )
    (raw / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")
    print(f"Verified Stage 31C complete in {elapsed_total:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
