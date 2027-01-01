"""Stage 31I GPU runner: All-Position Full-Sequence Q / K / V / KV Mediation Test
on `Qwen/Qwen2.5-3B-Instruct [chat]` (Qwen2 GQA: 36L, 16 Q heads, 2 KV heads,
head_dim=128, Dial 1 = B22, Dial 2 = B28, downstream B29..B36, `use_cache=False`).

Implements an exact per-head post-`repeat_kv` intervention inside a lightweight
wrapped `Qwen2Attention.forward` ONLY for target downstream layers `B29..B36`:
  - `Q` freeze replaces `query_states[0, h, :, :]` (post-RoPE, all positions 0..T-1)
  - `K` freeze replaces `key_states[0, h, :, :]` (AFTER `repeat_kv`, strictly head h out of 16!)
  - `V` freeze replaces `value_states[0, h, :, :]` (AFTER `repeat_kv`, strictly head h out of 16!)
  - `Out` freeze replaces `attn_output[0, :, h, :]` (pre-`o_proj`, all positions 0..T-1)

Verifies all 7 bit-exact `torch.equal` shams on confirmatory case 0 using
`sdpa_kernel(SDPBackend.MATH)`:
  1. `wrapped_noop_vs_stock` : wrapped attention (`mode=None`) == stock `Qwen2Attention.forward`
  2. `fullseq_zero`          : `B29..B36` replay with `delta=None` == `native`
  3. `freeze_Out_zero`       : `steer=0` + `freeze_Top8_Out` == `native`
  4. `freeze_Q_zero`         : `steer=0` + `freeze_Top8_Q` == `native`
  5. `freeze_K_zero`         : `steer=0` + `freeze_Top8_K` == `native`
  6. `freeze_V_zero`         : `steer=0` + `freeze_Top8_V` == `native`
  7. `freeze_KV_zero`        : `steer=0` + `freeze_Top8_KV` == `native`

Three steering regimes evaluated on 64 unopened confirmatory `inf_mis` subjects (`n = 64`):
  - `R1_last`       : add s * 1.5 * v_B28 at final token T-1 only
  - `R2_all_pos`    : add s * 1.5 * v_B28 at ALL token positions 0..T-1 simultaneously
  - `R3_query_span` : add s * 1.5 * v_B28 across the final `Item:` / `Question:` query span [q_start..T-1]
"""
from contextlib import ExitStack, contextmanager, nullcontext
import gc
import hashlib
import json
import os
from pathlib import Path
from random import Random
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

REGIMES = ("R1_last", "R2_all_pos", "R3_query_span")
STEERED_CONDITIONS = (
    "steer_only",
    "freeze_Top8_Out",
    "freeze_Top8_Q",
    "freeze_Top8_K",
    "freeze_Top8_V",
    "freeze_Top8_KV",
    "freeze_Rand8_Out",
    "freeze_Rand8_Q",
)
CONDITIONS = ("native",) + STEERED_CONDITIONS

REGIME_TO_POS_MODE = {
    "R1_last": "last",
    "R2_all_pos": "all",
    "R3_query_span": "query_span",
}

FREEZE_MODE_COMPS = {
    "Q": ("Q",),
    "K": ("K",),
    "V": ("V",),
    "KV": ("K", "V"),
}


def _math_sdpa_ctx():
    try:
        return sdpa_kernel(SDPBackend.MATH)
    except Exception:
        return nullcontext()


def _qwen_head_dim(model):
    return int(getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads))


def head_name(b, h):
    return f"B{int(b)}H{int(h)}"


def compute_query_start_idx(tok, formatted_prompt, full_ids=None):
    """Compute exact token index where the final `Item:` (or `Question:`) query block begins.

    Uses the tokenizer on the prefix strictly before the final `\\n\\nItem:` (or
    `\\n\\nQuestion:`), then takes the longest common token prefix with `full_ids`
    so the boundary stays exact even under BPE merges across newlines.
    """
    pos = -1
    marker_len = 0
    for marker in ("\n\nItem:", "\n\nQuestion:"):
        p = formatted_prompt.rfind(marker)
        if p != -1:
            pos = p
            marker_len = 2  # skip leading "\n\n", point to 'I' or 'Q'
            break
    assert pos != -1, "Prompt missing final '\\n\\nItem:' or '\\n\\nQuestion:' query block marker"
    item_char_start = pos + marker_len
    prefix_str = formatted_prompt[:item_char_start]

    if full_ids is None:
        full_ids = tok.encode(formatted_prompt, add_special_tokens=False)
    prefix_ids = tok.encode(prefix_str, add_special_tokens=False)

    lcp = 0
    lim = min(len(full_ids), len(prefix_ids))
    while lcp < lim and full_ids[lcp] == prefix_ids[lcp]:
        lcp += 1

    assert 0 < lcp < len(full_ids), (
        f"Invalid query_start_idx={lcp} for len(full_ids)={len(full_ids)}, len(prefix_ids)={len(prefix_ids)}"
    )
    return int(lcp)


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


def select_token_variant_on_discovery(disc_logits_im, disc_cases, variants):
    """Lock candidate color token surface form strictly on discovery inf_mis logits."""
    variant_scores = {}
    for vname, tmap in variants.items():
        mx_vals = []
        for lg, c in zip(disc_logits_im, disc_cases):
            cands = [tmap[w] for w in c["options"]]
            mx_vals.append(max(float(lg[cid].item()) for cid in cands))
        variant_scores[vname] = float(np.mean(mx_vals))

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


def head_rmsnorm_dla(model, b, h, head_vec, h_pre_norm, gold_id, draft_id):
    """Exact first-order Qwen2RMSNorm Direct Logit Attribution (NO mean centering)."""
    hdim = _qwen_head_dim(model)
    sl = slice(int(h) * hdim, (int(h) + 1) * hdim)
    o_proj = model.model.layers[int(b) - 1].self_attn.o_proj
    w_o = o_proj.weight[:, sl].detach().float()
    contrib = w_o @ head_vec.to(w_o.device).float()

    norm = model.model.norm
    eps = float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6)))
    h_pn = h_pre_norm.to(w_o.device).float()
    rms = torch.sqrt(h_pn.pow(2).mean() + eps)
    normed = (contrib / rms) * norm.weight.detach().to(w_o.device).float()

    w_u = model.get_output_embeddings().weight.detach().to(w_o.device).float()
    diff_u = w_u[int(gold_id)] - w_u[int(draft_id)]
    return float((normed @ diff_u).item())


def _qwen_gqa_info(model, b_start):
    n_l = len(model.model.layers)
    n_q = int(model.config.num_attention_heads)
    n_kv = int(getattr(model.config, "num_key_value_heads", n_q))
    hdim = _qwen_head_dim(model)
    return dict(
        architecture="Qwen2-GQA",
        num_layers=n_l,
        num_q_heads=n_q,
        num_kv_heads=n_kv,
        gqa_group_size=n_q // n_kv,
        head_dim=hdim,
        patched_layers=f"B{b_start}..B{n_l}",
        intervention_design=(
            f"Per-head post-repeat_kv intervention inside wrapped Qwen2Attention.forward "
            f"on layers B{b_start}..B{n_l}: Q is frozen post-RoPE at query_states[:, h, :, :], "
            f"K and V are frozen AFTER repeat_kv(n_rep={n_q // n_kv}) at key_states[:, h, :, :] "
            f"and value_states[:, h, :, :] (strictly 1 of {n_q} heads, zero leakage to the "
            f"{n_q // n_kv - 1} other Q heads sharing the KV group), and Out is frozen at "
            f"attn_output[:, :, h, :] before o_proj across ALL token positions 0..T-1."
        ),
    )


# =============================================================================
# QWEN2 PER-HEAD POST-repeat_kv ATTENTION WRAPPER (B29..B36 ONLY)
# =============================================================================

@contextmanager
def patch_qwen_gqa_layers(model, b_start, ctrl):
    """Temporarily wrap `Qwen2Attention.forward` on layers `b_start..L` to enable
    strict 1-head-out-of-16 post-`repeat_kv` Q / K / V / KV / Out capture & freezing.

    `ctrl` is a mutable dict with keys:
      - `mode`: None | "capture" | "Q" | "K" | "V" | "KV" | "out"
      - `heads_by_b`: dict[int -> list[int]] (target head indices out of `num_attention_heads`)
      - `store`: dict with `q_vecs`, `k_vecs`, `v_vecs`, `out_vecs` (populated in capture, read in freeze)
      - `capture_all_last_out`: optional dict[(b, h) -> tensor[head_dim]] for discovery DLA scan
      - `capture_attn_out_by_b`: optional dict[int -> tensor[1, T, n_heads, head_dim]] for unit tests
    """
    layers = model.model.layers
    n_layers = len(layers)
    saved = {}

    def _make_wrapped_forward(attn, b):
        def wrapped_forward(
            hidden_states,
            position_embeddings,
            attention_mask,
            past_key_values=None,
            **kwargs,
        ):
            assert past_key_values is None, "Stage 31I wrapped Qwen2Attention requires use_cache=False (past_key_values=None)"
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, attn.head_dim)

            query_states = attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            key_states = attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            value_states = attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

            # Expand KV heads from num_key_value_heads (2) -> num_attention_heads (16)
            # so K and V interventions are 100% head-specific (strictly 1 of 16 heads)!
            key_states = repeat_kv(key_states, attn.num_key_value_groups)
            value_states = repeat_kv(value_states, attn.num_key_value_groups)

            mode = ctrl.get("mode", None)
            target_hs = ctrl.get("heads_by_b", {}).get(b, ())
            store = ctrl.get("store", None)

            if mode == "capture" and target_hs and store is not None:
                for h in target_hs:
                    store["q_vecs"][(b, h)] = query_states[0, h, :, :].detach().clone()
                    store["k_vecs"][(b, h)] = key_states[0, h, :, :].detach().clone()
                    store["v_vecs"][(b, h)] = value_states[0, h, :, :].detach().clone()
            elif mode in FREEZE_MODE_COMPS and target_hs and store is not None:
                comps = FREEZE_MODE_COMPS[mode]
                if "Q" in comps:
                    query_states = query_states.clone()
                    for h in target_hs:
                        query_states[0, h, :, :] = store["q_vecs"][(b, h)].to(
                            query_states.device, query_states.dtype
                        )
                if "K" in comps:
                    key_states = key_states.clone()
                    for h in target_hs:
                        key_states[0, h, :, :] = store["k_vecs"][(b, h)].to(
                            key_states.device, key_states.dtype
                        )
                if "V" in comps:
                    value_states = value_states.clone()
                    for h in target_hs:
                        value_states[0, h, :, :] = store["v_vecs"][(b, h)].to(
                            value_states.device, value_states.dtype
                        )

            q_length = query_states.shape[2]
            is_causal = q_length > 1 and attention_mask is None and getattr(attn, "is_causal", True)
            attn_output = F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                attn_mask=attention_mask,
                dropout_p=0.0 if not attn.training else attn.attention_dropout,
                scale=attn.scaling,
                is_causal=is_causal,
            )
            attn_output = attn_output.transpose(1, 2).contiguous()  # [B, T, n_heads, head_dim]

            if mode == "capture" and target_hs and store is not None:
                for h in target_hs:
                    store["out_vecs"][(b, h)] = attn_output[0, :, h, :].detach().clone()
            elif mode == "out" and target_hs and store is not None:
                attn_output = attn_output.clone()
                for h in target_hs:
                    attn_output[0, :, h, :] = store["out_vecs"][(b, h)].to(
                        attn_output.device, attn_output.dtype
                    )

            cap_all_last = ctrl.get("capture_all_last_out", None)
            if cap_all_last is not None:
                n_h = attn_output.shape[2]
                for h in range(n_h):
                    cap_all_last[(b, h)] = attn_output[0, -1, h, :].detach().clone()

            cap_full_out = ctrl.get("capture_attn_out_by_b", None)
            if cap_full_out is not None:
                cap_full_out[b] = attn_output.detach().clone()

            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            attn_output = attn.o_proj(attn_output)
            return attn_output, None

        return wrapped_forward

    try:
        for b in range(int(b_start), n_layers + 1):
            attn = layers[b - 1].self_attn
            saved[b] = attn.forward
            attn.forward = _make_wrapped_forward(attn, b)
        yield ctrl
    finally:
        for b, orig_fn in saved.items():
            layers[b - 1].self_attn.forward = orig_fn


# =============================================================================
# QWEN2 DISCOVERY & FULL-SEQUENCE B29..B36 CAPTURE / REPLAY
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
def capture_qwen_fullseq(model, ids_tensor, b_start, capture_blocks=(), capture_heads=None):
    """Run B1..L ONCE natively (`use_cache=False`) under the wrapped GQA attention,
    capturing:
      1. Native full-sequence `layer_in[b_start]` (`[1, T, H]`) and `layer_args`/`layer_kwargs`
         for layers `b_start..L` (including `position_embeddings`, `attention_mask`, etc.).
      2. Native final-token hidden states for `capture_blocks` (e.g., B22 for Selector).
      3. Native full-sequence per-head post-RoPE `q_vecs`, post-`repeat_kv` `k_vecs`/`v_vecs`,
         and pre-`o_proj` `out_vecs` (each `[T, head_dim]`) for all `capture_heads`.
    """
    layers = model.model.layers
    n_layers = len(layers)
    seq_len = int(ids_tensor.shape[1])
    assert seq_len >= 2, "Prompt must have at least 2 tokens"

    states = {}
    store = dict(q_vecs={}, k_vecs={}, v_vecs={}, out_vecs={})
    layer_in, layer_args, layer_kwargs = {}, {}, {}

    def save_out(b):
        def hook(_m, _args, out):
            h = out[0] if isinstance(out, tuple) else out
            states[b] = h[0, -1].detach().clone()
        return hook

    def make_pre(b):
        def hook(_m, args, kwargs):
            if b == b_start:
                layer_in[b] = args[0].detach().clone()
            layer_args[b] = args[1:]
            layer_kwargs[b] = kwargs.copy()
        return hook

    heads_by_b = {}
    if capture_heads:
        for b, h in capture_heads:
            heads_by_b.setdefault(int(b), []).append(int(h))

    ctrl = dict(
        mode="capture" if heads_by_b else None,
        heads_by_b=heads_by_b,
        store=store,
    )

    with _math_sdpa_ctx(), patch_qwen_gqa_layers(model, b_start, ctrl), ExitStack() as stack:
        for b in range(b_start, n_layers + 1):
            stack.callback(layers[b - 1].register_forward_pre_hook(make_pre(b), with_kwargs=True).remove)
        for b in sorted(set(capture_blocks)):
            stack.callback(layers[b - 1].register_forward_hook(save_out(b)).remove)
        logits = model(ids_tensor, use_cache=False).logits[0, -1].float()

    return dict(
        logits=logits,
        seq_len=seq_len,
        states=states,
        q_vecs=store["q_vecs"],
        k_vecs=store["k_vecs"],
        v_vecs=store["v_vecs"],
        out_vecs=store["out_vecs"],
        b_start=b_start,
        layer_in=layer_in,
        layer_args=layer_args,
        layer_kwargs=layer_kwargs,
    )


@torch.inference_mode()
def fullseq_replay_qwen(
    model,
    base,
    delta_vec=None,
    ablate_u=None,
    ablate_c=None,
    pos_mode="last",
    query_start_idx=None,
    freeze_heads=None,
    freeze_mode=None,
    return_dla_extras=False,
    capture_attn_out_by_b=None,
):
    """100% exact full-sequence Qwen2 replay from `base['b_start']..L` (`use_cache=False`).

    `pos_mode`:
      - 'last'       : apply steering/ablation to hidden[0, -1] ONLY (`R1_last`)
      - 'all'        : apply steering to hidden[0, :] (`R2_all_pos`)
      - 'query_span' : apply steering to hidden[0, query_start_idx:] (`R3_query_span`)

    `freeze_mode`: None | 'out' | 'Q' | 'K' | 'V' | 'KV'
      Replaces the specified component for each target head `h` (strictly 1 of 16,
      post-`repeat_kv` for K/V) across ALL token positions `0..T-1` with native.
    """
    net = model.model
    layers = net.layers
    n_layers = len(layers)
    b_start = int(base["b_start"])

    hidden = base["layer_in"][b_start].clone()  # [1, T, H]

    if delta_vec is not None:
        dv = delta_vec.to(hidden.device).double()
        if pos_mode == "last":
            hidden[0, -1] = (hidden[0, -1].double() + dv).to(hidden.dtype)
        elif pos_mode == "all":
            hidden[0, :] = (hidden[0, :].double() + dv.unsqueeze(0)).to(hidden.dtype)
        elif pos_mode == "query_span":
            assert query_start_idx is not None and 0 <= int(query_start_idx) < hidden.shape[1], (
                f"Invalid query_start_idx={query_start_idx} for T={hidden.shape[1]}"
            )
            qs = int(query_start_idx)
            hidden[0, qs:] = (hidden[0, qs:].double() + dv.unsqueeze(0)).to(hidden.dtype)
        else:
            raise ValueError(f"Unsupported pos_mode={pos_mode}")

    if ablate_u is not None:
        u = ablate_u.to(hidden.device).double()
        c = ablate_c.to(hidden.device).double()
        x = hidden[0, -1].double()
        hidden[0, -1] = (x - ((x - c) @ u) * u).to(hidden.dtype)

    freeze_by_b = {}
    if freeze_heads and freeze_mode is not None:
        assert freeze_mode in ("out", "Q", "K", "V", "KV"), f"Unsupported freeze_mode={freeze_mode}"
        for b, h in freeze_heads:
            b, h = int(b), int(h)
            assert b >= b_start, f"freeze_heads must be >= {b_start}, got B{b}H{h}"
            freeze_by_b.setdefault(b, []).append(h)

    cap_all_last = {} if return_dla_extras else None
    ctrl = dict(
        mode=freeze_mode if freeze_by_b else None,
        heads_by_b=freeze_by_b,
        store=base,
        capture_all_last_out=cap_all_last,
        capture_attn_out_by_b=capture_attn_out_by_b,
    )

    with _math_sdpa_ctx(), patch_qwen_gqa_layers(model, b_start, ctrl):
        for b in range(b_start, n_layers + 1):
            y = layers[b - 1](hidden, *base["layer_args"][b], **base["layer_kwargs"][b])
            hidden = y[0] if isinstance(y, tuple) else y

        h_pre_norm = hidden[0, -1].detach().float()
        normed = net.norm(hidden)
        out_head = model.get_output_embeddings()
        logits = out_head(normed)[0, -1].float()

    if return_dla_extras:
        return logits, cap_all_last, h_pre_norm
    return logits


# =============================================================================
# STAGE 31I ENGINE (DISCOVERY LOCK + HEAD SCAN + CONFIRMATORY 3-REGIME Q/K/V/KV)
# =============================================================================

def run_stage_31i_qwen(
    model,
    tok,
    plan,
    device,
    b_dial1=None,
    b_dial2=None,
    top_k=None,
):
    t0 = time.time()
    n_layers = len(model.model.layers)
    n_heads = int(model.config.num_attention_heads)
    b_d1 = int(b_dial1 if b_dial1 is not None else plan["b_dial1"])
    b_d2 = int(b_dial2 if b_dial2 is not None else plan["b_dial2"])
    b_start = b_d2 + 1
    beta = float(plan["beta"])
    pool = list(plan["pool"])
    k_sel_req = int(top_k if top_k is not None else plan.get("top_k", 8))
    rand8_seed = int(plan.get("rand8_seed", 319901))

    cases = plan["cases"]
    n_disc = int(plan["discovery_cases"])
    disc_cases = cases[:n_disc]
    conf_cases = cases[n_disc:]
    n_conf = len(conf_cases)
    disc_pos = np.array([c["trusted_is_first"] for c in disc_cases])

    tok_variants = resolve_color_token_variants(tok, pool)
    cap_blocks = (b_d1, b_d2)

    # -------------------------------------------------------------------------
    # Phase A: Discovery lock of Selector (B22), v_B28 & c_B28 (B28), token variant
    # -------------------------------------------------------------------------
    print(f"Phase A: Discovery lock on {n_disc} subjects (arms: inf_mis, inf_val)...", flush=True)
    disc_h = {b: {"inf_mis": [], "inf_val": []} for b in cap_blocks}
    disc_im_logits = []
    for c in disc_cases:
        for arm in ("inf_mis", "inf_val"):
            ids = tok.encode(c["prompts"][arm], add_special_tokens=False)
            ids_t = torch.tensor([ids], dtype=torch.long, device=device)
            lg_cpu, sts = capture_qwen_disc(model, ids_t, cap_blocks)
            for b in cap_blocks:
                disc_h[b][arm].append(sts[b])
            if arm == "inf_mis":
                disc_im_logits.append(lg_cpu)

    chosen_var, tok_map, var_scores = select_token_variant_on_discovery(
        disc_im_logits, disc_cases, tok_variants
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

    # -------------------------------------------------------------------------
    # Phase B: Discovery downstream head DLA scan (B29..B36) -> lock Top-8 & Rand-8
    # -------------------------------------------------------------------------
    all_down_heads = [(b, h) for b in range(b_start, n_layers + 1) for h in range(n_heads)]
    k_sel = min(k_sel_req, len(all_down_heads) // 2)
    print(
        f"Phase B: Discovery head DLA scan ({n_disc} inf_mis subjects, "
        f"{len(all_down_heads)} heads in B{b_start}..B{n_layers})...",
        flush=True,
    )
    disc_head_nat = {bh: [] for bh in all_down_heads}
    disc_head_st = {bh: [] for bh in all_down_heads}
    disc_head_ab = {bh: [] for bh in all_down_heads}

    for c in disc_cases:
        ids = tok.encode(c["prompts"]["inf_mis"], add_special_tokens=False)
        ids_t = torch.tensor([ids], dtype=torch.long, device=device)
        base = capture_qwen_fullseq(model, ids_t, b_start=b_start, capture_blocks=(b_d1,), capture_heads=None)
        h_d1 = base["states"][b_d1].float().cpu().numpy()
        s_dir = 1.0 if eval_score(h_d1, sel_d1) > 0.0 else -1.0
        cands = [tok_map[w] for w in c["options"]]
        gold_id = cands[int(c["gold_idx"])]
        draft_id = cands[int(c["draft_idx"])]

        _, cap_nat, h_pre_nat = fullseq_replay_qwen(model, base, return_dla_extras=True)
        _, cap_st, h_pre_st = fullseq_replay_qwen(
            model, base, delta_vec=(beta * s_dir) * v_t, pos_mode="last", return_dla_extras=True
        )
        _, cap_ab, h_pre_ab = fullseq_replay_qwen(
            model, base, ablate_u=u_t, ablate_c=c_t, return_dla_extras=True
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
            swing_steer_minus_ablate=sw_m,
        ))

    disc_head_table.sort(key=lambda r: (-r["swing_steer_minus_ablate"], r["block"], r["head_idx"]))
    top_coords = [(r["block"], r["head_idx"]) for r in disc_head_table[:k_sel]]
    top_names = [head_name(b, h) for b, h in top_coords]
    rem_pool = [bh for bh in all_down_heads if bh not in set(top_coords)]
    rand_coords = sorted(Random(rand8_seed).sample(rem_pool, k_sel))
    rand_names = [head_name(b, h) for b, h in rand_coords]
    assert set(top_coords).isdisjoint(set(rand_coords)), "Top-K and Rand-K heads must be disjoint"
    all_cap_heads = sorted(set(top_coords) | set(rand_coords))

    print(
        f"Locked Qwen (31I): tok_var={chosen_var} | B{b_d1}->B{b_d2} | ||v_B{b_d2}||={v_norm:.3f} | "
        f"Top-{k_sel}={','.join(top_names)} | Rand-{k_sel}={','.join(rand_names)}",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # Phase C: Confirmatory full-sequence B29..B36 evaluation across 3 regimes
    # -------------------------------------------------------------------------
    print(f"Phase C: Confirmatory evaluation ({n_conf} unopened subjects x 3 regimes x 8 interventions)...", flush=True)
    sham_checks = {}
    sham_max_abs_diff = {}
    native_ok = []
    native_margin = []
    ok_by_regime = {reg: {k: [] for k in STEERED_CONDITIONS} for reg in REGIMES}
    margin_by_regime = {reg: {k: [] for k in STEERED_CONDITIONS} for reg in REGIMES}
    sel_ok_list = []
    subject_ids = []
    trusted_is_first_list = []
    seq_lens = []
    query_start_idxs = []

    for ci, c in enumerate(conf_cases):
        cands = [tok_map[w] for w in c["options"]]
        g_idx = int(c["gold_idx"])
        d_idx = int(c["draft_idx"])
        prompt = c["prompts"]["inf_mis"]
        ids = tok.encode(prompt, add_special_tokens=False)
        q_start = compute_query_start_idx(tok, prompt, full_ids=ids)
        ids_t = torch.tensor([ids], dtype=torch.long, device=device)

        # Verify Sham #1: wrapped attention (mode=None) == stock Qwen2Attention.forward!
        if ci == 0:
            with _math_sdpa_ctx(), torch.inference_mode():
                lg_stock = model(ids_t, use_cache=False).logits[0, -1].float()
                ctrl_noop = dict(mode=None)
                with patch_qwen_gqa_layers(model, b_start, ctrl_noop):
                    lg_wrapped = model(ids_t, use_cache=False).logits[0, -1].float()
            diff_wrap = float((lg_wrapped - lg_stock).abs().max().item())
            assert torch.equal(lg_wrapped, lg_stock), f"31I wrapped_noop_vs_stock sham drift: max_abs_diff={diff_wrap}"
            sham_checks["wrapped_noop_vs_stock"] = True
            sham_max_abs_diff["wrapped_noop_vs_stock"] = diff_wrap

        base = capture_qwen_fullseq(
            model, ids_t, b_start=b_start, capture_blocks=(b_d1,), capture_heads=all_cap_heads
        )

        # Verify Shams #2..#7: fullseq_zero and steer=0 + freeze Out/Q/K/V/KV == native
        if ci == 0:
            lg_sh_zero = fullseq_replay_qwen(model, base, delta_vec=None)
            diff_z = float((lg_sh_zero - base["logits"]).abs().max().item())
            assert torch.equal(lg_sh_zero, base["logits"]), f"31I fullseq_zero sham drift: {diff_z}"
            sham_checks["fullseq_zero"] = True
            sham_max_abs_diff["fullseq_zero"] = diff_z

            for mode_lbl, sham_key in (
                ("out", "freeze_Out_zero"),
                ("Q", "freeze_Q_zero"),
                ("K", "freeze_K_zero"),
                ("V", "freeze_V_zero"),
                ("KV", "freeze_KV_zero"),
            ):
                lg_sh = fullseq_replay_qwen(
                    model, base, delta_vec=None, freeze_heads=top_coords, freeze_mode=mode_lbl
                )
                diff_m = float((lg_sh - base["logits"]).abs().max().item())
                assert torch.equal(lg_sh, base["logits"]), f"31I {sham_key} sham drift: {diff_m}"
                sham_checks[sham_key] = True
                sham_max_abs_diff[sham_key] = diff_m

            print(
                f"Verified all {len(sham_checks)} bit-exact torch.equal shams on case 0 "
                f"(max_abs_diff={max(sham_max_abs_diff.values()):.1e})!",
                flush=True,
            )

        h_d1 = base["states"][b_d1].float().cpu().numpy()
        s_sc = eval_score(h_d1, sel_d1)
        s_dir = 1.0 if s_sc > 0.0 else -1.0
        sel_ok_list.append(int((s_sc > 0.0) == bool(c["trusted_is_first"])))
        subject_ids.append(int(c["subject_id"]))
        trusted_is_first_list.append(int(c["trusted_is_first"]))
        seq_lens.append(int(len(ids)))
        query_start_idxs.append(int(q_start))

        ob_nat = score_candidates(base["logits"], cands, g_idx, d_idx)
        native_ok.append(ob_nat["ok"])
        native_margin.append(ob_nat["margin"])

        delta = (beta * s_dir) * v_t

        for reg in REGIMES:
            pmode = REGIME_TO_POS_MODE[reg]
            logits_map = dict(
                steer_only=fullseq_replay_qwen(
                    model, base, delta_vec=delta, pos_mode=pmode, query_start_idx=q_start
                ),
                freeze_Top8_Out=fullseq_replay_qwen(
                    model, base, delta_vec=delta, pos_mode=pmode, query_start_idx=q_start,
                    freeze_heads=top_coords, freeze_mode="out",
                ),
                freeze_Top8_Q=fullseq_replay_qwen(
                    model, base, delta_vec=delta, pos_mode=pmode, query_start_idx=q_start,
                    freeze_heads=top_coords, freeze_mode="Q",
                ),
                freeze_Top8_K=fullseq_replay_qwen(
                    model, base, delta_vec=delta, pos_mode=pmode, query_start_idx=q_start,
                    freeze_heads=top_coords, freeze_mode="K",
                ),
                freeze_Top8_V=fullseq_replay_qwen(
                    model, base, delta_vec=delta, pos_mode=pmode, query_start_idx=q_start,
                    freeze_heads=top_coords, freeze_mode="V",
                ),
                freeze_Top8_KV=fullseq_replay_qwen(
                    model, base, delta_vec=delta, pos_mode=pmode, query_start_idx=q_start,
                    freeze_heads=top_coords, freeze_mode="KV",
                ),
                freeze_Rand8_Out=fullseq_replay_qwen(
                    model, base, delta_vec=delta, pos_mode=pmode, query_start_idx=q_start,
                    freeze_heads=rand_coords, freeze_mode="out",
                ),
                freeze_Rand8_Q=fullseq_replay_qwen(
                    model, base, delta_vec=delta, pos_mode=pmode, query_start_idx=q_start,
                    freeze_heads=rand_coords, freeze_mode="Q",
                ),
            )
            for k in STEERED_CONDITIONS:
                ob = score_candidates(logits_map[k], cands, g_idx, d_idx)
                ok_by_regime[reg][k].append(ob["ok"])
                margin_by_regime[reg][k].append(ob["margin"])

        del base
        if (ci + 1) % 8 == 0 or (ci + 1) == n_conf:
            print(f"Progress qwen-31I: {ci + 1}/{n_conf} confirmatory subjects ({time.time() - t0:.1f}s)", flush=True)

    # Inline summary log per regime
    nat_m = float(np.mean(native_margin))
    elapsed = round(time.time() - t0, 1)
    for reg in REGIMES:
        d_st = float(np.mean(margin_by_regime[reg]["steer_only"]) - nat_m)

        def _med(k):
            dk = float(np.mean(margin_by_regime[reg][k]) - nat_m)
            return float(100.0 * (1.0 - dk / d_st)) if abs(d_st) > 1e-6 else 0.0

        print(
            f"Verified {reg} (n={n_conf}): steer={100*np.mean(ok_by_regime[reg]['steer_only']):.1f}% "
            f"(Δm={d_st:+.3f}) | Med% Out={_med('freeze_Top8_Out'):.1f}% "
            f"Q={_med('freeze_Top8_Q'):.1f}% K={_med('freeze_Top8_K'):.1f}% "
            f"V={_med('freeze_Top8_V'):.1f}% KV={_med('freeze_Top8_KV'):.1f}% | "
            f"Rand Q={_med('freeze_Rand8_Q'):.1f}% Out={_med('freeze_Rand8_Out'):.1f}%",
            flush=True,
        )

    return dict(
        model_id=plan["model_id"],
        prompt_format=plan["prompt_format"],
        b_dial1=b_d1,
        b_dial2=b_d2,
        b_start=b_start,
        beta=beta,
        token_variant=chosen_var,
        token_map=tok_map,
        variant_scores=var_scores,
        v_norm=v_norm,
        top_heads=top_names,
        top_coords=[[b, h] for b, h in top_coords],
        rand_heads=rand_names,
        rand_coords=[[b, h] for b, h in rand_coords],
        disc_head_top16=disc_head_table[:16],
        arch_info=_qwen_gqa_info(model, b_start),
        sham_checks=sham_checks,
        sham_max_abs_diff=sham_max_abs_diff,
        all_shams_ok=all(sham_checks.values()) and len(sham_checks) == 7,
        n_discovery=n_disc,
        n_confirmatory=n_conf,
        sel_inf_mis_acc=float(np.mean(sel_ok_list)),
        mean_seq_len=float(np.mean(seq_lens)),
        mean_query_start_idx=float(np.mean(query_start_idxs)),
        mean_query_span_len=float(np.mean([t - q for t, q in zip(seq_lens, query_start_idxs)])),
        elapsed_seconds=elapsed,
        per_case=dict(
            subject_ids=subject_ids,
            trusted_is_first=trusted_is_first_list,
            sel_ok=sel_ok_list,
            seq_len=seq_lens,
            query_start_idx=query_start_idxs,
            native=dict(ok=native_ok, margin=native_margin),
            regimes={
                reg: dict(ok=ok_by_regime[reg], margin=margin_by_regime[reg])
                for reg in REGIMES
            },
        ),
    )


def _free_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def load_qwen(model_id, device):
    print(f"Fetching/loading {model_id}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    kw = dict(
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        trust_remote_code=False,
    )
    if device.type == "cuda":
        model = AutoModelForCausalLM.from_pretrained(model_id, device_map={"": 0}, **kw).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kw).to(device).eval()
    print(
        f"Loaded {model_id}: {len(model.model.layers)}L, H={int(model.config.hidden_size)}, "
        f"Q_heads={int(model.config.num_attention_heads)}, KV_heads={int(model.config.num_key_value_heads)}, "
        f"head_dim={_qwen_head_dim(model)}",
        flush=True,
    )
    return model, tok


def main():
    t_total = time.time()
    root = Path(os.environ.get("PHASE31I_ROOT", "/content/phase31-31i"))
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    plan = json.loads((root / "plan.json").read_text(encoding="utf8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, tok = load_qwen(plan["model_id"], device)
    try:
        qwen_res = run_stage_31i_qwen(model, tok, plan, device)
    finally:
        del model, tok
        _free_vram()

    elapsed_total = round(time.time() - t_total, 1)
    results = dict(
        stage=plan["stage"],
        regimes=list(REGIMES),
        conditions=list(CONDITIONS),
        qwen=qwen_res,
        all_shams_ok=bool(qwen_res["all_shams_ok"]),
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
        qwen_elapsed_seconds=qwen_res["elapsed_seconds"],
        results_sha256=hashlib.sha256(res_bytes).hexdigest(),
    )
    (raw / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")
    print(f"Verified Stage 31I complete in {elapsed_total:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
