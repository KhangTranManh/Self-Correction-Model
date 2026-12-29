"""Stage 31E GPU runner: All-Position Full-Sequence Q / K / V / KV Mediation Test
on EleutherAI/pythia-6.9b (revision="step143000").

Runs 100% exact full-sequence replay from B15..B32 (use_cache=False, NO KV-cache
shortcut!) so that K and V of ALL prefix table/audit tokens are also steered under
R2_all_pos and R3_query_span.

Three steering regimes evaluated on 64 unopened confirmatory inf_mis cases
(32 paired subjects x 2 trusted orders):
  1. R1_last_token : add s * 1.5 * v_B14 at hidden[0, -1] ONLY (replicates 31C)
  2. R2_all_pos    : add s * 1.5 * v_B14 at hidden[0, :] (ALL positions 0..T-1)
  3. R3_query_span : add s * 1.5 * v_B14 at hidden[0, query_start_idx:] (final "Item:" block)

For each regime, evaluates 8 steered conditions + shared native:
  - steer
  - freeze_out_top   (freeze pre-attention.dense slice at ALL positions 0..T-1)
  - freeze_Q_top     (freeze Q in attention.query_key_value at ALL positions 0..T-1)
  - freeze_K_top     (freeze K in attention.query_key_value at ALL positions 0..T-1)
  - freeze_V_top     (freeze V in attention.query_key_value at ALL positions 0..T-1)
  - freeze_KV_top    (freeze K & V in attention.query_key_value at ALL positions 0..T-1)
  - freeze_Q_rand    (freeze Q of disjoint Rand-7 at ALL positions 0..T-1)
  - freeze_out_rand  (freeze pre-attention.dense of disjoint Rand-7 at ALL positions 0..T-1)

Verifies all 6 bit-exact torch.equal shams on case 0 (fullseq_zero, freeze_out_top_zero,
freeze_Q_top_zero, freeze_K_top_zero, freeze_V_top_zero, freeze_KV_top_zero) using
sdpa_kernel(SDPBackend.MATH) and model.get_output_embeddings().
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

REGIMES = ("R1_last_token", "R2_all_pos", "R3_query_span")
STEERED_CONDITIONS = (
    "steer",
    "freeze_out_top",
    "freeze_Q_top",
    "freeze_K_top",
    "freeze_V_top",
    "freeze_KV_top",
    "freeze_Q_rand",
    "freeze_out_rand",
)
CONDITIONS = ("native",) + STEERED_CONDITIONS

QKV_COMP_INDEX = {"Q": 0, "K": 1, "V": 2}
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


def compute_query_start_idx(tok, prompt, full_ids=None):
    """Compute exact token index where the final `Item:` query block begins.

    Uses the tokenizer on the prefix strictly before the final `\\n\\nItem:`
    (keeping the `\\n\\n` in the prefix so the query span starts at `Item:`),
    then takes the longest common token prefix with `full_ids` to remain exact
    even if a BPE tokenizer merges across the boundary.
    """
    marker = "\n\nItem:"
    pos = prompt.rfind(marker)
    assert pos != -1, "Prompt missing final '\\n\\nItem:' query block marker"
    item_char_start = pos + 2  # points to 'I' in final "Item:"
    prefix_str = prompt[:item_char_start]

    if full_ids is None:
        full_ids = tok.encode(prompt, add_special_tokens=False)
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


def select_token_variant_on_discovery(disc_logits_im, disc_cases, variants, force_leading_space=True):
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


def _pythia_head_size(model):
    return int(model.config.hidden_size // model.config.num_attention_heads)


def _pythia_allpos_info(model):
    n_h = int(model.config.num_attention_heads)
    return dict(
        architecture="MHA",
        num_q_heads=n_h,
        num_kv_heads=n_h,
        gqa_group_size=1,
        qkv_layout="interleaved [B, T, num_heads, 3, head_size] on attention.query_key_value",
        rotary_note=(
            "GPT-NeoX applies rotary position embeddings (RoPE) deterministically per token "
            "position AFTER attention.query_key_value, so freezing Q/K/V slices in the "
            "query_key_value output at all positions 0..T-1 is 100% exact."
        ),
        note=(
            f"Pythia-6.9B (GPTNeoX) uses full MHA ({n_h} Q = {n_h} K = {n_h} V heads) with "
            "full-sequence B15..B32 replay (use_cache=False, zero KV-cache shortcut). Under "
            "R2_all_pos (steering all positions 0..T-1) and R3_query_span (steering final "
            "Item: query span), K and V of prefix tokens are steered alongside Q, enabling "
            "an unconfounded causal test of Q vs K vs V vs KV mediation."
        ),
    )


# =============================================================================
# PYTHIA (GPT-NeoX) DISCOVERY & FULL-SEQUENCE B15..B32 CAPTURE / REPLAY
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
def capture_pythia_fullseq(model, ids_tensor, b_start, capture_blocks=(), capture_heads=None):
    """Run B1..L ONCE natively (use_cache=False), capturing:
      1. Native full-sequence `layer_in[b_start]` ([1, T, H]) and `layer_args`/`layer_kwargs`
         for layers `b_start..L` (including `position_embeddings`, `attention_mask`, etc.).
      2. Native final-token hidden states for `capture_blocks` (e.g., B12 for Selector).
      3. Native full-sequence per-head Q/K/V projections (`[T, head_size]`) from
         `attention.query_key_value` and pre-`attention.dense` outputs (`[T, head_size]`)
         for all `capture_heads`.
    """
    layers = model.gpt_neox.layers
    n_layers = len(layers)
    n_heads = int(model.config.num_attention_heads)
    hsize = _pythia_head_size(model)
    seq_len = int(ids_tensor.shape[1])
    assert seq_len >= 2, "Prompt must have at least 2 tokens"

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
            if b == b_start:
                layer_in[b] = args[0].detach().clone()
            layer_args[b] = args[1:]
            layer_kwargs[b] = kwargs.copy()
        return hook

    def make_out_cap(b, hs):
        def hook(_m, args):
            x = args[0]  # [1, T, H]
            for h in hs:
                sl = slice(h * hsize, (h + 1) * hsize)
                out_vecs[(b, h)] = x[0, :, sl].detach().clone()
        return hook

    def make_qkv_cap(b, hs):
        def hook(_m, _args, out):
            # Verified GPTNeoXAttention interleaved layout: [B, T, n_heads, 3, head_size]
            qkv = out.view(*out.shape[:-1], n_heads, 3, hsize)
            for h in hs:
                qkv_vecs[(b, h, "Q")] = qkv[0, :, h, 0, :].detach().clone()
                qkv_vecs[(b, h, "K")] = qkv[0, :, h, 1, :].detach().clone()
                qkv_vecs[(b, h, "V")] = qkv[0, :, h, 2, :].detach().clone()
        return hook

    by_block = {}
    if capture_heads:
        for b, h in capture_heads:
            by_block.setdefault(int(b), []).append(int(h))

    with _math_sdpa_ctx(), ExitStack() as stack:
        for b in range(b_start, n_layers + 1):
            stack.callback(layers[b - 1].register_forward_pre_hook(make_pre(b), with_kwargs=True).remove)
        for b in sorted(set(capture_blocks)):
            stack.callback(layers[b - 1].register_forward_hook(save_out(b)).remove)
        for b, hs in by_block.items():
            stack.callback(layers[b - 1].attention.dense.register_forward_pre_hook(make_out_cap(b, hs)).remove)
            stack.callback(layers[b - 1].attention.query_key_value.register_forward_hook(make_qkv_cap(b, hs)).remove)
        logits = model(ids_tensor, use_cache=False).logits[0, -1].float()

    return dict(
        logits=logits,
        seq_len=seq_len,
        states=states,
        out_vecs=out_vecs,
        qkv_vecs=qkv_vecs,
        b_start=b_start,
        layer_in=layer_in,
        layer_args=layer_args,
        layer_kwargs=layer_kwargs,
    )


@torch.inference_mode()
def fullseq_replay_pythia(
    model,
    base,
    delta_vec=None,
    pos_mode="last",
    query_start_idx=None,
    freeze_heads=None,
    freeze_mode=None,
):
    """100% exact full-sequence GPT-NeoX replay from base['b_start']..L (use_cache=False).

    `pos_mode`:
      - 'last'       : add delta_vec to hidden[0, -1] ONLY (R1_last_token)
      - 'all'        : add delta_vec to hidden[0, :] (R2_all_pos)
      - 'query_span' : add delta_vec to hidden[0, query_start_idx:] (R3_query_span)

    `freeze_mode`: None | 'out' | 'Q' | 'K' | 'V' | 'KV'
      Replaces the specified component at ALL token positions 0..T-1 with native.
    """
    net = model.gpt_neox
    layers = net.layers
    n_layers = len(layers)
    n_heads = int(model.config.num_attention_heads)
    hsize = _pythia_head_size(model)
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

    freeze_by_b = {}
    if freeze_heads and freeze_mode is not None:
        assert freeze_mode in ("out", "Q", "K", "V", "KV"), f"Unsupported freeze_mode={freeze_mode}"
        for b, h in freeze_heads:
            b, h = int(b), int(h)
            assert b >= b_start, f"freeze_heads must be >= {b_start}, got B{b}H{h}"
            freeze_by_b.setdefault(b, []).append(h)

    def make_out_freeze(b, hs):
        def hook(_m, args):
            inp = args[0].clone()
            for h in hs:
                sl = slice(h * hsize, (h + 1) * hsize)
                inp[0, :, sl] = base["out_vecs"][(b, h)].to(inp.device, inp.dtype)
            return (inp, *args[1:])
        return hook

    def make_qkv_freeze(b, hs, mode_name):
        comps = FREEZE_MODE_COMPS[mode_name]
        comp_pairs = [(QKV_COMP_INDEX[c], c) for c in comps]

        def hook(_m, _args, out):
            y = out.clone()
            qkv = y.view(*y.shape[:-1], n_heads, 3, hsize)
            for h in hs:
                for c_idx, c_name in comp_pairs:
                    qkv[0, :, h, c_idx, :] = base["qkv_vecs"][(b, h, c_name)].to(y.device, y.dtype)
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
        logits = out_head(ln_final)[0, -1].float()

    return logits


# =============================================================================
# STAGE 31E ALL-POSITION FULL-SEQUENCE ENGINE
# =============================================================================

REGIME_TO_POS_MODE = {
    "R1_last_token": "last",
    "R2_all_pos": "all",
    "R3_query_span": "query_span",
}


def run_stage_31e_pythia(
    model,
    tok,
    plan,
    device,
    b_dial1=None,
    b_dial2=None,
    top_coords=None,
    rand_coords=None,
    top_names=None,
    rand_names=None,
):
    t0 = time.time()
    pcfg = plan["pythia"]
    b_d1 = int(b_dial1 if b_dial1 is not None else pcfg["b_dial1"])
    b_d2 = int(b_dial2 if b_dial2 is not None else pcfg["b_dial2"])
    b_start = b_d2 + 1
    beta = float(plan["beta"])
    pool = list(plan["pool"])

    t_coords = [(int(b), int(h)) for b, h in (top_coords if top_coords is not None else pcfg["top_coords"])]
    r_coords = [(int(b), int(h)) for b, h in (rand_coords if rand_coords is not None else pcfg["rand_coords"])]
    t_names = list(top_names if top_names is not None else pcfg["top_heads"])
    r_names = list(rand_names if rand_names is not None else pcfg["rand_heads"])
    all_cap_heads = sorted(set(t_coords) | set(r_coords))
    assert set(t_coords).isdisjoint(set(r_coords)), "pythia: top and rand heads must be disjoint"

    cases = plan["cases"]
    n_disc = int(plan["discovery_cases"])
    disc_cases = cases[:n_disc]
    conf_cases = cases[n_disc:]
    n_conf = len(conf_cases)
    disc_pos = np.array([c["trusted_is_first"] for c in disc_cases])

    tok_variants = resolve_color_token_variants(tok, pool)
    cap_blocks = (b_d1, b_d2)

    # 1. Discovery lock (24 cases x 2 arms = 48 full-sequence forwards)
    disc_h = {b: {"inf_mis": [], "inf_val": []} for b in cap_blocks}
    disc_im_logits = []
    for c in disc_cases:
        for arm in ("inf_mis", "inf_val"):
            ids = tok.encode(c["prompts"][arm], add_special_tokens=False)
            ids_t = torch.tensor([ids], dtype=torch.long, device=device)
            lg_cpu, sts = capture_pythia_disc(model, ids_t, cap_blocks)
            for b in cap_blocks:
                disc_h[b][arm].append(sts[b])
            if arm == "inf_mis":
                disc_im_logits.append(lg_cpu)

    chosen_var, tok_map, var_scores = select_token_variant_on_discovery(
        disc_im_logits, disc_cases, tok_variants, force_leading_space=True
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
    v_norm = float(np.linalg.norm(v_d2))
    v_t = torch.tensor(v_d2, dtype=torch.float64)

    print(
        f"Locked pythia (31E): tok_var={chosen_var} | B{b_d1}->B{b_d2} | "
        f"||v_B{b_d2}||={v_norm:.3f} | Top-{len(t_coords)}={','.join(t_names)}",
        flush=True,
    )

    # 2. Confirmatory full-sequence B15..B32 evaluation across all 3 steering regimes
    sham_checks = {}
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

        base = capture_pythia_fullseq(
            model, ids_t, b_start=b_start, capture_blocks=(b_d1,), capture_heads=all_cap_heads
        )

        # Verify ALL 6 bit-exact torch.equal shams on first confirmatory case!
        if ci == 0:
            lg_sh_zero = fullseq_replay_pythia(model, base, delta_vec=None)
            assert torch.equal(lg_sh_zero, base["logits"]), "pythia 31E: fullseq_zero sham drift!"
            sham_checks["fullseq_zero"] = True

            for mode_lbl in ("out", "Q", "K", "V", "KV"):
                lg_sh = fullseq_replay_pythia(
                    model, base, delta_vec=None, freeze_heads=t_coords, freeze_mode=mode_lbl
                )
                assert torch.equal(lg_sh, base["logits"]), (
                    f"pythia 31E: freeze_{mode_lbl}_top zero-delta sham drift!"
                )
                sham_checks[f"freeze_{mode_lbl}_top_zero"] = True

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
                steer=fullseq_replay_pythia(
                    model, base, delta_vec=delta, pos_mode=pmode, query_start_idx=q_start
                ),
                freeze_out_top=fullseq_replay_pythia(
                    model, base, delta_vec=delta, pos_mode=pmode, query_start_idx=q_start,
                    freeze_heads=t_coords, freeze_mode="out",
                ),
                freeze_Q_top=fullseq_replay_pythia(
                    model, base, delta_vec=delta, pos_mode=pmode, query_start_idx=q_start,
                    freeze_heads=t_coords, freeze_mode="Q",
                ),
                freeze_K_top=fullseq_replay_pythia(
                    model, base, delta_vec=delta, pos_mode=pmode, query_start_idx=q_start,
                    freeze_heads=t_coords, freeze_mode="K",
                ),
                freeze_V_top=fullseq_replay_pythia(
                    model, base, delta_vec=delta, pos_mode=pmode, query_start_idx=q_start,
                    freeze_heads=t_coords, freeze_mode="V",
                ),
                freeze_KV_top=fullseq_replay_pythia(
                    model, base, delta_vec=delta, pos_mode=pmode, query_start_idx=q_start,
                    freeze_heads=t_coords, freeze_mode="KV",
                ),
                freeze_Q_rand=fullseq_replay_pythia(
                    model, base, delta_vec=delta, pos_mode=pmode, query_start_idx=q_start,
                    freeze_heads=r_coords, freeze_mode="Q",
                ),
                freeze_out_rand=fullseq_replay_pythia(
                    model, base, delta_vec=delta, pos_mode=pmode, query_start_idx=q_start,
                    freeze_heads=r_coords, freeze_mode="out",
                ),
            )
            for k in STEERED_CONDITIONS:
                ob = score_candidates(logits_map[k], cands, g_idx, d_idx)
                ok_by_regime[reg][k].append(ob["ok"])
                margin_by_regime[reg][k].append(ob["margin"])

        del base
        if (ci + 1) % 8 == 0 or (ci + 1) == n_conf:
            print(f"Progress pythia-31E: {ci + 1}/{n_conf} confirmatory cases ({time.time() - t0:.1f}s)", flush=True)

    # Inline summary log per regime
    nat_m = float(np.mean(native_margin))
    elapsed = round(time.time() - t0, 1)
    for reg in REGIMES:
        d_st = float(np.mean(margin_by_regime[reg]["steer"]) - nat_m)

        def _med(k):
            dk = float(np.mean(margin_by_regime[reg][k]) - nat_m)
            return float(100.0 * (1.0 - dk / d_st)) if abs(d_st) > 1e-6 else 0.0

        print(
            f"Verified {reg} (n={n_conf}): steer={100*np.mean(ok_by_regime[reg]['steer']):.1f}% "
            f"(Δm={d_st:+.3f}) | Med% Out={_med('freeze_out_top'):.1f}% "
            f"Q={_med('freeze_Q_top'):.1f}% K={_med('freeze_K_top'):.1f}% "
            f"V={_med('freeze_V_top'):.1f}% KV={_med('freeze_KV_top'):.1f}% | "
            f"Rand Q={_med('freeze_Q_rand'):.1f}% Out={_med('freeze_out_rand'):.1f}%",
            flush=True,
        )

    return dict(
        model_id=pcfg["model_id"],
        revision=pcfg["revision"],
        commit=pcfg["commit"],
        prompt_format=pcfg["prompt_format"],
        b_dial1=b_d1,
        b_dial2=b_d2,
        b_start=b_start,
        beta=beta,
        token_variant=chosen_var,
        token_map=tok_map,
        variant_scores=var_scores,
        v_norm=v_norm,
        top_heads=t_names,
        top_coords=[[b, h] for b, h in t_coords],
        rand_heads=r_names,
        rand_coords=[[b, h] for b, h in r_coords],
        arch_info=_pythia_allpos_info(model),
        sham_checks=sham_checks,
        all_shams_ok=all(sham_checks.values()) and len(sham_checks) == 6,
        n_discovery=n_disc,
        n_confirmatory=n_conf,
        n_subjects=n_conf // 2,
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


def load_pythia(pcfg, device):
    model_id = pcfg["model_id"]
    rev = pcfg.get("commit") or pcfg["revision"]
    print(f"Fetching/loading {model_id} (rev={pcfg['revision']})...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, revision=rev, trust_remote_code=False)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    kw = dict(
        revision=rev,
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
        f"Loaded {model_id} ({pcfg['revision']}): {len(model.gpt_neox.layers)}L, "
        f"H={int(model.config.hidden_size)}, heads={int(model.config.num_attention_heads)}",
        flush=True,
    )
    return model, tok


def main():
    t_total = time.time()
    root = Path(os.environ.get("PHASE31E_ROOT", "/content/phase31-31e"))
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    plan = json.loads((root / "plan.json").read_text(encoding="utf8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, tok = load_pythia(plan["pythia"], device)
    try:
        pythia_res = run_stage_31e_pythia(model, tok, plan, device)
    finally:
        del model, tok
        _free_vram()

    elapsed_total = round(time.time() - t_total, 1)
    results = dict(
        stage=plan["stage"],
        regimes=list(REGIMES),
        conditions=list(CONDITIONS),
        pythia=pythia_res,
        all_shams_ok=bool(pythia_res["all_shams_ok"]),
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
        results_sha256=hashlib.sha256(res_bytes).hexdigest(),
    )
    (raw / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")
    print(f"Verified Stage 31E complete in {elapsed_total:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
