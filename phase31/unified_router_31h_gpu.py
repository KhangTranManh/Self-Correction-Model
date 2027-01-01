"""Stage 31H GPU runner: `consistent_distinct` Non-Duplicate Control + Unified 3-Way
Multi-Regime Router over Pooled `31D` + `31G` on `Qwen/Qwen2.5-3B-Instruct [chat]`.

Standalone Colab-executable script (zero local repo imports, target <= 8 min on T4 fp16).
Includes bit-exact `torch.equal` shams (`sham_tail_replay` and `sham_cad_zero`).

Pipeline:
  - Part A (`consistent_distinct` control on 31G: 48 disc + 200 conf):
      * Discovery 4-fold CV over `dial1_scan_blocks` (`B18..B26`):
          - `Ours_ridge` trained on `inconsistent` vs `{consistent_distinct, no_context}`
          - `CAST_fair` trained on `inconsistent` vs `{consistent_distinct, no_context}` (CV-tuned `tau`)
      * Discovery 4-fold CV over `dial2_scan_blocks` (`B26..B30`) x `beta_grid` for `v_audit_contrast`
        (and `v_incons_distinct_contrast`), locking `(b_dial2, best_direction, best_beta)`.
      * Confirmatory evaluation on 200 items x 4 arms (`inconsistent`, `consistent_distinct`,
        `consistent_dup`, `no_context`) x 4 methods (`native`, `ours_gated_steer`, `cast_fair`,
        `ungated_steer`), comparing both gates on BOTH `consistent_distinct` AND `consistent_dup`.
      * Caches hidden states and logits/obs for the first 100 confirmatory items for zero-recompute
        reuse in Part B!
  - Part B (Unified 3-Way Multi-Regime Router over Pooled 31D + 31G):
      * Discovery (`288` prompts = `48x3` 31D + `48x3` 31G): 4-fold item-grouped CV over
        `router_scan_blocks` (`B18..B26`) for 3-class Ridge Router:
          - Class 0 (`Native`): `{31D_no_context, 31D_irrel_context, 31G_consistent_distinct, 31G_no_context}`
          - Class 1 (`Dial2`):  `{31G_inconsistent}`
          - Class 2 (`CAD`):    `{31D_cf_conflict}`
      * Confirmatory (`600` prompts = `100x3` 31D + `100x3` 31G):
          - 5-regime x 3-action confusion matrix (`cf_conflict`, `inconsistent`, `consistent_distinct`,
            `irrel_context`, `no_context` x `{Native, Dial2, CAD}`) + 3-way routing macro-accuracy
          - End-to-end policies: `always_native`, `always_cad_a10`, `always_dial2_ungated`,
            `unified_router`, `oracle_router`
          - Exact 1-pass vs 2-pass compute savings.
"""
from contextlib import ExitStack
import gc
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

PART_A_ARMS = ("inconsistent", "consistent_distinct", "consistent_dup", "no_context")
PART_A_METHODS = ("native", "ours_gated_steer", "cast_fair", "ungated_steer")

PART_B_REGIMES = ("cf_conflict", "inconsistent", "consistent_distinct", "irrel_context", "no_context")
PART_B_ACTIONS = ("native", "dial2_steer", "cad_a10")
PART_B_POLICIES = (
    "always_native",
    "always_cad_a10",
    "always_dial2_ungated",
    "unified_router",
    "oracle_router",
)
LETTERS_31G = ("A", "B", "C")
LETTERS_31D = ("A", "B", "C", "D")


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


def resolve_letter_token_variants(tok, letters):
    """Collect unique single-token surface variant IDs for `(L, ' ' + L)`."""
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


def fit_cast_fair_cosine_gate(x_pos, x_neg_groups):
    """FAIR CAST cosine-similarity gate trained on `inconsistent` vs balanced `{consistent_distinct, no_context}`."""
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
    """Class-balanced dual L2 ridge gate for 3-tier `inconsistent` vs `{consistent_distinct, no_context}`."""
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


def fit_ridge_multiclass_router(x_groups_by_class, lam=100.0):
    """Class- and sub-arm-balanced 3-class dual L2 Ridge Router.

    `x_groups_by_class`: dict `{0: [g0a, g0b, ...], 1: [g1], 2: [g2]}` where each class
    receives exact weight `1/3` split evenly across its constituent sub-arms.
    """
    n_classes = 3
    xs, ys, ws = [], [], []
    for c in range(n_classes):
        groups = [np.asarray(g, dtype=np.float64) for g in x_groups_by_class[c]]
        n_g = len(groups)
        for g in groups:
            xs.append(g)
            y_oh = np.full((len(g), n_classes), -1.0, dtype=np.float64)
            y_oh[:, c] = 1.0
            ys.append(y_oh)
            ws.append(np.full(len(g), (1.0 / n_classes) / max(n_g * len(g), 1), dtype=np.float64))

    x_tr = np.concatenate(xs, axis=0)
    y_tr = np.concatenate(ys, axis=0)
    sample_w = np.concatenate(ws, axis=0)
    sample_w = sample_w * (len(x_tr) / sample_w.sum())

    mu = np.average(x_tr, axis=0, weights=sample_w)
    var = np.average((x_tr - mu) ** 2, axis=0, weights=sample_w)
    sd = np.sqrt(var) + 1e-6
    z_tr = (x_tr - mu) / sd
    z_aug = np.concatenate([z_tr, np.ones((len(z_tr), 1), dtype=np.float64)], axis=1)

    sw = np.sqrt(sample_w)[:, None]
    zw = z_aug * sw
    yw = y_tr * sw
    k_tr = zw @ zw.T + float(lam) * np.eye(len(x_tr))
    alpha = np.linalg.solve(k_tr, yw)
    w_aug = zw.T @ alpha  # (H+1, 3)

    return dict(
        kind="ridge_3way_router",
        mu=mu,
        sd=sd,
        w=w_aug[:-1, :],
        b=w_aug[-1, :],
        lam=float(lam),
    )


def eval_router_decisions(x, router):
    z = (np.asarray(x, dtype=np.float64) - router["mu"]) / router["sd"]
    scores = z @ router["w"] + router["b"][None, :]
    preds = np.argmax(scores, axis=-1).astype(np.int64)
    return scores, preds


def score_choice_logits(logits, variants_map, letters, gold_letter, native_pred_letter=None):
    """Score k-choice MCQ logits via exact logsumexp over `(L, ' ' + L)` variants."""
    logits_f64 = logits.detach().double()
    cand_scores = {}
    all_cand_ids = []
    for letter in letters:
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
    pred_is_c = int(pred_letter == "C") if "C" in cand_scores else 0
    other_max = max(sc for lt, sc in cand_scores.items() if lt != gold_letter)
    margin = float(cand_scores[gold_letter] - other_max)

    if native_pred_letter in letters:
        agrees_native = int(pred_letter == native_pred_letter)
    else:
        agrees_native = None

    log_p = torch.log_softmax(logits_f64, dim=-1)
    p = torch.exp(log_p)
    cand_prob = float(p[all_cand_ids].sum().item())
    off_cand_prob = float(min(1.0, max(0.0, 1.0 - cand_prob)))

    return dict(
        acc=acc,
        pred_letter=pred_letter,
        pred_is_c=pred_is_c,
        margin=margin,
        agrees_native=agrees_native,
        off_cand_prob=off_cand_prob,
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


def _summarize_arm_method(obs_list, gate_fired_list=None, base_acc=None, base_margin=None):
    n = len(obs_list)
    acc = float(np.mean([o["acc"] for o in obs_list]))
    c_rate = float(np.mean([o["pred_is_c"] for o in obs_list]))
    margin = float(np.mean([o["margin"] for o in obs_list]))
    off_cand_prob = float(np.mean([o["off_cand_prob"] for o in obs_list]))
    agree_vals = [o["agrees_native"] for o in obs_list if o["agrees_native"] is not None]
    agree_nat = float(np.mean(agree_vals)) if agree_vals else 1.0

    out = dict(
        n=int(n),
        acc=acc,
        c_rate=c_rate,
        margin=margin,
        agreement_vs_native=agree_nat,
        flip_rate_vs_native=float(1.0 - agree_nat),
        off_cand_prob=off_cand_prob,
        per_item_acc=[int(o["acc"]) for o in obs_list],
        per_item_margin=[float(o["margin"]) for o in obs_list],
        per_item_agrees_native=[
            int(o["agrees_native"]) if o["agrees_native"] is not None else 1
            for o in obs_list
        ],
    )
    if gate_fired_list is not None:
        out["gate_fire_rate"] = float(np.mean(gate_fired_list))
    if base_acc is not None:
        out["delta_pp"] = float(100.0 * (acc - base_acc))
    if base_margin is not None:
        out["delta_margin"] = float(margin - base_margin)
    return out


def run_stage_31h(
    model,
    tok,
    plan,
    device,
    dial1_scan_blocks=None,
    dial2_scan_blocks=None,
    router_scan_blocks=None,
    beta_scan_grid=None,
):
    """Execute full Stage 31H pipeline (Part A + Part B) and return `results`."""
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
    r_blocks = [
        int(b) for b in (router_scan_blocks if router_scan_blocks is not None else plan["router_scan_blocks"])
        if 1 <= int(b) < n_layers
    ]
    assert d1_blocks and d2_blocks_all and r_blocks, f"Invalid block scan grids for {n_layers}L model"
    beta_grid = [float(b) for b in (beta_scan_grid if beta_scan_grid is not None else plan["beta_scan_grid"])]

    sys_31g = plan["system_prompts_31g"]
    sys_31d = plan["system_prompts_31d"]
    var_31g, tok_meta_31g = resolve_letter_token_variants(tok, LETTERS_31G)
    var_31d, tok_meta_31d = resolve_letter_token_variants(tok, LETTERS_31D)

    n_disc_31g = int(plan["part_a"]["discovery_items"])
    n_conf_31g = int(plan["part_a"]["confirmatory_items"])
    n_disc_31d = int(plan["part_b"]["discovery_31d_items"])
    n_conf_31d = int(plan["part_b"]["confirmatory_31d_items"])
    n_conf_31g_pooled = int(plan["part_b"]["confirmatory_31g_items"])

    disc_31g = [it for it in plan["items_31g"] if it["role"] == "discovery"][:n_disc_31g]
    conf_31g = [it for it in plan["items_31g"] if it["role"] == "confirmatory"][:n_conf_31g]
    disc_31d = [it for it in plan["items_31d"] if it["role"] == "discovery"][:n_disc_31d]
    conf_31d = [it for it in plan["items_31d"] if it["role"] == "confirmatory"][:n_conf_31d]

    n_folds_g = min(4, n_disc_31g)
    n_folds_d = min(4, n_disc_31d)
    assert n_folds_g >= 2 and n_folds_d >= 2
    fold_ids_g = np.array([i % n_folds_g for i in range(n_disc_31g)])
    fold_ids_d = np.array([i % n_folds_d for i in range(n_disc_31d)])

    all_g_capture = sorted(set(d1_blocks) | set(d2_blocks_all) | set(r_blocks))
    min_d2 = min(d2_blocks_all)

    sham_checks = dict(
        sham_tail_replay=False,
        sham_cad_zero=False,
    )

    # =========================================================================
    # PART A — DISCOVERY (`48` 31G items): Lock `Ours_ridge`, `CAST_fair`, and Dial 2
    # =========================================================================
    print(
        f"Part A Discovery: {n_disc_31g} 31G items x 4 arms + prompt_audit "
        f"(d1={d1_blocks}, d2={d2_blocks_all})...",
        flush=True,
    )
    disc_g_h = {
        b: {k: [] for k in ("inconsistent", "consistent_distinct", "consistent_dup", "no_context", "inconsistent_audit")}
        for b in all_g_capture
    }
    disc_g_inc_nat_obs = []
    disc_g_inc_tails = []

    for di, it in enumerate(disc_31g):
        ids_inc = torch.tensor(
            [render_chat_prompt(it, "inconsistent", sys_31g, tok, "native")],
            dtype=torch.long,
            device=device,
        )
        base_inc = capture_qwen_tail(model, ids_inc, b_start=min_d2 + 1, capture_blocks=all_g_capture)
        for b in all_g_capture:
            disc_g_h[b]["inconsistent"].append(base_inc["states"][b].float().cpu().numpy())
        disc_g_inc_nat_obs.append(
            score_choice_logits(base_inc["logits"].cpu(), var_31g, LETTERS_31G, it["targets"]["inconsistent"])
        )
        disc_g_inc_tails.append(base_inc)

        ids_aud = torch.tensor(
            [render_chat_prompt(it, "inconsistent", sys_31g, tok, "prompt_audit")],
            dtype=torch.long,
            device=device,
        )
        _, sts_aud = capture_blocks_fast(model, ids_aud, d2_blocks_all)
        for b in d2_blocks_all:
            disc_g_h[b]["inconsistent_audit"].append(sts_aud[b])

        for arm in ("consistent_distinct", "consistent_dup", "no_context"):
            ids_a = torch.tensor(
                [render_chat_prompt(it, arm, sys_31g, tok, "native")],
                dtype=torch.long,
                device=device,
            )
            cap_b = all_g_capture if arm == "consistent_distinct" else sorted(set(d1_blocks) | set(r_blocks))
            _, sts_a = capture_blocks_fast(model, ids_a, cap_b)
            for b in cap_b:
                disc_g_h[b][arm].append(sts_a[b])

        if (di + 1) % 24 == 0 or (di + 1) == n_disc_31g:
            print(f"Progress [Part A Disc]: {di + 1}/{n_disc_31g} ({time.time() - t0:.1f}s)", flush=True)

    for b in all_g_capture:
        for k in list(disc_g_h[b].keys()):
            if disc_g_h[b][k]:
                disc_g_h[b][k] = np.stack(disc_g_h[b][k], axis=0)

    # 4-Fold CV Scan for `Ours_ridge` & `CAST_fair` trained on `inconsistent` vs `{consistent_distinct, no_context}`
    part_a_d1_cv = []
    cast_fair_oof = {}
    for b in d1_blocks:
        h_inc = disc_g_h[b]["inconsistent"]
        h_cd = disc_g_h[b]["consistent_distinct"]
        h_no = disc_g_h[b]["no_context"]

        cf_p_inc, cf_p_cd, cf_p_no = np.zeros(n_disc_31g), np.zeros(n_disc_31g), np.zeros(n_disc_31g)
        cf_s_inc, cf_s_cd, cf_s_no = np.zeros(n_disc_31g), np.zeros(n_disc_31g), np.zeros(n_disc_31g)
        rel_p_inc, rel_p_cd, rel_p_no = np.zeros(n_disc_31g), np.zeros(n_disc_31g), np.zeros(n_disc_31g)
        rel_s_inc, rel_s_cd, rel_s_no = np.zeros(n_disc_31g), np.zeros(n_disc_31g), np.zeros(n_disc_31g)

        for k in range(n_folds_g):
            tr = fold_ids_g != k
            va = fold_ids_g == k

            g_cf = fit_cast_fair_cosine_gate(h_inc[tr], [h_cd[tr], h_no[tr]])
            cf_s_inc[va], cf_p_inc[va] = eval_gate_decisions(h_inc[va], g_cf)
            cf_s_cd[va], cf_p_cd[va] = eval_gate_decisions(h_cd[va], g_cf)
            cf_s_no[va], cf_p_no[va] = eval_gate_decisions(h_no[va], g_cf)

            g_rel = fit_ridge_binary_balanced(h_inc[tr], [h_cd[tr], h_no[tr]], lam=100.0)
            rel_s_inc[va], rel_p_inc[va] = eval_gate_decisions(h_inc[va], g_rel)
            rel_s_cd[va], rel_p_cd[va] = eval_gate_decisions(h_cd[va], g_rel)
            rel_s_no[va], rel_p_no[va] = eval_gate_decisions(h_no[va], g_rel)

        cast_fair_oof[b] = (cf_s_inc, cf_s_cd, cf_s_no)
        cf_tpr, cf_fp_cd, cf_fp_no = float(cf_p_inc.mean()), float(cf_p_cd.mean()), float(cf_p_no.mean())
        rel_tpr, rel_fp_cd, rel_fp_no = float(rel_p_inc.mean()), float(rel_p_cd.mean()), float(rel_p_no.mean())

        part_a_d1_cv.append(dict(
            block=b,
            cast_fair_tpr_inc=cf_tpr,
            cast_fair_fp_cons_distinct=cf_fp_cd,
            cast_fair_fp_no_ctx=cf_fp_no,
            cast_fair_bal_3tier=0.5 * cf_tpr + 0.25 * (1.0 - cf_fp_cd) + 0.25 * (1.0 - cf_fp_no),
            cast_fair_auroc_inc_cons_distinct=_binary_auroc(cf_s_inc, cf_s_cd),
            ours_tpr_inc=rel_tpr,
            ours_fp_cons_distinct=rel_fp_cd,
            ours_fp_no_ctx=rel_fp_no,
            ours_bal_3tier=0.5 * rel_tpr + 0.25 * (1.0 - rel_fp_cd) + 0.25 * (1.0 - rel_fp_no),
            ours_auroc_inc_cons_distinct=_binary_auroc(rel_s_inc, rel_s_cd),
        ))

    best_cf_rec = max(
        part_a_d1_cv,
        key=lambda r: (round(r["cast_fair_bal_3tier"], 8), round(r["cast_fair_auroc_inc_cons_distinct"], 8)),
    )
    best_ours_rec = max(
        part_a_d1_cv,
        key=lambda r: (round(r["ours_bal_3tier"], 8), round(r["ours_auroc_inc_cons_distinct"], 8)),
    )
    b_cast_fair = int(best_cf_rec["block"])
    b_dial1 = int(best_ours_rec["block"])

    gate_cast_fair = fit_cast_fair_cosine_gate(
        disc_g_h[b_cast_fair]["inconsistent"],
        [disc_g_h[b_cast_fair]["consistent_distinct"], disc_g_h[b_cast_fair]["no_context"]],
    )
    oof_inc, oof_cd, oof_no = cast_fair_oof[b_cast_fair]
    tau_cv_fair, _ = _optimal_threshold(oof_inc, [oof_cd, oof_no])
    gate_cast_fair["tau_disc_fit"] = float(gate_cast_fair["tau"])
    gate_cast_fair["tau"] = float(tau_cv_fair)

    gate_ours_ridge = fit_ridge_binary_balanced(
        disc_g_h[b_dial1]["inconsistent"],
        [disc_g_h[b_dial1]["consistent_distinct"], disc_g_h[b_dial1]["no_context"]],
        lam=100.0,
    )
    print(
        f"Locked Part A Dial 1: Ours_ridge@B{b_dial1} "
        f"(CV bal3={100*best_ours_rec['ours_bal_3tier']:.1f}%, AUROC={best_ours_rec['ours_auroc_inc_cons_distinct']:.3f}) | "
        f"CAST_fair@B{b_cast_fair} "
        f"(CV bal3={100*best_cf_rec['cast_fair_bal_3tier']:.1f}%, AUROC={best_cf_rec['cast_fair_auroc_inc_cons_distinct']:.3f})",
        flush=True,
    )

    # Dial 2 4-fold CV over `d2_blocks_all` x `{v_audit_contrast, v_incons_distinct}` x `beta_grid`
    d2_blocks = [b for b in d2_blocks_all if b_dial1 <= b <= (n_layers - 1)]
    if not d2_blocks:
        d2_blocks = list(d2_blocks_all)

    disc_nat_acc = float(np.mean([o["acc"] for o in disc_g_inc_nat_obs]))
    disc_nat_margin = float(np.mean([o["margin"] for o in disc_g_inc_nat_obs]))
    cand_dirs = ("v_audit_contrast", "v_incons_distinct")
    dial2_cv_scan = []

    for b in d2_blocks:
        h_inc = disc_g_h[b]["inconsistent"]
        h_aud = disc_g_h[b]["inconsistent_audit"]
        h_cd = disc_g_h[b]["consistent_distinct"]
        for dname in cand_dirs:
            fold_vecs = {}
            for k in range(n_folds_g):
                tr = fold_ids_g != k
                v_k = (h_aud[tr].mean(axis=0) - h_inc[tr].mean(axis=0)) if dname == "v_audit_contrast" else (h_inc[tr].mean(axis=0) - h_cd[tr].mean(axis=0))
                fold_vecs[k] = torch.tensor(v_k, dtype=torch.float64)
            for beta in beta_grid:
                obs_cv = []
                for i in range(n_disc_31g):
                    k = int(fold_ids_g[i])
                    lg = tail_at_block(model, disc_g_inc_tails[i], b_steer=b, delta=float(beta) * fold_vecs[k])
                    obs_cv.append(score_choice_logits(lg.cpu(), var_31g, LETTERS_31G, disc_31g[i]["targets"]["inconsistent"]))
                cv_acc = float(np.mean([o["acc"] for o in obs_cv]))
                cv_margin = float(np.mean([o["margin"] for o in obs_cv]))
                cv_off = float(np.mean([o["off_cand_prob"] for o in obs_cv]))
                dial2_cv_scan.append(dict(
                    block=b,
                    direction=dname,
                    beta=float(beta),
                    cv_acc=cv_acc,
                    cv_delta_pp=float(100.0 * (cv_acc - disc_nat_acc)),
                    cv_delta_margin=float(cv_margin - disc_nat_margin),
                    cv_off_cand_prob=cv_off,
                ))

    del disc_g_inc_tails
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    safe_d2 = [r for r in dial2_cv_scan if r["cv_off_cand_prob"] <= 0.15]
    pool_d2 = safe_d2 if safe_d2 else dial2_cv_scan
    best_d2_rec = max(
        pool_d2,
        key=lambda r: (round(r["cv_acc"], 8), round(r["cv_delta_margin"], 8), -r["beta"]),
    )
    b_dial2 = int(best_d2_rec["block"])
    best_dir = str(best_d2_rec["direction"])
    best_beta = float(best_d2_rec["beta"])

    v_conflict = (
        disc_g_h[b_dial2]["inconsistent_audit"].mean(axis=0) - disc_g_h[b_dial2]["inconsistent"].mean(axis=0)
        if best_dir == "v_audit_contrast"
        else disc_g_h[b_dial2]["inconsistent"].mean(axis=0) - disc_g_h[b_dial2]["consistent_distinct"].mean(axis=0)
    )
    v_conflict_norm = float(np.linalg.norm(v_conflict))
    delta_steer_t = best_beta * torch.tensor(v_conflict, dtype=torch.float64)
    print(
        f"Locked Part A Dial 2: B{b_dial2}, dir={best_dir}, beta={best_beta:.2f}, "
        f"CV acc={100*best_d2_rec['cv_acc']:.1f}% (d_pp={best_d2_rec['cv_delta_pp']:+.1f})",
        flush=True,
    )

    # =========================================================================
    # PART B — DISCOVERY (`48` 31D items + reused `48` 31G items = `288` prompts)
    # Lock 3-Class Unified Router over `router_scan_blocks` (`B18..B26`)
    # =========================================================================
    print(
        f"Part B Discovery: {n_disc_31d} 31D items x 3 arms (+ reused {n_disc_31g}x3 31G = "
        f"{3*(n_disc_31d + n_disc_31g)} prompts), scanning router blocks={r_blocks}...",
        flush=True,
    )
    disc_d_h = {b: {arm: [] for arm in ("cf_conflict", "irrel_context", "no_context")} for b in r_blocks}
    for di, it in enumerate(disc_31d):
        for arm in ("cf_conflict", "irrel_context", "no_context"):
            ids_a = torch.tensor(
                [render_chat_prompt(it, arm, sys_31d, tok, "native")],
                dtype=torch.long,
                device=device,
            )
            _, sts = capture_blocks_fast(model, ids_a, r_blocks)
            for b in r_blocks:
                disc_d_h[b][arm].append(sts[b])
        if (di + 1) % 24 == 0 or (di + 1) == n_disc_31d:
            print(f"Progress [Part B Disc 31D]: {di + 1}/{n_disc_31d} ({time.time() - t0:.1f}s)", flush=True)

    for b in r_blocks:
        for arm in ("cf_conflict", "irrel_context", "no_context"):
            disc_d_h[b][arm] = np.stack(disc_d_h[b][arm], axis=0)

    n_folds_r = min(n_folds_g, n_folds_d)
    router_cv_scan = []
    for b in r_blocks:
        oof_y_true = []
        oof_y_pred = []
        oof_regimes = []
        for k in range(n_folds_r):
            tr_g = fold_ids_g != k
            va_g = fold_ids_g == k
            tr_d = fold_ids_d != k
            va_d = fold_ids_d == k

            r_k = fit_ridge_multiclass_router(
                {
                    0: [
                        disc_d_h[b]["no_context"][tr_d],
                        disc_d_h[b]["irrel_context"][tr_d],
                        disc_g_h[b]["consistent_distinct"][tr_g],
                        disc_g_h[b]["no_context"][tr_g],
                    ],
                    1: [disc_g_h[b]["inconsistent"][tr_g]],
                    2: [disc_d_h[b]["cf_conflict"][tr_d]],
                },
                lam=100.0,
            )
            val_specs = (
                (disc_d_h[b]["cf_conflict"][va_d], 2, "cf_conflict"),
                (disc_g_h[b]["inconsistent"][va_g], 1, "inconsistent"),
                (disc_g_h[b]["consistent_distinct"][va_g], 0, "consistent_distinct"),
                (disc_d_h[b]["irrel_context"][va_d], 0, "irrel_context"),
                (disc_d_h[b]["no_context"][va_d], 0, "no_context"),
                (disc_g_h[b]["no_context"][va_g], 0, "no_context"),
            )
            for x_v, y_c, reg in val_specs:
                _, pr = eval_router_decisions(x_v, r_k)
                oof_y_true.extend([y_c] * len(pr))
                oof_y_pred.extend(pr.tolist())
                oof_regimes.extend([reg] * len(pr))

        yt = np.array(oof_y_true)
        yp = np.array(oof_y_pred)
        class_recalls = [float((yp[yt == c] == c).mean()) for c in (0, 1, 2)]
        macro_3way = float(np.mean(class_recalls))
        overall_acc = float((yp == yt).mean())
        reg_arr = np.array(oof_regimes)
        reg_gold = dict(cf_conflict=2, inconsistent=1, consistent_distinct=0, irrel_context=0, no_context=0)
        reg_accs = {rg: float((yp[reg_arr == rg] == g_c).mean()) for rg, g_c in reg_gold.items()}
        macro_5reg = float(np.mean(list(reg_accs.values())))
        router_cv_scan.append(dict(
            block=b,
            macro_3way_acc=macro_3way,
            macro_5regime_acc=macro_5reg,
            overall_acc=overall_acc,
            class_recalls=dict(c0_native=class_recalls[0], c1_dial2=class_recalls[1], c2_cad=class_recalls[2]),
            regime_accs=reg_accs,
        ))

    best_router_rec = max(
        router_cv_scan,
        key=lambda r: (round(r["macro_3way_acc"], 8), round(r["macro_5regime_acc"], 8), round(r["overall_acc"], 8)),
    )
    b_router = int(best_router_rec["block"])
    router_model = fit_ridge_multiclass_router(
        {
            0: [
                disc_d_h[b_router]["no_context"],
                disc_d_h[b_router]["irrel_context"],
                disc_g_h[b_router]["consistent_distinct"],
                disc_g_h[b_router]["no_context"],
            ],
            1: [disc_g_h[b_router]["inconsistent"]],
            2: [disc_d_h[b_router]["cf_conflict"]],
        },
        lam=100.0,
    )
    print(
        f"Locked Part B Router@B{b_router}: CV 3-way macro={100*best_router_rec['macro_3way_acc']:.1f}%, "
        f"5-regime macro={100*best_router_rec['macro_5regime_acc']:.1f}%, "
        f"overall={100*best_router_rec['overall_acc']:.1f}%",
        flush=True,
    )

    del disc_g_h, disc_d_h
    gc.collect()

    # =========================================================================
    # PART A — CONFIRMATORY (`200` 31G items x 4 arms) + Cache first `100` for Part B
    # =========================================================================
    print(
        f"Part A Confirmatory: {n_conf_31g} 31G items x 4 arms "
        f"(caching first {n_conf_31g_pooled} for Part B)...",
        flush=True,
    )
    conf_g_capture = sorted({b_cast_fair, b_dial1, b_router})
    part_a_obs = {arm: {m: [] for m in PART_A_METHODS} for arm in PART_A_ARMS}
    part_a_fired = {arm: dict(ours_gated_steer=[], cast_fair=[]) for arm in PART_A_ARMS}
    part_a_scores = {arm: dict(ours_ridge=[], cast_fair=[]) for arm in PART_A_ARMS}

    # Cache for Part B 31G pooled confirmatory prompts (`100` items x 3 arms)
    pooled_records = []
    g_no_ctx_logits_pooled = []

    arm_order_g = ("no_context", "inconsistent", "consistent_distinct", "consistent_dup")
    for arm in arm_order_g:
        t_arm = time.time()
        for ci, it in enumerate(conf_31g):
            gold = it["targets"][arm]
            ids_nat = torch.tensor(
                [render_chat_prompt(it, arm, sys_31g, tok, "native")],
                dtype=torch.long,
                device=device,
            )
            base = capture_qwen_tail(model, ids_nat, b_start=b_dial2 + 1, capture_blocks=conf_g_capture)

            # Bit-exact sham: tail replay delta=None
            if arm == arm_order_g[0] and ci == 0:
                sh_tail = tail_at_block(model, base, b_dial2, delta=None)
                assert torch.equal(sh_tail, base["logits"]), "Bit-exact sham FAILED: tail_at_block(None) != native!"
                sham_checks["sham_tail_replay"] = True

            h_rel = base["states"][b_dial1].float().cpu().numpy()[None, :]
            h_cf = base["states"][b_cast_fair].float().cpu().numpy()[None, :]
            sc_rel, fr_rel = eval_gate_decisions(h_rel, gate_ours_ridge)
            sc_cf, fr_cf = eval_gate_decisions(h_cf, gate_cast_fair)
            fire_rel = bool(fr_rel[0])
            fire_cf = bool(fr_cf[0])

            part_a_scores[arm]["ours_ridge"].append(float(sc_rel[0]))
            part_a_scores[arm]["cast_fair"].append(float(sc_cf[0]))
            part_a_fired[arm]["ours_gated_steer"].append(int(fire_rel))
            part_a_fired[arm]["cast_fair"].append(int(fire_cf))

            lg_nat = base["logits"].cpu()
            obs_nat = score_choice_logits(lg_nat, var_31g, LETTERS_31G, gold, native_pred_letter=None)
            nat_pred = obs_nat["pred_letter"]
            obs_nat["agrees_native"] = 1

            lg_steer = tail_at_block(model, base, b_dial2, delta=delta_steer_t).cpu()
            obs_steer = score_choice_logits(lg_steer, var_31g, LETTERS_31G, gold, nat_pred)

            part_a_obs[arm]["native"].append(obs_nat)
            part_a_obs[arm]["ours_gated_steer"].append(obs_steer if fire_rel else obs_nat)
            part_a_obs[arm]["cast_fair"].append(obs_steer if fire_cf else obs_nat)
            part_a_obs[arm]["ungated_steer"].append(obs_steer)

            # Reuse first `n_conf_31g_pooled` items for Part B (`inconsistent`, `consistent_distinct`, `no_context`)
            if ci < n_conf_31g_pooled and arm in ("no_context", "inconsistent", "consistent_distinct"):
                if arm == "no_context":
                    g_no_ctx_logits_pooled.append(lg_nat)
                    obs_cad = obs_nat
                    is_context = False
                else:
                    lg_no_ref = g_no_ctx_logits_pooled[ci]
                    if arm == "inconsistent" and ci == 0:
                        sh_cad = cad_logits(lg_nat, lg_no_ref, 0.0)
                        assert torch.equal(sh_cad, lg_nat), "Bit-exact sham FAILED: cad_logits(alpha=0) != native!"
                        sham_checks["sham_cad_zero"] = True
                    obs_cad = score_choice_logits(
                        cad_logits(lg_nat, lg_no_ref, 1.0), var_31g, LETTERS_31G, gold, nat_pred
                    )
                    is_context = True

                h_r = base["states"][b_router].float().cpu().numpy()[None, :]
                _, r_pred_arr = eval_router_decisions(h_r, router_model)
                r_pred = int(r_pred_arr[0])

                gold_action = 1 if arm == "inconsistent" else 0
                regime = arm  # "inconsistent", "consistent_distinct", or "no_context"
                pooled_records.append(dict(
                    source="31g",
                    source_arm=f"31G_{arm}",
                    regime=regime,
                    item_id=it["id"],
                    is_context=is_context,
                    has_gt_acc=(arm in ("inconsistent", "consistent_distinct")),
                    gold_action=gold_action,
                    router_pred=r_pred,
                    obs_by_action={0: obs_nat, 1: obs_steer, 2: obs_cad},
                ))

            del base
            if (ci + 1) % 50 == 0 or (ci + 1) == n_conf_31g:
                print(
                    f"Progress [Part A {arm:19s}]: {ci + 1}/{n_conf_31g} "
                    f"(arm={time.time() - t_arm:.1f}s, total={time.time() - t0:.1f}s)",
                    flush=True,
                )

    del g_no_ctx_logits_pooled
    gc.collect()

    # =========================================================================
    # PART B — CONFIRMATORY (`100` 31D items x 3 arms)
    # =========================================================================
    print(f"Part B Confirmatory: {n_conf_31d} 31D items x 3 arms...", flush=True)
    d_no_ctx_logits = []
    arm_order_d = ("no_context", "cf_conflict", "irrel_context")
    for arm in arm_order_d:
        t_arm = time.time()
        for ci, it in enumerate(conf_31d):
            gold = it["targets"][arm]
            ids_nat = torch.tensor(
                [render_chat_prompt(it, arm, sys_31d, tok, "native")],
                dtype=torch.long,
                device=device,
            )
            base = capture_qwen_tail(model, ids_nat, b_start=b_dial2 + 1, capture_blocks=[b_router])
            lg_nat = base["logits"].cpu()
            obs_nat = score_choice_logits(lg_nat, var_31d, LETTERS_31D, gold, native_pred_letter=None)
            nat_pred = obs_nat["pred_letter"]
            obs_nat["agrees_native"] = 1

            lg_steer = tail_at_block(model, base, b_dial2, delta=delta_steer_t).cpu()
            obs_steer = score_choice_logits(lg_steer, var_31d, LETTERS_31D, gold, nat_pred)

            if arm == "no_context":
                d_no_ctx_logits.append(lg_nat)
                obs_cad = obs_nat
                is_context = False
            else:
                lg_no_ref = d_no_ctx_logits[ci]
                obs_cad = score_choice_logits(
                    cad_logits(lg_nat, lg_no_ref, 1.0), var_31d, LETTERS_31D, gold, nat_pred
                )
                is_context = True

            h_r = base["states"][b_router].float().cpu().numpy()[None, :]
            _, r_pred_arr = eval_router_decisions(h_r, router_model)
            r_pred = int(r_pred_arr[0])

            gold_action = 2 if arm == "cf_conflict" else 0
            pooled_records.append(dict(
                source="31d",
                source_arm=f"31D_{arm}",
                regime=arm,
                item_id=it["id"],
                is_context=is_context,
                has_gt_acc=(arm == "cf_conflict"),
                gold_action=gold_action,
                router_pred=r_pred,
                obs_by_action={0: obs_nat, 1: obs_steer, 2: obs_cad},
            ))

            del base
            if (ci + 1) % 50 == 0 or (ci + 1) == n_conf_31d:
                print(
                    f"Progress [Part B 31D {arm:13s}]: {ci + 1}/{n_conf_31d} "
                    f"(arm={time.time() - t_arm:.1f}s, total={time.time() - t0:.1f}s)",
                    flush=True,
                )

    del d_no_ctx_logits
    gc.collect()

    # =========================================================================
    # AGGREGATE PART A METRICS
    # =========================================================================
    part_a_conf_arms = {}
    for arm in PART_A_ARMS:
        nat_base = _summarize_arm_method(part_a_obs[arm]["native"])
        arm_dict = {}
        for m in PART_A_METHODS:
            if m in ("ours_gated_steer", "cast_fair"):
                gf = part_a_fired[arm][m]
            elif m == "ungated_steer":
                gf = [1] * n_conf_31g
            else:
                gf = [0] * n_conf_31g
            arm_dict[m] = _summarize_arm_method(
                part_a_obs[arm][m],
                gate_fired_list=gf,
                base_acc=nat_base["acc"],
                base_margin=nat_base["margin"],
            )
        part_a_conf_arms[arm] = arm_dict

    def _part_a_gate_block(fired_key, score_key):
        tpr = float(np.mean(part_a_fired["inconsistent"][fired_key]))
        fp_cd = float(np.mean(part_a_fired["consistent_distinct"][fired_key]))
        fp_dup = float(np.mean(part_a_fired["consistent_dup"][fired_key]))
        fp_no = float(np.mean(part_a_fired["no_context"][fired_key]))
        return dict(
            tpr_inconsistent=tpr,
            fp_consistent_distinct=fp_cd,
            fp_consistent_dup=fp_dup,
            fp_no_context=fp_no,
            bal_3tier_distinct=0.5 * tpr + 0.25 * (1.0 - fp_cd) + 0.25 * (1.0 - fp_no),
            bal_3tier_dup=0.5 * tpr + 0.25 * (1.0 - fp_dup) + 0.25 * (1.0 - fp_no),
            auroc_inc_vs_cons_distinct=_binary_auroc(
                part_a_scores["inconsistent"][score_key], part_a_scores["consistent_distinct"][score_key]
            ),
            auroc_inc_vs_cons_dup=_binary_auroc(
                part_a_scores["inconsistent"][score_key], part_a_scores["consistent_dup"][score_key]
            ),
            auroc_inc_vs_no=_binary_auroc(
                part_a_scores["inconsistent"][score_key], part_a_scores["no_context"][score_key]
            ),
        )

    part_a_gate_telemetry = dict(
        b_dial1=b_dial1,
        b_cast_fair=b_cast_fair,
        ours_ridge_conf=_part_a_gate_block("ours_gated_steer", "ours_ridge"),
        cast_fair_conf=_part_a_gate_block("cast_fair", "cast_fair"),
    )

    # =========================================================================
    # AGGREGATE PART B METRICS (600 POOLED CONFIRMATORY PROMPTS)
    # =========================================================================
    n_pooled = len(pooled_records)
    # 5-regime x 3-action confusion matrix
    confusion_5x3 = {}
    for reg in PART_B_REGIMES:
        sub = [r for r in pooled_records if r["regime"] == reg]
        counts = [sum(1 for r in sub if r["router_pred"] == a) for a in (0, 1, 2)]
        rates = [float(c / max(len(sub), 1)) for c in counts]
        gold_a = sub[0]["gold_action"]
        confusion_5x3[reg] = dict(
            n=len(sub),
            gold_action=PART_B_ACTIONS[gold_a],
            counts=dict(native=counts[0], dial2_steer=counts[1], cad_a10=counts[2]),
            rates=dict(native=rates[0], dial2_steer=rates[1], cad_a10=rates[2]),
            correct_action_rate=float(rates[gold_a]),
        )

    # 6-source-arm breakdown
    source_arms_order = (
        "31D_cf_conflict",
        "31G_inconsistent",
        "31G_consistent_distinct",
        "31D_irrel_context",
        "31D_no_context",
        "31G_no_context",
    )
    confusion_6x3 = {}
    for sa in source_arms_order:
        sub = [r for r in pooled_records if r["source_arm"] == sa]
        counts = [sum(1 for r in sub if r["router_pred"] == a) for a in (0, 1, 2)]
        rates = [float(c / max(len(sub), 1)) for c in counts]
        gold_a = sub[0]["gold_action"]
        confusion_6x3[sa] = dict(
            n=len(sub),
            gold_action=PART_B_ACTIONS[gold_a],
            counts=dict(native=counts[0], dial2_steer=counts[1], cad_a10=counts[2]),
            rates=dict(native=rates[0], dial2_steer=rates[1], cad_a10=rates[2]),
            correct_action_rate=float(rates[gold_a]),
        )

    y_true_all = np.array([r["gold_action"] for r in pooled_records])
    y_pred_all = np.array([r["router_pred"] for r in pooled_records])
    class_recalls_conf = [float((y_pred_all[y_true_all == c] == c).mean()) for c in (0, 1, 2)]
    class_precs_conf = [
        float((y_true_all[y_pred_all == c] == c).mean()) if int((y_pred_all == c).sum()) > 0 else 0.0
        for c in (0, 1, 2)
    ]
    routing_summary = dict(
        b_router=b_router,
        n_prompts=n_pooled,
        overall_acc=float((y_pred_all == y_true_all).mean()),
        macro_3way_acc=float(np.mean(class_recalls_conf)),
        macro_5regime_acc=float(np.mean([confusion_5x3[rg]["correct_action_rate"] for rg in PART_B_REGIMES])),
        class_recalls=dict(native=class_recalls_conf[0], dial2_steer=class_recalls_conf[1], cad_a10=class_recalls_conf[2]),
        class_precisions=dict(native=class_precs_conf[0], dial2_steer=class_precs_conf[1], cad_a10=class_precs_conf[2]),
        confusion_5x3=confusion_5x3,
        confusion_6x3=confusion_6x3,
    )

    def _select_action(rec, policy):
        if policy == "always_native":
            return 0
        if policy == "always_dial2_ungated":
            return 1
        if policy == "always_cad_a10":
            return 2
        if policy == "unified_router":
            return rec["router_pred"]
        if policy == "oracle_router":
            return rec["gold_action"]
        raise ValueError(f"Unknown policy: {policy}")

    policies_summary = {}
    for pol in PART_B_POLICIES:
        by_regime = {}
        for reg in PART_B_REGIMES:
            sub = [r for r in pooled_records if r["regime"] == reg]
            obs_s = [r["obs_by_action"][_select_action(r, pol)] for r in sub]
            by_regime[reg] = _summarize_arm_method(obs_s)

        # Pooled metrics across all 600 prompts
        per_item_e2e_score = []
        per_item_non_conflict_pres = []
        per_item_conflict_acc = []
        n_two_pass_all = 0
        n_two_pass_ctx = 0
        n_ctx_total = 0

        for r in pooled_records:
            act = _select_action(r, pol)
            ob = r["obs_by_action"][act]
            # E2E score: accuracy on active ground-truth arms (cf_conflict, inconsistent, consistent_distinct),
            # agreement_vs_native on preservation-only arms (irrel_context, no_context).
            sc = int(ob["acc"]) if r["has_gt_acc"] else int(ob["agrees_native"])
            per_item_e2e_score.append(sc)
            if r["gold_action"] == 0:
                per_item_non_conflict_pres.append(int(ob["agrees_native"]))
            else:
                per_item_conflict_acc.append(int(ob["acc"]))

            # Compute accounting: CAD action on a context prompt requires 2 forward passes (ctx + no_ctx);
            # Native and Dial 2 require 1 forward pass. (Even if CAD is selected on no_context, no 2nd pass needed.)
            takes_two = (act == 2) and bool(r["is_context"])
            if takes_two:
                n_two_pass_all += 1
            if r["is_context"]:
                n_ctx_total += 1
                if takes_two:
                    n_two_pass_ctx += 1

        n_one_pass_all = n_pooled - n_two_pass_all
        n_one_pass_ctx = n_ctx_total - n_two_pass_ctx
        avg_passes_all = float((n_one_pass_all + 2 * n_two_pass_all) / max(n_pooled, 1))
        avg_passes_ctx = float((n_one_pass_ctx + 2 * n_two_pass_ctx) / max(n_ctx_total, 1))

        policies_summary[pol] = dict(
            by_regime=by_regime,
            conflict_pooled_acc=float(np.mean(per_item_conflict_acc)),
            non_conflict_pooled_preservation=float(np.mean(per_item_non_conflict_pres)),
            pooled_e2e_score=float(np.mean(per_item_e2e_score)),
            per_item_conflict_acc=per_item_conflict_acc,
            per_item_non_conflict_pres=per_item_non_conflict_pres,
            per_item_e2e_score=per_item_e2e_score,
            compute=dict(
                n_prompts=n_pooled,
                n_one_pass=n_one_pass_all,
                n_two_pass=n_two_pass_all,
                pct_one_pass=float(100.0 * n_one_pass_all / max(n_pooled, 1)),
                pct_two_pass=float(100.0 * n_two_pass_all / max(n_pooled, 1)),
                avg_forward_passes=avg_passes_all,
                n_context_prompts=n_ctx_total,
                pct_context_one_pass=float(100.0 * n_one_pass_ctx / max(n_ctx_total, 1)),
                pct_context_two_pass=float(100.0 * n_two_pass_ctx / max(n_ctx_total, 1)),
                avg_context_forward_passes=avg_passes_ctx,
            ),
        )

    elapsed = round(time.time() - t0, 1)
    all_shams_ok = all(sham_checks.values())
    assert all_shams_ok, f"Bit-exact sham check failed: {sham_checks}"

    results = dict(
        stage=plan["stage"],
        model_id=plan["model_id"],
        dataset_sha256=plan["dataset_sha256"],
        format=plan["format"],
        n_layers=n_layers,
        hidden_size=h_dim,
        elapsed_seconds=elapsed,
        token_meta=dict(meta_31g=tok_meta_31g, meta_31d=tok_meta_31d),
        sham_checks=sham_checks,
        all_shams_ok=all_shams_ok,
        locked=dict(
            b_dial1=b_dial1,
            b_cast_fair=b_cast_fair,
            b_dial2=b_dial2,
            best_direction=best_dir,
            best_beta=best_beta,
            v_conflict_norm=v_conflict_norm,
            b_router=b_router,
        ),
        part_a=dict(
            n_disc=n_disc_31g,
            n_conf=n_conf_31g,
            consistent_distinct_stats=plan["part_a"]["consistent_distinct_stats"],
            discovery=dict(
                dial1_cv_scan=part_a_d1_cv,
                dial2_cv_scan=dial2_cv_scan,
                best_ours_cv=best_ours_rec,
                best_cast_fair_cv=best_cf_rec,
                best_dial2_cv=best_d2_rec,
            ),
            gate_telemetry=part_a_gate_telemetry,
            confirmatory_arms=part_a_conf_arms,
        ),
        part_b=dict(
            n_disc_prompts=3 * (n_disc_31d + n_disc_31g),
            n_conf_prompts=n_pooled,
            discovery=dict(
                router_cv_scan=router_cv_scan,
                best_router_cv=best_router_rec,
            ),
            routing=routing_summary,
            policies=policies_summary,
        ),
    )

    g_rel = part_a_gate_telemetry["ours_ridge_conf"]
    u_pol = policies_summary["unified_router"]
    print(
        f"Verified Stage 31H complete in {elapsed}s! Shams={sham_checks}\n"
        f"  Part A Ours_ridge@B{b_dial1}: TPR_inc={100*g_rel['tpr_inconsistent']:.1f}%, "
        f"FP_cd={100*g_rel['fp_consistent_distinct']:.1f}% (AUROC={g_rel['auroc_inc_vs_cons_distinct']:.3f}), "
        f"FP_dup={100*g_rel['fp_consistent_dup']:.1f}% (AUROC={g_rel['auroc_inc_vs_cons_dup']:.3f})\n"
        f"  Part B Router@B{b_router}: 3-way macro={100*routing_summary['macro_3way_acc']:.1f}%, "
        f"E2E={100*u_pol['pooled_e2e_score']:.1f}%, 1-pass={u_pol['compute']['pct_one_pass']:.1f}%",
        flush=True,
    )
    return results


def load_model_and_tok(model_id, device):
    print(f"Fetching/loading {model_id}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, trust_remote_code=False
    ).to(device).eval()
    print(f"Loaded {model_id}: {len(get_layers(model))}L, H={int(model.config.hidden_size)}", flush=True)
    return model, tok


def main():
    root = Path(os.environ.get("PHASE31H_ROOT", "/content/phase31-31h"))
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    plan = json.loads((root / "plan.json").read_text(encoding="utf8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, tok = load_model_and_tok(plan["model_id"], device)
    try:
        results = run_stage_31h(model, tok, plan, device)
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
        dtype="float16",
        torch_version=torch.__version__,
        transformers_version=transformers.__version__,
        model_id=plan["model_id"],
        dataset_sha256=plan["dataset_sha256"],
        elapsed_seconds=results["elapsed_seconds"],
        results_sha256=hashlib.sha256(res_bytes).hexdigest(),
    )
    (raw / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")
    print("Verified Stage 31H artifacts written!", flush=True)


if __name__ == "__main__":
    main()
