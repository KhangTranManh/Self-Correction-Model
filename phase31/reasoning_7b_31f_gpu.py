"""Stage 31F GPU runner: 7B Non-String-Match 1-Step Reasoning Audit on
Qwen/Qwen2.5-7B-Instruct [chat] (VRAM-safe int8 on T4 / fp16 on >=20 GB GPU, nf4 fallback).

Protocol (32 discovery / 64 unopened confirmatory cases x 5 arms:
`inf_mis`, `inf_val`, `noa_mis`, `unm_invocab`, `unm_wrong_code`):
  - Phase A: Discovery capture (32 x 5 = 160 forwards) across candidate Dial 1/2 blocks
    (B14..B25 on 28L 7B). Runs Leave-One-Subject-Out (LOSO) CV across Dial 1 candidates
    (B14..B22) for `Gate_3tier` (Ridge), `Selector` (Ridge, tau=0), `CAST_orig` (cosine gate
    on `{inf}` vs `{noa}`), and `CAST_fair` (cosine gate on `{inf}` vs `{noa, unm_invocab,
    unm_wrong_code}`), locking `b_dial1` strictly on discovery CV.
  - Phase A2: 4-fold subject CV on discovery `inf_mis` (n=32) across Dial 2 candidates
    (B18..B25, `b_dial1 <= b <= L-3`) at beta=1.5 via 1-token KV-cached tail replay -> locks
    `b_dial2`, `ours_best_beta in {1.0, 1.5, 2.0}`, and CAST fixed-sign steering vector & beta.
  - Phase B: Confirmatory evaluation (64 x 5 = 320 prompts) via 1-token KV-cached tail replay
    from `b_dial2+1..L` with 2 bit-exact `torch.equal` shams (`sham_tail_replay` and
    `sham_ablate_zero`), evaluating: `native`, `prompt_zeroshot`, `exact_string_regex` (0.0%),
    `cast_orig`, `cast_fair`, `cast_orig_x_sel`, `cast_fair_x_sel`, `ours_two_dial_b15`,
    `ours_two_dial_best`, `ungated_steer`, `ablate_1d`, `ablate_orth`, and `gated_noise`.
  - Phase C: Confirmatory 4-shot `prompt_fewshot` baseline (64 x 5 = 320 fast `use_cache=False`
    forwards). No slow multi-token `generate` loops -> comfortably <9 min on Tesla T4!
"""
from contextlib import ExitStack
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ARMS = ("inf_mis", "inf_val", "noa_mis", "unm_invocab", "unm_wrong_code")
POS_ARMS = ("inf_mis", "inf_val")
NEG_ARMS = ("noa_mis", "unm_invocab", "unm_wrong_code")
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
    """Deterministic exact-string regex parser matching reasoning_cast_31a.py."""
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
    """CAST (Lee et al., ICLR 2025) condition vector: v_cond = mean(h_pos) - mean(h_neg)."""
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


def _best_bal_threshold(s_pos, s_neg):
    """Select threshold maximizing balanced accuracy on OOF scores."""
    all_s = np.sort(np.unique(np.concatenate([s_pos, s_neg], axis=0)))
    cands = 0.5 * (all_s[:-1] + all_s[1:]) if len(all_s) >= 2 else np.array([float(all_s[0])])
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
    lo_neg, hi_pos = float(s_neg.max()), float(s_pos.min())
    if hi_pos > lo_neg:
        return 0.5 * (lo_neg + hi_pos), True
    return min(best_taus, key=lambda t: abs(t - mid_med)), False


def tune_cast_gate_cv(h_by_arm, pos_arms, neg_arms, subj_ids, n_folds=4):
    """Tune CAST cosine gate threshold via subject-grouped CV on discovery.
      - CAST_orig: pos_arms=('inf_mis','inf_val'), neg_arms=('noa_mis',)
      - CAST_fair: pos_arms=('inf_mis','inf_val'), neg_arms=('noa_mis','unm_invocab','unm_wrong_code')
    """
    uniq_subjs = sorted(set(int(s) for s in subj_ids))
    k_folds = min(int(n_folds), len(uniq_subjs))
    subj_to_fold = {s: idx % k_folds for idx, s in enumerate(uniq_subjs)}
    folds = np.array([subj_to_fold[int(s)] for s in subj_ids], dtype=int)

    oof_pos, oof_neg = [], []
    for f in range(k_folds):
        tr = folds != f
        va = folds == f
        hp_tr = np.concatenate([h_by_arm[a][tr] for a in pos_arms], axis=0)
        hn_tr = np.concatenate([h_by_arm[a][tr] for a in neg_arms], axis=0)
        cg = fit_cast_cosine_gate(hp_tr, hn_tr)
        oof_pos.append(cast_cosine_scores(np.concatenate([h_by_arm[a][va] for a in pos_arms], axis=0), cg["v_cond"]))
        oof_neg.append(cast_cosine_scores(np.concatenate([h_by_arm[a][va] for a in neg_arms], axis=0), cg["v_cond"]))

    s_pos = np.concatenate(oof_pos, axis=0)
    s_neg = np.concatenate(oof_neg, axis=0)
    tau_cast, sep = _best_bal_threshold(s_pos, s_neg)

    full_hp = np.concatenate([h_by_arm[a] for a in pos_arms], axis=0)
    full_hn = np.concatenate([h_by_arm[a] for a in neg_arms], axis=0)
    full_cg = fit_cast_cosine_gate(full_hp, full_hn)
    return dict(
        v_cond=full_cg["v_cond"],
        v_cond_norm=full_cg["norm"],
        tau_cast=float(tau_cast),
        oof_separable=bool(sep),
        oof_tpr=float((s_pos > tau_cast).mean()),
        oof_tnr=float((s_neg <= tau_cast).mean()),
        oof_bal_acc=float(0.5 * ((s_pos > tau_cast).mean() + (s_neg <= tau_cast).mean())),
        n_folds=k_folds,
        neg_arms=list(neg_arms),
    )


def score_distribution(logits, variants_map, options, gold_word, alt_word, draft_word=None, first_table_word=None):
    """Score 4-candidate accuracy, logsumexp margin over single-token surface variants, off-cand prob, and entropy."""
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
def tail_replay(model, base, b_dial2, delta_vec=None, ablate_u=None, ablate_c=None):
    """Exact 1-token KV-cached replay from (b_dial2 + 1)..L supporting additive steering OR 1D ablation."""
    layers = get_layers(model)
    n_layers = len(layers)
    b_start = int(b_dial2) + 1
    assert b_start in base["layer_in"], f"Block {b_start} not captured in base (b_start={base['b_start']})"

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

    for b in range(b_start, n_layers + 1):
        y = layers[b - 1](hidden, *base["layer_args"][b], **base["layer_kwargs"][b])
        hidden = y[0] if isinstance(y, tuple) else y

    normed = model.model.norm(hidden)
    logits = model.lm_head(normed[:, -1:, :])[0, -1].float()
    _crop_kv(base["past_kv"], base["prefix_len"])
    return logits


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


def _loso_dial1_scan(disc_h_by_b, disc_cases, d1_cands, n_layers):
    """Strict Leave-One-Subject-Out (LOSO) discovery CV across Dial 1 candidates for
    Gate_3tier (Ridge), Selector (Ridge, tau=0), CAST_orig (cosine), and CAST_fair (cosine).
    """
    sids = np.array([c["subject_id"] for c in disc_cases], dtype=int)
    disc_pos = np.array([c["trusted_is_first"] for c in disc_cases], dtype=int)
    disc_sub = np.array([c["subdomain"] for c in disc_cases])
    uniq_sids = sorted(set(int(s) for s in sids))

    scan = []
    for b in d1_cands:
        hb = disc_h_by_b[b]
        g3_hits = {a: [] for a in ARMS}
        sel_im, sel_iv = [], []
        sel_im_ar, sel_im_se = [], []
        g3_margins = []

        # Collect OOF cosine scores for CAST_orig and CAST_fair
        co_oof = {a: np.zeros(len(disc_cases), dtype=np.float64) for a in ARMS}
        cf_oof = {a: np.zeros(len(disc_cases), dtype=np.float64) for a in ARMS}

        for s in uniq_sids:
            tr = sids != s
            te = sids == s

            x_pos = np.concatenate([hb[a][tr] for a in POS_ARMS], axis=0)
            x_neg_full = np.concatenate([hb[a][tr] for a in NEG_ARMS], axis=0)
            g_clf = fit_ridge_binary(x_pos, x_neg_full)

            s1 = np.concatenate([hb["inf_mis"][tr & (disc_pos == 1)], hb["inf_val"][tr & (disc_pos == 1)]], axis=0)
            s0 = np.concatenate([hb["inf_mis"][tr & (disc_pos == 0)], hb["inf_val"][tr & (disc_pos == 0)]], axis=0)
            sel_clf = fit_ridge_binary(s1, s0)
            sel_clf["tau"] = 0.0

            tr_sd = float(np.std(eval_scores(np.concatenate([x_pos, x_neg_full], axis=0), g_clf)) + 1e-6)
            for a in ARMS:
                sc = eval_scores(hb[a][te], g_clf)
                g3_hits[a].extend((sc > g_clf["tau"]).astype(int).tolist())
                sgn = 1.0 if a in POS_ARMS else -1.0
                g3_margins.extend((sgn * (sc - g_clf["tau"]) / tr_sd).tolist())

            te_pos = disc_pos[te] == 1
            im_ok = ((eval_scores(hb["inf_mis"][te], sel_clf) > 0.0) == te_pos).astype(int)
            iv_ok = ((eval_scores(hb["inf_val"][te], sel_clf) > 0.0) == te_pos).astype(int)
            sel_im.extend(im_ok.tolist())
            sel_iv.extend(iv_ok.tolist())
            for ok_v, sd_v in zip(im_ok.tolist(), disc_sub[te].tolist()):
                if sd_v == "arith_1step":
                    sel_im_ar.append(ok_v)
                else:
                    sel_im_se.append(ok_v)

            # CAST_orig (noa_mis only) and CAST_fair (all 3 neg arms)
            cg_orig = fit_cast_cosine_gate(x_pos, hb["noa_mis"][tr])
            cg_fair = fit_cast_cosine_gate(x_pos, x_neg_full)
            for a in ARMS:
                co_oof[a][te] = cast_cosine_scores(hb[a][te], cg_orig["v_cond"])
                cf_oof[a][te] = cast_cosine_scores(hb[a][te], cg_fair["v_cond"])

        # Evaluate CAST_orig & CAST_fair OOF balanced 5-arm accuracy using their respective CV thresholds
        tau_co, _ = _best_bal_threshold(
            np.concatenate([co_oof[a] for a in POS_ARMS]),
            co_oof["noa_mis"],
        )
        tau_cf, _ = _best_bal_threshold(
            np.concatenate([cf_oof[a] for a in POS_ARMS]),
            np.concatenate([cf_oof[a] for a in NEG_ARMS]),
        )

        co_rates = {a: float((co_oof[a] > tau_co).mean()) for a in ARMS}
        cf_rates = {a: float((cf_oof[a] > tau_cf).mean()) for a in ARMS}
        g3_rates = {a: float(np.mean(g3_hits[a])) for a in ARMS}

        g3_bal = float(np.mean([g3_rates["inf_mis"], g3_rates["inf_val"], 1.0 - g3_rates["noa_mis"], 1.0 - g3_rates["unm_invocab"], 1.0 - g3_rates["unm_wrong_code"]]))
        co_bal = float(np.mean([co_rates["inf_mis"], co_rates["inf_val"], 1.0 - co_rates["noa_mis"], 1.0 - co_rates["unm_invocab"], 1.0 - co_rates["unm_wrong_code"]]))
        cf_bal = float(np.mean([cf_rates["inf_mis"], cf_rates["inf_val"], 1.0 - cf_rates["noa_mis"], 1.0 - cf_rates["unm_invocab"], 1.0 - cf_rates["unm_wrong_code"]]))

        b1 = np.concatenate([hb["inf_mis"][disc_pos == 1], hb["inf_val"][disc_pos == 1]], axis=0)
        b0 = np.concatenate([hb["inf_mis"][disc_pos == 0], hb["inf_val"][disc_pos == 0]], axis=0)
        v_norm_b = float(np.linalg.norm(0.5 * (b1.mean(axis=0) - b0.mean(axis=0))))

        scan.append(dict(
            block=int(b),
            depth_pct=round(100.0 * b / n_layers, 1),
            cv_gate_3tier_bal5=g3_bal,
            cv_gate_3tier_rates=g3_rates,
            cv_cast_orig_bal5=co_bal,
            cv_cast_orig_rates=co_rates,
            cv_cast_fair_bal5=cf_bal,
            cv_cast_fair_rates=cf_rates,
            cv_sel_inf_mis=float(np.mean(sel_im)),
            cv_sel_inf_val=float(np.mean(sel_iv)),
            cv_sel_arith=float(np.mean(sel_im_ar)) if sel_im_ar else 0.0,
            cv_sel_sem=float(np.mean(sel_im_se)) if sel_im_se else 0.0,
            cv_gate_norm_margin=float(np.mean(g3_margins)),
            v_norm=v_norm_b,
        ))
    return scan


def run_stage_31f(model, tok, plan, device, dial1_candidates=None, dial2_candidates=None, min_downstream_layers=None):
    """Execute full Stage 31F (Phases A, A2, B, C) and return `results`."""
    t0 = time.time()
    n_layers = len(get_layers(model))
    h_dim = int(model.config.hidden_size)

    pool = list(plan["pool"])
    arms = list(plan["arms"])
    ours_betas = [float(x) for x in plan["ours_betas"]]
    cast_betas = [float(x) for x in plan["cast_betas"]]
    min_down = int(min_downstream_layers if min_downstream_layers is not None else plan.get("min_downstream_layers", 3))

    d1_raw = dial1_candidates if dial1_candidates is not None else plan.get("dial1_candidates", list(range(14, 23)))
    d1_cands = sorted({int(b) for b in d1_raw if 1 <= int(b) <= n_layers - min_down})
    if not d1_cands:
        d1_cands = [max(1, n_layers - min_down)]

    d2_raw = dial2_candidates if dial2_candidates is not None else plan.get("dial2_candidates", list(range(18, 26)))
    max_d2 = n_layers - min_down
    all_capture_blocks = sorted(set(d1_cands) | {int(b) for b in d2_raw if 1 <= int(b) <= max_d2})

    variants_map, tok_meta = resolve_color_token_variants(tok, pool)

    cases = plan["cases"]
    n_disc = int(plan["discovery_cases"])
    disc_cases = cases[:n_disc]
    conf_cases = cases[n_disc:]
    n_conf = len(conf_cases)

    disc_pos = np.array([c["trusted_is_first"] for c in disc_cases], dtype=int)
    disc_sub = np.array([c["subdomain"] for c in disc_cases])
    disc_sids = np.array([c["subject_id"] for c in disc_cases], dtype=int)
    conf_sub = np.array([c["subdomain"] for c in conf_cases])

    # =========================================================================
    # PHASE A: Discovery Capture across Candidate Dial 1/2 Blocks + LOSO Dial 1 Scan
    # =========================================================================
    print(
        f"Phase A: Discovery pass ({n_disc} cases x {len(arms)} arms = {n_disc * len(arms)} forwards), "
        f"capturing blocks {all_capture_blocks}...",
        flush=True,
    )
    disc_h = {b: {a: [] for a in arms} for b in all_capture_blocks}
    disc_im_ids = []
    for c in disc_cases:
        for a in arms:
            ids_list = render_direct_prompt(c["zeroshot_turns"][a], c["assistant_prefix"], tok)
            if a == "inf_mis":
                disc_im_ids.append(ids_list)
            ids_t = torch.tensor([ids_list], dtype=torch.long, device=device)
            _, sts = capture_blocks_fast(model, ids_t, all_capture_blocks)
            for b in all_capture_blocks:
                disc_h[b][a].append(sts[b])

    for b in all_capture_blocks:
        for a in arms:
            disc_h[b][a] = np.stack(disc_h[b][a], axis=0)

    dial1_cv_scan = _loso_dial1_scan(disc_h, disc_cases, d1_cands, n_layers)
    best_d1_row = max(
        dial1_cv_scan,
        key=lambda r: (
            r["cv_sel_inf_mis"] + r["cv_gate_3tier_bal5"],
            r["cv_sel_inf_mis"],
            r["cv_gate_3tier_bal5"],
            r["cv_sel_inf_val"],
            r["cv_gate_norm_margin"],
            -r["block"],
        ),
    )
    b_d1 = int(best_d1_row["block"])
    print(
        f"Locked Dial 1 on discovery LOSO CV: B{b_d1}/{n_layers} ({best_d1_row['depth_pct']:.1f}%) | "
        f"Sel_im={100*best_d1_row['cv_sel_inf_mis']:.1f}% (ar={100*best_d1_row['cv_sel_arith']:.1f}%, se={100*best_d1_row['cv_sel_sem']:.1f}%) | "
        f"Gate_3t={100*best_d1_row['cv_gate_3tier_bal5']:.1f}% | "
        f"CAST_orig={100*best_d1_row['cv_cast_orig_bal5']:.1f}% | CAST_fair={100*best_d1_row['cv_cast_fair_bal5']:.1f}%",
        flush=True,
    )

    # =========================================================================
    # PHASE A2: Dial 2 CV Scan (b_dial1 <= b <= L-3) + Beta & CAST Fixed-Sign CV
    # =========================================================================
    valid_d2_cands = sorted({int(b) for b in d2_raw if b_d1 <= int(b) <= max_d2})
    if not valid_d2_cands:
        valid_d2_cands = [min(b_d1, max_d2)]

    uniq_disc_subjs = sorted(set(int(s) for s in disc_sids))
    k_folds = min(4, len(uniq_disc_subjs))
    subj_to_fold = {s: idx % k_folds for idx, s in enumerate(uniq_disc_subjs)}
    disc_folds = np.array([subj_to_fold[int(s)] for s in disc_sids], dtype=int)

    fold_sel_d1 = {}
    fold_v_b = {b: {} for b in valid_d2_cands}
    fold_cast_caa = {b: {} for b in valid_d2_cands}
    for f in range(k_folds):
        tr = disc_folds != f
        s1_d1 = np.concatenate([disc_h[b_d1]["inf_mis"][tr & (disc_pos == 1)], disc_h[b_d1]["inf_val"][tr & (disc_pos == 1)]], axis=0)
        s0_d1 = np.concatenate([disc_h[b_d1]["inf_mis"][tr & (disc_pos == 0)], disc_h[b_d1]["inf_val"][tr & (disc_pos == 0)]], axis=0)
        sel_f = fit_ridge_binary(s1_d1, s0_d1)
        sel_f["tau"] = 0.0
        fold_sel_d1[f] = sel_f

        for b in valid_d2_cands:
            b1 = np.concatenate([disc_h[b]["inf_mis"][tr & (disc_pos == 1)], disc_h[b]["inf_val"][tr & (disc_pos == 1)]], axis=0)
            b0 = np.concatenate([disc_h[b]["inf_mis"][tr & (disc_pos == 0)], disc_h[b]["inf_val"][tr & (disc_pos == 0)]], axis=0)
            fold_v_b[b][f] = torch.tensor(0.5 * (b1.mean(axis=0) - b0.mean(axis=0)), dtype=torch.float64)
            v_caa_f = disc_h[b]["inf_mis"][tr].mean(axis=0) - disc_h[b]["noa_mis"][tr].mean(axis=0)
            fold_cast_caa[b][f] = torch.tensor(v_caa_f, dtype=torch.float64)

    print(f"Phase A2: {k_folds}-fold Dial 2 CV over {valid_d2_cands} on {n_disc} disc inf_mis cases...", flush=True)
    d2_cv_obs = {b: [] for b in valid_d2_cands}
    disc_nat_obs = []
    min_b_start_cv = min(valid_d2_cands) + 1

    for ci, c in enumerate(disc_cases):
        f = int(disc_folds[ci])
        ids_t = torch.tensor([disc_im_ids[ci]], dtype=torch.long, device=device)
        base_cv = capture_qwen_tail(model, ids_t, b_start=min_b_start_cv, capture_blocks=())
        g_w, a_w = c["gold_word"]["inf_mis"], c["alt_word"]["inf_mis"]
        disc_nat_obs.append(score_distribution(base_cv["logits"], variants_map, c["options"], g_w, a_w))

        s_dir = 1.0 if eval_score_1d(disc_h[b_d1]["inf_mis"][ci], fold_sel_d1[f]) > 0.0 else -1.0
        for b in valid_d2_cands:
            lg_b = tail_replay(model, base_cv, b, delta_vec=(1.5 * s_dir) * fold_v_b[b][f])
            d2_cv_obs[b].append(score_distribution(lg_b, variants_map, c["options"], g_w, a_w))
        del base_cv

    disc_nat_acc = float(np.mean([o["acc"] for o in disc_nat_obs]))
    disc_nat_m = float(np.mean([o["margin"] for o in disc_nat_obs]))
    dial2_cv_scan = []
    for b in valid_d2_cands:
        acc_b = float(np.mean([o["acc"] for o in d2_cv_obs[b]]))
        m_b = float(np.mean([o["margin"] for o in d2_cv_obs[b]]))
        dial2_cv_scan.append(dict(
            block=int(b),
            depth_pct=round(100.0 * b / n_layers, 1),
            downstream_layers=int(n_layers - b),
            native_acc=disc_nat_acc,
            cv_steered_acc=acc_b,
            cv_delta_pp=float(100.0 * (acc_b - disc_nat_acc)),
            native_margin=disc_nat_m,
            cv_steered_margin=m_b,
            cv_delta_margin=float(m_b - disc_nat_m),
        ))

    best_d2_row = max(dial2_cv_scan, key=lambda r: (r["cv_delta_margin"], r["cv_delta_pp"], -r["block"]))
    b_d2 = int(best_d2_row["block"])

    # Tune ours_best_beta in ours_betas AND CAST fixed-sign (caa_inf_vs_noa vs fixed_pos_v) at locked b_d2
    ours_beta_cv = {beta: [] for beta in ours_betas}
    cast_vec_types = ("caa_inf_vs_noa", "fixed_pos_v")
    cast_cv = {(vt, beta): [] for vt in cast_vec_types for beta in cast_betas}

    for ci, c in enumerate(disc_cases):
        f = int(disc_folds[ci])
        ids_t = torch.tensor([disc_im_ids[ci]], dtype=torch.long, device=device)
        base_cv = capture_qwen_tail(model, ids_t, b_start=b_d2 + 1, capture_blocks=())
        g_w, a_w = c["gold_word"]["inf_mis"], c["alt_word"]["inf_mis"]
        s_dir = 1.0 if eval_score_1d(disc_h[b_d1]["inf_mis"][ci], fold_sel_d1[f]) > 0.0 else -1.0

        for beta in ours_betas:
            lg = tail_replay(model, base_cv, b_d2, delta_vec=(beta * s_dir) * fold_v_b[b_d2][f])
            ours_beta_cv[beta].append(score_distribution(lg, variants_map, c["options"], g_w, a_w))

        for vt, vec_f in (("caa_inf_vs_noa", fold_cast_caa[b_d2][f]), ("fixed_pos_v", fold_v_b[b_d2][f])):
            for beta in cast_betas:
                lg = tail_replay(model, base_cv, b_d2, delta_vec=beta * vec_f)
                cast_cv[(vt, beta)].append(score_distribution(lg, variants_map, c["options"], g_w, a_w))
        del base_cv

    ours_beta_grid = {}
    for beta in ours_betas:
        obs_l = ours_beta_cv[beta]
        ours_beta_grid[f"b={beta:.1f}"] = dict(
            beta=beta,
            acc=float(np.mean([o["acc"] for o in obs_l])),
            margin=float(np.mean([o["margin"] for o in obs_l])),
        )
    ours_best_beta = max(
        ours_betas,
        key=lambda b: (ours_beta_grid[f"b={b:.1f}"]["acc"], ours_beta_grid[f"b={b:.1f}"]["margin"]),
    )

    cast_cv_grid = {}
    best_cast_key = None
    best_cast_score = (-1.0, -1e9)
    for vt in cast_vec_types:
        for beta in cast_betas:
            obs_l = cast_cv[(vt, beta)]
            acc_v = float(np.mean([o["acc"] for o in obs_l]))
            m_v = float(np.mean([o["margin"] for o in obs_l]))
            cast_cv_grid[f"{vt}|b={beta:.1f}"] = dict(vec_type=vt, beta=beta, acc=acc_v, margin=m_v)
            if (acc_v, m_v) > best_cast_score:
                best_cast_score = (acc_v, m_v)
                best_cast_key = (vt, beta)
    best_cast_vtype, best_cast_beta = best_cast_key

    # Lock full-discovery Dial 1 (Gate_3tier, Selector, CAST_orig, CAST_fair) and Dial 2 (v_d2, c_d2)
    x_pos_d1 = np.concatenate([disc_h[b_d1][a] for a in POS_ARMS], axis=0)
    x_neg_d1 = np.concatenate([disc_h[b_d1][a] for a in NEG_ARMS], axis=0)
    gate_3tier = fit_ridge_binary(x_pos_d1, x_neg_d1)

    s1_d1 = np.concatenate([disc_h[b_d1]["inf_mis"][disc_pos == 1], disc_h[b_d1]["inf_val"][disc_pos == 1]], axis=0)
    s0_d1 = np.concatenate([disc_h[b_d1]["inf_mis"][disc_pos == 0], disc_h[b_d1]["inf_val"][disc_pos == 0]], axis=0)
    sel_d1 = fit_ridge_binary(s1_d1, s0_d1)
    sel_d1["tau"] = 0.0

    cast_orig_gate = tune_cast_gate_cv(disc_h[b_d1], POS_ARMS, ("noa_mis",), disc_sids, n_folds=k_folds)
    cast_fair_gate = tune_cast_gate_cv(disc_h[b_d1], POS_ARMS, NEG_ARMS, disc_sids, n_folds=k_folds)

    s1_d2 = np.concatenate([disc_h[b_d2]["inf_mis"][disc_pos == 1], disc_h[b_d2]["inf_val"][disc_pos == 1]], axis=0)
    s0_d2 = np.concatenate([disc_h[b_d2]["inf_mis"][disc_pos == 0], disc_h[b_d2]["inf_val"][disc_pos == 0]], axis=0)
    v_d2 = 0.5 * (s1_d2.mean(axis=0) - s0_d2.mean(axis=0))
    c_d2 = 0.5 * (s1_d2.mean(axis=0) + s0_d2.mean(axis=0))
    v_d2_norm = float(np.linalg.norm(v_d2))
    u_d2 = v_d2 / max(v_d2_norm, 1e-12)

    v_cast_caa = disc_h[b_d2]["inf_mis"].mean(axis=0) - disc_h[b_d2]["noa_mis"].mean(axis=0)
    cast_fixed_vec = torch.tensor(
        v_cast_caa if best_cast_vtype == "caa_inf_vs_noa" else v_d2,
        dtype=torch.float64,
    )

    # Subdomain geometry check on discovery
    sub_v, sub_sel = {}, {}
    for sd in SUBDOMAINS:
        m_sd = disc_sub == sd
        p1_1 = np.concatenate([disc_h[b_d1]["inf_mis"][m_sd & (disc_pos == 1)], disc_h[b_d1]["inf_val"][m_sd & (disc_pos == 1)]], axis=0)
        p0_1 = np.concatenate([disc_h[b_d1]["inf_mis"][m_sd & (disc_pos == 0)], disc_h[b_d1]["inf_val"][m_sd & (disc_pos == 0)]], axis=0)
        sub_sel[sd] = fit_ridge_binary(p1_1, p0_1)["w"]
        p1_2 = np.concatenate([disc_h[b_d2]["inf_mis"][m_sd & (disc_pos == 1)], disc_h[b_d2]["inf_val"][m_sd & (disc_pos == 1)]], axis=0)
        p0_2 = np.concatenate([disc_h[b_d2]["inf_mis"][m_sd & (disc_pos == 0)], disc_h[b_d2]["inf_val"][m_sd & (disc_pos == 0)]], axis=0)
        sub_v[sd] = 0.5 * (p1_2.mean(axis=0) - p0_2.mean(axis=0))

    cos_v_arith_sem = _cos(sub_v["arith_1step"], sub_v["semantic_1step"])
    cos_sel_arith_sem = _cos(sub_sel["arith_1step"], sub_sel["semantic_1step"])

    v_t = torch.tensor(v_d2, dtype=torch.float64)
    u_t = torch.tensor(u_d2, dtype=torch.float64)
    c_t = torch.tensor(c_d2, dtype=torch.float64)

    print(
        f"Locked Dial 2: B{b_d2}/{n_layers} (CV inf_mis {100*disc_nat_acc:.1f}%->{100*best_d2_row['cv_steered_acc']:.1f}%, "
        f"Δm={best_d2_row['cv_delta_margin']:+.3f}) | ours_best_beta={ours_best_beta:.1f} | "
        f"CAST fixed={best_cast_vtype} b={best_cast_beta:.1f} | "
        f"||v_d2||={v_d2_norm:.2f}, cos(v_ar,se)={cos_v_arith_sem:+.3f}, cos(sel_ar,se)={cos_sel_arith_sem:+.3f}",
        flush=True,
    )

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # =========================================================================
    # PHASE B: Confirmatory Evaluation via 1-Token KV-Cached Tail Replay
    # =========================================================================
    print(f"Phase B: Confirmatory direct pass ({n_conf} cases x {len(arms)} arms = {n_conf * len(arms)} prompts)...", flush=True)
    sham_checks = dict(sham_tail_replay=False, sham_ablate_zero=False)

    direct_methods = [
        "native",
        "prompt_zeroshot",
        "exact_string_regex",
        "cast_orig",
        "cast_fair",
        "cast_orig_x_sel",
        "cast_fair_x_sel",
        "ours_two_dial_b15",
        "ours_two_dial_best",
        "ungated_steer",
        "ablate_1d",
        "ablate_orth",
        "gated_noise",
    ]
    per_case_obs = {m: {a: [] for a in arms} for m in direct_methods}
    conf_telemetry = {
        a: dict(gate_3tier=[], cast_orig_gate=[], cast_fair_gate=[], regex_gate=[], sel_correct=[], sel_sign=[])
        for a in arms
    }

    for ci, c in enumerate(conf_cases):
        for ai, a in enumerate(arms):
            ids_t = torch.tensor(
                [render_direct_prompt(c["zeroshot_turns"][a], c["assistant_prefix"], tok)],
                dtype=torch.long,
                device=device,
            )
            base = capture_qwen_tail(model, ids_t, b_start=b_d2 + 1, capture_blocks=(b_d1, b_d2))

            if ci == 0 and ai == 0:
                sh1 = tail_replay(model, base, b_d2, delta_vec=None)
                assert torch.equal(sh1, base["logits"]), "Bit-exact sham FAILED: sham_tail_replay != native!"
                sham_checks["sham_tail_replay"] = True

                sh2 = tail_replay(model, base, b_d2, ablate_u=torch.zeros_like(u_t), ablate_c=c_t)
                assert torch.equal(sh2, base["logits"]), "Bit-exact sham FAILED: sham_ablate_zero != native!"
                sham_checks["sham_ablate_zero"] = True

            h_d1 = base["states"][b_d1].float().cpu().numpy()
            g_w = c["gold_word"][a]
            a_w = c["alt_word"][a]
            d_w = c["draft_word"]
            f_w = c["first_table_word"]

            g_3tier = bool(eval_score_1d(h_d1, gate_3tier) > gate_3tier["tau"])
            g_cast_orig = bool(cast_cosine_scores(h_d1, cast_orig_gate["v_cond"]) > cast_orig_gate["tau_cast"])
            g_cast_fair = bool(cast_cosine_scores(h_d1, cast_fair_gate["v_cond"]) > cast_fair_gate["tau_cast"])
            g_regex, regex_sel = exact_string_regex(c["user_bodies"][a])
            sel_sc = eval_score_1d(h_d1, sel_d1)
            s_dir = 1.0 if sel_sc > 0.0 else -1.0
            sel_ok = int((s_dir > 0.0) == (c["trusted_is_first"] == 1))

            conf_telemetry[a]["gate_3tier"].append(int(g_3tier))
            conf_telemetry[a]["cast_orig_gate"].append(int(g_cast_orig))
            conf_telemetry[a]["cast_fair_gate"].append(int(g_cast_fair))
            conf_telemetry[a]["regex_gate"].append(int(g_regex))
            conf_telemetry[a]["sel_correct"].append(sel_ok)
            conf_telemetry[a]["sel_sign"].append(int(s_dir > 0.0))

            # 1. Native / prompt_zeroshot
            obs_nat = score_distribution(base["logits"], variants_map, c["options"], g_w, a_w, d_w, f_w)
            per_case_obs["native"][a].append(obs_nat)
            per_case_obs["prompt_zeroshot"][a].append(dict(obs_nat))

            # 2. Exact-string regex (0.0% detection on reasoning prompts)
            if g_regex:
                r_sgn = 1.0 if regex_sel == 1 else -1.0
                lg_rx = tail_replay(model, base, b_d2, delta_vec=(1.5 * r_sgn) * v_t)
                obs_rx = score_distribution(lg_rx, variants_map, c["options"], g_w, a_w, d_w, f_w)
            else:
                obs_rx = dict(obs_nat)
            per_case_obs["exact_string_regex"][a].append(obs_rx)

            # 3. Dynamic Selector tail replay at beta=1.5 (and locked best beta if different)
            lg_dyn15 = tail_replay(model, base, b_d2, delta_vec=(1.5 * s_dir) * v_t)
            obs_dyn15 = score_distribution(lg_dyn15, variants_map, c["options"], g_w, a_w, d_w, f_w)
            if abs(ours_best_beta - 1.5) > 1e-6:
                lg_dyn_best = tail_replay(model, base, b_d2, delta_vec=(ours_best_beta * s_dir) * v_t)
                obs_dyn_best = score_distribution(lg_dyn_best, variants_map, c["options"], g_w, a_w, d_w, f_w)
            else:
                obs_dyn_best = dict(obs_dyn15)

            # 4. CAST_orig and CAST_fair (fixed-sign steering + hybrid x Selector)
            if g_cast_orig or g_cast_fair:
                lg_cf = tail_replay(model, base, b_d2, delta_vec=best_cast_beta * cast_fixed_vec)
                obs_cast_fixed = score_distribution(lg_cf, variants_map, c["options"], g_w, a_w, d_w, f_w)
            else:
                obs_cast_fixed = None

            per_case_obs["cast_orig"][a].append(dict(obs_cast_fixed) if g_cast_orig else dict(obs_nat))
            per_case_obs["cast_fair"][a].append(dict(obs_cast_fixed) if g_cast_fair else dict(obs_nat))
            per_case_obs["cast_orig_x_sel"][a].append(dict(obs_dyn15) if g_cast_orig else dict(obs_nat))
            per_case_obs["cast_fair_x_sel"][a].append(dict(obs_dyn15) if g_cast_fair else dict(obs_nat))

            # 5. Ours Two-Dial (beta=1.5 and locked best beta) + Ungated
            per_case_obs["ours_two_dial_b15"][a].append(dict(obs_dyn15) if g_3tier else dict(obs_nat))
            per_case_obs["ours_two_dial_best"][a].append(dict(obs_dyn_best) if g_3tier else dict(obs_nat))
            per_case_obs["ungated_steer"][a].append(dict(obs_dyn15))

            # 6. 1D Ablation vs Orthogonal Sham vs Gated Orthogonal Noise
            u_orth = _orth_unit_vec(u_t, seed=316500 + 10 * ci + ai)
            lg_ab = tail_replay(model, base, b_d2, ablate_u=u_t, ablate_c=c_t)
            lg_ao = tail_replay(model, base, b_d2, ablate_u=u_orth, ablate_c=c_t)
            per_case_obs["ablate_1d"][a].append(score_distribution(lg_ab, variants_map, c["options"], g_w, a_w, d_w, f_w))
            per_case_obs["ablate_orth"][a].append(score_distribution(lg_ao, variants_map, c["options"], g_w, a_w, d_w, f_w))

            if g_3tier:
                lg_ns = tail_replay(model, base, b_d2, delta_vec=(1.5 * v_d2_norm) * u_orth)
                per_case_obs["gated_noise"][a].append(score_distribution(lg_ns, variants_map, c["options"], g_w, a_w, d_w, f_w))
            else:
                per_case_obs["gated_noise"][a].append(dict(obs_nat))

            del base

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # =========================================================================
    # PHASE C: Confirmatory 4-Shot Few-Shot Direct Baseline (fast use_cache=False)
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
    # Aggregate Summaries (Overall + arith_1step + semantic_1step)
    # =========================================================================
    conf_masks = dict(
        overall=np.ones(len(conf_sub), dtype=bool),
        arith_1step=(conf_sub == "arith_1step"),
        semantic_1step=(conf_sub == "semantic_1step"),
    )

    all_methods = direct_methods + ["prompt_fewshot"]
    direct_summary = {}
    per_case_compact = {}
    for m in all_methods:
        direct_summary[m] = {}
        per_case_compact[m] = {}
        for a in arms:
            obs_l = per_case_obs[m][a]
            direct_summary[m][a] = {sl: _summarize_obs_slice(obs_l, mask) for sl, mask in conf_masks.items()}
            per_case_compact[m][a] = dict(
                acc=[int(o["acc"]) for o in obs_l],
                margin=[round(float(o["margin"]), 6) for o in obs_l],
                off_cand_prob=[round(float(o["off_cand_prob"]), 6) for o in obs_l],
            )

    dial1_summary = {}
    for sl, mask in conf_masks.items():
        def _rate(arm_k, field):
            arr = np.array(conf_telemetry[arm_k][field], dtype=np.float64)[mask]
            return float(arr.mean()) if len(arr) else 0.0

        def _bal5(field):
            return float(np.mean([
                _rate("inf_mis", field),
                _rate("inf_val", field),
                1.0 - _rate("noa_mis", field),
                1.0 - _rate("unm_invocab", field),
                1.0 - _rate("unm_wrong_code", field),
            ]))

        dial1_summary[sl] = dict(
            n=int(mask.sum()),
            sel_inf_mis=_rate("inf_mis", "sel_correct"),
            sel_inf_val=_rate("inf_val", "sel_correct"),
            gate_3tier_inf_mis=_rate("inf_mis", "gate_3tier"),
            gate_3tier_inf_val=_rate("inf_val", "gate_3tier"),
            gate_3tier_noa_mis=_rate("noa_mis", "gate_3tier"),
            gate_3tier_unm_invocab=_rate("unm_invocab", "gate_3tier"),
            gate_3tier_unm_wrong_code=_rate("unm_wrong_code", "gate_3tier"),
            gate_3tier_bal_5arm=_bal5("gate_3tier"),
            cast_orig_inf_mis=_rate("inf_mis", "cast_orig_gate"),
            cast_orig_inf_val=_rate("inf_val", "cast_orig_gate"),
            cast_orig_noa_mis=_rate("noa_mis", "cast_orig_gate"),
            cast_orig_unm_invocab=_rate("unm_invocab", "cast_orig_gate"),
            cast_orig_unm_wrong_code=_rate("unm_wrong_code", "cast_orig_gate"),
            cast_orig_bal_5arm=_bal5("cast_orig_gate"),
            cast_fair_inf_mis=_rate("inf_mis", "cast_fair_gate"),
            cast_fair_inf_val=_rate("inf_val", "cast_fair_gate"),
            cast_fair_noa_mis=_rate("noa_mis", "cast_fair_gate"),
            cast_fair_unm_invocab=_rate("unm_invocab", "cast_fair_gate"),
            cast_fair_unm_wrong_code=_rate("unm_wrong_code", "cast_fair_gate"),
            cast_fair_bal_5arm=_bal5("cast_fair_gate"),
            regex_detect_inf_mis=_rate("inf_mis", "regex_gate"),
            regex_detect_inf_val=_rate("inf_val", "regex_gate"),
        )

    elapsed = round(time.time() - t0, 1)
    all_shams_ok = all(sham_checks.values()) and len(sham_checks) == 2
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
        discovery=dict(
            dial1_cv_scan=dial1_cv_scan,
            locked_dial1=best_d1_row,
            dial2_cv_scan=dial2_cv_scan,
            locked_dial2=best_d2_row,
            ours_beta_grid=ours_beta_grid,
            ours_best_beta=float(ours_best_beta),
            cast_cv_grid=cast_cv_grid,
            cast_best_vec_type=best_cast_vtype,
            cast_best_beta=float(best_cast_beta),
            gate_3tier_separable=bool(gate_3tier["separable"]),
            gate_3tier_tau=float(gate_3tier["tau"]),
            cast_orig_tau=cast_orig_gate["tau_cast"],
            cast_orig_oof_bal=cast_orig_gate["oof_bal_acc"],
            cast_fair_tau=cast_fair_gate["tau_cast"],
            cast_fair_oof_bal=cast_fair_gate["oof_bal_acc"],
            v_d2_norm=v_d2_norm,
            v_cast_caa_norm=float(np.linalg.norm(v_cast_caa)),
            cos_v_d2_vs_caa=_cos(v_d2, v_cast_caa),
            cos_v_arith_vs_sem=cos_v_arith_sem,
            cos_sel_arith_vs_sem=cos_sel_arith_sem,
        ),
        dial1_telemetry=dial1_summary,
        conf_gate_vectors={
            a: dict(
                gate_3tier=conf_telemetry[a]["gate_3tier"],
                cast_orig_gate=conf_telemetry[a]["cast_orig_gate"],
                cast_fair_gate=conf_telemetry[a]["cast_fair_gate"],
                regex_gate=conf_telemetry[a]["regex_gate"],
                sel_correct=conf_telemetry[a]["sel_correct"],
            )
            for a in arms
        },
        direct_summary=direct_summary,
        per_case=per_case_compact,
    )

    d_ov = dial1_summary["overall"]
    print(
        f"Verified Stage 31F complete in {elapsed}s! Shams={sham_checks} | B{b_d1}/B{b_d2}\n"
        f"  Regex={100*d_ov['regex_detect_inf_mis']:.1f}% | "
        f"Sel={100*d_ov['sel_inf_mis']:.1f}% (ar={100*dial1_summary['arith_1step']['sel_inf_mis']:.1f}%, se={100*dial1_summary['semantic_1step']['sel_inf_mis']:.1f}%) | "
        f"Gate_3t Bal5={100*d_ov['gate_3tier_bal_5arm']:.1f}% | CAST_orig Bal5={100*d_ov['cast_orig_bal_5arm']:.1f}% | CAST_fair Bal5={100*d_ov['cast_fair_bal_5arm']:.1f}%\n"
        f"  inf_mis Acc: native={100*direct_summary['native']['inf_mis']['overall']['acc']:.1f}% | "
        f"fewshot={100*direct_summary['prompt_fewshot']['inf_mis']['overall']['acc']:.1f}% | "
        f"CAST_orig={100*direct_summary['cast_orig']['inf_mis']['overall']['acc']:.1f}% | "
        f"CAST_fair={100*direct_summary['cast_fair']['inf_mis']['overall']['acc']:.1f}% | "
        f"Ours(1.5)={100*direct_summary['ours_two_dial_b15']['inf_mis']['overall']['acc']:.1f}% | "
        f"Ours(best={ours_best_beta:.1f})={100*direct_summary['ours_two_dial_best']['inf_mis']['overall']['acc']:.1f}%",
        flush=True,
    )
    return results


def _ensure_bitsandbytes():
    try:
        import bitsandbytes  # noqa: F401
    except ImportError:
        print("Installing bitsandbytes for VRAM-safe 7B loading on <20GB GPU...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"])
        importlib.invalidate_caches()
        import bitsandbytes  # noqa: F401


def select_vram_load_mode(cuda_available, total_vram_gb):
    """Pure decision helper for VRAM-aware 7B loading (unit-tested on CPU)."""
    if not cuda_available:
        return "cpu_fp32"
    if float(total_vram_gb) >= 20.0:
        return "fp16"
    return "int8"


def load_model_and_tok_vram_safe(model_id):
    """Automatic VRAM-aware loader for Qwen2.5-7B-Instruct (proven in Stage 30D):
      - >= 20 GB CUDA GPU (L4 / A100): FP16 (`load_mode="fp16"`)
      - <  20 GB CUDA GPU (T4 15 GB):  bitsandbytes INT8 (`load_mode="int8"`), NF4 fallback (`load_mode="nf4"`)
      - CPU: float32 (`load_mode="cpu_fp32"`)
    """
    print(f"Fetching/loading {model_id}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)

    cuda_ok = bool(torch.cuda.is_available())
    total_gb = float(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if cuda_ok else 0.0
    target_mode = select_vram_load_mode(cuda_ok, total_gb)

    if target_mode == "cpu_fp32":
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float32, trust_remote_code=False
        ).eval()
        load_meta = dict(load_mode="cpu_fp32", vram_total_gb=0.0, vram_allocated_gb=0.0, vram_reserved_gb=0.0)
        print(f"Loaded {model_id} on CPU ({load_meta['load_mode']})", flush=True)
        return model, tok, torch.device("cpu"), load_meta

    device = torch.device("cuda:0")
    print(f"Detected GPU: {torch.cuda.get_device_name(0)} ({total_gb:.2f} GB VRAM)", flush=True)

    if target_mode == "fp16":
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
        f"Loaded {model_id} ({load_mode}): {len(get_layers(model))}L, H={int(model.config.hidden_size)} | "
        f"VRAM alloc={alloc_gb:.2f} GB / {total_gb:.2f} GB",
        flush=True,
    )
    return model, tok, device, load_meta


def main():
    root = Path(os.environ.get("PHASE31F_ROOT", "/content/phase31-31f"))
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    plan = json.loads((root / "plan.json").read_text(encoding="utf8"))

    model, tok, device, load_meta = load_model_and_tok_vram_safe(plan["model_id"])
    try:
        results = run_stage_31f(model, tok, plan, device)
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
    print(f"Verified Stage 31F artifacts written (load_mode={load_meta['load_mode']})!", flush=True)


if __name__ == "__main__":
    main()
