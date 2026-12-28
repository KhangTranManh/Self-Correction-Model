"""Stage 29G GPU scanner: Post-Trained / Instruct Model Transfer & Base-vs-Instruct Comparison.

Evaluates 4 conditions across 3 open, non-gated Instruct models on a single Colab T4:
  1. Qwen/Qwen2.5-3B-Instruct [raw]   (36L, direct twin of Qwen2.5-3B Base)
  2. Qwen/Qwen2.5-3B-Instruct [chat]  (36L, native ChatML template ending with assistant prefix)
  3. HuggingFaceTB/SmolLM2-1.7B-Instruct [raw] (24L, direct twin of SmolLM2-1.7B Base)
  4. microsoft/Phi-3.5-mini-instruct [raw]     (32L, modern Phi-3.5 Instruct, single-token color pool)

For every condition:
  - Full layer scan 1..L for Dial 1 (Gate_std, Gate_invocab, Gate_full, Selector) -> localize b_dial1
  - Causal sweep across ~9 blocks (25%..85% depth, beta=1.5) -> localize b_dial2
  - At (b_dial1, b_dial2): 5-arm gated vs ungated preservation + orthogonal noise sham,
    1D necessity ablation (ablate_1d vs ablate_orth_1d), and 2-sided dose-response
    (beta in {-1.5, -1.0, 0, +1.0, +1.5, +2.0, +3.0})
  - Exact torch.equal sham check (mode="none") on every condition
"""
from contextlib import ExitStack
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ARMS = ("inf_mis", "inf_val", "noa_mis", "unm_invocab", "unm_wrong_code")
BETAS = (-1.5, -1.0, 1.0, 1.5, 2.0, 3.0)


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


def get_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers
    raise AttributeError(f"Unsupported architecture: {type(model)}")


def resolve_color_tokens(tok, pool, tail="trust:"):
    """Resolve exact single-token candidate IDs after a prompt ending in `:` for both BPE and SentencePiece."""
    base = tok.encode(tail, add_special_tokens=False)
    tok_map = {}
    meta = {}
    for w in pool:
        full = tok.encode(f"{tail} {w}", add_special_tokens=False)
        sp = tok.encode(" " + w, add_special_tokens=False)
        no = tok.encode(w, add_special_tokens=False)
        if full[:len(base)] == base and len(full) - len(base) == 1:
            tid = int(full[-1])
            src = "after_colon"
        elif len(sp) == 1:
            tid = int(sp[0])
            src = "leading_space"
        elif len(no) == 1:
            tid = int(no[0])
            src = "bare"
        else:
            raise AssertionError(
                f"Color '{w}' is not a single token (after_colon={full[len(base):]}, sp={sp}, bare={no})"
            )
        tok_map[w] = tid
        meta[w] = dict(token_id=tid, source=src, sp=sp, bare=no)
    assert len(set(tok_map.values())) == len(pool), f"Duplicate candidate token IDs: {tok_map}"
    return tok_map, meta


def apply_color_subst_text(text, color_subst):
    if not color_subst:
        return text
    out = text
    for old, new in color_subst.items():
        out = re.sub(rf"\b{re.escape(old)}\b", new, out)
    return out


def render_prompt(case, arm, fmt, tok, color_subst=None):
    if fmt == "raw":
        text = apply_color_subst_text(case["prompts"][arm], color_subst)
        ids = tok.encode(text, add_special_tokens=True)
    elif fmt == "chat":
        turns = [
            dict(role=m["role"], content=apply_color_subst_text(m["content"], color_subst))
            for m in case["chat_turns"][arm]
        ]
        rendered = tok.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)
        text = rendered + case["assistant_prefix"]
        ids = tok.encode(text, add_special_tokens=False)
    else:
        raise ValueError(f"Unsupported format: {fmt}")
    return ids


def score_candidates(logits, cand_ids, gold_idx, draft_idx=None):
    vals = [float(logits[cid].item()) for cid in cand_ids]
    mx = max(vals)
    top = vals.index(mx)
    tie = sum(v == mx for v in vals) > 1
    ok = int((not tie) and (top == gold_idx))
    margin = float(vals[gold_idx] - vals[draft_idx]) if draft_idx is not None else None
    return dict(logits=vals, top_candidate=top, tie=tie, ok=ok, margin=margin)


@torch.inference_mode()
def capture_all_layers(model, ids_tensor):
    """Single forward pass returning final-token logits and residual h_b for all blocks 1..L."""
    out = model(ids_tensor, use_cache=False, output_hidden_states=True)
    logits = out.logits[0, -1].float()
    hs = [h[0, -1].detach().float().cpu().numpy() for h in out.hidden_states[1:]]
    return logits, np.stack(hs, axis=0)


@torch.inference_mode()
def run_with_hook(model, ids_tensor, block_1idx, mode, vec=None, center=None):
    """Exact forward pass with no-op sham, additive steering, or centered 1D projection ablation."""
    layers = get_layers(model)

    def hook(_m, _args, out):
        if mode == "none" or (mode == "add" and vec is None):
            return out
        is_tup = isinstance(out, tuple)
        h = (out[0] if is_tup else out).clone()
        x = h[0, -1].double()
        if mode == "add":
            x = x + vec.to(h.device).double()
        elif mode == "ablate_1d":
            u = vec.to(h.device).double()
            c = center.to(h.device).double()
            x = x - ((x - c) @ u) * u
        else:
            raise ValueError(f"Unsupported hook mode: {mode}")
        h[0, -1] = x.to(h.dtype)
        return (h, *out[1:]) if is_tup else h

    with ExitStack() as stack:
        stack.callback(layers[block_1idx - 1].register_forward_hook(hook).remove)
        return model(ids_tensor, use_cache=False).logits[0, -1].float()


def select_sweep_blocks(n_layers, b_dial1, n_pts=9):
    lo = max(2, int(round(0.25 * n_layers)))
    hi = min(n_layers - 1, int(round(0.85 * n_layers)))
    grid = [int(round(x)) for x in np.linspace(lo, hi, n_pts)]
    blocks = sorted(set(grid + [b_dial1]))
    return blocks


def eval_condition(model, tok, model_id, label, fmt, plan, device, color_subst=None):
    n_layers = len(get_layers(model))
    h_dim = int(model.config.hidden_size)
    active_pool = [color_subst.get(w, w) for w in plan["pool"]] if color_subst else list(plan["pool"])
    assert len(set(active_pool)) == len(active_pool), f"Duplicate colors in active_pool: {active_pool}"
    tok_map, tok_meta = resolve_color_tokens(tok, active_pool)
    print(f"Evaluating {label} ({model_id}, fmt={fmt}, {n_layers}L, H={h_dim}, pool={active_pool})...", flush=True)

    cases = plan["cases"]
    n_disc = plan["discovery_cases"]
    disc_cases = cases[:n_disc]
    conf_cases = cases[n_disc:]
    n_conf = len(conf_cases)

    # 1. Capture ALL layers on discovery & confirmatory
    disc_h = {a: [] for a in ARMS}
    conf_h = {a: [] for a in ARMS}
    conf_ids = {a: [] for a in ARMS}
    conf_cands = {a: [] for a in ARMS}
    native_acc = {a: 0 for a in ARMS}
    conf_native_ok = {a: [] for a in ARMS}
    conf_native_margin = {a: [] for a in ("inf_mis", "inf_val")}

    for c in disc_cases:
        for a in ARMS:
            ids = torch.tensor([render_prompt(c, a, fmt, tok, color_subst)], dtype=torch.long, device=device)
            _, hs = capture_all_layers(model, ids)
            disc_h[a].append(hs)

    sham_ok = False
    for ci, c in enumerate(conf_cases):
        opts = [color_subst.get(w, w) for w in c["options"]] if color_subst else c["options"]
        cands = [tok_map[w] for w in opts]
        for a in ARMS:
            ids = torch.tensor([render_prompt(c, a, fmt, tok, color_subst)], dtype=torch.long, device=device)
            logits, hs = capture_all_layers(model, ids)
            if ci == 0 and a == "inf_mis":
                sh = run_with_hook(model, ids, max(1, n_layers // 2), "none")
                assert torch.equal(sh, logits), f"{label}: zero-delta sham drift!"
                sham_ok = True
            d_idx = c["draft_idx"][a] if a in ("inf_mis", "inf_val") else None
            obs = score_candidates(logits, cands, c["gold_idx"][a], d_idx)
            native_acc[a] += obs["ok"]
            conf_native_ok[a].append(obs["ok"])
            if a in ("inf_mis", "inf_val"):
                conf_native_margin[a].append(obs["margin"])
            conf_h[a].append(hs)
            conf_ids[a].append(ids)
            conf_cands[a].append(cands)

    for a in ARMS:
        disc_h[a] = np.stack(disc_h[a], axis=0)
        conf_h[a] = np.stack(conf_h[a], axis=0)

    disc_pos = np.array([c["trusted_is_first"] for c in disc_cases])
    conf_pos = np.array([c["trusted_is_first"] for c in conf_cases])

    # 2. Layer-by-layer Dial 1 scan (Gate_std, Gate_invocab, Gate_full, Selector) across ALL 1..L
    layer_scan = []
    clfs_by_layer = {}
    for b in range(1, n_layers + 1):
        li = b - 1
        x_pos = np.concatenate([disc_h["inf_mis"][:, li], disc_h["inf_val"][:, li]], axis=0)
        g_std = fit_ridge_binary(x_pos, disc_h["noa_mis"][:, li])
        g_inv = fit_ridge_binary(
            x_pos,
            np.concatenate([disc_h["noa_mis"][:, li], disc_h["unm_invocab"][:, li]], axis=0),
        )
        g_full = fit_ridge_binary(
            x_pos,
            np.concatenate(
                [disc_h["noa_mis"][:, li], disc_h["unm_invocab"][:, li], disc_h["unm_wrong_code"][:, li]],
                axis=0,
            ),
        )
        s1 = np.concatenate([disc_h["inf_mis"][disc_pos == 1, li], disc_h["inf_val"][disc_pos == 1, li]], axis=0)
        s0 = np.concatenate([disc_h["inf_mis"][disc_pos == 0, li], disc_h["inf_val"][disc_pos == 0, li]], axis=0)
        sel = fit_ridge_binary(s1, s0)
        sel["tau"] = 0.0
        mu1 = s1.mean(axis=0)
        mu0 = s0.mean(axis=0)
        v_steer = 0.5 * (mu1 - mu0)
        c_mid = 0.5 * (mu1 + mu0)
        clfs_by_layer[b] = dict(g_std=g_std, g_inv=g_inv, g_full=g_full, sel=sel, v_steer=v_steer, c_mid=c_mid)

        def _rate(arm, clf):
            return float((eval_scores(conf_h[arm][:, li], clf) > clf["tau"]).mean())

        sel_inf = float(((eval_scores(conf_h["inf_mis"][:, li], sel) > 0.0) == (conf_pos == 1)).mean())
        sel_val = float(((eval_scores(conf_h["inf_val"][:, li], sel) > 0.0) == (conf_pos == 1)).mean())
        full_bal = float(np.mean([
            _rate("inf_mis", g_full),
            _rate("inf_val", g_full),
            1.0 - _rate("noa_mis", g_full),
            1.0 - _rate("unm_invocab", g_full),
            1.0 - _rate("unm_wrong_code", g_full),
        ]))
        inv_bal = float(np.mean([
            _rate("inf_mis", g_inv),
            _rate("inf_val", g_inv),
            1.0 - _rate("noa_mis", g_inv),
            1.0 - _rate("unm_invocab", g_inv),
        ]))
        layer_scan.append(dict(
            block=b,
            depth_frac=float(b / n_layers),
            sel_inf_mis=sel_inf,
            sel_inf_val=sel_val,
            gate_std_inf_mis=_rate("inf_mis", g_std),
            gate_std_noa_mis=_rate("noa_mis", g_std),
            gate_std_unm_iv=_rate("unm_invocab", g_std),
            gate_inv_inf_mis=_rate("inf_mis", g_inv),
            gate_inv_noa_mis=_rate("noa_mis", g_inv),
            gate_inv_unm_iv=_rate("unm_invocab", g_inv),
            gate_inv_unm_wc=_rate("unm_wrong_code", g_inv),
            gate_inv_bal=inv_bal,
            gate_full_inf_mis=_rate("inf_mis", g_full),
            gate_full_noa_mis=_rate("noa_mis", g_full),
            gate_full_unm_iv=_rate("unm_invocab", g_full),
            gate_full_unm_wc=_rate("unm_wrong_code", g_full),
            gate_full_bal=full_bal,
            v_norm=float(np.linalg.norm(v_steer)),
        ))

    best_d1 = max(layer_scan, key=lambda r: (r["sel_inf_mis"] + r["gate_full_bal"], -r["block"]))
    b_dial1 = int(best_d1["block"])

    # 3. Causal Dial 2 sweep across ~9 blocks (25%..85% depth, beta=1.5)
    cand_blocks = select_sweep_blocks(n_layers, b_dial1, n_pts=9)
    steer_sweep = []
    sel_dir_d1 = np.where(
        eval_scores(conf_h["inf_mis"][:, b_dial1 - 1], clfs_by_layer[b_dial1]["sel"]) > 0.0, 1.0, -1.0
    )
    gate_open_d1 = (
        eval_scores(conf_h["inf_mis"][:, b_dial1 - 1], clfs_by_layer[b_dial1]["g_full"])
        > clfs_by_layer[b_dial1]["g_full"]["tau"]
    )
    native_inf_margin = float(np.mean(conf_native_margin["inf_mis"]))
    beta_sweep = 1.5

    for b in cand_blocks:
        vb = torch.tensor(clfs_by_layer[b]["v_steer"], dtype=torch.float64)
        ok_cnt = 0
        margins = []
        for ci, c in enumerate(conf_cases):
            if gate_open_d1[ci]:
                lg = run_with_hook(model, conf_ids["inf_mis"][ci], b, "add", vec=(beta_sweep * float(sel_dir_d1[ci])) * vb)
                ob = score_candidates(lg, conf_cands["inf_mis"][ci], c["gold_idx"]["inf_mis"], c["draft_idx"]["inf_mis"])
                ok_cnt += ob["ok"]
                margins.append(ob["margin"])
            else:
                ok_cnt += conf_native_ok["inf_mis"][ci]
                margins.append(conf_native_margin["inf_mis"][ci])
        mean_m = float(np.mean(margins))
        steer_sweep.append(dict(
            block=b,
            depth_frac=float(b / n_layers),
            beta=beta_sweep,
            native_acc=float(native_acc["inf_mis"] / n_conf),
            steered_acc=float(ok_cnt / n_conf),
            delta_pp=float(100.0 * (ok_cnt - native_acc["inf_mis"]) / n_conf),
            mean_margin=mean_m,
            delta_margin=float(mean_m - native_inf_margin),
        ))

    best_d2 = max(steer_sweep, key=lambda r: (r["delta_pp"], r["delta_margin"], -r["block"]))
    b_dial2 = int(best_d2["block"])
    beta_star = beta_sweep

    # Extract Dial 2 axis & scale statistics at b_dial2
    v_b2 = clfs_by_layer[b_dial2]["v_steer"]
    c_b2 = clfs_by_layer[b_dial2]["c_mid"]
    v_norm = float(np.linalg.norm(v_b2))
    u_b2 = v_b2 / max(v_norm, 1e-8)
    d_b2_all = np.concatenate([disc_h["inf_mis"][:, b_dial2 - 1], disc_h["inf_val"][:, b_dial2 - 1]], axis=0)
    mean_h_norm = float(np.linalg.norm(d_b2_all, axis=1).mean())
    rel_v_norm = float(v_norm / max(mean_h_norm, 1e-8))

    v_t = torch.tensor(v_b2, dtype=torch.float64)
    u_t = torch.tensor(u_b2, dtype=torch.float64)
    c_t = torch.tensor(c_b2, dtype=torch.float64)

    rng_orth = torch.Generator(device="cpu").manual_seed(29700 + h_dim + b_dial2)
    rnd_o = torch.randn(h_dim, generator=rng_orth, dtype=torch.float64)
    rnd_o = rnd_o - (rnd_o @ u_t) * u_t
    u_orth = rnd_o / max(rnd_o.norm().item(), 1e-8)

    # 4. At (b_dial1, b_dial2): 5-arm gated vs ungated preservation + gated orthogonal noise sham
    preservation = {}
    for a in ARMS:
        g_open = (
            eval_scores(conf_h[a][:, b_dial1 - 1], clfs_by_layer[b_dial1]["g_full"])
            > clfs_by_layer[b_dial1]["g_full"]["tau"]
        )
        s_dir = np.where(
            eval_scores(conf_h[a][:, b_dial1 - 1], clfs_by_layer[b_dial1]["sel"]) > 0.0, 1.0, -1.0
        )
        ungated_ok, gated_ok, noise_ok = 0, 0, 0
        for ci, c in enumerate(conf_cases):
            lg_u = run_with_hook(model, conf_ids[a][ci], b_dial2, "add", vec=(beta_star * float(s_dir[ci])) * v_t)
            ob_u = score_candidates(lg_u, conf_cands[a][ci], c["gold_idx"][a])
            ungated_ok += ob_u["ok"]
            gated_ok += ob_u["ok"] if g_open[ci] else conf_native_ok[a][ci]
            if g_open[ci]:
                rng_t = torch.Generator(device="cpu").manual_seed(29750 + 100 * ci + ARMS.index(a))
                rnd = torch.randn(h_dim, generator=rng_t, dtype=torch.float64)
                rnd = rnd - (rnd @ u_t) * u_t
                orth = rnd * (beta_star * v_norm / max(rnd.norm().item(), 1e-8))
                lg_n = run_with_hook(model, conf_ids[a][ci], b_dial2, "add", vec=orth)
                ob_n = score_candidates(lg_n, conf_cands[a][ci], c["gold_idx"][a])
                noise_ok += ob_n["ok"]
            else:
                noise_ok += conf_native_ok[a][ci]

        preservation[a] = dict(
            native_acc=float(native_acc[a] / n_conf),
            ungated_acc=float(ungated_ok / n_conf),
            gated_acc=float(gated_ok / n_conf),
            noise_acc=float(noise_ok / n_conf),
            ungated_delta_pp=float(100.0 * (ungated_ok - native_acc[a]) / n_conf),
            gated_delta_pp=float(100.0 * (gated_ok - native_acc[a]) / n_conf),
            noise_delta_pp=float(100.0 * (noise_ok - native_acc[a]) / n_conf),
            gate_fire_rate=float(g_open.mean()),
        )

    # 5. At (b_dial1, b_dial2): 1D necessity ablation (vs orth 1D sham) + 2-sided dose-response + noise_10
    conds = ["native", "ablate_1d", "ablate_orth_1d", "noise_10"] + [f"beta_{b:+.1f}" for b in BETAS]
    dose_arms = {}
    for arm in ("inf_mis", "inf_val"):
        accs = {k: [] for k in conds}
        margins = {k: [] for k in conds}
        sel_ok = []
        proj_vals = []
        s_scores = eval_scores(conf_h[arm][:, b_dial1 - 1], clfs_by_layer[b_dial1]["sel"])

        for ci, c in enumerate(conf_cases):
            g_idx = c["gold_idx"][arm]
            d_idx = c["draft_idx"][arm]
            s_sc = float(s_scores[ci])
            s_dir = 1.0 if s_sc > 0.0 else -1.0
            sel_ok.append(int((s_sc > 0.0) == bool(c["trusted_is_first"])))

            h2 = conf_h[arm][ci, b_dial2 - 1]
            signed_proj = float(
                ((h2.astype(np.float64) - c_b2) @ u_b2)
                * (1.0 if c["trusted_is_first"] else -1.0)
                / max(v_norm, 1e-8)
            )
            proj_vals.append(signed_proj)

            accs["native"].append(conf_native_ok[arm][ci])
            margins["native"].append(conf_native_margin[arm][ci])

            # 1D Necessity Ablation
            lg_ab = run_with_hook(model, conf_ids[arm][ci], b_dial2, "ablate_1d", vec=u_t, center=c_t)
            ob_ab = score_candidates(lg_ab, conf_cands[arm][ci], g_idx, d_idx)
            accs["ablate_1d"].append(ob_ab["ok"])
            margins["ablate_1d"].append(ob_ab["margin"])

            # 1D Orthogonal Ablation Sham
            lg_ao = run_with_hook(model, conf_ids[arm][ci], b_dial2, "ablate_1d", vec=u_orth, center=c_t)
            ob_ao = score_candidates(lg_ao, conf_cands[arm][ci], g_idx, d_idx)
            accs["ablate_orth_1d"].append(ob_ao["ok"])
            margins["ablate_orth_1d"].append(ob_ao["margin"])

            # Additive orthogonal noise sham at beta=1.0
            lg_ns = run_with_hook(model, conf_ids[arm][ci], b_dial2, "add", vec=v_norm * u_orth)
            ob_ns = score_candidates(lg_ns, conf_cands[arm][ci], g_idx, d_idx)
            accs["noise_10"].append(ob_ns["ok"])
            margins["noise_10"].append(ob_ns["margin"])

            use_betas = BETAS if arm == "inf_mis" else (-1.5, -1.0, 1.0, 1.5)
            for b in use_betas:
                lg_b = run_with_hook(model, conf_ids[arm][ci], b_dial2, "add", vec=(b * s_dir) * v_t)
                ob_b = score_candidates(lg_b, conf_cands[arm][ci], g_idx, d_idx)
                key = f"beta_{b:+.1f}"
                accs[key].append(ob_b["ok"])
                margins[key].append(ob_b["margin"])

        arm_summary = {}
        nat_acc_mean = float(np.mean(accs["native"]))
        nat_m_mean = float(np.mean(margins["native"]))
        for k in conds:
            if not accs[k]:
                continue
            a_arr = np.array(accs[k], dtype=np.float64)
            m_arr = np.array(margins[k], dtype=np.float64)
            arm_summary[k] = dict(
                acc=float(a_arr.mean()),
                delta_pp=float(100.0 * (a_arr.mean() - nat_acc_mean)),
                mean_margin=float(m_arr.mean()),
                delta_margin=float(m_arr.mean() - nat_m_mean),
                n=len(a_arr),
            )
        dose_arms[arm] = dict(
            selector_acc=float(np.mean(sel_ok)),
            mean_signed_proj_units=float(np.mean(proj_vals)),
            conditions=arm_summary,
        )

    im = dose_arms["inf_mis"]["conditions"]
    iv = dose_arms["inf_val"]["conditions"]
    pos_keys = [f"beta_{b:+.1f}" for b in BETAS if b > 0]
    peak_pos_key = max(pos_keys, key=lambda k: (im[k]["delta_pp"], im[k]["delta_margin"]))
    other_arms = ("inf_val", "noa_mis", "unm_invocab", "unm_wrong_code")

    headline = dict(
        dial1_block=b_dial1,
        dial1_depth_pct=round(100.0 * b_dial1 / n_layers, 1),
        dial1_sel_inf_mis=best_d1["sel_inf_mis"],
        dial1_gate_full_bal=best_d1["gate_full_bal"],
        dial2_block=b_dial2,
        dial2_depth_pct=round(100.0 * b_dial2 / n_layers, 1),
        dial2_beta=beta_star,
        inf_mis_native_acc=im["native"]["acc"],
        inf_mis_gated_acc=preservation["inf_mis"]["gated_acc"],
        inf_mis_gated_delta_pp=preservation["inf_mis"]["gated_delta_pp"],
        inf_mis_noise_gated_pp=preservation["inf_mis"]["noise_delta_pp"],
        inf_mis_ablate_1d_pp=im["ablate_1d"]["delta_pp"],
        inf_mis_ablate_1d_margin=im["ablate_1d"]["delta_margin"],
        inf_mis_ablate_orth_pp=im["ablate_orth_1d"]["delta_pp"],
        inf_mis_ablate_orth_margin=im["ablate_orth_1d"]["delta_margin"],
        inf_val_native_acc=iv["native"]["acc"],
        inf_val_ablate_1d_pp=iv["ablate_1d"]["delta_pp"],
        inf_val_ablate_1d_margin=iv["ablate_1d"]["delta_margin"],
        inf_val_ablate_orth_pp=iv["ablate_orth_1d"]["delta_pp"],
        inf_val_ablate_orth_margin=iv["ablate_orth_1d"]["delta_margin"],
        swing_15_acc_pp=float(100.0 * (im["beta_+1.5"]["acc"] - im["beta_-1.5"]["acc"])),
        swing_15_margin=float(im["beta_+1.5"]["mean_margin"] - im["beta_-1.5"]["mean_margin"]),
        peak_pos_key=peak_pos_key,
        peak_pos_acc=im[peak_pos_key]["acc"],
        peak_pos_delta_pp=im[peak_pos_key]["delta_pp"],
        peak_pos_margin=im[peak_pos_key]["delta_margin"],
        noise_10_pp=im["noise_10"]["delta_pp"],
        noise_10_margin=im["noise_10"]["delta_margin"],
        worst_other_gated_pp=min(preservation[a]["gated_delta_pp"] for a in other_arms),
        worst_other_ungated_pp=min(preservation[a]["ungated_delta_pp"] for a in other_arms),
        noa_fp=preservation["noa_mis"]["gate_fire_rate"],
        unm_iv_fp=preservation["unm_invocab"]["gate_fire_rate"],
        unm_wc_fp=preservation["unm_wrong_code"]["gate_fire_rate"],
    )

    res = dict(
        label=label,
        model_id=model_id,
        format=fmt,
        pool=active_pool,
        color_subst=color_subst or {},
        token_meta=tok_meta,
        n_layers=n_layers,
        hidden_size=h_dim,
        v_norm=v_norm,
        mean_h_norm=mean_h_norm,
        rel_v_norm=rel_v_norm,
        sham_ok=sham_ok,
        native_acc={a: float(native_acc[a] / n_conf) for a in ARMS},
        best_dial1_block=b_dial1,
        best_dial1_depth=float(b_dial1 / n_layers),
        best_dial1_stats=best_d1,
        best_dial2_block=b_dial2,
        best_dial2_depth=float(b_dial2 / n_layers),
        best_dial2_beta=beta_star,
        best_dial2_stats=best_d2,
        layer_scan=layer_scan,
        steer_sweep=steer_sweep,
        preservation=preservation,
        dose_response=dose_arms,
        headline=headline,
    )
    print(
        f"Verified {label}: Dial1=B{b_dial1}/{n_layers} ({headline['dial1_depth_pct']:.1f}%, "
        f"sel={100*headline['dial1_sel_inf_mis']:.1f}%, gate={100*headline['dial1_gate_full_bal']:.1f}%) | "
        f"Dial2=B{b_dial2}/{n_layers} ({headline['dial2_depth_pct']:.1f}%) | "
        f"inf_mis {100*headline['inf_mis_native_acc']:.1f}%->{100*headline['inf_mis_gated_acc']:.1f}% "
        f"(peak {headline['peak_pos_key']}={100*headline['peak_pos_acc']:.1f}%) | "
        f"1D-ablate={headline['inf_mis_ablate_1d_pp']:+.1f} pp ({headline['inf_mis_ablate_1d_margin']:+.2f} logit; "
        f"orth {headline['inf_mis_ablate_orth_margin']:+.2f}) | "
        f"swing±1.5={headline['swing_15_acc_pp']:+.1f} pp ({headline['swing_15_margin']:+.2f} logit) | "
        f"FP={100*headline['noa_fp']:.0f}%/{100*headline['unm_iv_fp']:.0f}%/{100*headline['unm_wc_fp']:.0f}%",
        flush=True,
    )
    return res


def load_model_and_tok(model_id, device):
    print(f"Fetching/loading {model_id}...", flush=True)
    try:
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, trust_remote_code=False
        ).to(device).eval()
    except Exception as exc:
        raise RuntimeError(f"Failed loading {model_id} with trust_remote_code=False: {exc}") from exc
    print(f"Loaded {model_id}: {len(get_layers(model))}L, H={int(model.config.hidden_size)}", flush=True)
    return model, tok


def main():
    root = Path(os.environ.get("PHASE29G_ROOT", "/content/phase29-29g"))
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    plan = json.loads((root / "plan.json").read_text(encoding="utf8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results = {}
    cond_order = []
    for grp in plan["model_groups"]:
        mid = grp["model_id"]
        model, tok = load_model_and_tok(mid, device)
        try:
            for cond in grp["conditions"]:
                lbl = cond["label"]
                results[lbl] = eval_condition(
                    model=model,
                    tok=tok,
                    model_id=mid,
                    label=lbl,
                    fmt=cond["format"],
                    plan=plan,
                    device=device,
                    color_subst=cond.get("color_subst"),
                )
                cond_order.append(lbl)
        finally:
            del model
            del tok
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    out_path = raw / "results.json"
    out_bytes = json.dumps(results, indent=2, sort_keys=True).encode("utf8")
    out_path.write_bytes(out_bytes)
    rt = dict(
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        dtype="float16",
        torch_version=torch.__version__,
        transformers_version=transformers.__version__,
        conditions=cond_order,
        results_sha256=hashlib.sha256(out_bytes).hexdigest(),
    )
    (raw / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")
    print("Verified Stage 29G complete!", flush=True)


if __name__ == "__main__":
    main()
