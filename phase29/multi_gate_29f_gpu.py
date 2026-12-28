"""Stage 29F GPU scorer: Multi-Template Zero-Shot Gate & Full Zero-Shot 2-Dial Transfer.

Discovery (strictly locked before touching ANY U1 or U2 prompt):
  - 12 discovery subjects (24 cases) EACH from T1_orig, T2_para, T3_obj (= 72 cases total)
  - 5 arms each: inf_mis, inf_val, noa_mis, unm_invocab, unm_wrong_code
  - Locks:
      * gate_single_full    (T1_orig only, raw B12)
      * gate_single_full_l2 (T1_orig only, L2-unit-normalized B12)
      * gate_multi_invocab  (T1+T2+T3, {inf_mis, inf_val} vs {noa_mis, unm_invocab}, raw B12)
      * gate_multi_invocab_l2 (same, L2-unit-normalized B12)
      * gate_multi_full     (T1+T2+T3, {inf_mis, inf_val} vs {noa_mis, unm_invocab, unm_wrong_code}, raw B12)
      * gate_multi_full_l2  (same, L2-unit-normalized B12)
      * sel_multi           (T1+T2+T3, trusted_is_first 1 vs 0 on {inf_mis, inf_val}, raw B12)
      * sel_multi_l2        (same, L2-unit-normalized B12)
      * v_b14_multi         (mean half-difference at B14 pooled across T1+T2+T3 on {inf_mis, inf_val})

Confirmatory zero-shot evaluation (ZERO retraining, ZERO threshold re-tuning):
  - U1_animals: 32 fresh subjects (64 cases) x 5 arms
  - U2_prose_foods: 32 fresh subjects (64 cases) x 5 arms
  - Evaluates native, steer_10 (beta=1.0), steer_15 (beta=1.5), and steer_noise (norm-matched
    orthogonal sham at B14) via exact 1-token KV-cached tail replay from B15..32.
"""
from contextlib import ExitStack
import json
import numpy as np
import torch


def _crop_kv_29f(past_kv, prefix_len):
    """Restore mutable KV cache (DynamicCache across transformers 4.x and 5.x) to prefix_len tokens."""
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


def capture_29f(model, row, need_tail=True):
    """Capture native logits, B12 & B14 final-query residuals, and optional 1-token KV-cached tail from B15."""
    net = model.gpt_neox
    layers = net.layers
    n_layers = len(layers)
    layer_in, layer_args, layer_kwargs = {}, {}, {}
    states = {}
    device = next(model.parameters()).device
    ids = torch.tensor([row["ids"]], dtype=torch.long, device=device)

    def make_pre(b):
        def hook(_m, args, kwargs):
            layer_in[b] = args[0].detach().clone()
            layer_args[b] = args[1:]
            layer_kwargs[b] = kwargs.copy()
        return hook

    def save_out(b):
        def hook(_m, _args, out):
            h = out[0] if isinstance(out, tuple) else out
            states[b] = h[0, -1].detach().clone()
        return hook

    if not need_tail:
        with ExitStack() as stack:
            stack.callback(layers[11].register_forward_hook(save_out(12)).remove)
            stack.callback(layers[13].register_forward_hook(save_out(14)).remove)
            logits = model(ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        return dict(logits=logits, b12=states[12], b14=states[14])

    prefix_len = ids.shape[1] - 1
    past_kv = model(ids[:, :-1], use_cache=True).past_key_values
    with ExitStack() as stack:
        for b in range(15, n_layers + 1):
            stack.callback(layers[b - 1].register_forward_pre_hook(make_pre(b), with_kwargs=True).remove)
        stack.callback(layers[11].register_forward_hook(save_out(12)).remove)
        stack.callback(layers[13].register_forward_hook(save_out(14)).remove)
        logits = model(ids[:, -1:], past_key_values=past_kv, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    _crop_kv_29f(past_kv, prefix_len)

    return dict(logits=logits, b12=states[12], b14=states[14],
                past_kv=past_kv, prefix_len=prefix_len,
                layer_in=layer_in, layer_args=layer_args, layer_kwargs=layer_kwargs)


def b14_steer_tail_29f(model, base, delta_b14):
    """Exact 1-token KV-cached tail replay from B15..32 after adding delta_b14 at B14."""
    net = model.gpt_neox
    layers = net.layers
    _crop_kv_29f(base["past_kv"], base["prefix_len"])
    hidden = base["layer_in"][15].clone()
    if delta_b14 is not None:
        hidden[0, -1] = (hidden[0, -1].double() + delta_b14.to(hidden.device).double()).to(hidden.dtype)
    for b in range(15, len(layers) + 1):
        y = layers[b - 1](hidden, *base["layer_args"][b], **base["layer_kwargs"][b])
        hidden = y[0] if isinstance(y, tuple) else y
    _crop_kv_29f(base["past_kv"], base["prefix_len"])
    return model.embed_out(net.final_layer_norm(hidden)[:, -1:, :])[0, -1].float()


def l2_unit_29f(x):
    """Normalize vector or row-matrix to unit L2 norm."""
    arr = np.asarray(x, dtype=np.float64)
    denom = np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-8)
    return arr / denom


def fit_ridge_binary_29f(x_pos, x_neg, lam=100.0, use_l2=False):
    xp = l2_unit_29f(x_pos) if use_l2 else np.asarray(x_pos, dtype=np.float64)
    xn = l2_unit_29f(x_neg) if use_l2 else np.asarray(x_neg, dtype=np.float64)
    x_tr = np.concatenate([xp, xn], axis=0)
    y_tr = np.concatenate([np.ones(len(xp)), -np.ones(len(xn))], axis=0)
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = x_tr.std(axis=0, keepdims=True) + 1e-6
    z_tr = (x_tr - mu) / sd
    k_tr = z_tr @ z_tr.T + lam * np.eye(len(z_tr))
    alpha = np.linalg.solve(k_tr, y_tr)
    w = z_tr.T @ alpha
    s_pos = ((xp - mu) / sd) @ w
    s_neg = ((xn - mu) / sd) @ w
    lo, hi = float(s_neg.max()), float(s_pos.min())
    if hi > lo:
        tau = 0.5 * (lo + hi)
    else:
        tau = 0.5 * (float(np.median(s_pos)) + float(np.median(s_neg)))
    return dict(
        mu=mu[0], sd=sd[0], w=w, tau=tau, use_l2=bool(use_l2),
        separable=bool(hi > lo),
        train_pos_min=hi, train_neg_max=lo,
        train_pos_med=float(np.median(s_pos)), train_neg_med=float(np.median(s_neg)),
    )


def eval_linear_29f(x, clf):
    arr = l2_unit_29f(x) if clf.get("use_l2", False) else np.asarray(x, dtype=np.float64)
    return float(((arr - clf["mu"]) / clf["sd"]) @ clf["w"])


def lock_multitemplate_dials_29f(disc_b12, disc_b14, disc_meta, train_panels=("T1_orig", "T2_para", "T3_obj")):
    """Lock all single-template and multi-template Gates, Selector, and v_B14 strictly on discovery."""
    pos_arms = ("inf_mis", "inf_val")
    invocab_neg = ("noa_mis", "unm_invocab")
    full_neg = ("noa_mis", "unm_invocab", "unm_wrong_code")

    def stack_b12(panels, arms):
        return np.stack([
            disc_b12[p][(j, a)]
            for p in panels
            for j in range(len(disc_meta[p]))
            for a in arms
        ])

    # Single-template baseline (T1_orig only)
    x_pos_t1 = stack_b12(("T1_orig",), pos_arms)
    x_neg_t1 = stack_b12(("T1_orig",), full_neg)

    # Multi-template mixture (T1 + T2 + T3)
    x_pos_all = stack_b12(train_panels, pos_arms)
    x_neg_inv = stack_b12(train_panels, invocab_neg)
    x_neg_full = stack_b12(train_panels, full_neg)

    gates = {
        "single_full": fit_ridge_binary_29f(x_pos_t1, x_neg_t1, lam=100.0, use_l2=False),
        "single_full_l2": fit_ridge_binary_29f(x_pos_t1, x_neg_t1, lam=100.0, use_l2=True),
        "multi_invocab": fit_ridge_binary_29f(x_pos_all, x_neg_inv, lam=100.0, use_l2=False),
        "multi_invocab_l2": fit_ridge_binary_29f(x_pos_all, x_neg_inv, lam=100.0, use_l2=True),
        "multi_full": fit_ridge_binary_29f(x_pos_all, x_neg_full, lam=100.0, use_l2=False),
        "multi_full_l2": fit_ridge_binary_29f(x_pos_all, x_neg_full, lam=100.0, use_l2=True),
    }

    # Selector pooled across T1 + T2 + T3
    sel_1 = np.stack([
        disc_b12[p][(j, a)]
        for p in train_panels
        for j, m in enumerate(disc_meta[p])
        for a in pos_arms
        if m["trusted_is_first"] == 1
    ])
    sel_0 = np.stack([
        disc_b12[p][(j, a)]
        for p in train_panels
        for j, m in enumerate(disc_meta[p])
        for a in pos_arms
        if m["trusted_is_first"] == 0
    ])
    sel_multi = fit_ridge_binary_29f(sel_1, sel_0, lam=100.0, use_l2=False)
    sel_multi["tau"] = 0.0
    sel_multi_l2 = fit_ridge_binary_29f(sel_1, sel_0, lam=100.0, use_l2=True)
    sel_multi_l2["tau"] = 0.0

    # v_B14 pooled across T1 + T2 + T3 (and per-template vectors for cosine diagnostics)
    v_per_panel = {}
    for p in train_panels:
        b1 = np.stack([disc_b14[p][(j, a)] for j, m in enumerate(disc_meta[p]) for a in pos_arms if m["trusted_is_first"] == 1])
        b0 = np.stack([disc_b14[p][(j, a)] for j, m in enumerate(disc_meta[p]) for a in pos_arms if m["trusted_is_first"] == 0])
        v_per_panel[p] = 0.5 * (b1.mean(axis=0) - b0.mean(axis=0))

    b14_1 = np.stack([
        disc_b14[p][(j, a)]
        for p in train_panels
        for j, m in enumerate(disc_meta[p])
        for a in pos_arms
        if m["trusted_is_first"] == 1
    ])
    b14_0 = np.stack([
        disc_b14[p][(j, a)]
        for p in train_panels
        for j, m in enumerate(disc_meta[p])
        for a in pos_arms
        if m["trusted_is_first"] == 0
    ])
    v_b14_multi = 0.5 * (b14_1.mean(axis=0) - b14_0.mean(axis=0))
    v_norm = float(np.linalg.norm(v_b14_multi))

    v_cos = {}
    for i_p, p1 in enumerate(train_panels):
        n1 = max(float(np.linalg.norm(v_per_panel[p1])), 1e-8)
        v_cos[f"{p1}_vs_multi"] = float((v_per_panel[p1] @ v_b14_multi) / max(n1 * v_norm, 1e-8))
        for p2 in train_panels[i_p + 1:]:
            n2 = max(float(np.linalg.norm(v_per_panel[p2])), 1e-8)
            v_cos[f"{p1}_vs_{p2}"] = float((v_per_panel[p1] @ v_per_panel[p2]) / max(n1 * n2, 1e-8))

    # Discovery-only Leave-One-Template-Out (LOTO) diagnostics (never touches U1/U2!)
    loto = {}
    all_arms = ("inf_mis", "inf_val", "noa_mis", "unm_invocab", "unm_wrong_code")
    for held in train_panels:
        tr = tuple(p for p in train_panels if p != held)
        xp_tr = stack_b12(tr, pos_arms)
        xn_tr = stack_b12(tr, full_neg)
        g_raw = fit_ridge_binary_29f(xp_tr, xn_tr, lam=100.0, use_l2=False)
        g_l2 = fit_ridge_binary_29f(xp_tr, xn_tr, lam=100.0, use_l2=True)
        loto[held] = {}
        for gname, gclf in (("raw_full", g_raw), ("l2_full", g_l2)):
            arm_rates = {}
            for a in all_arms:
                scores = [eval_linear_29f(disc_b12[held][(j, a)], gclf) for j in range(len(disc_meta[held]))]
                arm_rates[a] = float(np.mean([s > gclf["tau"] for s in scores]))
            loto[held][gname] = arm_rates

    return dict(
        gates=gates,
        sel_multi=sel_multi,
        sel_multi_l2=sel_multi_l2,
        v_b14_multi=v_b14_multi,
        v_b14_norm=v_norm,
        v_cos=v_cos,
        loto_discovery=loto,
    )


def score_29f(model, plan, rows, output):
    n_par = plan["parity_groups"]
    train_panels = tuple(plan["train_panels"])
    disc_b12 = {p: {} for p in train_panels}
    disc_b14 = {p: {} for p in train_panels}
    disc_meta = {p: [] for p in train_panels}

    locked = None
    v_multi_t = None
    eval_b12, eval_b14, eval_keys = [], [], []
    sham_checks = 0
    sham_done = set()

    def obs(logits, row):
        return observe_logits(logits, row["candidates"])

    with (output / "scores.jsonl").open("w") as stream:
        for i, g in enumerate(plan["groups"]):
            if i < n_par:
                native = {k: obs(forward(model, rows[j]), rows[j]) for k, j in g["rows"].items()}
                record = dict(index=i, native=native)
            else:
                pname = g["panel"]
                role = g["role"]
                arms = list(g["arm_names"])

                if role == "discovery":
                    assert locked is None, "Discovery group appeared after lock!"
                    c_idx = len(disc_meta[pname])
                    disc_meta[pname].append(dict(case=c_idx, trusted_is_first=g["trusted_is_first"]))
                    beh = {}
                    for a in arms:
                        row = rows[g["rows"][a]]
                        base = capture_29f(model, row, need_tail=False)
                        disc_b12[pname][(c_idx, a)] = base["b12"].cpu().float().numpy()
                        disc_b14[pname][(c_idx, a)] = base["b14"].cpu().float().numpy()
                        beh[a] = obs(base["logits"], row)
                    record = dict(index=i, panel=pname, role="discovery", case=c_idx, arms=beh)
                else:
                    if locked is None:
                        for p in train_panels:
                            assert len(disc_meta[p]) == plan["discovery_cases_per_panel"], (
                                f"Incomplete discovery panel {p}: {len(disc_meta[p])}"
                            )
                        locked = lock_multitemplate_dials_29f(disc_b12, disc_b14, disc_meta, train_panels=train_panels)
                        v_multi_t = torch.tensor(locked["v_b14_multi"], dtype=torch.float64)

                        lock_meta = dict(
                            gates={
                                gn: {k: v for k, v in gd.items() if k not in ("mu", "sd", "w")}
                                for gn, gd in locked["gates"].items()
                            },
                            sel_multi={k: v for k, v in locked["sel_multi"].items() if k not in ("mu", "sd", "w")},
                            sel_multi_l2={k: v for k, v in locked["sel_multi_l2"].items() if k not in ("mu", "sd", "w")},
                            v_b14_norm=locked["v_b14_norm"],
                            v_cos=locked["v_cos"],
                            loto_discovery=locked["loto_discovery"],
                        )
                        lock_arrays = dict(
                            v_b14_multi=locked["v_b14_multi"],
                            sel_multi_mu=locked["sel_multi"]["mu"],
                            sel_multi_sd=locked["sel_multi"]["sd"],
                            sel_multi_w=locked["sel_multi"]["w"],
                            sel_multi_l2_mu=locked["sel_multi_l2"]["mu"],
                            sel_multi_l2_sd=locked["sel_multi_l2"]["sd"],
                            sel_multi_l2_w=locked["sel_multi_l2"]["w"],
                        )
                        for gn, gd in locked["gates"].items():
                            lock_arrays[f"gate_{gn}_mu"] = gd["mu"]
                            lock_arrays[f"gate_{gn}_sd"] = gd["sd"]
                            lock_arrays[f"gate_{gn}_w"] = gd["w"]
                        np.savez_compressed(output / "dials-29f.npz", **lock_arrays)
                        (output / "dials-29f-meta.json").write_text(json.dumps(lock_meta, sort_keys=True))
                        print("Verified 29F multi-template lock (before any U1/U2 prompt):", lock_meta["v_cos"], flush=True)
                        print("Verified 29F locked gate taus:", {gn: round(gd["tau"], 4) for gn, gd in lock_meta["gates"].items()}, flush=True)
                        print("Verified 29F LOTO discovery CV:", lock_meta["loto_discovery"], flush=True)

                    arms_out = {}
                    for a_ix, a in enumerate(arms):
                        row = rows[g["rows"][a]]
                        base = capture_29f(model, row, need_tail=True)
                        h12 = base["b12"].cpu().float().numpy()
                        h14 = base["b14"].cpu().float().numpy()
                        eval_b12.append(h12.astype(np.float16))
                        eval_b14.append(h14.astype(np.float16))
                        eval_keys.append(dict(panel=pname, case=g["panel_case"], arm=a))

                        if pname not in sham_done and a == "inf_mis":
                            sh = b14_steer_tail_29f(model, base, None)
                            assert torch.equal(sh, base["logits"]), f"29F sham drift on {pname}"
                            sham_checks += 1
                            sham_done.add(pname)

                        gate_scores = {gn: eval_linear_29f(h12, gd) for gn, gd in locked["gates"].items()}
                        sel_score = eval_linear_29f(h12, locked["sel_multi"])
                        sel_l2_score = eval_linear_29f(h12, locked["sel_multi_l2"])
                        sgn = 1.0 if sel_score > 0.0 else -1.0

                        out_10 = obs(b14_steer_tail_29f(model, base, (1.0 * sgn) * v_multi_t), row)
                        out_15 = obs(b14_steer_tail_29f(model, base, (1.5 * sgn) * v_multi_t), row)

                        # Norm-matched orthogonal noise sham at B14
                        rng_t = torch.Generator(device="cpu").manual_seed(plan["seed"] + 1000 * i + a_ix)
                        rnd = torch.randn(v_multi_t.shape[0], generator=rng_t, dtype=torch.float64)
                        u_v = v_multi_t / max(locked["v_b14_norm"], 1e-8)
                        rnd = rnd - (rnd @ u_v) * u_v
                        orth_b14 = rnd * (locked["v_b14_norm"] / max(rnd.norm().item(), 1e-8))
                        out_noise = obs(b14_steer_tail_29f(model, base, orth_b14), row)

                        arms_out[a] = dict(
                            native=obs(base["logits"], row),
                            gates=gate_scores,
                            sel_multi=sel_score,
                            sel_multi_l2=sel_l2_score,
                            steer_10=out_10,
                            steer_15=out_15,
                            steer_noise=out_noise,
                        )
                    record = dict(index=i, panel=pname, role="confirmatory", case=g["panel_case"], arms=arms_out)

                if (i - n_par + 1) % 24 == 0:
                    print(f"Verified {i - n_par + 1}/{len(plan['groups']) - n_par} Stage 29F cases ({pname}/{role})", flush=True)
            print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=stream, flush=True)

    np.savez_compressed(output / "eval-states.npz", b12=np.stack(eval_b12), b14=np.stack(eval_b14))
    (output / "eval-keys.json").write_text(json.dumps(eval_keys, sort_keys=True))
    audit = dict(
        sham_checks=sham_checks,
        dials_29f=digest(output / "dials-29f.npz"),
        dials_29f_meta=digest(output / "dials-29f-meta.json"),
        eval_states=digest(output / "eval-states.npz"),
        eval_keys=digest(output / "eval-keys.json"),
    )
    (output / "batch-audit.json").write_text(json.dumps(audit, sort_keys=True))
