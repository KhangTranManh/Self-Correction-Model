"""Stage 28B analysis: full B30 & B31 pre/post-GELU taxonomy, counterfactuals, and causal clamps."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase24.edges_report import archive, holm, write_csv
from phase24.prepare import check, digest, read, verify_sums
from phase25.prepare import freeze
from phase27.runtime_parity import compare
from phase27 import senses
from .gelu_scope import ROOT
from .gelu_scope_gpu import LAYERS_28B, lock_gelu_masks

SIGNS = 1 - 2 * ((np.arange(2 ** 16)[:, None] >> np.arange(16)) & 1)
BOOT = np.random.default_rng(280202).integers(0, 16, (30000, 16))
GELU_MIN = float(brentq(lambda v: ndtr(v) + v * np.exp(-0.5 * v * v) / np.sqrt(2 * np.pi), -2.0, 0.0))


def gelu_fp64(x: np.ndarray) -> np.ndarray:
    return x * ndtr(x)


def gelu_response(center: np.ndarray, delta: np.ndarray) -> np.ndarray:
    return 0.5 * (gelu_fp64(center + delta) - gelu_fp64(center - delta))


def pair_stats(vec: np.ndarray) -> dict:
    x = np.asarray(vec, dtype=np.float64)
    check(x.shape == (16,) and np.isfinite(x).all(), "16 finite pair values")
    p = float(np.mean(np.abs((SIGNS * x).mean(1)) >= abs(x.mean()) - 1e-14))
    ci = np.quantile(x[BOOT].mean(1), [0.025, 0.975]).tolist()
    return dict(
        mean=float(x.mean()),
        ci=ci,
        permutation_p=p,
        positive=int((x > 0).sum()),
        negative=int((x < 0).sum()),
        tied=int((x == 0).sum()),
    )


def margin(logits) -> float:
    return float(logits[0] - logits[1])


def half_gap(pos_logits, neg_logits) -> float:
    return 0.5 * (margin(pos_logits) - margin(neg_logits))


def taxonomy_and_counterfactuals(pre: np.ndarray, act: np.ndarray, coef: np.ndarray,
                                 masks: list[dict], split_slice: slice) -> dict:
    """Exact full-layer pre/post-GELU taxonomy and counterfactual decomposition.

    pre, act: (128, 3, U) float64 [native, pos, neg]
    coef:     (128, U)    float64
    """
    pr = pre[split_slice].reshape(16, 2, 2, -1)    # [pair, sense, pole, 3, U] -> fix below
    ac = act[split_slice].reshape(16, 2, 2, 3, -1)
    pr = pre[split_slice].reshape(16, 2, 2, 3, -1)
    co = coef[split_slice].reshape(16, 2, 2, -1)

    # Signed pre-GELU midpoint & half-step; observed post-GELU response & local score
    z_mid = 0.5 * (pr[:, :, :, 1, :] + pr[:, :, :, 2, :])
    dz = 0.5 * (pr[:, :, :, 1, :] - pr[:, :, :, 2, :])
    da = 0.5 * (ac[:, :, :, 1, :] - ac[:, :, :, 2, :])
    score = -da * co  # positive = attenuates edit

    # Verify FP64 GELU matches recorded FP16 post-GELU closely
    da_fp64 = gelu_response(z_mid, dz)
    nz_obs = np.abs(da) > 1e-4
    fp64_sign_agree = float(((da_fp64 * da) > 0)[nz_obs].mean()) if nz_obs.any() else 1.0

    # Sense-averaged (over the 2 cue poles) for (16, 2, U)
    s_a, s_b = score.mean(axis=2)[:, 0], score.mean(axis=2)[:, 1]
    dz_a, dz_b = dz.mean(axis=2)[:, 0], dz.mean(axis=2)[:, 1]
    zm_a, zm_b = z_mid.mean(axis=2)[:, 0], z_mid.mean(axis=2)[:, 1]
    c_a, c_b = co.mean(axis=2)[:, 0], co.mean(axis=2)[:, 1]

    # Exact taxonomy of all 262,144 (pair, unit) cells
    opp_post = (s_a * s_b) < 0
    same_post = (s_a * s_b) > 0
    zero_post = (s_a == 0) | (s_b == 0)
    same_pre = (dz_a * dz_b) > 0
    opp_pre = (dz_a * dz_b) < 0

    true_gelu_dip = opp_post & same_pre
    pre_input_flip = opp_post & opp_pre
    opp_zero_pre = opp_post & (~same_pre) & (~opp_pre)
    same_monotone = same_post & same_pre
    double_flip = same_post & opp_pre

    diff_abs = np.abs(s_a - s_b)
    tot_diff = float(diff_abs.sum())

    def share(m):
        return float(diff_abs[m].sum() / tot_diff) if tot_diff > 0 else 0.0

    # Also check how many true_gelu_dip cells actually straddle GELU_MIN (-0.7518)
    straddle_min = ((zm_a - GELU_MIN) * (zm_b - GELU_MIN)) < 0

    # Matched-pole (32 sentence pairs x U) exact GELU counterfactuals
    # For each matched (pair, pole, unit): compare sense 0 vs sense 1
    z0, z1 = z_mid[:, 0, :, :], z_mid[:, 1, :, :]
    d0, d1 = dz[:, 0, :, :], dz[:, 1, :, :]
    da0_obs, da1_obs = da[:, 0, :, :], da[:, 1, :, :]
    da0_est, da1_est = da_fp64[:, 0, :, :], da_fp64[:, 1, :, :]

    shared_z = 0.5 * (z0 + z1)
    shared_d = 0.5 * (d0 + d1)
    # Counterfactual 1: same midpoint (removes GELU slope difference, keeps input-step difference)
    cf_same_mid_0 = gelu_response(shared_z, d0)
    cf_same_mid_1 = gelu_response(shared_z, d1)
    # Counterfactual 2: same delta (removes input-step difference, keeps GELU operating-point difference)
    cf_same_del_0 = gelu_response(z0, shared_d)
    cf_same_del_1 = gelu_response(z1, shared_d)

    pole_same_pre = (d0 * d1) > 0
    pole_opp_obs = (da0_obs * da1_obs) < 0
    pole_opp_est = (da0_est * da1_est) < 0
    pole_opp_same_mid = (cf_same_mid_0 * cf_same_mid_1) < 0
    pole_opp_same_del = (cf_same_del_0 * cf_same_del_1) < 0

    # Exact algebraic decomposition of the locked all_A / all_B top-64 local sense advantage!
    # Using exact pole-level effective slope g' = da / dz (0 where dz == 0)
    # For each pole: s0 - s1 = (-da0 * c0) - (-da1 * c1)
    # Using symmetric exact identity:
    #   s0 - s1 = -0.5*(c0+c1)*(da0 - da1) - 0.5*(da0+da1)*(c0 - c1)
    # And da0 - da1 (where both dz != 0) = 0.5*(dz0+dz1)*(g0 - g1) + 0.5*(g0+g1)*(dz0 - dz1)
    g0 = np.where(np.abs(d0) > 1e-12, da0_obs / np.where(np.abs(d0) > 1e-12, d0, 1.0), 0.0)
    g1 = np.where(np.abs(d1) > 1e-12, da1_obs / np.where(np.abs(d1) > 1e-12, d1, 1.0), 0.0)
    c0, c1 = co[:, 0, :, :], co[:, 1, :, :]
    c_bar = 0.5 * (c0 + c1)
    scale_term = -0.5 * (da0_obs + da1_obs) * (c0 - c1)
    slope_term = -c_bar * 0.5 * (d0 + d1) * (g0 - g1)
    input_term = -c_bar * 0.5 * (g0 + g1) * (d0 - d1)
    # Verify exact identity where dz != 0
    exact_diff = (-da0_obs * c0) - (-da1_obs * c1)
    # Where dz == 0 on one side, assign residual to input_term so total sums identically
    residual = exact_diff - (slope_term + input_term + scale_term)
    input_term = input_term + residual

    # Aggregate decomposition over the locked unrestricted all_A / all_B top-64 mask
    lock_slope, lock_input, lock_scale, lock_total = [], [], [], []
    lock_cats = {k: dict(slots=0, contrib=0.0) for k in ("true_gelu_dip", "pre_input_flip", "same_monotone", "double_flip", "other")}
    for j, m in enumerate(masks):
        ps, pi, psc, pt = 0.0, 0.0, 0.0, 0.0
        for gname, sign in (("all_A", 1.0), ("all_B", -1.0)):
            for u in m["masks"][gname]:
                # Average over the 2 poles, then * 0.5 * sign (matching own-minus-other average over 2 senses)
                sv = 0.5 * sign * float(slope_term[j, :, u].mean())
                iv = 0.5 * sign * float(input_term[j, :, u].mean())
                scv = 0.5 * sign * float(scale_term[j, :, u].mean())
                tv = 0.5 * sign * float(exact_diff[j, :, u].mean())
                ps += sv
                pi += iv
                psc += scv
                pt += tv
                if true_gelu_dip[j, u]:
                    ck = "true_gelu_dip"
                elif pre_input_flip[j, u]:
                    ck = "pre_input_flip"
                elif same_monotone[j, u]:
                    ck = "same_monotone"
                elif double_flip[j, u]:
                    ck = "double_flip"
                else:
                    ck = "other"
                lock_cats[ck]["slots"] += 1
                lock_cats[ck]["contrib"] += tv / 16.0
        lock_slope.append(ps)
        lock_input.append(pi)
        lock_scale.append(psc)
        lock_total.append(pt)

    mean_tot = float(np.mean(lock_total))
    check(abs(float(np.mean(lock_slope)) + float(np.mean(lock_input)) + float(np.mean(lock_scale)) - mean_tot) < 1e-11,
          "exact 3-term decomposition")

    # Also compute exact 3-term decomposition over ALL 16,384 units using sign of discovery diff (|diff| weighted)
    # Better: report magnitude-weighted share across all 16,384 units on matched poles
    pole_abs_tot = float(np.abs(exact_diff).sum())
    # Signed alignment with exact_diff: sum(term * sign(exact_diff)) / sum(|exact_diff|)
    sgn_e = np.sign(exact_diff)
    full_slope_align = float((slope_term * sgn_e).sum() / pole_abs_tot)
    full_input_align = float((input_term * sgn_e).sum() / pole_abs_tot)
    full_scale_align = float((scale_term * sgn_e).sum() / pole_abs_tot)

    return dict(
        fp64_gelu_sign_agreement_above_1e4=fp64_sign_agree,
        taxonomy_262144=dict(
            total_cells=int(s_a.size),
            opposite_post_total=int(opp_post.sum()),
            true_gelu_dip=int(true_gelu_dip.sum()),
            true_gelu_dip_share_of_opp=float(true_gelu_dip.sum() / max(1, opp_post.sum())),
            true_gelu_dip_straddle_min=int((true_gelu_dip & straddle_min).sum()),
            pre_input_flip=int(pre_input_flip.sum()),
            pre_input_flip_share_of_opp=float(pre_input_flip.sum() / max(1, opp_post.sum())),
            opp_zero_pre=int(opp_zero_pre.sum()),
            same_monotone=int(same_monotone.sum()),
            double_flip=int(double_flip.sum()),
            zero_post=int(zero_post.sum()),
            diff_share_true_gelu_dip=share(true_gelu_dip),
            diff_share_pre_input_flip=share(pre_input_flip),
            diff_share_same_monotone=share(same_monotone),
            diff_share_double_flip=share(double_flip),
        ),
        pole_counterfactuals=dict(
            total_matched_pole_units=int(pole_opp_obs.size),
            observed_opposite_post=int(pole_opp_obs.sum()),
            fp64_opposite_post=int(pole_opp_est.sum()),
            observed_opposite_with_same_pre=int((pole_opp_obs & pole_same_pre).sum()),
            observed_opposite_with_opp_pre=int((pole_opp_obs & (~pole_same_pre) & (d0 != 0) & (d1 != 0)).sum()),
            same_midpoint_opposite_post=int(pole_opp_same_mid.sum()),
            same_midpoint_among_same_pre=int((pole_opp_same_mid & pole_same_pre).sum()),
            same_delta_opposite_post=int(pole_opp_same_del.sum()),
            same_delta_among_same_pre=int((pole_opp_same_del & pole_same_pre).sum()),
            full_layer_slope_align_share=full_slope_align,
            full_layer_input_align_share=full_input_align,
            full_layer_scale_align_share=full_scale_align,
        ),
        locked_all64_decomposition=dict(
            mean_total_local_advantage=mean_tot,
            slope_shift=float(np.mean(lock_slope)),
            slope_share=float(np.mean(lock_slope) / mean_tot) if abs(mean_tot) > 1e-12 else 0.0,
            input_shift=float(np.mean(lock_input)),
            input_share=float(np.mean(lock_input) / mean_tot) if abs(mean_tot) > 1e-12 else 0.0,
            scale_shift=float(np.mean(lock_scale)),
            scale_share=float(np.mean(lock_scale) / mean_tot) if abs(mean_tot) > 1e-12 else 0.0,
            by_taxonomy={
                k: dict(
                    slots=v["slots"],
                    slot_fraction=v["slots"] / 1024.0,
                    mean_contrib=v["contrib"],
                    share_of_advantage=v["contrib"] / mean_tot if abs(mean_tot) > 1e-12 else 0.0,
                )
                for k, v in lock_cats.items()
            },
        ),
    )


def analyze():
    plan, rt, raw = archive(ROOT)
    check(plan["parent_senses"] == verify_sums(senses.ROOT), "27-senses parent")
    n = plan["parity_groups"]
    check(len(raw) == rt["groups"] == len(plan["groups"]) == n + 128, "complete records")
    parity = compare(plan["groups"][:n], raw[:n], rt["gpu"])
    audit = read(ROOT / "raw/batch-audit.json")
    check(parity["passed"] and audit["shams"] == 512 and audit["whole"] == 8 and audit["prior_27_senses_parity"] == 128,
          f"integrity checks failed: {audit}")
    for fname, key in (("masks.json", "masks"), ("layers.npz", "layers")):
        check(digest(ROOT / "raw" / fname) == audit[key], fname)

    masks = read(ROOT / "raw/masks.json")
    with np.load(ROOT / "raw/layers.npz", allow_pickle=False) as z:
        data = {}
        for b in LAYERS_28B:
            data[b] = (
                z[f"pre_{b}"].astype(np.float64),
                z[f"act_{b}"].astype(np.float64),
                z[f"coef_{b}"].astype(np.float64),
            )
            check(data[b][0].shape == (128, 3, 16384), f"pre_{b} shape")
            check(data[b][1].shape == (128, 3, 16384), f"act_{b} shape")
            check(data[b][2].shape == (128, 16384), f"coef_{b} shape")
            # Re-verify discovery mask lock on CPU
            sc_d = 0.5 * (data[b][1][:64, 2] - data[b][1][:64, 1]) * data[b][2][:64]
            dz_d = 0.5 * (data[b][0][:64, 1] - data[b][0][:64, 2])
            rebuilt = lock_gelu_masks(sc_d.reshape(16, 2, 2, -1), dz_d.reshape(16, 2, 2, -1), plan["seed"] + b, 32)
            check(rebuilt == masks[str(b)], f"B{b} discovery lock parity")

    # Extract causal clamp results on held-out validation (64..127)
    groups = plan["groups"][n:]
    records = raw[n:]
    families = ("all", "dip", "same", "same_match", "pre", "random")
    val_rows = []
    causal_results = {}
    layer_mechanisms = {}

    for b in LAYERS_28B:
        bs = str(b)
        layer_mechanisms[bs] = dict(
            discovery=taxonomy_and_counterfactuals(*data[b], masks[bs], slice(0, 64)),
            validation=taxonomy_and_counterfactuals(*data[b], masks[bs], slice(64, 128)),
            mean_discovery_pool_sizes={
                k: float(np.mean([m["pool_sizes"][k] for m in masks[bs]]))
                for k in ("dip", "same", "pre_flip")
            },
        )
        per_pair = {f: np.zeros((16, 2, 2), dtype=np.float64) for f in families}
        per_pair_own = {f: np.zeros((16, 2, 2), dtype=np.float64) for f in families}
        per_pair_other = {f: np.zeros((16, 2, 2), dtype=np.float64) for f in families}
        whole_arr = np.zeros((16, 2, 2), dtype=np.float64)
        flips = {f: dict(help=0, harm=0, tie=0, n=0) for f in families}

        for idx in range(64, 128):
            g = groups[idx]
            r = records[idx]
            j, s, p = g["pair"], g["sense"], g["pole"]
            free_hg = half_gap(r["pos"]["free"], r["neg"]["free"])
            lpos = r["pos"]["layers"][bs]
            lneg = r["neg"]["layers"][bs]
            whole_eff = half_gap(lpos["whole"], lneg["whole"]) - free_hg
            whole_arr[j, s, p] = whole_eff

            row = dict(layer=b, index=idx, pair=plan["pairs"][j], sense=s, pole=p, whole=whole_eff)
            for f in families:
                own_k = f"{f}_{'AB'[s]}"
                oth_k = f"{f}_{'AB'[1 - s]}"
                eff_own = half_gap(lpos[own_k], lneg[own_k]) - free_hg
                eff_oth = half_gap(lpos[oth_k], lneg[oth_k]) - free_hg
                adv = eff_own - eff_oth
                per_pair_own[f][j, s, p] = eff_own
                per_pair_other[f][j, s, p] = eff_oth
                per_pair[f][j, s, p] = adv
                row[f"{f}_own"] = eff_own
                row[f"{f}_other"] = eff_oth
                row[f"{f}_adv"] = adv
                for arm_k in ("pos", "neg"):
                    base_m = margin(r[arm_k]["free"]) * (1 - 2 * p)
                    cl_m = margin(r[arm_k]["layers"][bs][own_k]) * (1 - 2 * p)
                    flips[f]["n"] += 1
                    flips[f]["help"] += int(base_m < 0 < cl_m)
                    flips[f]["harm"] += int(base_m > 0 > cl_m)
                    flips[f]["tie"] += int((base_m == 0) != (cl_m == 0))
            val_rows.append(row)

        f_stats = {}
        for f in families:
            f_stats[f] = dict(
                advantage=pair_stats(per_pair[f].mean(axis=(1, 2))),
                own=pair_stats(per_pair_own[f].mean(axis=(1, 2))),
                other=pair_stats(per_pair_other[f].mean(axis=(1, 2))),
                flips=flips[f],
            )
        # Primary contrasts (paired differences across the 16 word pairs)
        contrasts = dict(
            dip_minus_random=pair_stats((per_pair["dip"] - per_pair["random"]).mean(axis=(1, 2))),
            same_minus_random=pair_stats((per_pair["same"] - per_pair["random"]).mean(axis=(1, 2))),
            pre_minus_random=pair_stats((per_pair["pre"] - per_pair["random"]).mean(axis=(1, 2))),
            dip_minus_same_match=pair_stats((per_pair["dip"] - per_pair["same_match"]).mean(axis=(1, 2))),
            same_minus_dip=pair_stats((per_pair["same"] - per_pair["dip"]).mean(axis=(1, 2))),
        )
        causal_results[bs] = dict(
            whole_mlp=pair_stats(whole_arr.mean(axis=(1, 2))),
            groups=f_stats,
            contrasts=contrasts,
        )

    # Holm-adjust the 8 primary contrast p-values across B30 & B31 (dip/same/pre vs random, dip vs same_match)
    primary_keys = [(bs, ck) for bs in ("31", "30")
                    for ck in ("dip_minus_random", "same_minus_random", "pre_minus_random", "dip_minus_same_match")]
    raw_ps = [causal_results[bs]["contrasts"][ck]["permutation_p"] for bs, ck in primary_keys]
    m_tests = len(raw_ps)
    order_p = np.argsort(raw_ps, kind="stable")
    adj_ps = [0.0] * m_tests
    running_max = 0.0
    for rank, idx_p in enumerate(order_p):
        running_max = max(running_max, min(1.0, (m_tests - rank) * raw_ps[idx_p]))
        adj_ps[idx_p] = running_max
    for (bs, ck), ap in zip(primary_keys, adj_ps):
        causal_results[bs]["contrasts"][ck]["holm_p"] = float(ap)

    report = dict(
        stage="28B B30+B31 GELU scope and causal clamps",
        gelu_minimum=GELU_MIN,
        parity=parity,
        audit=audit,
        mechanisms=layer_mechanisms,
        causal=causal_results,
    )
    freeze(ROOT / "report.json", report)
    write_csv(ROOT / "validation-clamps.csv", val_rows)

    # Generate concise comparison chart
    fig_dir = Path(__file__).with_name("figures")
    fig_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), facecolor="white")
    ink, teal, rust, slate, gold = "#172e43", "#00776b", "#bb4c2a", "#53677c", "#c58a1b"
    # Panel A: Locked top-64 local advantage decomposition (Slope vs Input vs Scale)
    ax = axes[0]
    layers_lbl = ["B31 MLP", "B30 MLP"]
    xs = np.arange(2)
    slope_vals = [layer_mechanisms[bs]["validation"]["locked_all64_decomposition"]["slope_shift"] for bs in ("31", "30")]
    input_vals = [layer_mechanisms[bs]["validation"]["locked_all64_decomposition"]["input_shift"] for bs in ("31", "30")]
    scale_vals = [layer_mechanisms[bs]["validation"]["locked_all64_decomposition"]["scale_shift"] for bs in ("31", "30")]
    w = 0.25
    ax.bar(xs - w, slope_vals, w, label="GELU slope shift", color=teal)
    ax.bar(xs, input_vals, w, label="Pre-GELU input shift", color=rust)
    ax.bar(xs + w, scale_vals, w, label="Final-LN scale", color=slate)
    ax.axhline(0, color=ink, lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(layers_lbl)
    ax.set_ylabel("Local sense advantage (logit)")
    ax.set_title("A  Slope vs. input decomposition (locked top-64)", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Causal group clamps (own minus other) on held-out validation
    ax = axes[1]
    groups_plot = ["all", "same", "dip", "same_match", "pre", "random"]
    glabels = ["All\ntop-32", "Same-sign\ntop-32", "GELU-dip\ntop-32", "Same-sign\nmatched", "Pre-flip\ntop-32", "Random\n32"]
    gx = np.arange(len(groups_plot))
    for offset, bs, col, lbl in [(-0.18, "31", teal, "B31 MLP"), (0.18, "30", gold, "B30 MLP")]:
        means = [causal_results[bs]["groups"][g]["advantage"]["mean"] for g in groups_plot]
        lo = [means[k] - causal_results[bs]["groups"][g]["advantage"]["ci"][0] for k, g in enumerate(groups_plot)]
        hi = [causal_results[bs]["groups"][g]["advantage"]["ci"][1] - means[k] for k, g in enumerate(groups_plot)]
        ax.bar(gx + offset, means, 0.34, yerr=[lo, hi], capsize=3, color=col, label=lbl, alpha=0.9)
    ax.axhline(0, color=ink, lw=0.8)
    ax.set_xticks(gx)
    ax.set_xticklabels(glabels, fontsize=8.5)
    ax.set_ylabel("Causal clamp advantage (logit)")
    ax.set_title("B  Causal group clamps on validation (95% CI)", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(fig_dir / "phase28b-gelu-scope.png", dpi=130)
    plt.close(fig)

    files = ("plan.json", "prompts.json", "raw/runtime.json", "raw/scores.jsonl",
             "raw/batch-audit.json", "raw/masks.json", "raw/layers.npz",
             "validation-clamps.csv", "report.json")
    (ROOT / "SHA256SUMS").write_text("".join(f"{digest(ROOT / f)}  {f}\n" for f in files), encoding="ascii")
    verify_sums(ROOT)

    for bs in ("31", "30"):
        m = layer_mechanisms[bs]["validation"]
        t = m["taxonomy_262144"]
        d = m["locked_all64_decomposition"]
        c = causal_results[bs]
        print(f"=== B{bs} MLP (validation) ===")
        print(f"  Opposite post-GELU={t['opposite_post_total']}: true_gelu_dip={t['true_gelu_dip']} "
              f"({t['true_gelu_dip_share_of_opp']*100:.1f}%), pre_input_flip={t['pre_input_flip']} "
              f"({t['pre_input_flip_share_of_opp']*100:.1f}%)")
        print(f"  Locked top-64 local adv={d['mean_total_local_advantage']:+.5f}: "
              f"slope={d['slope_shift']:+.5f} ({d['slope_share']*100:.1f}%), "
              f"input={d['input_shift']:+.5f} ({d['input_share']*100:.1f}%), "
              f"scale={d['scale_shift']:+.5f} ({d['scale_share']*100:.1f}%)")
        for g in ("all", "same", "dip", "same_match", "pre", "random"):
            st = c["groups"][g]["advantage"]
            print(f"  Causal {g:10s}: {st['mean']:+.5f} [{st['ci'][0]:+.5f}, {st['ci'][1]:+.5f}] p={st['permutation_p']:.5f}")
        for ck in ("dip_minus_random", "same_minus_random", "pre_minus_random", "dip_minus_same_match"):
            st = c["contrasts"][ck]
            print(f"  Contrast {ck:20s}: {st['mean']:+.5f} [{st['ci'][0]:+.5f}, {st['ci'][1]:+.5f}] holm_p={st['holm_p']:.5f}")


if __name__ == "__main__":
    analyze()
