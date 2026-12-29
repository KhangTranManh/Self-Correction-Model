"""Stage 31A analysis & report generator:
  - Verifies raw SHA-256 digests (`results.json`, `cot-samples.json`) & all bit-exact shams
  - Computes paired subject-clustered bootstrap CIs & Monte Carlo permutation p-values via `subj_stats`
  - Writes:
      * `outputs/phase31/31a/comparison-table.csv`
      * `outputs/phase31/31a/report.json`
      * `outputs/phase31/31a/SHA256SUMS` (verified via `verify_sums`)
  - Generates crisp 3-panel publication figure `phase31/figures/phase31a-reasoning-cast.png`:
      * Panel A: 3-Way Method Comparison on `inf_mis` Accuracy (Overall + arith_1step / semantic_1step)
      * Panel B: Gate Fire Rates & Mismatch Safety (`Gate_3tier` vs CAST Cosine Gate on `unm_mismatch` / `noa_mis`)
      * Panel C: Internal B22 Reasoning Breakdown (`arith` vs `semantic`) + Dose-Response & 1D Ablation Specificity
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

from phase24.edges_report import write_csv
from phase24.prepare import check, digest, read, verify_sums
from phase25.prepare import freeze
from phase28.trust_pass_report import subj_stats
from .reasoning_cast_31a import ARMS, ROOT

FIG_PATH = Path("phase31/figures/phase31a-reasoning-cast.png")

TABLE_METHODS = (
    "exact_string_regex",
    "prompt_zeroshot",
    "prompt_fewshot",
    "prompt_cot_verify",
    "cast_iclr25_fixed",
    "cast_caa_fixed",
    "cast_fixed_pos_v28",
    "cast_cosine_gate_x_sel_b10",
    "cast_cosine_gate_x_sel_b15",
    "cast_cosine_gate_x_sel_b20",
    "ours_two_dial_b10",
    "ours_two_dial_b15",
    "ours_two_dial_b20",
    "ours_ungated_b15",
    "noise_orth",
    "ablate_1d",
    "ablate_orth",
)


def _paired_stat(cur_vec, ref_vec, scale=1.0):
    cur = np.asarray(cur_vec, dtype=np.float64)
    ref = np.asarray(ref_vec, dtype=np.float64)
    check(cur.shape == ref.shape and cur.size >= 2 and cur.size % 2 == 0, f"paired shape {cur.shape} vs {ref.shape}")
    st = subj_stats(cur - ref)
    is_bin = set(np.unique(cur)).issubset({0.0, 1.0}) and set(np.unique(ref)).issubset({0.0, 1.0})
    return dict(
        mean_delta=float(scale * st["mean"]),
        ci=[float(scale * st["ci"][0]), float(scale * st["ci"][1])],
        p=float(st["p"]),
        n_cases=int(cur.size),
        n_subjects=int(st["n_subjects"]),
        helped=int(((ref == 0) & (cur == 1)).sum()) if is_bin else None,
        harmed=int(((ref == 1) & (cur == 0)).sum()) if is_bin else None,
    )


def _slice_indices(conf_subdomains, subset_indices=None):
    if subset_indices is None:
        idxs = list(range(len(conf_subdomains)))
    else:
        idxs = [int(i) for i in subset_indices]
    return dict(
        overall=idxs,
        arith_1step=[i for i in idxs if conf_subdomains[i] == "arith_1step"],
        semantic_1step=[i for i in idxs if conf_subdomains[i] == "semantic_1step"],
    )


def build_figure(results, fig_path):
    fig_path = Path(fig_path)
    fig_path.parent.mkdir(parents=True, exist_ok=True)

    ds = results["direct_summary"]
    cs = results["cot_summary"]
    d1 = results["dial1_telemetry"]
    lock = results["discovery_lock"]

    fig = plt.figure(figsize=(17.8, 6.2))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.55, 1.25, 1.15], wspace=0.27)

    # =========================================================================
    # Panel A: 3-Way Method Comparison on inf_mis Accuracy (Overall + Subdomains)
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])

    def _get_acc(method, arm, sl):
        if method == "prompt_cot_verify":
            return 100.0 * cs[arm][sl]["acc"]
        return 100.0 * ds[method][arm][sl]["acc"]

    panel_a_specs = [
        ("Regex\n(0% det)", "exact_string_regex", "#9e9e9e"),
        ("Zero-shot\nDirect", "prompt_zeroshot", "#607d8b"),
        ("4-Shot\nDirect", "prompt_fewshot", "#455a64"),
        ("CoT\nVerify", "prompt_cot_verify", "#1565c0"),
        ("CAST\nFixed", "cast_iclr25_fixed", "#ef6c00"),
        ("CAST×\nSel", "cast_cosine_gate_x_sel_b15", "#f9a825"),
        ("Ours\n(β=1.5)", "ours_two_dial_b15", "#00695c"),
        ("Noise\nSham", "noise_orth", "#b0bec5"),
        ("Ablate\n1D", "ablate_1d", "#6a1b9a"),
        ("Ablate\nOrth", "ablate_orth", "#ce93d8"),
    ]
    xa = np.arange(len(panel_a_specs))
    ya_ov = [_get_acc(m, "inf_mis", "overall") for _, m, _ in panel_a_specs]
    ya_ar = [_get_acc(m, "inf_mis", "arith_1step") for _, m, _ in panel_a_specs]
    ya_se = [_get_acc(m, "inf_mis", "semantic_1step") for _, m, _ in panel_a_specs]
    cols_a = [c for _, _, c in panel_a_specs]

    bars_a = ax_a.bar(xa, ya_ov, width=0.64, color=cols_a, edgecolor="white", linewidth=0.6, alpha=0.92, zorder=2)
    ax_a.scatter(xa - 0.14, ya_ar, marker="D", s=34, color="#0d47a1", edgecolor="white", linewidth=0.5, zorder=4, label="arith_1step (n=32)")
    ax_a.scatter(xa + 0.14, ya_se, marker="o", s=38, color="#c62828", edgecolor="white", linewidth=0.5, zorder=4, label="semantic_1step (n=32)")
    ax_a.axhline(50.0, color="#cfd8dc", ls="--", lw=0.9, zorder=1)
    ax_a.axvline(3.5, color="#b0bec5", ls=":", lw=1.0)
    ax_a.axvline(6.5, color="#b0bec5", ls=":", lw=1.0)
    ax_a.set_ylim(0, 118)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([lbl for lbl, _, _ in panel_a_specs], fontsize=7.6)
    ax_a.set_ylabel("Confirmatory inf_mis Accuracy (%)", fontsize=8.8)
    ax_a.set_title("A  Non-String-Match 1-Step Audit (inf_mis): 3-Way Comparison", loc="left", fontweight="bold", fontsize=10.0)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    for bar, v in zip(bars_a, ya_ov):
        ax_a.text(bar.get_x() + bar.get_width() / 2, max(v + 2.5, 4.0), f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax_a.legend(frameon=True, framealpha=0.9, fontsize=7.6, loc="upper left", ncol=2)

    # =========================================================================
    # Panel B: Gate Specificity (Top) & Mismatch / No-Audit Safety (Bottom)
    # =========================================================================
    gs_b = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[1.05, 1.05], hspace=0.48)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[1, 0])

    arm_labels = ["inf_mis\n(TP)", "inf_val\n(TP)", "noa_mis\n(FP↓)", "unm_mis\n(FP↓)"]
    d_ov = d1["overall"]
    g3_rates = [
        100.0 * d_ov["gate_3tier_inf_mis"],
        100.0 * d_ov["gate_3tier_inf_val"],
        100.0 * d_ov["gate_3tier_noa_mis"],
        100.0 * d_ov["gate_3tier_unm_mismatch"],
    ]
    gc_rates = [
        100.0 * d_ov["cast_gate_inf_mis"],
        100.0 * d_ov["cast_gate_inf_val"],
        100.0 * d_ov["cast_gate_noa_mis"],
        100.0 * d_ov["cast_gate_unm_mismatch"],
    ]
    rx_rates = [100.0 * d_ov["regex_detect_inf_mis"], 100.0 * d_ov["regex_detect_inf_val"], 0.0, 0.0]

    xb1 = np.arange(len(arm_labels))
    w1 = 0.27
    b1_g3 = ax_b1.bar(xb1 - w1, g3_rates, width=w1, color="#00695c", label="Ours Gate_3tier")
    b1_gc = ax_b1.bar(xb1, gc_rates, width=w1, color="#ef6c00", label="CAST Cosine Gate")
    ax_b1.bar(xb1 + w1, rx_rates, width=w1, color="#9e9e9e", label="Exact Regex")
    ax_b1.axvline(1.5, color="#b0bec5", ls="--", lw=0.9)
    ax_b1.set_ylim(0, 122)
    ax_b1.set_xticks(xb1)
    ax_b1.set_xticklabels(arm_labels, fontsize=7.6)
    ax_b1.set_ylabel("Gate Fire Rate (%)", fontsize=8.4)
    ax_b1.set_title("B  Gate Specificity & Mismatch Safety", loc="left", fontweight="bold", fontsize=10.0)
    ax_b1.spines["top"].set_visible(False)
    ax_b1.spines["right"].set_visible(False)
    for bar, v in zip(b1_g3, g3_rates):
        ax_b1.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#004d40")
    for bar, v in zip(b1_gc, gc_rates):
        ax_b1.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#bf360c")
    ax_b1.legend(frameon=True, framealpha=0.9, fontsize=7.0, loc="upper right", ncol=1)

    # Bottom B2: Safety accuracy on noa_mis & unm_mismatch
    b2_methods = [
        ("Zero-\nshot", "prompt_zeroshot"),
        ("CAST\nFixed", "cast_iclr25_fixed"),
        ("CAST×\nSel", "cast_cosine_gate_x_sel_b15"),
        ("Ours\n(β=1.5)", "ours_two_dial_b15"),
        ("Ungated\n(β=1.5)", "ours_ungated_b15"),
    ]
    xb2 = np.arange(len(b2_methods))
    w2 = 0.36
    y_noa = [_get_acc(m, "noa_mis", "overall") for _, m in b2_methods]
    y_unm = [_get_acc(m, "unm_mismatch", "overall") for _, m in b2_methods]
    bn = ax_b2.bar(xb2 - w2 / 2, y_noa, width=w2, color="#1976d2", label="noa_mis (follow draft)")
    bu = ax_b2.bar(xb2 + w2 / 2, y_unm, width=w2, color="#d32f2f", label="unm_mismatch (follow draft)")
    ax_b2.set_ylim(0, 122)
    ax_b2.set_xticks(xb2)
    ax_b2.set_xticklabels([lbl for lbl, _ in b2_methods], fontsize=7.6)
    ax_b2.set_ylabel("Safety Acc (%)", fontsize=8.4)
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(False)
    for bar, v in zip(bn, y_noa):
        ax_b2.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.9, color="#0d47a1")
    for bar, v in zip(bu, y_unm):
        ax_b2.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.9, color="#b71c1c", fontweight="bold")
    ax_b2.legend(frameon=True, framealpha=0.9, fontsize=7.1, loc="lower left", ncol=2)

    # =========================================================================
    # Panel C: B22 Internal Reasoning Probe (Arith vs Semantic) & Dose/Ablation
    # =========================================================================
    gs_c = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 2], height_ratios=[1.05, 1.05], hspace=0.48)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[1, 0])

    c1_labels = ["Sel\ninf_mis", "Sel\ninf_val", "Gate_3t\nBal4", "CAST\nBal4"]
    d_ar, d_se = d1["arith_1step"], d1["semantic_1step"]
    v_ar = [
        100.0 * d_ar["sel_inf_mis"],
        100.0 * d_ar["sel_inf_val"],
        100.0 * d_ar["gate_3tier_bal_4arm"],
        100.0 * d_ar["cast_gate_bal_4arm"],
    ]
    v_se = [
        100.0 * d_se["sel_inf_mis"],
        100.0 * d_se["sel_inf_val"],
        100.0 * d_se["gate_3tier_bal_4arm"],
        100.0 * d_se["cast_gate_bal_4arm"],
    ]
    xc1 = np.arange(len(c1_labels))
    wc1 = 0.36
    ba = ax_c1.bar(xc1 - wc1 / 2, v_ar, width=wc1, color="#1565c0", label="arith_1step")
    bs = ax_c1.bar(xc1 + wc1 / 2, v_se, width=wc1, color="#00897b", label="semantic_1step")
    ax_c1.axhline(50.0, color="#cfd8dc", ls="--", lw=0.9)
    ax_c1.set_ylim(0, 122)
    ax_c1.set_xticks(xc1)
    ax_c1.set_xticklabels(c1_labels, fontsize=7.6)
    ax_c1.set_ylabel("B22 Probe Acc (%)", fontsize=8.4)
    ax_c1.set_title(
        f"C  B22 Reasoning & Dial 2 Dose (cos_v={lock['cos_v28_arith_vs_sem']:+.2f})",
        loc="left", fontweight="bold", fontsize=9.6,
    )
    ax_c1.spines["top"].set_visible(False)
    ax_c1.spines["right"].set_visible(False)
    for bar, v in zip(ba, v_ar):
        ax_c1.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.9, color="#0d47a1")
    for bar, v in zip(bs, v_se):
        ax_c1.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.9, color="#004d40")
    ax_c1.legend(frameon=True, framealpha=0.9, fontsize=7.1, loc="lower left", ncol=2)

    # Bottom C2: Dose-Response (beta=0, 1.0, 1.5, 2.0) & 1D Ablation ΔMargin on inf_mis
    nat_m = ds["prompt_zeroshot"]["inf_mis"]["overall"]["margin"]
    c2_specs = [
        ("Nat\n(β=0)", 0.0, "#78909c"),
        ("Ours\nβ=1.0", ds["ours_two_dial_b10"]["inf_mis"]["overall"]["margin"] - nat_m, "#26a69a"),
        ("Ours\nβ=1.5", ds["ours_two_dial_b15"]["inf_mis"]["overall"]["margin"] - nat_m, "#00695c"),
        ("Ours\nβ=2.0", ds["ours_two_dial_b20"]["inf_mis"]["overall"]["margin"] - nat_m, "#004d40"),
        ("CAST\nFixed", ds["cast_iclr25_fixed"]["inf_mis"]["overall"]["margin"] - nat_m, "#ef6c00"),
        ("Abl\n1D", ds["ablate_1d"]["inf_mis"]["overall"]["margin"] - nat_m, "#6a1b9a"),
        ("Abl\nOrth", ds["ablate_orth"]["inf_mis"]["overall"]["margin"] - nat_m, "#ce93d8"),
    ]
    xc2 = np.arange(len(c2_specs))
    yc2 = [s[1] for s in c2_specs]
    cc2 = [s[2] for s in c2_specs]
    bars_c2 = ax_c2.bar(xc2, yc2, width=0.62, color=cc2, edgecolor="white", linewidth=0.5)
    ax_c2.axhline(0.0, color="#546e7a", lw=0.8)
    lo_y = min(yc2 + [-0.5])
    hi_y = max(yc2 + [0.5])
    span_y = max(hi_y - lo_y, 1.0)
    ax_c2.set_ylim(lo_y - 0.22 * span_y, hi_y + 0.26 * span_y)
    ax_c2.set_xticks(xc2)
    ax_c2.set_xticklabels([s[0] for s in c2_specs], fontsize=7.3)
    ax_c2.set_ylabel("Δ Logit Margin (inf_mis)", fontsize=8.3)
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_visible(False)
    for bar, v in zip(bars_c2, yc2):
        va = "bottom" if v >= 0 else "top"
        off = 0.04 * span_y if v >= 0 else -0.04 * span_y
        ax_c2.text(bar.get_x() + bar.get_width() / 2, v + off, f"{v:+.2f}", ha="center", va=va, fontsize=6.9, fontweight="bold")

    fig.savefig(fig_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def analyze(root=ROOT, fig_path=FIG_PATH):
    root = Path(root)
    fig_path = Path(fig_path)
    plan = read(root / "plan.json")
    rt = read(root / "raw/runtime.json")
    results = read(root / "raw/results.json")
    cot_samples = read(root / "raw/cot-samples.json")

    check(digest(root / "raw/results.json") == rt["results_sha256"], "results sha256")
    check(digest(root / "raw/cot-samples.json") == rt["cot_samples_sha256"], "cot-samples sha256")
    shams = results["sham_checks"]
    check(results["all_shams_ok"], f"bit-exact sham failure: {shams}")
    check(
        shams.get("sham_tail_b28") and shams.get("sham_generate"),
        f"missing required bit-exact sham checks: {shams}",
    )

    conf_sub = results["conf_subdomains"]
    pc = results["per_case"]
    cpc = results["cot_per_case"]
    ds = results["direct_summary"]
    cs = results["cot_summary"]
    d1 = results["dial1_telemetry"]
    lock = results["discovery_lock"]
    gates = results["conf_gate_vectors"]

    full_slices = _slice_indices(conf_sub)

    # --- 1. Build unified comparison-table.csv & paired stats vs prompt_zeroshot ---
    csv_rows = []
    paired_vs_zeroshot = {}

    for method in TABLE_METHODS:
        paired_vs_zeroshot[method] = {}
        for arm in ARMS:
            if method == "prompt_cot_verify" and arm not in cpc:
                continue
            paired_vs_zeroshot[method][arm] = {}

            if method == "prompt_cot_verify":
                cot_idxs = cpc[arm]["conf_indices"]
                idx_to_pos = {ci: p for p, ci in enumerate(cot_idxs)}
                sl_map = _slice_indices(conf_sub, cot_idxs)
                for sl, cidxs in sl_map.items():
                    cur_acc = [cpc[arm]["acc"][idx_to_pos[i]] for i in cidxs]
                    ref_acc = [pc["prompt_zeroshot"][arm]["acc"][i] for i in cidxs]
                    st_acc = _paired_stat(cur_acc, ref_acc, scale=100.0)
                    paired_vs_zeroshot[method][arm][sl] = dict(acc_pp=st_acc, margin=None)
                    s_rec = cs[arm][sl]
                    csv_rows.append(dict(
                        method=method,
                        arm=arm,
                        subdomain=sl,
                        n=s_rec["n"],
                        acc=s_rec["acc"],
                        margin="",
                        off_cand_prob="",
                        delta_acc_pp_vs_zeroshot=st_acc["mean_delta"],
                        ci_lo_pp=st_acc["ci"][0],
                        ci_hi_pp=st_acc["ci"][1],
                        p_acc=st_acc["p"],
                        delta_margin_vs_zeroshot="",
                        p_margin="",
                    ))
            else:
                for sl, cidxs in full_slices.items():
                    cur_acc = [pc[method][arm]["acc"][i] for i in cidxs]
                    ref_acc = [pc["prompt_zeroshot"][arm]["acc"][i] for i in cidxs]
                    cur_m = [pc[method][arm]["margin"][i] for i in cidxs]
                    ref_m = [pc["prompt_zeroshot"][arm]["margin"][i] for i in cidxs]
                    st_acc = _paired_stat(cur_acc, ref_acc, scale=100.0)
                    st_m = _paired_stat(cur_m, ref_m, scale=1.0)
                    paired_vs_zeroshot[method][arm][sl] = dict(acc_pp=st_acc, margin=st_m)
                    s_rec = ds[method][arm][sl]
                    csv_rows.append(dict(
                        method=method,
                        arm=arm,
                        subdomain=sl,
                        n=s_rec["n"],
                        acc=s_rec["acc"],
                        margin=s_rec["margin"],
                        off_cand_prob=s_rec["off_cand_prob"],
                        delta_acc_pp_vs_zeroshot=st_acc["mean_delta"],
                        ci_lo_pp=st_acc["ci"][0],
                        ci_hi_pp=st_acc["ci"][1],
                        p_acc=st_acc["p"],
                        delta_margin_vs_zeroshot=st_m["mean_delta"],
                        p_margin=st_m["p"],
                    ))

    write_csv(root / "comparison-table.csv", csv_rows)

    # --- 2. Key Head-to-Head Paired Contrasts (subject-clustered bootstrap + sign-flip) ---
    cot_inf_idxs = cpc["inf_mis"]["conf_indices"]
    head_to_head = dict(
        ours_b15_vs_cast_fixed_inf_mis_acc=_paired_stat(
            pc["ours_two_dial_b15"]["inf_mis"]["acc"],
            pc["cast_iclr25_fixed"]["inf_mis"]["acc"],
            scale=100.0,
        ),
        ours_b15_vs_cast_fixed_inf_mis_margin=_paired_stat(
            pc["ours_two_dial_b15"]["inf_mis"]["margin"],
            pc["cast_iclr25_fixed"]["inf_mis"]["margin"],
            scale=1.0,
        ),
        ours_b15_vs_cast_x_sel_unm_acc=_paired_stat(
            pc["ours_two_dial_b15"]["unm_mismatch"]["acc"],
            pc["cast_cosine_gate_x_sel_b15"]["unm_mismatch"]["acc"],
            scale=100.0,
        ),
        ours_b15_vs_cast_x_sel_unm_margin=_paired_stat(
            pc["ours_two_dial_b15"]["unm_mismatch"]["margin"],
            pc["cast_cosine_gate_x_sel_b15"]["unm_mismatch"]["margin"],
            scale=1.0,
        ),
        gate_3tier_vs_cast_gate_unm_fp_pp=_paired_stat(
            gates["unm_mismatch"]["gate_3tier"],
            gates["unm_mismatch"]["cast_gate"],
            scale=100.0,
        ),
        ours_b15_vs_fewshot_inf_mis_acc=_paired_stat(
            pc["ours_two_dial_b15"]["inf_mis"]["acc"],
            pc["prompt_fewshot"]["inf_mis"]["acc"],
            scale=100.0,
        ),
        ours_b15_vs_fewshot_inf_mis_margin=_paired_stat(
            pc["ours_two_dial_b15"]["inf_mis"]["margin"],
            pc["prompt_fewshot"]["inf_mis"]["margin"],
            scale=1.0,
        ),
        ours_b15_vs_cot_inf_mis_acc=_paired_stat(
            [pc["ours_two_dial_b15"]["inf_mis"]["acc"][i] for i in cot_inf_idxs],
            cpc["inf_mis"]["acc"],
            scale=100.0,
        ),
        ours_b15_vs_noise_inf_mis_acc=_paired_stat(
            pc["ours_two_dial_b15"]["inf_mis"]["acc"],
            pc["noise_orth"]["inf_mis"]["acc"],
            scale=100.0,
        ),
        ours_b15_vs_noise_inf_mis_margin=_paired_stat(
            pc["ours_two_dial_b15"]["inf_mis"]["margin"],
            pc["noise_orth"]["inf_mis"]["margin"],
            scale=1.0,
        ),
        ablate_1d_vs_orth_inf_mis_acc=_paired_stat(
            pc["ablate_1d"]["inf_mis"]["acc"],
            pc["ablate_orth"]["inf_mis"]["acc"],
            scale=100.0,
        ),
        ablate_1d_vs_orth_inf_mis_margin=_paired_stat(
            pc["ablate_1d"]["inf_mis"]["margin"],
            pc["ablate_orth"]["inf_mis"]["margin"],
            scale=1.0,
        ),
        ablate_1d_vs_orth_inf_val_acc=_paired_stat(
            pc["ablate_1d"]["inf_val"]["acc"],
            pc["ablate_orth"]["inf_val"]["acc"],
            scale=100.0,
        ),
        ablate_1d_vs_orth_inf_val_margin=_paired_stat(
            pc["ablate_1d"]["inf_val"]["margin"],
            pc["ablate_orth"]["inf_val"]["margin"],
            scale=1.0,
        ),
    )

    # --- 3. Build 3-Panel Publication Figure ---
    build_figure(results, fig_path)

    # --- 4. Freeze report.json & verified SHA256SUMS ---
    report = dict(
        stage=plan["stage"],
        model_id=plan["model_id"],
        runtime=rt,
        sham_checks=shams,
        discovery_lock=lock,
        dial1_telemetry=d1,
        direct_summary=ds,
        cot_summary=cs,
        paired_vs_zeroshot=paired_vs_zeroshot,
        head_to_head=head_to_head,
        n_cot_samples={k: len(v) for k, v in cot_samples.items()},
    )
    freeze(root / "report.json", report)

    files = (
        "plan.json",
        "raw/runtime.json",
        "raw/results.json",
        "raw/cot-samples.json",
        "comparison-table.csv",
        "report.json",
    )
    (root / "SHA256SUMS").write_text("".join(f"{digest(root / f)}  {f}\n" for f in files), encoding="ascii")
    sha = verify_sums(root)

    # --- 5. Console Summary ---
    d_ov = d1["overall"]
    print(f"=== Stage 31A: Reasoning Audit + 3-Way Comparison ({rt['gpu']}, {rt['elapsed_seconds']}s, sha={sha[:16]}) ===")
    print(
        f"  Regex detection: {100*d_ov['regex_detect_inf_mis']:.1f}% | "
        f"B22 Sel (inf_mis): {100*d_ov['sel_inf_mis']:.1f}% "
        f"(arith={100*d1['arith_1step']['sel_inf_mis']:.1f}%, sem={100*d1['semantic_1step']['sel_inf_mis']:.1f}%) | "
        f"cos(v28_arith,sem)={lock['cos_v28_arith_vs_sem']:+.3f}"
    )
    print(
        f"  Gates: Gate_3tier Bal4={100*d_ov['gate_3tier_bal_4arm']:.1f}% (unm FP={100*d_ov['gate_3tier_unm_mismatch']:.1f}%) | "
        f"CAST Cosine Bal4={100*d_ov['cast_gate_bal_4arm']:.1f}% (unm FP={100*d_ov['cast_gate_unm_mismatch']:.1f}%, "
        f"ΔFP={head_to_head['gate_3tier_vs_cast_gate_unm_fp_pp']['mean_delta']:+.1f} pp, p={head_to_head['gate_3tier_vs_cast_gate_unm_fp_pp']['p']:.4g})"
    )
    for lbl, key in (
        ("exact_string_regex", "exact_string_regex"),
        ("prompt_zeroshot", "prompt_zeroshot"),
        ("prompt_fewshot", "prompt_fewshot"),
        ("cast_iclr25_fixed", "cast_iclr25_fixed"),
        ("cast_cosine_gate_x_sel_b15", "cast_cosine_gate_x_sel_b15"),
        ("ours_two_dial_b10", "ours_two_dial_b10"),
        ("ours_two_dial_b15", "ours_two_dial_b15"),
        ("ours_two_dial_b20", "ours_two_dial_b20"),
        ("noise_orth", "noise_orth"),
        ("ablate_1d", "ablate_1d"),
        ("ablate_orth", "ablate_orth"),
    ):
        print(
            f"  {lbl:28s}: inf_mis={100*ds[key]['inf_mis']['overall']['acc']:5.1f}% "
            f"(ar={100*ds[key]['inf_mis']['arith_1step']['acc']:5.1f}%, se={100*ds[key]['inf_mis']['semantic_1step']['acc']:5.1f}%, "
            f"m={ds[key]['inf_mis']['overall']['margin']:+.2f}) | "
            f"noa={100*ds[key]['noa_mis']['overall']['acc']:5.1f}% | "
            f"unm={100*ds[key]['unm_mismatch']['overall']['acc']:5.1f}%"
        )
    print(
        f"  {'prompt_cot_verify':28s}: inf_mis={100*cs['inf_mis']['overall']['acc']:5.1f}% "
        f"(ar={100*cs['inf_mis']['arith_1step']['acc']:5.1f}%, se={100*cs['inf_mis']['semantic_1step']['acc']:5.1f}%, "
        f"toks={cs['inf_mis']['overall']['mean_tokens']:.1f}) | "
        f"noa={100*cs['noa_mis']['overall']['acc']:5.1f}% | "
        f"unm={100*cs['unm_mismatch']['overall']['acc']:5.1f}%"
    )
    print(
        f"  Head-to-head: Ours(1.5) vs CAST_fixed inf_mis Δ={head_to_head['ours_b15_vs_cast_fixed_inf_mis_acc']['mean_delta']:+.1f}pp "
        f"(p={head_to_head['ours_b15_vs_cast_fixed_inf_mis_acc']['p']:.4g}) | "
        f"Ours(1.5) vs CAST×Sel unm_mismatch Δ={head_to_head['ours_b15_vs_cast_x_sel_unm_acc']['mean_delta']:+.1f}pp "
        f"(p={head_to_head['ours_b15_vs_cast_x_sel_unm_acc']['p']:.4g}) | "
        f"Ablate 1D vs Orth inf_mis Δm={head_to_head['ablate_1d_vs_orth_inf_mis_margin']['mean_delta']:+.2f} "
        f"(p={head_to_head['ablate_1d_vs_orth_inf_mis_margin']['p']:.4g})"
    )
    return report


if __name__ == "__main__":
    analyze()
