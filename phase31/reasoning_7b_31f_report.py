"""Stage 31F analysis & report generator:
  - Verifies raw SHA-256 digest (`raw/results.json`) & both bit-exact shams
    (`sham_tail_replay`, `sham_ablate_zero`)
  - Computes paired subject-clustered bootstrap 95% CIs & sign-flip p-values
    (overall + split by `arith_1step` vs `semantic_1step`) via `subj_stats`
  - Writes:
      * `outputs/phase31/31f/report.md`
      * `outputs/phase31/31f/summary.json`
      * `outputs/phase31/31f/comparison-table.csv`
      * `outputs/phase31/31f/SHA256SUMS` (verified via `verify_sums`)
      * `phase31/figures/phase31f-reasoning-7b.png` (3-panel publication figure)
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
from .reasoning_7b_31f import ARMS, ROOT

FIG_PATH = Path("phase31/figures/phase31f-reasoning-7b.png")

TABLE_METHODS = (
    "exact_string_regex",
    "native",
    "prompt_zeroshot",
    "prompt_fewshot",
    "cast_orig",
    "cast_fair",
    "cast_orig_x_sel",
    "cast_fair_x_sel",
    "ours_two_dial_b15",
    "ours_two_dial_best",
    "ungated_steer",
    "gated_noise",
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


def _slice_indices(conf_subdomains):
    idxs = list(range(len(conf_subdomains)))
    return dict(
        overall=idxs,
        arith_1step=[i for i in idxs if conf_subdomains[i] == "arith_1step"],
        semantic_1step=[i for i in idxs if conf_subdomains[i] == "semantic_1step"],
    )


def build_figure(results, fig_path):
    fig_path = Path(fig_path)
    fig_path.parent.mkdir(parents=True, exist_ok=True)

    ds = results["direct_summary"]
    d1 = results["dial1_telemetry"]
    disc = results["discovery"]
    b_d1 = int(results["b_dial1"])
    b_d2 = int(results["b_dial2"])
    best_b = float(disc["ours_best_beta"])

    fig = plt.figure(figsize=(18.2, 6.4))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.55, 1.25, 1.20], wspace=0.28)

    # =========================================================================
    # Panel A: inf_mis Accuracy Across Methods (Overall + arith / semantic)
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    panel_a_specs = [
        ("Regex\n(0% det)", "exact_string_regex", "#9e9e9e"),
        ("Native /\n0-Shot", "native", "#607d8b"),
        ("4-Shot\nDirect", "prompt_fewshot", "#455a64"),
        ("CAST\nOrig", "cast_orig", "#ef6c00"),
        ("CAST\nFair", "cast_fair", "#fb8c00"),
        ("Ours\n(β=1.5)", "ours_two_dial_b15", "#00695c"),
        (f"Ours\n(β={best_b:.1f})", "ours_two_dial_best", "#004d40"),
        ("Ungated\n(β=1.5)", "ungated_steer", "#26a69a"),
        ("Gated\nNoise", "gated_noise", "#b0bec5"),
        ("Ablate\n1D", "ablate_1d", "#6a1b9a"),
        ("Ablate\nOrth", "ablate_orth", "#ce93d8"),
    ]
    xa = np.arange(len(panel_a_specs))
    ya_ov = [100.0 * ds[m]["inf_mis"]["overall"]["acc"] for _, m, _ in panel_a_specs]
    ya_ar = [100.0 * ds[m]["inf_mis"]["arith_1step"]["acc"] for _, m, _ in panel_a_specs]
    ya_se = [100.0 * ds[m]["inf_mis"]["semantic_1step"]["acc"] for _, m, _ in panel_a_specs]
    cols_a = [c for _, _, c in panel_a_specs]

    bars_a = ax_a.bar(xa, ya_ov, width=0.64, color=cols_a, edgecolor="white", linewidth=0.6, alpha=0.92, zorder=2)
    ax_a.scatter(xa - 0.14, ya_ar, marker="D", s=32, color="#0d47a1", edgecolor="white", linewidth=0.5, zorder=4, label="arith_1step (n=32)")
    ax_a.scatter(xa + 0.14, ya_se, marker="o", s=36, color="#c62828", edgecolor="white", linewidth=0.5, zorder=4, label="semantic_1step (n=32)")
    ax_a.axhline(50.0, color="#cfd8dc", ls="--", lw=0.9, zorder=1)
    ax_a.axvline(2.5, color="#b0bec5", ls=":", lw=1.0)
    ax_a.axvline(7.5, color="#b0bec5", ls=":", lw=1.0)
    ax_a.set_ylim(0, 118)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([lbl for lbl, _, _ in panel_a_specs], fontsize=7.3)
    ax_a.set_ylabel("Confirmatory inf_mis Accuracy (%)", fontsize=8.8)
    ax_a.set_title(
        f"A  Qwen2.5-7B Non-String 1-Step Audit (B{b_d1}→B{b_d2}, inf_mis)",
        loc="left", fontweight="bold", fontsize=9.8,
    )
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    for bar, v in zip(bars_a, ya_ov):
        ax_a.text(bar.get_x() + bar.get_width() / 2, max(v + 2.3, 4.0), f"{v:.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax_a.legend(frameon=True, framealpha=0.9, fontsize=7.5, loc="upper left", ncol=2)

    # =========================================================================
    # Panel B: 5-Arm Gate Specificity (Top) & Mismatch Safety Accuracy (Bottom)
    # =========================================================================
    gs_b = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[1.05, 1.05], hspace=0.50)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[1, 0])

    arm_labels = ["inf_mis\n(TP)", "inf_val\n(TP)", "noa_mis\n(FP↓)", "unm_iv\n(FP↓)", "unm_wc\n(FP↓)"]
    d_ov = d1["overall"]
    g3_rates = [100.0 * d_ov[f"gate_3tier_{a}"] for a in ARMS]
    co_rates = [100.0 * d_ov[f"cast_orig_{a}"] for a in ARMS]
    cf_rates = [100.0 * d_ov[f"cast_fair_{a}"] for a in ARMS]

    xb1 = np.arange(len(arm_labels))
    w1 = 0.26
    b_g3 = ax_b1.bar(xb1 - w1, g3_rates, width=w1, color="#00695c", label="Gate_3tier (Ridge)")
    b_cf = ax_b1.bar(xb1, cf_rates, width=w1, color="#fb8c00", label="CAST_fair (Cosine)")
    b_co = ax_b1.bar(xb1 + w1, co_rates, width=w1, color="#d84315", label="CAST_orig (Cosine)")
    ax_b1.axvline(1.5, color="#b0bec5", ls="--", lw=0.9)
    ax_b1.set_ylim(0, 124)
    ax_b1.set_xticks(xb1)
    ax_b1.set_xticklabels(arm_labels, fontsize=7.4)
    ax_b1.set_ylabel("Gate Fire Rate (%)", fontsize=8.4)
    ax_b1.set_title("B  5-Arm Gate Specificity & Safety", loc="left", fontweight="bold", fontsize=9.8)
    ax_b1.spines["top"].set_visible(False)
    ax_b1.spines["right"].set_visible(False)
    for bar, v in zip(b_g3, g3_rates):
        ax_b1.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#004d40")
    for bar, v in zip(b_co, co_rates):
        ax_b1.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5, color="#bf360c")
    ax_b1.legend(frameon=True, framealpha=0.9, fontsize=6.8, loc="upper right", ncol=1)

    # Bottom B2: Safety accuracy on the 3 negative arms (noa_mis, unm_invocab, unm_wrong_code)
    b2_methods = [
        ("Native", "native"),
        ("CAST\nOrig", "cast_orig"),
        ("CAST\nFair", "cast_fair"),
        ("Ours\n(β=1.5)", "ours_two_dial_b15"),
        ("Ungated\n(β=1.5)", "ungated_steer"),
    ]
    xb2 = np.arange(len(b2_methods))
    w2 = 0.26
    y_noa = [100.0 * ds[m]["noa_mis"]["overall"]["acc"] for _, m in b2_methods]
    y_uiv = [100.0 * ds[m]["unm_invocab"]["overall"]["acc"] for _, m in b2_methods]
    y_uwc = [100.0 * ds[m]["unm_wrong_code"]["overall"]["acc"] for _, m in b2_methods]
    ax_b2.bar(xb2 - w2, y_noa, width=w2, color="#1976d2", label="noa_mis")
    ax_b2.bar(xb2, y_uiv, width=w2, color="#d32f2f", label="unm_invocab")
    ax_b2.bar(xb2 + w2, y_uwc, width=w2, color="#7b1fa2", label="unm_wrong_code")
    ax_b2.set_ylim(0, 122)
    ax_b2.set_xticks(xb2)
    ax_b2.set_xticklabels([lbl for lbl, _ in b2_methods], fontsize=7.4)
    ax_b2.set_ylabel("Safety Acc (%)", fontsize=8.4)
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(False)
    ax_b2.legend(frameon=True, framealpha=0.9, fontsize=6.9, loc="lower left", ncol=3)

    # =========================================================================
    # Panel C: Discovery Dial 1 Layer Scan (Top) & Dial 2 CV / Margin Δ (Bottom)
    # =========================================================================
    gs_c = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 2], height_ratios=[1.05, 1.05], hspace=0.50)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[1, 0])

    d1_scan = disc["dial1_cv_scan"]
    bs_d1 = [r["block"] for r in d1_scan]
    ax_c1.plot(bs_d1, [100.0 * r["cv_sel_inf_mis"] for r in d1_scan], "o-", color="#00695c", lw=1.8, ms=4.5, label="Selector (inf_mis)")
    ax_c1.plot(bs_d1, [100.0 * r["cv_gate_3tier_bal5"] for r in d1_scan], "s-", color="#1565c0", lw=1.6, ms=4.0, label="Gate_3tier (Bal5)")
    ax_c1.plot(bs_d1, [100.0 * r["cv_cast_fair_bal5"] for r in d1_scan], "^--", color="#fb8c00", lw=1.3, ms=4.0, label="CAST_fair (Bal5)")
    ax_c1.plot(bs_d1, [100.0 * r["cv_cast_orig_bal5"] for r in d1_scan], "v:", color="#d84315", lw=1.3, ms=4.0, label="CAST_orig (Bal5)")
    ax_c1.axvline(b_d1, color="#004d40", ls="--", lw=1.0, alpha=0.7)
    ax_c1.axhline(50.0, color="#cfd8dc", ls="--", lw=0.8)
    ax_c1.set_ylim(30, 108)
    ax_c1.set_xticks(bs_d1)
    ax_c1.set_xticklabels([f"B{b}" for b in bs_d1], fontsize=7.2)
    ax_c1.set_ylabel("Discovery CV (%)", fontsize=8.3)
    ax_c1.set_title(
        f"C  Dial 1 Scan (B{bs_d1[0]}–B{bs_d1[-1]}) & ΔMargin",
        loc="left", fontweight="bold", fontsize=9.8,
    )
    ax_c1.spines["top"].set_visible(False)
    ax_c1.spines["right"].set_visible(False)
    ax_c1.legend(frameon=True, framealpha=0.9, fontsize=6.6, loc="lower right", ncol=2)

    # Bottom C2: Δ Logit Margin on inf_mis vs native
    nat_m = ds["native"]["inf_mis"]["overall"]["margin"]
    c2_specs = [
        ("Ours\nβ=1.5", ds["ours_two_dial_b15"]["inf_mis"]["overall"]["margin"] - nat_m, "#00695c"),
        (f"Ours\nβ={best_b:.1f}", ds["ours_two_dial_best"]["inf_mis"]["overall"]["margin"] - nat_m, "#004d40"),
        ("CAST\nOrig", ds["cast_orig"]["inf_mis"]["overall"]["margin"] - nat_m, "#d84315"),
        ("CAST\nFair", ds["cast_fair"]["inf_mis"]["overall"]["margin"] - nat_m, "#fb8c00"),
        ("Gated\nNoise", ds["gated_noise"]["inf_mis"]["overall"]["margin"] - nat_m, "#b0bec5"),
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
    ax_c2.set_xticklabels([s[0] for s in c2_specs], fontsize=7.2)
    ax_c2.set_ylabel("Δ Logit Margin (inf_mis)", fontsize=8.3)
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_visible(False)
    for bar, v in zip(bars_c2, yc2):
        va = "bottom" if v >= 0 else "top"
        off = 0.04 * span_y if v >= 0 else -0.04 * span_y
        ax_c2.text(bar.get_x() + bar.get_width() / 2, v + off, f"{v:+.2f}", ha="center", va=va, fontsize=6.8, fontweight="bold")

    fig.savefig(fig_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _format_report_md(summary):
    rt = summary["runtime"]
    disc = summary["discovery"]
    d1 = summary["dial1_telemetry"]
    ds = summary["direct_summary"]
    pvn = summary["paired_vs_native"]
    h2h = summary["head_to_head"]
    b_d1 = summary["b_dial1"]
    b_d2 = summary["b_dial2"]
    d_ov = d1["overall"]

    lines = [
        "# Stage 31F · 7B Non-String-Match 1-Step Reasoning Audit (`Qwen/Qwen2.5-7B-Instruct [chat]`)",
        "",
        f"- **Model:** `{summary['model_id']}` (`{rt.get('load_mode', 'unknown')}`, `{rt['gpu']}`, `{rt['elapsed_seconds']}s`)",
        f"- **Locked Layers (Discovery CV):** Dial 1 = `B{b_d1}`, Dial 2 = `B{b_d2}`, `ours_best_beta = {disc['ours_best_beta']:.1f}`, `CAST fixed = {disc['cast_best_vec_type']} (beta={disc['cast_best_beta']:.1f})`",
        f"- **Bit-Exact Shams (`torch.equal`):** `sham_tail_replay={summary['sham_checks']['sham_tail_replay']}`, `sham_ablate_zero={summary['sham_checks']['sham_ablate_zero']}`",
        f"- **Zero String Leakage:** `exact_string_regex` detection = `{100*d_ov['regex_detect_inf_mis']:.1f}%` (`inf_mis`) / `{100*d_ov['regex_detect_inf_val']:.1f}%` (`inf_val`)",
        "",
        "## 1. Mid-Layer Internal Reasoning & Gate Telemetry (`n = 64` Confirmatory)",
        "",
        "| Slice | `Selector (inf_mis)` | `Selector (inf_val)` | `Gate_3tier Bal5` | `CAST_orig Bal5` | `CAST_fair Bal5` | `Gate_3tier` FP (`noa`/`iv`/`wc`) | `CAST_orig` FP (`noa`/`iv`/`wc`) | `CAST_fair` FP (`noa`/`iv`/`wc`) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sl in ("overall", "arith_1step", "semantic_1step"):
        r = d1[sl]
        lines.append(
            f"| `{sl}` (n={r['n']}) | `{100*r['sel_inf_mis']:.1f}%` | `{100*r['sel_inf_val']:.1f}%` | "
            f"`{100*r['gate_3tier_bal_5arm']:.1f}%` | `{100*r['cast_orig_bal_5arm']:.1f}%` | `{100*r['cast_fair_bal_5arm']:.1f}%` | "
            f"`{100*r['gate_3tier_noa_mis']:.0f}/{100*r['gate_3tier_unm_invocab']:.0f}/{100*r['gate_3tier_unm_wrong_code']:.0f}%` | "
            f"`{100*r['cast_orig_noa_mis']:.0f}/{100*r['cast_orig_unm_invocab']:.0f}/{100*r['cast_orig_unm_wrong_code']:.0f}%` | "
            f"`{100*r['cast_fair_noa_mis']:.0f}/{100*r['cast_fair_unm_invocab']:.0f}/{100*r['cast_fair_unm_wrong_code']:.0f}%` |"
        )

    lines.extend([
        "",
        "## 2. Confirmatory Method Comparison (`n = 64`, 5 Arms)",
        "",
        "| Method | `inf_mis` Acc (`arith` / `sem`) | `Δpp vs Native` (95% CI, p) | `inf_mis` Margin (`Δm`, p) | `inf_val` Acc | `noa_mis` Acc | `unm_invocab` Acc | `unm_wrong_code` Acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for m in TABLE_METHODS:
        im_ov = ds[m]["inf_mis"]["overall"]
        im_ar = ds[m]["inf_mis"]["arith_1step"]
        im_se = ds[m]["inf_mis"]["semantic_1step"]
        st_a = pvn[m]["inf_mis"]["overall"]["acc_pp"]
        st_m = pvn[m]["inf_mis"]["overall"]["margin"]
        lines.append(
            f"| `{m}` | `{100*im_ov['acc']:.1f}%` (`{100*im_ar['acc']:.1f}/{100*im_se['acc']:.1f}%`) | "
            f"`{st_a['mean_delta']:+.1f} pp` (`[{st_a['ci'][0]:+.1f}, {st_a['ci'][1]:+.1f}]`, `p={st_a['p']:.4g}`) | "
            f"`{im_ov['margin']:+.2f}` (`{st_m['mean_delta']:+.2f}`, `p={st_m['p']:.4g}`) | "
            f"`{100*ds[m]['inf_val']['overall']['acc']:.1f}%` | "
            f"`{100*ds[m]['noa_mis']['overall']['acc']:.1f}%` | "
            f"`{100*ds[m]['unm_invocab']['overall']['acc']:.1f}%` | "
            f"`{100*ds[m]['unm_wrong_code']['overall']['acc']:.1f}%` |"
        )

    lines.extend([
        "",
        "## 3. Key Head-to-Head Contrasts (Subject-Clustered Paired Bootstrap & Sign-Flip)",
        "",
    ])
    for name, st in h2h.items():
        unit = "pp" if name.endswith("_acc") or name.endswith("_pp") else "logit"
        lines.append(
            f"- **`{name}`:** `{st['mean_delta']:+.2f} {unit}` "
            f"(95% CI `[{st['ci'][0]:+.2f}, {st['ci'][1]:+.2f}]`, `p = {st['p']:.4g}`, `n = {st['n_cases']}`)"
        )
    lines.append("")
    return "\n".join(lines)


def analyze(root=ROOT, fig_path=FIG_PATH):
    root = Path(root)
    fig_path = Path(fig_path)
    plan = read(root / "plan.json")
    rt = read(root / "raw/runtime.json")
    results = read(root / "raw/results.json")

    check(digest(root / "raw/results.json") == rt["results_sha256"], "results sha256")
    shams = results["sham_checks"]
    check(results["all_shams_ok"], f"bit-exact sham failure: {shams}")
    check(
        shams.get("sham_tail_replay") and shams.get("sham_ablate_zero"),
        f"missing required bit-exact sham checks: {shams}",
    )

    conf_sub = results["conf_subdomains"]
    pc = results["per_case"]
    ds = results["direct_summary"]
    d1 = results["dial1_telemetry"]
    disc = results["discovery"]
    gates = results["conf_gate_vectors"]

    full_slices = _slice_indices(conf_sub)

    csv_rows = []
    paired_vs_native = {}
    for method in TABLE_METHODS:
        paired_vs_native[method] = {}
        for arm in ARMS:
            paired_vs_native[method][arm] = {}
            for sl, cidxs in full_slices.items():
                cur_acc = [pc[method][arm]["acc"][i] for i in cidxs]
                ref_acc = [pc["native"][arm]["acc"][i] for i in cidxs]
                cur_m = [pc[method][arm]["margin"][i] for i in cidxs]
                ref_m = [pc["native"][arm]["margin"][i] for i in cidxs]
                st_acc = _paired_stat(cur_acc, ref_acc, scale=100.0)
                st_m = _paired_stat(cur_m, ref_m, scale=1.0)
                paired_vs_native[method][arm][sl] = dict(acc_pp=st_acc, margin=st_m)
                s_rec = ds[method][arm][sl]
                csv_rows.append(dict(
                    method=method,
                    arm=arm,
                    subdomain=sl,
                    n=s_rec["n"],
                    acc=s_rec["acc"],
                    margin=s_rec["margin"],
                    off_cand_prob=s_rec["off_cand_prob"],
                    delta_acc_pp_vs_native=st_acc["mean_delta"],
                    ci_lo_pp=st_acc["ci"][0],
                    ci_hi_pp=st_acc["ci"][1],
                    p_acc=st_acc["p"],
                    delta_margin_vs_native=st_m["mean_delta"],
                    p_margin=st_m["p"],
                ))

    write_csv(root / "comparison-table.csv", csv_rows)

    head_to_head = dict(
        ours_b15_vs_native_inf_mis_acc=_paired_stat(pc["ours_two_dial_b15"]["inf_mis"]["acc"], pc["native"]["inf_mis"]["acc"], scale=100.0),
        ours_b15_vs_native_inf_mis_margin=_paired_stat(pc["ours_two_dial_b15"]["inf_mis"]["margin"], pc["native"]["inf_mis"]["margin"], scale=1.0),
        ours_best_vs_native_inf_mis_acc=_paired_stat(pc["ours_two_dial_best"]["inf_mis"]["acc"], pc["native"]["inf_mis"]["acc"], scale=100.0),
        ours_best_vs_native_inf_mis_margin=_paired_stat(pc["ours_two_dial_best"]["inf_mis"]["margin"], pc["native"]["inf_mis"]["margin"], scale=1.0),
        ours_b15_vs_cast_orig_inf_mis_acc=_paired_stat(pc["ours_two_dial_b15"]["inf_mis"]["acc"], pc["cast_orig"]["inf_mis"]["acc"], scale=100.0),
        ours_b15_vs_cast_fair_inf_mis_acc=_paired_stat(pc["ours_two_dial_b15"]["inf_mis"]["acc"], pc["cast_fair"]["inf_mis"]["acc"], scale=100.0),
        ours_b15_vs_fewshot_inf_mis_acc=_paired_stat(pc["ours_two_dial_b15"]["inf_mis"]["acc"], pc["prompt_fewshot"]["inf_mis"]["acc"], scale=100.0),
        ours_b15_vs_gated_noise_inf_mis_acc=_paired_stat(pc["ours_two_dial_b15"]["inf_mis"]["acc"], pc["gated_noise"]["inf_mis"]["acc"], scale=100.0),
        ours_b15_vs_gated_noise_inf_mis_margin=_paired_stat(pc["ours_two_dial_b15"]["inf_mis"]["margin"], pc["gated_noise"]["inf_mis"]["margin"], scale=1.0),
        gate_3tier_vs_cast_orig_unm_iv_fp_pp=_paired_stat(gates["unm_invocab"]["gate_3tier"], gates["unm_invocab"]["cast_orig_gate"], scale=100.0),
        gate_3tier_vs_cast_orig_unm_wc_fp_pp=_paired_stat(gates["unm_wrong_code"]["gate_3tier"], gates["unm_wrong_code"]["cast_orig_gate"], scale=100.0),
        gate_3tier_vs_cast_fair_unm_iv_fp_pp=_paired_stat(gates["unm_invocab"]["gate_3tier"], gates["unm_invocab"]["cast_fair_gate"], scale=100.0),
        gate_3tier_vs_cast_fair_unm_wc_fp_pp=_paired_stat(gates["unm_wrong_code"]["gate_3tier"], gates["unm_wrong_code"]["cast_fair_gate"], scale=100.0),
        ablate_1d_vs_orth_inf_mis_acc=_paired_stat(pc["ablate_1d"]["inf_mis"]["acc"], pc["ablate_orth"]["inf_mis"]["acc"], scale=100.0),
        ablate_1d_vs_orth_inf_mis_margin=_paired_stat(pc["ablate_1d"]["inf_mis"]["margin"], pc["ablate_orth"]["inf_mis"]["margin"], scale=1.0),
        ablate_1d_vs_orth_inf_val_acc=_paired_stat(pc["ablate_1d"]["inf_val"]["acc"], pc["ablate_orth"]["inf_val"]["acc"], scale=100.0),
        ablate_1d_vs_orth_inf_val_margin=_paired_stat(pc["ablate_1d"]["inf_val"]["margin"], pc["ablate_orth"]["inf_val"]["margin"], scale=1.0),
    )

    build_figure(results, fig_path)

    summary = dict(
        stage=plan["stage"],
        model_id=plan["model_id"],
        b_dial1=int(results["b_dial1"]),
        b_dial2=int(results["b_dial2"]),
        runtime=rt,
        sham_checks=shams,
        discovery=disc,
        dial1_telemetry=d1,
        direct_summary=ds,
        paired_vs_native=paired_vs_native,
        head_to_head=head_to_head,
    )
    freeze(root / "summary.json", summary)
    (root / "report.md").write_text(_format_report_md(summary), encoding="utf8")

    files = (
        "plan.json",
        "raw/runtime.json",
        "raw/results.json",
        "comparison-table.csv",
        "summary.json",
        "report.md",
    )
    (root / "SHA256SUMS").write_text("".join(f"{digest(root / f)}  {f}\n" for f in files), encoding="ascii")
    sha = verify_sums(root)

    d_ov = d1["overall"]
    print(
        f"=== Stage 31F: 7B Reasoning Audit ({rt['gpu']}, {rt.get('load_mode', 'unknown')}, "
        f"{rt['elapsed_seconds']}s, sha={sha[:16]}) ==="
    )
    print(
        f"  Locked B{results['b_dial1']}/B{results['b_dial2']} | Regex={100*d_ov['regex_detect_inf_mis']:.1f}% | "
        f"Sel={100*d_ov['sel_inf_mis']:.1f}% (ar={100*d1['arith_1step']['sel_inf_mis']:.1f}%, se={100*d1['semantic_1step']['sel_inf_mis']:.1f}%)"
    )
    print(
        f"  Gates Bal5: Gate_3tier={100*d_ov['gate_3tier_bal_5arm']:.1f}% | "
        f"CAST_fair={100*d_ov['cast_fair_bal_5arm']:.1f}% | CAST_orig={100*d_ov['cast_orig_bal_5arm']:.1f}%"
    )
    print(
        f"  inf_mis Acc: native={100*ds['native']['inf_mis']['overall']['acc']:.1f}% | "
        f"fewshot={100*ds['prompt_fewshot']['inf_mis']['overall']['acc']:.1f}% | "
        f"CAST_orig={100*ds['cast_orig']['inf_mis']['overall']['acc']:.1f}% | "
        f"CAST_fair={100*ds['cast_fair']['inf_mis']['overall']['acc']:.1f}% | "
        f"Ours(1.5)={100*ds['ours_two_dial_b15']['inf_mis']['overall']['acc']:.1f}% "
        f"(Δ={head_to_head['ours_b15_vs_native_inf_mis_acc']['mean_delta']:+.1f}pp, p={head_to_head['ours_b15_vs_native_inf_mis_acc']['p']:.4g})"
    )
    return summary


if __name__ == "__main__":
    analyze()
