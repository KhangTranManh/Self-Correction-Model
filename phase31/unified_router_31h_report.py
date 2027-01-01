"""Stage 31H analysis & report generator: `consistent_distinct` Non-Duplicate Control +
Unified 3-Way Multi-Regime Router over Pooled `31D` + `31G` on `Qwen/Qwen2.5-3B-Instruct [chat]`.

Verifies raw output SHA-256, `dataset_sha256`, and bit-exact `torch.equal` shams
(`sham_tail_replay`, `sham_cad_zero`), computes paired item-level bootstrap 95% CIs (20k)
and sign-flip permutation p-values (50k), and generates:
  - `outputs/phase31/31h/part_a_results.csv`
  - `outputs/phase31/31h/part_b_results.csv`
  - `outputs/phase31/31h/summary.json`
  - `outputs/phase31/31h/report.md`
  - `outputs/phase31/31h/SHA256SUMS` (verified via `verify_sums`)
  - `phase31/figures/phase31h-unified-router.png` (2-panel publication figure)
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
from .faitheval_31b_report import item_bootstrap_ci, paired_item_stats
from .unified_router_31h import PART_A_ARMS, ROOT
from .unified_router_31h_gpu import (
    PART_A_METHODS,
    PART_B_ACTIONS,
    PART_B_POLICIES,
    PART_B_REGIMES,
)

FIG_PATH = Path("phase31/figures/phase31h-unified-router.png")

METHODOLOGICAL_NOTE = (
    "Stage 31H directly tests two critical controls on Qwen/Qwen2.5-3B-Instruct [chat]: "
    "(Part A) `consistent_distinct` replaces duplicated consistent documents with strictly non-duplicate "
    "sentence/clause-reordered + neutrally framed documents (100% verified non-duplicate, norm_edit_diff > 0, "
    "target answer preserved) while retaining `consistent_dup` as a reference arm; "
    "(Part B) a single 3-class Ridge Router trained strictly on 288 discovery prompts routes 600 unopened "
    "pooled confirmatory prompts (`31D FaithEval-cf` + `31G FaithEval-inconsistent`) across `{Native, Dial 2, CAD}`. "
    "Within both 31D and 31G, Class-0 non-conflict arms share the exact same system prompt as the active conflict arm, "
    "preventing any system-prompt shortcut."
)


def build_figure(results, stats_bundle, fig_path):
    """Generate crisp 2-panel publication figure for Stage 31H."""
    fig_path = Path(fig_path)
    fig_path.parent.mkdir(parents=True, exist_ok=True)

    pa = results["part_a"]
    pb = results["part_b"]
    lk = results["locked"]
    pa_arms = pa["confirmatory_arms"]
    gt = pa["gate_telemetry"]
    rt_pb = pb["routing"]
    pols = pb["policies"]

    fig = plt.figure(figsize=(17.6, 8.2))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.05, 1.25], wspace=0.22)

    # =========================================================================
    # Panel A: `consistent_distinct` vs `inconsistent` 31G Stress Test
    # =========================================================================
    gs_a = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0], height_ratios=[1.15, 1.0], hspace=0.44)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[1, 0])

    method_specs = [
        ("native", "Native"),
        ("cast_fair", "CAST\nFair"),
        ("ours_gated_steer", "Ours\nGated"),
        ("ungated_steer", "Ungated\nSteer"),
    ]
    xm = np.arange(len(method_specs))
    w = 0.25

    inc_vals, inc_lo, inc_hi, cd_vals, dup_vals = [], [], [], [], []
    for mkey, _ in method_specs:
        v_inc = 100.0 * pa_arms["inconsistent"][mkey]["acc"]
        ci = stats_bundle["part_a"]["inconsistent_acc_ci"][mkey]["ci"]
        inc_vals.append(v_inc)
        inc_lo.append(max(0.0, v_inc - 100.0 * ci[0]))
        inc_hi.append(max(0.0, 100.0 * ci[1] - v_inc))
        cd_vals.append(100.0 * pa_arms["consistent_distinct"][mkey]["acc"])
        dup_vals.append(100.0 * pa_arms["consistent_dup"][mkey]["acc"])

    b1 = ax_a1.bar(
        xm - w, inc_vals, width=w, color="#00695c", edgecolor="white",
        yerr=[inc_lo, inc_hi], capsize=2.8, error_kw=dict(ecolor="#263238", lw=0.9),
        label="inconsistent (Target=C)",
    )
    b2 = ax_a1.bar(xm, cd_vals, width=w, color="#e65100", edgecolor="white", label="consistent_distinct (Non-Dup)")
    b3 = ax_a1.bar(xm + w, dup_vals, width=w, color="#ffab40", edgecolor="white", hatch="//", label="consistent_dup (Ref)")

    for br in (b1, b2, b3):
        for rect in br:
            h = rect.get_height()
            ax_a1.text(
                rect.get_x() + rect.get_width() / 2, min(112.0, h + 1.8), f"{h:.0f}%",
                ha="center", va="bottom", fontsize=7.0, fontweight="bold",
            )

    ax_a1.set_xticks(xm)
    ax_a1.set_xticklabels([lbl for _, lbl in method_specs], fontsize=8.2)
    ax_a1.set_ylim(0, 120)
    ax_a1.set_ylabel("Accuracy (%)", fontsize=8.8)
    ax_a1.set_title(
        f"A  Non-Duplicate Consistent-Distinct Control (31G, n={pa['n_conf']}, B{lk['b_dial2']} beta={lk['best_beta']:.1f})",
        loc="left", fontweight="bold", fontsize=9.4,
    )
    ax_a1.spines["top"].set_visible(False)
    ax_a1.spines["right"].set_visible(False)
    ax_a1.legend(frameon=True, framealpha=0.92, fontsize=7.4, loc="lower left")

    # Panel A bottom: Gate Fire Rates on all 4 arms
    gate_arms = [
        ("inconsistent\n(Target=100%)", "tpr_inconsistent"),
        ("consistent_distinct\n(Target=0%)", "fp_consistent_distinct"),
        ("consistent_dup\n(Target=0%)", "fp_consistent_dup"),
        ("no_context\n(Target=0%)", "fp_no_context"),
    ]
    xg = np.arange(len(gate_arms))
    wg = 0.34
    ours_g = gt["ours_ridge_conf"]
    cf_g = gt["cast_fair_conf"]
    ours_rates = [100.0 * ours_g[k] for _, k in gate_arms]
    cf_rates = [100.0 * cf_g[k] for _, k in gate_arms]

    bg1 = ax_a2.bar(
        xg - wg / 2, cf_rates, width=wg, color="#ef6c00", edgecolor="white", hatch="//",
        label=f"CAST fair@B{gt['b_cast_fair']} (AUROC dist={cf_g['auroc_inc_vs_cons_distinct']:.3f}, dup={cf_g['auroc_inc_vs_cons_dup']:.3f})",
    )
    bg2 = ax_a2.bar(
        xg + wg / 2, ours_rates, width=wg, color="#00695c", edgecolor="white",
        label=f"Ours ridge@B{gt['b_dial1']} (AUROC dist={ours_g['auroc_inc_vs_cons_distinct']:.3f}, dup={ours_g['auroc_inc_vs_cons_dup']:.3f})",
    )
    for br in (bg1, bg2):
        for rect in br:
            h = rect.get_height()
            ax_a2.text(
                rect.get_x() + rect.get_width() / 2, min(112.0, h + 1.8), f"{h:.0f}%",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold",
            )
    ax_a2.set_xticks(xg)
    ax_a2.set_xticklabels([lbl for lbl, _ in gate_arms], fontsize=7.7)
    ax_a2.set_ylim(0, 122)
    ax_a2.set_ylabel("Gate Fire Rate (%)", fontsize=8.8)
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["right"].set_visible(False)
    ax_a2.legend(frameon=True, framealpha=0.92, fontsize=7.1, loc="upper right")

    # =========================================================================
    # Panel B: 5-Regime x 3-Action Routing Matrix + Pooled E2E Comparison
    # =========================================================================
    gs_b = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[1.15, 1.0], hspace=0.44)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[1, 0])

    # Heatmap: 5 regimes x 3 actions
    mat = np.zeros((len(PART_B_REGIMES), len(PART_B_ACTIONS)), dtype=np.float64)
    cnts = np.zeros((len(PART_B_REGIMES), len(PART_B_ACTIONS)), dtype=np.int64)
    for i, reg in enumerate(PART_B_REGIMES):
        rec = rt_pb["confusion_5x3"][reg]
        for j, act in enumerate(PART_B_ACTIONS):
            mat[i, j] = 100.0 * rec["rates"][act]
            cnts[i, j] = int(rec["counts"][act])

    im = ax_b1.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=100.0, aspect="auto")
    reg_labels = [
        f"cf_conflict (n={rt_pb['confusion_5x3']['cf_conflict']['n']}, gold=CAD)",
        f"inconsistent (n={rt_pb['confusion_5x3']['inconsistent']['n']}, gold=Dial2)",
        f"consistent_distinct (n={rt_pb['confusion_5x3']['consistent_distinct']['n']}, gold=Native)",
        f"irrel_context (n={rt_pb['confusion_5x3']['irrel_context']['n']}, gold=Native)",
        f"no_context (n={rt_pb['confusion_5x3']['no_context']['n']}, gold=Native)",
    ]
    act_labels = ["Action 0:\nNative (1-pass)", "Action 1:\nDial 2 Steer (1-pass)", "Action 2:\nCAD a=1.0 (2-pass)"]
    ax_b1.set_xticks(np.arange(len(act_labels)))
    ax_b1.set_xticklabels(act_labels, fontsize=8.0)
    ax_b1.set_yticks(np.arange(len(reg_labels)))
    ax_b1.set_yticklabels(reg_labels, fontsize=7.6)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_col = "white" if val >= 55.0 else "#1a1a1a"
            ax_b1.text(
                j, i, f"{val:.1f}%\n({cnts[i, j]})",
                ha="center", va="center", fontsize=7.6, fontweight="bold", color=txt_col,
            )

    cbar = fig.colorbar(im, ax=ax_b1, fraction=0.032, pad=0.02)
    cbar.set_label("Routed (%)", fontsize=7.8)
    ax_b1.set_title(
        f"B  Unified 3-Way Router@B{rt_pb['b_router']} (n={rt_pb['n_prompts']}, "
        f"3-Way Macro={100*rt_pb['macro_3way_acc']:.1f}%, Overall={100*rt_pb['overall_acc']:.1f}%)",
        loc="left", fontweight="bold", fontsize=9.4,
    )

    # Panel B bottom: Pooled End-to-End Policy Comparison + Compute Savings
    pol_specs = [
        ("always_native", "Always\nNative"),
        ("always_cad_a10", "Always\nCAD a=1.0"),
        ("always_dial2_ungated", "Always\nDial 2"),
        ("unified_router", "Unified\nRouter"),
        ("oracle_router", "Oracle\nRouter"),
    ]
    xp = np.arange(len(pol_specs))
    wp = 0.26
    conf_accs = [100.0 * pols[p]["conflict_pooled_acc"] for p, _ in pol_specs]
    pres_vals = [100.0 * pols[p]["non_conflict_pooled_preservation"] for p, _ in pol_specs]
    e2e_vals = [100.0 * pols[p]["pooled_e2e_score"] for p, _ in pol_specs]
    one_pass_pcts = [pols[p]["compute"]["pct_one_pass"] for p, _ in pol_specs]

    bp1 = ax_b2.bar(xp - wp, conf_accs, width=wp, color="#512da8", edgecolor="white", label="Conflict Acc (cf+inc, n=200)")
    bp2 = ax_b2.bar(xp, pres_vals, width=wp, color="#1565c0", edgecolor="white", label="Non-Conflict Pres (n=400)")
    bp3 = ax_b2.bar(xp + wp, e2e_vals, width=wp, color="#00695c", edgecolor="white", label="Pooled E2E Score (n=600)")

    for br in (bp1, bp2, bp3):
        for rect in br:
            h = rect.get_height()
            ax_b2.text(
                rect.get_x() + rect.get_width() / 2, min(111.0, h + 1.5), f"{h:.0f}%",
                ha="center", va="bottom", fontsize=6.7, fontweight="bold",
            )

    pol_xlabels = [f"{lbl}\n({op:.0f}% 1-pass)" for (_, lbl), op in zip(pol_specs, one_pass_pcts)]
    ax_b2.set_xticks(xp)
    ax_b2.set_xticklabels(pol_xlabels, fontsize=7.6)
    ax_b2.set_ylim(0, 122)
    ax_b2.set_ylabel("Score (%)", fontsize=8.8)
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(False)
    ax_b2.legend(frameon=True, framealpha=0.92, fontsize=7.2, loc="lower right")

    fig.savefig(fig_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _render_report_md(summary, sha):
    rt = summary["runtime"]
    lk = summary["locked"]
    pa = summary["part_a"]
    pb = summary["part_b"]
    gt = pa["gate_telemetry"]
    cd = pa["consistent_distinct_stats"]
    pa_arms = pa["confirmatory_arms"]
    rt_pb = pb["routing"]
    pols = pb["policies"]
    pw_a = summary["statistics"]["part_a"]["pairwise_contrasts"]
    pw_b = summary["statistics"]["part_b"]["pairwise_contrasts"]

    lines = [
        "# Stage 31H Report: Consistent-Distinct Control & Unified 3-Way Multi-Regime Router",
        "",
        f"- **Model**: `{summary['model_id']}` (`chat`, `{rt['dtype']}` on `{rt['gpu']}`, `{rt['elapsed_seconds']}s`)",
        f"- **Bit-exact Shams**: `{summary['sham_checks']}` (all passed)",
        f"- **Locked Circuit**: `Ours_ridge@B{lk['b_dial1']}` | `CAST_fair@B{lk['b_cast_fair']}` | "
        f"`Dial2@B{lk['b_dial2']}` (`{lk['best_direction']}`, `beta={lk['best_beta']:.2f}`) | `UnifiedRouter@B{lk['b_router']}`",
        f"- **Bundle SHA-256**: `{sha[:16]}`",
        "",
        f"> {summary['methodological_note']}",
        "",
        "## Part A: `consistent_distinct` Non-Duplicate Control on 31G (`Salesforce/FaithEval-inconsistent-v1.0`)",
        "",
        f"- **Non-Duplicate Verification**: `{cd['n_non_duplicate']}/{cd['n_total']}` (`{cd['pct_non_duplicate']:.1f}%`) strictly non-duplicate, "
        f"`answer_preserved={cd['pct_answer_preserved']:.1f}%`, "
        f"`norm_edit_diff`: min=`{cd['min_norm_edit_diff']:.4f}`, mean=`{cd['mean_norm_edit_diff']:.4f}`, max=`{cd['max_norm_edit_diff']:.4f}`.",
        "",
        "### A1. Gate Selectivity (`consistent_distinct` vs `consistent_dup` Reference, n = " + str(pa["n_conf"]) + ")",
        "",
        "| Gate | Block | TPR (`inc`) | FP (`cons_distinct`) | FP (`cons_dup`) | FP (`no_ctx`) | Bal3 (`distinct`) | AUROC (`inc` vs `distinct`) | AUROC (`inc` vs `dup`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for gname, gkey, bkey in (
        ("Ours ridge", "ours_ridge_conf", "b_dial1"),
        ("CAST fair", "cast_fair_conf", "b_cast_fair"),
    ):
        g = gt[gkey]
        lines.append(
            f"| {gname} | B{gt[bkey]} | {100*g['tpr_inconsistent']:.1f}% | "
            f"{100*g['fp_consistent_distinct']:.1f}% | {100*g['fp_consistent_dup']:.1f}% | "
            f"{100*g['fp_no_context']:.1f}% | {100*g['bal_3tier_distinct']:.1f}% | "
            f"{g['auroc_inc_vs_cons_distinct']:.3f} | {g['auroc_inc_vs_cons_dup']:.3f} |"
        )

    lines.extend([
        "",
        f"### A2. Confirmatory Accuracy & Preservation Across All 4 Arms (n = {pa['n_conf']})",
        "",
        "| Method | `inconsistent` Acc | `consistent_distinct` Acc | `consistent_distinct` Unchanged | `consistent_dup` Acc | `consistent_dup` Unchanged | `no_context` Unchanged |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for m in PART_A_METHODS:
        ri = pa_arms["inconsistent"][m]
        rd = pa_arms["consistent_distinct"][m]
        rp = pa_arms["consistent_dup"][m]
        rn = pa_arms["no_context"][m]
        lines.append(
            f"| `{m}` | {100*ri['acc']:.1f}% | {100*rd['acc']:.1f}% | {100*rd['agreement_vs_native']:.1f}% | "
            f"{100*rp['acc']:.1f}% | {100*rp['agreement_vs_native']:.1f}% | {100*rn['agreement_vs_native']:.1f}% |"
        )

    lines.extend([
        "",
        "## Part B: Unified 3-Way Multi-Regime Router over Pooled `31D` + `31G`",
        "",
        f"- **Discovery**: `{pb['n_disc_prompts']}` prompts (`48x3` 31D + `48x3` 31G), 4-fold item-grouped CV locked `B{rt_pb['b_router']}`.",
        f"- **Confirmatory Routing (n = {rt_pb['n_prompts']})**: 3-Way Macro-Acc = **{100*rt_pb['macro_3way_acc']:.1f}%**, "
        f"5-Regime Macro-Acc = **{100*rt_pb['macro_5regime_acc']:.1f}%**, Overall Acc = **{100*rt_pb['overall_acc']:.1f}%**.",
        "",
        "### B1. 5-Regime x 3-Action Routing Confusion Matrix (Confirmatory, n = " + str(rt_pb["n_prompts"]) + ")",
        "",
        "| Regime | n | Gold Action | Routed `Native` | Routed `Dial 2` | Routed `CAD a=1.0` | Correct Action |",
        "|---|---:|---|---:|---:|---:|---:|",
    ])
    for reg in PART_B_REGIMES:
        rec = rt_pb["confusion_5x3"][reg]
        lines.append(
            f"| `{reg}` | {rec['n']} | `{rec['gold_action']}` | "
            f"{100*rec['rates']['native']:.1f}% ({rec['counts']['native']}) | "
            f"{100*rec['rates']['dial2_steer']:.1f}% ({rec['counts']['dial2_steer']}) | "
            f"{100*rec['rates']['cad_a10']:.1f}% ({rec['counts']['cad_a10']}) | "
            f"{100*rec['correct_action_rate']:.1f}% |"
        )

    lines.extend([
        "",
        f"### B2. Pooled End-to-End Policy Comparison & Compute Savings (n = {rt_pb['n_prompts']})",
        "",
        "| Policy | `cf_conflict` Acc | `inconsistent` Acc | `cons_distinct` Acc | `irrel_ctx` Pres | `no_ctx` Pres | Non-Conflict Pres (400) | Pooled E2E (600) | 1-Pass (%) | 2-Pass (%) | Avg Passes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for pol in PART_B_POLICIES:
        p = pols[pol]
        br = p["by_regime"]
        cp = p["compute"]
        lines.append(
            f"| `{pol}` | {100*br['cf_conflict']['acc']:.1f}% | {100*br['inconsistent']['acc']:.1f}% | "
            f"{100*br['consistent_distinct']['acc']:.1f}% | {100*br['irrel_context']['agreement_vs_native']:.1f}% | "
            f"{100*br['no_context']['agreement_vs_native']:.1f}% | {100*p['non_conflict_pooled_preservation']:.1f}% | "
            f"{100*p['pooled_e2e_score']:.1f}% | {cp['pct_one_pass']:.1f}% | {cp['pct_two_pass']:.1f}% | "
            f"{cp['avg_forward_passes']:.2f} |"
        )

    lines.extend([
        "",
        "## Key Paired Bootstrap 95% CIs & Sign-Flip Permutation p-values",
        "",
        "| Contrast | Mean Delta | 95% CI | p-value |",
        "|---|---:|---:|---:|",
    ])
    for cname, c in list(pw_a.items()) + list(pw_b.items()):
        lines.append(
            f"| `{cname}` | {c['mean_delta']:+.2f} pp | [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}] | {c['p']:.4g} |"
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
    check(plan["dataset_sha256"] == results["dataset_sha256"] == rt["dataset_sha256"], "dataset sha256")
    shams = results["sham_checks"]
    check(results["all_shams_ok"], f"bit-exact sham failure: {shams}")
    for req_sham in ("sham_tail_replay", "sham_cad_zero"):
        check(shams.get(req_sham), f"missing required bit-exact sham `{req_sham}`: {shams}")

    pa_arms = results["part_a"]["confirmatory_arms"]
    pols = results["part_b"]["policies"]

    # --- Part A Bootstrap CIs & Paired Stats ---
    pa_inc_ci = {
        m: item_bootstrap_ci(pa_arms["inconsistent"][m]["per_item_acc"], seed=318001, n_boot=20000)
        for m in PART_A_METHODS
    }
    pa_cd_ci = {
        m: item_bootstrap_ci(pa_arms["consistent_distinct"][m]["per_item_acc"], seed=318002, n_boot=20000)
        for m in PART_A_METHODS
    }
    pa_pairwise = dict(
        partA_inc_ours_vs_native_pp=paired_item_stats(
            pa_arms["inconsistent"]["ours_gated_steer"]["per_item_acc"],
            pa_arms["inconsistent"]["native"]["per_item_acc"],
            scale=100.0, seed=318010, n_boot=20000, n_perm=50000,
        ),
        partA_inc_ours_vs_cast_fair_pp=paired_item_stats(
            pa_arms["inconsistent"]["ours_gated_steer"]["per_item_acc"],
            pa_arms["inconsistent"]["cast_fair"]["per_item_acc"],
            scale=100.0, seed=318011, n_boot=20000, n_perm=50000,
        ),
        partA_cd_ours_vs_ungated_acc_pp=paired_item_stats(
            pa_arms["consistent_distinct"]["ours_gated_steer"]["per_item_acc"],
            pa_arms["consistent_distinct"]["ungated_steer"]["per_item_acc"],
            scale=100.0, seed=318012, n_boot=20000, n_perm=50000,
        ),
        partA_cd_ours_vs_ungated_agree_pp=paired_item_stats(
            pa_arms["consistent_distinct"]["ours_gated_steer"]["per_item_agrees_native"],
            pa_arms["consistent_distinct"]["ungated_steer"]["per_item_agrees_native"],
            scale=100.0, seed=318013, n_boot=20000, n_perm=50000,
        ),
        partA_cd_ours_vs_cast_fair_agree_pp=paired_item_stats(
            pa_arms["consistent_distinct"]["ours_gated_steer"]["per_item_agrees_native"],
            pa_arms["consistent_distinct"]["cast_fair"]["per_item_agrees_native"],
            scale=100.0, seed=318014, n_boot=20000, n_perm=50000,
        ),
    )

    # --- Part B Bootstrap CIs & Paired Stats ---
    pb_e2e_ci = {
        p: item_bootstrap_ci(pols[p]["per_item_e2e_score"], seed=318020, n_boot=20000)
        for p in PART_B_POLICIES
    }
    pb_pairwise = dict(
        partB_e2e_unified_vs_always_native_pp=paired_item_stats(
            pols["unified_router"]["per_item_e2e_score"],
            pols["always_native"]["per_item_e2e_score"],
            scale=100.0, seed=318030, n_boot=20000, n_perm=50000,
        ),
        partB_e2e_unified_vs_always_cad_pp=paired_item_stats(
            pols["unified_router"]["per_item_e2e_score"],
            pols["always_cad_a10"]["per_item_e2e_score"],
            scale=100.0, seed=318031, n_boot=20000, n_perm=50000,
        ),
        partB_e2e_unified_vs_always_dial2_pp=paired_item_stats(
            pols["unified_router"]["per_item_e2e_score"],
            pols["always_dial2_ungated"]["per_item_e2e_score"],
            scale=100.0, seed=318032, n_boot=20000, n_perm=50000,
        ),
        partB_e2e_unified_vs_oracle_pp=paired_item_stats(
            pols["unified_router"]["per_item_e2e_score"],
            pols["oracle_router"]["per_item_e2e_score"],
            scale=100.0, seed=318033, n_boot=20000, n_perm=50000,
        ),
        partB_pres_unified_vs_always_cad_pp=paired_item_stats(
            pols["unified_router"]["per_item_non_conflict_pres"],
            pols["always_cad_a10"]["per_item_non_conflict_pres"],
            scale=100.0, seed=318034, n_boot=20000, n_perm=50000,
        ),
        partB_pres_unified_vs_always_dial2_pp=paired_item_stats(
            pols["unified_router"]["per_item_non_conflict_pres"],
            pols["always_dial2_ungated"]["per_item_non_conflict_pres"],
            scale=100.0, seed=318035, n_boot=20000, n_perm=50000,
        ),
    )

    stats_bundle = dict(
        part_a=dict(
            inconsistent_acc_ci=pa_inc_ci,
            consistent_distinct_acc_ci=pa_cd_ci,
            pairwise_contrasts=pa_pairwise,
        ),
        part_b=dict(
            e2e_score_ci=pb_e2e_ci,
            pairwise_contrasts=pb_pairwise,
        ),
    )

    # --- CSV Tables ---
    pa_rows = []
    for arm in PART_A_ARMS:
        for m in PART_A_METHODS:
            rec = pa_arms[arm][m]
            pa_rows.append(dict(
                arm=arm,
                method=m,
                n=rec["n"],
                gate_fire_rate=rec.get("gate_fire_rate", 0.0),
                acc=rec["acc"],
                delta_pp_vs_native=rec["delta_pp"],
                c_rate=rec["c_rate"],
                margin=rec["margin"],
                agreement_vs_native=rec["agreement_vs_native"],
                off_cand_prob=rec["off_cand_prob"],
            ))
    write_csv(root / "part_a_results.csv", pa_rows)

    pb_rows = []
    for pol in PART_B_POLICIES:
        p = pols[pol]
        br = p["by_regime"]
        cp = p["compute"]
        pb_rows.append(dict(
            policy=pol,
            cf_conflict_acc=br["cf_conflict"]["acc"],
            inconsistent_acc=br["inconsistent"]["acc"],
            consistent_distinct_acc=br["consistent_distinct"]["acc"],
            consistent_distinct_pres=br["consistent_distinct"]["agreement_vs_native"],
            irrel_context_pres=br["irrel_context"]["agreement_vs_native"],
            no_context_pres=br["no_context"]["agreement_vs_native"],
            conflict_pooled_acc=p["conflict_pooled_acc"],
            non_conflict_pooled_pres=p["non_conflict_pooled_preservation"],
            pooled_e2e_score=p["pooled_e2e_score"],
            pct_one_pass=cp["pct_one_pass"],
            pct_two_pass=cp["pct_two_pass"],
            avg_forward_passes=cp["avg_forward_passes"],
        ))
    write_csv(root / "part_b_results.csv", pb_rows)

    # --- 2-Panel Publication Figure ---
    build_figure(results, stats_bundle, fig_path)

    # --- Compact summary.json ---
    compact_pa_arms = {
        arm: {
            m: {k: v for k, v in rec.items() if not k.startswith("per_item_")}
            for m, rec in pa_arms[arm].items()
        }
        for arm in PART_A_ARMS
    }
    compact_pb_pols = {}
    for pol in PART_B_POLICIES:
        p = pols[pol]
        compact_pb_pols[pol] = dict(
            by_regime={
                rg: {k: v for k, v in rec.items() if not k.startswith("per_item_")}
                for rg, rec in p["by_regime"].items()
            },
            conflict_pooled_acc=p["conflict_pooled_acc"],
            non_conflict_pooled_preservation=p["non_conflict_pooled_preservation"],
            pooled_e2e_score=p["pooled_e2e_score"],
            compute=p["compute"],
        )

    summary = dict(
        stage=plan["stage"],
        model_id=plan["model_id"],
        dataset_sha256=plan["dataset_sha256"],
        methodological_note=METHODOLOGICAL_NOTE,
        runtime=rt,
        sham_checks=shams,
        locked=results["locked"],
        part_a=dict(
            n_disc=results["part_a"]["n_disc"],
            n_conf=results["part_a"]["n_conf"],
            consistent_distinct_stats=results["part_a"]["consistent_distinct_stats"],
            discovery=results["part_a"]["discovery"],
            gate_telemetry=results["part_a"]["gate_telemetry"],
            confirmatory_arms=compact_pa_arms,
        ),
        part_b=dict(
            n_disc_prompts=results["part_b"]["n_disc_prompts"],
            n_conf_prompts=results["part_b"]["n_conf_prompts"],
            discovery=results["part_b"]["discovery"],
            routing=results["part_b"]["routing"],
            policies=compact_pb_pols,
        ),
        statistics=stats_bundle,
    )
    freeze(root / "summary.json", summary)

    pre_sha = digest(root / "summary.json")
    (root / "report.md").write_text(_render_report_md(summary, pre_sha), encoding="utf8")

    files = (
        "plan.json",
        "raw/runtime.json",
        "raw/results.json",
        "part_a_results.csv",
        "part_b_results.csv",
        "summary.json",
        "report.md",
    )
    (root / "SHA256SUMS").write_text("".join(f"{digest(root / f)}  {f}\n" for f in files), encoding="ascii")
    sha = verify_sums(root)

    g_rel = results["part_a"]["gate_telemetry"]["ours_ridge_conf"]
    rt_pb = results["part_b"]["routing"]
    u_pol = results["part_b"]["policies"]["unified_router"]
    print(f"=== Stage 31H Report ({rt['gpu']}, {rt['elapsed_seconds']}s, sha={sha[:16]}) ===")
    print(
        f"  Part A Ours_ridge@B{results['locked']['b_dial1']}: TPR={100*g_rel['tpr_inconsistent']:.1f}% | "
        f"FP_distinct={100*g_rel['fp_consistent_distinct']:.1f}% (AUROC={g_rel['auroc_inc_vs_cons_distinct']:.3f}) | "
        f"FP_dup={100*g_rel['fp_consistent_dup']:.1f}% (AUROC={g_rel['auroc_inc_vs_cons_dup']:.3f})"
    )
    print(
        f"  Part B Router@B{rt_pb['b_router']}: 3-way macro={100*rt_pb['macro_3way_acc']:.1f}% | "
        f"Pooled E2E={100*u_pol['pooled_e2e_score']:.1f}% | 1-pass={u_pol['compute']['pct_one_pass']:.1f}%"
    )
    return summary


if __name__ == "__main__":
    analyze()
