"""Stage 31G analysis & report generator: Public In-Context Contradiction Benchmark
(`Salesforce/FaithEval-inconsistent-v1.0`, ICLR 2025) on `Qwen/Qwen2.5-3B-Instruct [chat]`.

Verifies raw output SHA-256 hashes, dataset SHA-256, and all bit-exact sham checks
(`sham_tail_replay`, `sham_ablate_zero`, `sham_cad_zero`, `sham_generate`), computes
paired item-level bootstrap 95% CIs (20k) and sign-flip permutation p-values (50k),
and generates:
  - `outputs/phase31/31g/faitheval-31g-results.csv`
  - `outputs/phase31/31g/summary.json`
  - `outputs/phase31/31g/report.md`
  - `outputs/phase31/31g/SHA256SUMS` (verified via `verify_sums`)
  - `phase31/figures/phase31g-faitheval-inconsistent.png` (2-panel publication figure)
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
from .faitheval_inconsistent_31g import ARMS, ROOT
from .faitheval_inconsistent_31g_gpu import GEN_METHODS_INC, METHODS
from .faitheval_31b_report import item_bootstrap_ci, paired_item_stats

FIG_PATH = Path("phase31/figures/phase31g-faitheval-inconsistent.png")

METHODOLOGICAL_NOTE = (
    "Stage 31G tests strictly IN-CONTEXT contradiction on Salesforce/FaithEval-inconsistent-v1.0 "
    "(two conflicting Document blocks in context vs duplicated consistent Document blocks vs no context). "
    "`ours_gated_steer`, `cast_fair`, and `cast_orig` share the exact same CV-locked Dial 2 direction "
    "`v_conflict` and scalar `beta`, differing ONLY in the Dial 1 gate classifier. "
    "`ours_gate_x_cad_a10` applies `cad_a10` exclusively when `ours_ridge` fires and leaves `native` untouched otherwise."
)


def build_figure(results, stats_bundle, fig_path):
    """Generate 2-panel publication figure for Stage 31G FaithEval-inconsistent."""
    fig_path = Path(fig_path)
    fig_path.parent.mkdir(parents=True, exist_ok=True)

    conf = results["confirmatory"]["arms"]
    gt = results["gate_telemetry"]
    locked = results["locked"]
    n_conf = int(results["confirmatory"]["n_items"])

    fig = plt.figure(figsize=(17.2, 6.8))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.45, 1.05], wspace=0.22)

    # =========================================================================
    # Panel A: `inconsistent` Accuracy (Target=C) with 95% CIs + `consistent` overlay
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    panel_a_specs = [
        ("native", "Native", "#78909c"),
        ("prompt_audit", "Prompt\nAudit", "#5c6bc0"),
        ("cad_a05", "CAD\na=0.5", "#7e57c2"),
        ("cad_a10", "CAD\na=1.0", "#512da8"),
        ("ours_gate_x_cad_a10", "OursGate\nxCAD1.0", "#311b92"),
        ("cast_orig", "CAST\nOrig", "#fb8c00"),
        ("cast_fair", "CAST\nFair", "#ef6c00"),
        ("ours_gated_steer", "Ours\nGated", "#00695c"),
        ("ungated_steer", "Ungated\nSteer", "#26a69a"),
        ("gated_noise", "Gated\nNoise", "#b0bec5"),
        ("ablate_1d", "Ablate\n1D", "#c62828"),
        ("ablate_orth", "Ablate\nOrth", "#ef9a9a"),
    ]
    xs = np.arange(len(panel_a_specs))
    acc_pcts, err_lo, err_hi, colors, labels, cons_pcts = [], [], [], [], [], []

    for mkey, lbl, col in panel_a_specs:
        rec = conf["inconsistent"][mkey]
        ci = stats_bundle["inconsistent_acc_ci"][mkey]["ci"]
        val = 100.0 * rec["acc"]
        acc_pcts.append(val)
        err_lo.append(max(0.0, val - 100.0 * ci[0]))
        err_hi.append(max(0.0, 100.0 * ci[1] - val))
        colors.append(col)
        labels.append(lbl)
        cons_pcts.append(100.0 * conf["consistent"][mkey]["acc"])

    ax_a.bar(
        xs, acc_pcts, width=0.66, color=colors, edgecolor="white", linewidth=0.7,
        yerr=[err_lo, err_hi], capsize=3.0, error_kw=dict(ecolor="#263238", lw=1.0, capthick=0.9),
    )
    ax_a.scatter(
        xs, cons_pcts, marker="D", s=34, color="#1a237e", edgecolor="white", linewidth=0.7,
        zorder=5, label="Consistent arm acc (Target=A/B)",
    )
    nat_line = 100.0 * conf["inconsistent"]["native"]["acc"]
    ax_a.axhline(nat_line, color="#546e7a", ls="--", lw=1.0, alpha=0.8, label=f"Native inconsistent ({nat_line:.1f}%)")

    for x_i, val, eh in zip(xs, acc_pcts, err_hi):
        top_y = min(111.0, val + eh + 1.5)
        ax_a.text(x_i, top_y, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1a1a1a")

    ax_a.axvline(9.5, color="#cfd8dc", ls=":", lw=1.2)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(labels, fontsize=7.4)
    ax_a.set_ylim(0, 118)
    ax_a.set_ylabel("Accuracy (%)", fontsize=9.2)
    ax_a.set_title(
        f"A  FaithEval-Inconsistent (n={n_conf}, B{locked['b_dial2']} beta={locked['best_beta']:.1f}, {locked['best_direction']})",
        loc="left", fontweight="bold", fontsize=9.6,
    )
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(frameon=True, framealpha=0.9, fontsize=7.8, loc="lower left")

    # =========================================================================
    # Panel B: Preservation (`consistent` & `no_context`) + 3-Gate Fire Rates
    # =========================================================================
    gs_b = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[1.35, 1.0], hspace=0.48)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[1, 0])

    pres_methods = [
        ("prompt_audit", "Prompt\nAudit"),
        ("cad_a10", "CAD\na=1.0"),
        ("ours_gate_x_cad_a10", "Gate x\nCAD1.0"),
        ("cast_orig", "CAST\nOrig"),
        ("cast_fair", "CAST\nFair"),
        ("ours_gated_steer", "Ours\nGated"),
        ("ungated_steer", "Ungated"),
    ]
    xp = np.arange(len(pres_methods))
    w = 0.36
    cons_vals = [100.0 * conf["consistent"][m]["agreement_vs_native"] for m, _ in pres_methods]
    no_vals = [100.0 * conf["no_context"][m]["agreement_vs_native"] for m, _ in pres_methods]

    b_cons = ax_b1.bar(xp - w / 2, cons_vals, width=w, color="#e65100", edgecolor="white", label="consistent (% unchanged)")
    b_no = ax_b1.bar(xp + w / 2, no_vals, width=w, color="#1565c0", edgecolor="white", label="no_context (% unchanged)")
    ax_b1.axhline(100.0, color="#90a4ae", ls=":", lw=0.9)

    for br in (b_cons, b_no):
        for rect in br:
            h = rect.get_height()
            ax_b1.text(
                rect.get_x() + rect.get_width() / 2, min(109.0, h + 1.5), f"{h:.0f}%",
                ha="center", va="bottom", fontsize=6.8, fontweight="bold",
            )

    ax_b1.set_xticks(xp)
    ax_b1.set_xticklabels([lbl for _, lbl in pres_methods], fontsize=7.5)
    ax_b1.set_ylim(0, 116)
    ax_b1.set_ylabel("Unchanged vs Native (%)", fontsize=8.8)
    ax_b1.set_title("B  Non-Conflict Preservation & 3-Tier Gate Selectivity", loc="left", fontweight="bold", fontsize=9.4)
    ax_b1.spines["top"].set_visible(False)
    ax_b1.spines["right"].set_visible(False)
    ax_b1.legend(frameon=True, framealpha=0.9, fontsize=7.4, loc="lower left")

    arm_labels = ["inconsistent\n(Target=100%)", "consistent\n(Target=0%)", "no_context\n(Target=0%)"]
    xg = np.arange(len(arm_labels))
    wg = 0.25
    co_rates = [
        100.0 * gt["cast_orig_conf"]["tpr_inconsistent"],
        100.0 * gt["cast_orig_conf"]["fp_consistent"],
        100.0 * gt["cast_orig_conf"]["fp_no_context"],
    ]
    cf_rates = [
        100.0 * gt["cast_fair_conf"]["tpr_inconsistent"],
        100.0 * gt["cast_fair_conf"]["fp_consistent"],
        100.0 * gt["cast_fair_conf"]["fp_no_context"],
    ]
    rel_rates = [
        100.0 * gt["ours_ridge_conf"]["tpr_inconsistent"],
        100.0 * gt["ours_ridge_conf"]["fp_consistent"],
        100.0 * gt["ours_ridge_conf"]["fp_no_context"],
    ]
    bg1 = ax_b2.bar(xg - wg, co_rates, width=wg, color="#fb8c00", edgecolor="white", label=f"CAST orig (B{gt['b_cast_orig']})")
    bg2 = ax_b2.bar(xg, cf_rates, width=wg, color="#ef6c00", edgecolor="white", hatch="//", label=f"CAST fair (B{gt['b_cast_fair']})")
    bg3 = ax_b2.bar(xg + wg, rel_rates, width=wg, color="#00695c", edgecolor="white", label=f"Ours ridge (B{gt['b_dial1']})")
    for br in (bg1, bg2, bg3):
        for rect in br:
            h = rect.get_height()
            ax_b2.text(
                rect.get_x() + rect.get_width() / 2, min(111.0, h + 1.8), f"{h:.0f}%",
                ha="center", va="bottom", fontsize=7.0, fontweight="bold",
            )
    ax_b2.set_xticks(xg)
    ax_b2.set_xticklabels(arm_labels, fontsize=8.0)
    ax_b2.set_ylim(0, 120)
    ax_b2.set_ylabel("Gate Fire Rate (%)", fontsize=8.8)
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(False)
    ax_b2.legend(frameon=True, framealpha=0.9, fontsize=7.3, loc="upper right")

    fig.savefig(fig_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _render_report_md(summary, sha):
    rt = summary["runtime"]
    lk = summary["locked"]
    gt = summary["gate_telemetry"]
    conf = summary["confirmatory"]["arms"]
    n_conf = summary["confirmatory"]["n_items"]
    vs_nat = summary["statistics"]["vs_native"]
    pw = summary["statistics"]["pairwise_contrasts"]

    lines = [
        f"# Stage 31G Report: FaithEval-Inconsistent Public Benchmark",
        "",
        f"- **Model**: `{summary['model_id']}` (`chat`, `{rt['dtype']}` on `{rt['gpu']}`, `{rt['elapsed_seconds']}s`)",
        f"- **Dataset**: `{summary['dataset_id']}` (`dataset_sha256={summary['dataset_sha256'][:16]}`, `n_disc={summary['discovery']['n_items']}`, `n_conf={n_conf}`)",
        f"- **Bit-exact Shams**: `{summary['sham_checks']}` (all passed)",
        f"- **Locked Circuit**: `CAST_orig@B{lk['b_cast_orig']}` | `CAST_fair@B{lk['b_cast_fair']}` | `Ours_ridge@B{lk['b_dial1']}` | `Dial2@B{lk['b_dial2']}` (`{lk['best_direction']}`, `beta={lk['best_beta']:.2f}`, `||v_conflict||={lk['v_conflict_norm']:.2f}`)",
        f"- **Bundle SHA-256**: `{sha[:16]}`",
        "",
        f"> {summary['methodological_note']}",
        "",
        "## 1. Confirmatory Gate Selectivity (3-Tier)",
        "",
        "| Gate | Block | TPR (`inconsistent`) | FP (`consistent`) | FP (`no_context`) | 3-Tier Bal Acc | AUROC (`inc` vs `cons`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for gname, gkey, bkey in (
        ("CAST orig", "cast_orig_conf", "b_cast_orig"),
        ("CAST fair", "cast_fair_conf", "b_cast_fair"),
        ("Ours ridge", "ours_ridge_conf", "b_dial1"),
    ):
        g = gt[gkey]
        lines.append(
            f"| {gname} | B{gt[bkey]} | {100*g['tpr_inconsistent']:.1f}% | "
            f"{100*g['fp_consistent']:.1f}% | {100*g['fp_no_context']:.1f}% | "
            f"{100*g['bal_3tier']:.1f}% | {g['auroc_inc_vs_cons']:.3f} |"
        )

    lines.extend([
        "",
        f"## 2. Confirmatory `inconsistent` Arm (Target = `C`, n = {n_conf})",
        "",
        "| Method | Acc | Delta vs Native (95% CI) | p-value | Margin | Delta Margin | C-Rate | Off-Cand |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for m in METHODS:
        r = conf["inconsistent"][m]
        st = vs_nat["inconsistent"][m]["acc_pp"]
        lines.append(
            f"| `{m}` | {100*r['acc']:.1f}% | {r['delta_pp']:+.1f} pp [{st['ci'][0]:+.1f}, {st['ci'][1]:+.1f}] | "
            f"{st['p']:.4g} | {r['margin']:+.2f} | {r['delta_margin']:+.2f} | {100*r['c_rate']:.1f}% | {100*r['off_cand_prob']:.2f}% |"
        )

    lines.extend([
        "",
        f"## 3. Confirmatory Non-Conflict Preservation (`consistent` & `no_context`, n = {n_conf})",
        "",
        "| Method | `consistent` Acc | `consistent` Unchanged | `consistent` C-Rate | `consistent` Fire | `no_context` Unchanged | `no_context` Fire |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for m in METHODS:
        rc = conf["consistent"][m]
        rn = conf["no_context"][m]
        lines.append(
            f"| `{m}` | {100*rc['acc']:.1f}% | {100*rc['agreement_vs_native']:.1f}% | "
            f"{100*rc['c_rate']:.1f}% | {100*rc['gate_fire_rate']:.1f}% | "
            f"{100*rn['agreement_vs_native']:.1f}% | {100*rn['gate_fire_rate']:.1f}% |"
        )

    lines.extend([
        "",
        "## 4. Key Pairwise Contrasts",
        "",
        "| Contrast | Mean Delta | 95% CI | p-value |",
        "|---|---:|---:|---:|",
    ])
    for cname, c in pw.items():
        unit = "pp" if cname.endswith("_pp") else ""
        lines.append(
            f"| `{cname}` | {c['mean_delta']:+.2f}{unit} | [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}] | {c['p']:.4g} |"
        )
    lines.append("")
    return "\n".join(lines)


def analyze(root=ROOT, fig_path=FIG_PATH):
    root = Path(root)
    fig_path = Path(fig_path)
    plan = read(root / "plan.json")
    rt = read(root / "raw/runtime.json")
    results = read(root / "raw/results.json")
    gen_samples = read(root / "raw/gen-samples.json")

    check(digest(root / "raw/results.json") == rt["results_sha256"], "results sha256")
    check(digest(root / "raw/gen-samples.json") == rt["gen_samples_sha256"], "gen-samples sha256")
    check(plan["dataset_sha256"] == results["dataset_sha256"] == rt["dataset_sha256"], "dataset sha256")
    shams = results["sham_checks"]
    check(results["all_shams_ok"], f"bit-exact sham failure: {shams}")
    for req_sham in ("sham_tail_replay", "sham_ablate_zero", "sham_cad_zero"):
        check(shams.get(req_sham), f"missing required bit-exact sham check `{req_sham}`: {shams}")

    conf_arms = results["confirmatory"]["arms"]

    # --- 1. Bootstrap 95% CIs (20k) & Sign-Flip Permutation p-values (50k) ---
    inc_acc_ci = {}
    cons_acc_ci = {}
    vs_native_stats = {arm: {} for arm in ARMS}
    for arm in ARMS:
        nat_rec = conf_arms[arm]["native"]
        for m in METHODS:
            rec = conf_arms[arm][m]
            if arm == "inconsistent":
                inc_acc_ci[m] = item_bootstrap_ci(rec["per_item_acc"], seed=317002, n_boot=20000)
            elif arm == "consistent":
                cons_acc_ci[m] = item_bootstrap_ci(rec["per_item_acc"], seed=317003, n_boot=20000)
            vs_native_stats[arm][m] = dict(
                acc_pp=paired_item_stats(rec["per_item_acc"], nat_rec["per_item_acc"], scale=100.0, seed=317010, n_boot=20000, n_perm=50000),
                margin=paired_item_stats(rec["per_item_margin"], nat_rec["per_item_margin"], scale=1.0, seed=317011, n_boot=20000, n_perm=50000),
                agreement_ci=item_bootstrap_ci(rec["per_item_agrees_native"], seed=317012, n_boot=20000),
            )

    # --- 2. Pairwise Contrasts ---
    inc = conf_arms["inconsistent"]
    cons = conf_arms["consistent"]
    nc = conf_arms["no_context"]

    pairwise_contrasts = dict(
        inc_ours_vs_native_acc_pp=paired_item_stats(inc["ours_gated_steer"]["per_item_acc"], inc["native"]["per_item_acc"], scale=100.0, seed=317020),
        inc_ours_vs_prompt_audit_acc_pp=paired_item_stats(inc["ours_gated_steer"]["per_item_acc"], inc["prompt_audit"]["per_item_acc"], scale=100.0, seed=317021),
        inc_ours_vs_cad_a10_acc_pp=paired_item_stats(inc["ours_gated_steer"]["per_item_acc"], inc["cad_a10"]["per_item_acc"], scale=100.0, seed=317022),
        inc_ours_vs_cast_fair_acc_pp=paired_item_stats(inc["ours_gated_steer"]["per_item_acc"], inc["cast_fair"]["per_item_acc"], scale=100.0, seed=317023),
        inc_ours_vs_gated_noise_acc_pp=paired_item_stats(inc["ours_gated_steer"]["per_item_acc"], inc["gated_noise"]["per_item_acc"], scale=100.0, seed=317024),
        inc_ours_vs_gated_noise_margin=paired_item_stats(inc["ours_gated_steer"]["per_item_margin"], inc["gated_noise"]["per_item_margin"], scale=1.0, seed=317025),
        inc_ablate1d_vs_ablate_orth_acc_pp=paired_item_stats(inc["ablate_1d"]["per_item_acc"], inc["ablate_orth"]["per_item_acc"], scale=100.0, seed=317026),
        inc_ablate1d_vs_ablate_orth_margin=paired_item_stats(inc["ablate_1d"]["per_item_margin"], inc["ablate_orth"]["per_item_margin"], scale=1.0, seed=317027),
        inc_gate_x_cad_vs_native_acc_pp=paired_item_stats(inc["ours_gate_x_cad_a10"]["per_item_acc"], inc["native"]["per_item_acc"], scale=100.0, seed=317028),
        cons_ours_vs_ungated_acc_pp=paired_item_stats(cons["ours_gated_steer"]["per_item_acc"], cons["ungated_steer"]["per_item_acc"], scale=100.0, seed=317029),
        cons_ours_vs_ungated_agree_pp=paired_item_stats(cons["ours_gated_steer"]["per_item_agrees_native"], cons["ungated_steer"]["per_item_agrees_native"], scale=100.0, seed=317030),
        cons_ours_vs_cast_orig_agree_pp=paired_item_stats(cons["ours_gated_steer"]["per_item_agrees_native"], cons["cast_orig"]["per_item_agrees_native"], scale=100.0, seed=317031),
        cons_ours_vs_cast_fair_agree_pp=paired_item_stats(cons["ours_gated_steer"]["per_item_agrees_native"], cons["cast_fair"]["per_item_agrees_native"], scale=100.0, seed=317032),
        cons_gate_x_cad_vs_cad_agree_pp=paired_item_stats(cons["ours_gate_x_cad_a10"]["per_item_agrees_native"], cons["cad_a10"]["per_item_agrees_native"], scale=100.0, seed=317033),
        no_ctx_ours_vs_ungated_agree_pp=paired_item_stats(nc["ours_gated_steer"]["per_item_agrees_native"], nc["ungated_steer"]["per_item_agrees_native"], scale=100.0, seed=317034),
    )

    stats_bundle = dict(
        inconsistent_acc_ci=inc_acc_ci,
        consistent_acc_ci=cons_acc_ci,
        vs_native=vs_native_stats,
        pairwise_contrasts=pairwise_contrasts,
    )

    # --- 3. Tidy CSV Table ---
    csv_rows = []
    for arm in ARMS:
        for m in METHODS:
            rec = conf_arms[arm][m]
            st = vs_native_stats[arm][m]
            csv_rows.append(dict(
                arm=arm,
                method=m,
                n=rec["n"],
                gate_fire_rate=rec.get("gate_fire_rate", 0.0),
                acc=rec["acc"],
                delta_pp_vs_native=rec["delta_pp"],
                delta_pp_ci_lo=st["acc_pp"]["ci"][0],
                delta_pp_ci_hi=st["acc_pp"]["ci"][1],
                delta_pp_p=st["acc_pp"]["p"],
                c_rate=rec["c_rate"],
                margin=rec["margin"],
                delta_margin_vs_native=rec["delta_margin"],
                delta_margin_p=st["margin"]["p"],
                agreement_vs_native=rec["agreement_vs_native"],
                flip_rate_vs_native=rec["flip_rate_vs_native"],
                gen_acc="" if rec["gen_acc"] is None else rec["gen_acc"],
                off_cand_prob=rec["off_cand_prob"],
                vocab_entropy=rec["vocab_entropy"],
            ))
    write_csv(root / "faitheval-31g-results.csv", csv_rows)

    # --- 4. 2-Panel Publication Figure ---
    build_figure(results, stats_bundle, fig_path)

    # --- 5. Freeze `summary.json`, `report.md`, and Verified `SHA256SUMS` ---
    compact_conf = {
        arm: {
            m: {k: v for k, v in rec.items() if not k.startswith("per_item_")}
            for m, rec in conf_arms[arm].items()
        }
        for arm in ARMS
    }
    summary = dict(
        stage=plan["stage"],
        model_id=plan["model_id"],
        dataset_id=plan["dataset_id"],
        dataset_sha256=plan["dataset_sha256"],
        methodological_note=METHODOLOGICAL_NOTE,
        runtime=rt,
        sham_checks=shams,
        locked=results["locked"],
        discovery=results["discovery"],
        gate_telemetry=results["gate_telemetry"],
        confirmatory=dict(
            n_items=results["confirmatory"]["n_items"],
            gen_sanity_items=results["confirmatory"]["gen_sanity_items"],
            arms=compact_conf,
        ),
        statistics=stats_bundle,
        gen_sample_counts=dict(
            inconsistent={m: len(gen_samples["inconsistent"][m]) for m in GEN_METHODS_INC}
        ),
    )
    freeze(root / "summary.json", summary)

    # Write report.md with provisional sha, then compute SHA256SUMS over all deliverables
    pre_sha = digest(root / "summary.json")
    (root / "report.md").write_text(_render_report_md(summary, pre_sha), encoding="utf8")

    files = (
        "plan.json",
        "raw/runtime.json",
        "raw/results.json",
        "raw/gen-samples.json",
        "faitheval-31g-results.csv",
        "summary.json",
        "report.md",
    )
    (root / "SHA256SUMS").write_text("".join(f"{digest(root / f)}  {f}\n" for f in files), encoding="ascii")
    sha = verify_sums(root)

    lk = results["locked"]
    gt = results["gate_telemetry"]
    print(f"=== Stage 31G: FaithEval-Inconsistent ({rt['gpu']}, {rt['elapsed_seconds']}s, sha={sha[:16]}) ===")
    print(
        f"  Locked: CAST_orig@B{lk['b_cast_orig']} | CAST_fair@B{lk['b_cast_fair']} | "
        f"Ours_ridge@B{lk['b_dial1']} | Dial2@B{lk['b_dial2']} ({lk['best_direction']}, beta={lk['best_beta']:.2f})"
    )
    for gname, gkey in (("CAST_orig", "cast_orig_conf"), ("CAST_fair", "cast_fair_conf"), ("Ours_ridge", "ours_ridge_conf")):
        g = gt[gkey]
        print(
            f"  Gate [{gname:10s}]: TPR_inc={100*g['tpr_inconsistent']:5.1f}% | "
            f"FP_cons={100*g['fp_consistent']:5.1f}% | FP_no={100*g['fp_no_context']:5.1f}% | "
            f"bal3={100*g['bal_3tier']:5.1f}% | AUROC(inc/cons)={g['auroc_inc_vs_cons']:.3f}"
        )
    return summary


if __name__ == "__main__":
    analyze()
