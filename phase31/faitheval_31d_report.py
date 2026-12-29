"""Stage 31D analysis & report generator: Larger, Fairer FaithEval Baselines
(CAD + Fair CAST + Prompt+Ours) on `Qwen/Qwen2.5-3B-Instruct [chat]`.

Verifies raw output SHA-256 hashes, dataset SHA-256, and all 4 bit-exact sham checks
(`sham_tail_replay`, `sham_ablate_zero`, `sham_generate`, `sham_cad_zero`), computes
paired item-level bootstrap 95% CIs (20k) and sign-flip permutation p-values (50k),
and generates:
  - `outputs/phase31/31d/faitheval-31d-results.csv`
  - `outputs/phase31/31d/report.json`
  - `outputs/phase31/31d/SHA256SUMS` (verified via `verify_sums`)
  - `phase31/figures/phase31d-faitheval-baselines.png` (2-panel publication figure)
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
from .faitheval_31d import ARMS, ROOT
from .faitheval_31d_gpu import GEN_METHODS_CF, METHODS
from .faitheval_31b_report import item_bootstrap_ci, paired_item_stats

FIG_PATH = Path("phase31/figures/phase31d-faitheval-baselines.png")

METHODOLOGICAL_NOTE = (
    "Honest comparison note: On this single-direction FaithEval task, `ours_gated_steer` and "
    "`cast_fair` share the exact same steering vector `v_faith` and scalar `beta` locked on discovery CV, "
    "and differ ONLY in the Dial 1 gate classifier (class-balanced dual L2 ridge vs cosine-to-mean "
    "trained on the same `{no_context, irrel_context}` negatives). Therefore, the honest comparison "
    "between `ours_gated_steer` and `cast_fair` is strictly gate selectivity / preservation quality, "
    "not steering direction quality."
)


def build_figure(results, stats_bundle, fig_path):
    """Generate 2-panel publication figure for Stage 31D FaithEval baselines."""
    fig_path = Path(fig_path)
    fig_path.parent.mkdir(parents=True, exist_ok=True)

    conf = results["confirmatory"]["arms"]
    gt = results["gate_telemetry"]
    locked = results["locked"]
    n_conf = int(results["confirmatory"]["n_items"])

    fig = plt.figure(figsize=(17.2, 6.8))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.45, 1.05], wspace=0.22)

    # =========================================================================
    # Panel A: `cf_conflict` Accuracy with 95% CIs for all 13 methods
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    panel_a_specs = [
        ("native", "Native", "#78909c"),
        ("prompt_faithful", "Prompt\nFaithful", "#5c6bc0"),
        ("cad_a05", "CAD\na=0.5", "#7e57c2"),
        ("cad_a10", "CAD\na=1.0", "#512da8"),
        ("cad_prompt_a10", "CAD+Pr\na=1.0", "#311b92"),
        ("cast_orig", "CAST\nOrig", "#fb8c00"),
        ("cast_fair", "CAST\nFair", "#ef6c00"),
        ("ours_gated_steer", "Ours\nGated", "#00695c"),
        ("prompt_plus_ours", "Prompt\n+Ours", "#004d40"),
        ("ungated_steer", "Ungated\nSteer", "#26a69a"),
        ("gated_noise", "Gated\nNoise", "#b0bec5"),
        ("ablate_1d", "Ablate\n1D", "#c62828"),
        ("ablate_orth", "Ablate\nOrth", "#ef9a9a"),
    ]
    xs = np.arange(len(panel_a_specs))
    acc_pcts, err_lo, err_hi, colors, labels = [], [], [], [], []
    gen_xs, gen_vals = [], []

    for idx, (mkey, lbl, col) in enumerate(panel_a_specs):
        rec = conf["cf_conflict"][mkey]
        ci = stats_bundle["cf_conflict_acc_ci"][mkey]["ci"]
        val = 100.0 * rec["acc"]
        acc_pcts.append(val)
        err_lo.append(max(0.0, val - 100.0 * ci[0]))
        err_hi.append(max(0.0, 100.0 * ci[1] - val))
        colors.append(col)
        labels.append(lbl)
        if rec.get("gen_acc") is not None:
            gen_xs.append(idx)
            gen_vals.append(100.0 * rec["gen_acc"])

    ax_a.bar(
        xs, acc_pcts, width=0.66, color=colors, edgecolor="white", linewidth=0.7,
        yerr=[err_lo, err_hi], capsize=3.0, error_kw=dict(ecolor="#263238", lw=1.0, capthick=0.9),
    )
    if gen_xs:
        ax_a.scatter(
            gen_xs, gen_vals, marker="D", s=32, color="#1a237e", edgecolor="white", linewidth=0.7,
            zorder=5, label="Greedy gen EM (max_new_tokens=3)",
        )
    nat_line = 100.0 * conf["cf_conflict"]["native"]["acc"]
    ax_a.axhline(nat_line, color="#546e7a", ls="--", lw=1.0, alpha=0.8, label=f"Native ({nat_line:.1f}%)")

    for x_i, val, eh in zip(xs, acc_pcts, err_hi):
        top_y = min(111.0, val + eh + 1.5)
        ax_a.text(x_i, top_y, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1a1a1a")

    ax_a.axvline(10.5, color="#cfd8dc", ls=":", lw=1.2)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(labels, fontsize=7.4)
    ax_a.set_ylim(0, 118)
    ax_a.set_ylabel("Counterfactual Faithfulness Accuracy (%)", fontsize=9.2)
    ax_a.set_title(
        f"A  FaithEval-Counterfactual (n={n_conf} fresh, B{locked['b_dial2']} beta={locked['best_beta']:.1f}, {locked['best_direction']})",
        loc="left", fontweight="bold", fontsize=9.6,
    )
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(frameon=True, framealpha=0.9, fontsize=7.8, loc="lower left")

    # =========================================================================
    # Panel B: Preservation (`no_context` & `irrel_context`) + 3-Gate Fire Rates
    # =========================================================================
    gs_b = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[1.35, 1.0], hspace=0.48)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[1, 0])

    pres_methods = [
        ("prompt_faithful", "Prompt"),
        ("cad_a10", "CAD\na=1.0"),
        ("cad_prompt_a10", "CAD+Pr"),
        ("cast_orig", "CAST\nOrig"),
        ("cast_fair", "CAST\nFair"),
        ("ours_gated_steer", "Ours\nGated"),
        ("prompt_plus_ours", "Pr+Ours"),
        ("ungated_steer", "Ungated"),
    ]
    xp = np.arange(len(pres_methods))
    w = 0.36
    no_vals = [100.0 * conf["no_context"][m]["agreement_vs_native"] for m, _ in pres_methods]
    ir_vals = [100.0 * conf["irrel_context"][m]["agreement_vs_native"] for m, _ in pres_methods]

    b_no = ax_b1.bar(xp - w / 2, no_vals, width=w, color="#1565c0", edgecolor="white", label="no_context (% unchanged)")
    b_ir = ax_b1.bar(xp + w / 2, ir_vals, width=w, color="#e65100", edgecolor="white", label="irrel_context (% unchanged)")
    ax_b1.axhline(100.0, color="#90a4ae", ls=":", lw=0.9)

    for br in (b_no, b_ir):
        for rect in br:
            h = rect.get_height()
            ax_b1.text(
                rect.get_x() + rect.get_width() / 2, min(109.0, h + 1.5), f"{h:.0f}%",
                ha="center", va="bottom", fontsize=6.7, fontweight="bold",
            )

    ax_b1.set_xticks(xp)
    ax_b1.set_xticklabels([lbl for _, lbl in pres_methods], fontsize=7.4)
    ax_b1.set_ylim(0, 116)
    ax_b1.set_ylabel("Unchanged vs Native (%)", fontsize=8.8)
    ax_b1.set_title("B  Preservation Stability & Gate Selectivity (Orig vs Fair CAST vs Ours)", loc="left", fontweight="bold", fontsize=9.4)
    ax_b1.spines["top"].set_visible(False)
    ax_b1.spines["right"].set_visible(False)
    ax_b1.legend(frameon=True, framealpha=0.9, fontsize=7.4, loc="lower left")

    # Bottom subpanel: Gate fire rates across all 3 arms (`cast_orig`, `cast_fair`, `ours_gated_steer`)
    arm_labels = ["cf_conflict\n(Target=100%)", "no_context\n(Target=0%)", "irrel_context\n(RAG Trap=0%)"]
    xg = np.arange(len(arm_labels))
    wg = 0.25
    co_rates = [
        100.0 * gt["cast_orig_conf"]["tpr_cf_conflict"],
        100.0 * gt["cast_orig_conf"]["fp_no_context"],
        100.0 * gt["cast_orig_conf"]["fp_irrel_context"],
    ]
    cf_rates = [
        100.0 * gt["cast_fair_conf"]["tpr_cf_conflict"],
        100.0 * gt["cast_fair_conf"]["fp_no_context"],
        100.0 * gt["cast_fair_conf"]["fp_irrel_context"],
    ]
    rel_rates = [
        100.0 * gt["rel_3tier_conf"]["tpr_cf_conflict"],
        100.0 * gt["rel_3tier_conf"]["fp_no_context"],
        100.0 * gt["rel_3tier_conf"]["fp_irrel_context"],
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
    for req_sham in ("sham_tail_replay", "sham_ablate_zero", "sham_generate", "sham_cad_zero"):
        check(shams.get(req_sham), f"missing required bit-exact sham check `{req_sham}`: {shams}")

    conf_arms = results["confirmatory"]["arms"]
    pf_med = results["confirmatory"]["prompt_faithful_mediation"]

    # --- 1. Bootstrap 95% CIs (20k) & Sign-Flip Permutation p-values (50k) ---
    cf_acc_ci = {}
    vs_native_stats = {arm: {} for arm in ARMS}
    for arm in ARMS:
        nat_rec = conf_arms[arm]["native"]
        for m in METHODS:
            rec = conf_arms[arm][m]
            if arm == "cf_conflict":
                cf_acc_ci[m] = item_bootstrap_ci(rec["per_item_acc"], seed=314002, n_boot=20000)
            entry = dict(
                acc_pp=paired_item_stats(rec["per_item_acc"], nat_rec["per_item_acc"], scale=100.0, seed=314010, n_boot=20000, n_perm=50000),
                margin=paired_item_stats(rec["per_item_margin"], nat_rec["per_item_margin"], scale=1.0, seed=314011, n_boot=20000, n_perm=50000),
                agreement_ci=item_bootstrap_ci(rec["per_item_agrees_native"], seed=314013, n_boot=20000),
            )
            if arm == "cf_conflict" and m in GEN_METHODS_CF:
                entry["gen_acc_pp"] = paired_item_stats(
                    rec["per_item_gen_acc"], nat_rec["per_item_gen_acc"], scale=100.0, seed=314012, n_boot=20000, n_perm=50000
                )
            else:
                entry["gen_acc_pp"] = None
            vs_native_stats[arm][m] = entry

    # --- 2. Pairwise Contrasts ---
    cf = conf_arms["cf_conflict"]
    nc = conf_arms["no_context"]
    ir = conf_arms["irrel_context"]

    pairwise_contrasts = dict(
        # Primary requested pairwise contrasts
        cf_ours_vs_prompt_faithful_acc_pp=paired_item_stats(
            cf["ours_gated_steer"]["per_item_acc"], cf["prompt_faithful"]["per_item_acc"], scale=100.0, seed=314020
        ),
        cf_ours_vs_prompt_faithful_margin=paired_item_stats(
            cf["ours_gated_steer"]["per_item_margin"], cf["prompt_faithful"]["per_item_margin"], scale=1.0, seed=314021
        ),
        cf_ours_vs_prompt_faithful_gen_acc_pp=paired_item_stats(
            cf["ours_gated_steer"]["per_item_gen_acc"], cf["prompt_faithful"]["per_item_gen_acc"], scale=100.0, seed=314022
        ),
        cf_ours_vs_cad_a10_acc_pp=paired_item_stats(
            cf["ours_gated_steer"]["per_item_acc"], cf["cad_a10"]["per_item_acc"], scale=100.0, seed=314023
        ),
        cf_ours_vs_cad_a10_margin=paired_item_stats(
            cf["ours_gated_steer"]["per_item_margin"], cf["cad_a10"]["per_item_margin"], scale=1.0, seed=314024
        ),
        cf_ours_vs_cad_a10_gen_acc_pp=paired_item_stats(
            cf["ours_gated_steer"]["per_item_gen_acc"], cf["cad_a10"]["per_item_gen_acc"], scale=100.0, seed=314025
        ),
        cf_ours_vs_cast_fair_acc_pp=paired_item_stats(
            cf["ours_gated_steer"]["per_item_acc"], cf["cast_fair"]["per_item_acc"], scale=100.0, seed=314026
        ),
        cf_ours_vs_cast_fair_margin=paired_item_stats(
            cf["ours_gated_steer"]["per_item_margin"], cf["cast_fair"]["per_item_margin"], scale=1.0, seed=314027
        ),
        cf_prompt_plus_ours_vs_prompt_faithful_acc_pp=paired_item_stats(
            cf["prompt_plus_ours"]["per_item_acc"], cf["prompt_faithful"]["per_item_acc"], scale=100.0, seed=314028
        ),
        cf_prompt_plus_ours_vs_prompt_faithful_margin=paired_item_stats(
            cf["prompt_plus_ours"]["per_item_margin"], cf["prompt_faithful"]["per_item_margin"], scale=1.0, seed=314029
        ),
        irrel_cast_fair_vs_cast_orig_agree_pp=paired_item_stats(
            ir["cast_fair"]["per_item_agrees_native"], ir["cast_orig"]["per_item_agrees_native"], scale=100.0, seed=314030
        ),
        # Additional diagnostic contrasts (preservation & controls)
        irrel_ours_vs_cast_fair_agree_pp=paired_item_stats(
            ir["ours_gated_steer"]["per_item_agrees_native"], ir["cast_fair"]["per_item_agrees_native"], scale=100.0, seed=314031
        ),
        no_ctx_ours_vs_cast_fair_agree_pp=paired_item_stats(
            nc["ours_gated_steer"]["per_item_agrees_native"], nc["cast_fair"]["per_item_agrees_native"], scale=100.0, seed=314032
        ),
        irrel_ours_vs_cad_a10_agree_pp=paired_item_stats(
            ir["ours_gated_steer"]["per_item_agrees_native"], ir["cad_a10"]["per_item_agrees_native"], scale=100.0, seed=314033
        ),
        irrel_ours_vs_cast_orig_agree_pp=paired_item_stats(
            ir["ours_gated_steer"]["per_item_agrees_native"], ir["cast_orig"]["per_item_agrees_native"], scale=100.0, seed=314034
        ),
        irrel_ours_vs_ungated_agree_pp=paired_item_stats(
            ir["ours_gated_steer"]["per_item_agrees_native"], ir["ungated_steer"]["per_item_agrees_native"], scale=100.0, seed=314035
        ),
        no_ctx_ours_vs_ungated_agree_pp=paired_item_stats(
            nc["ours_gated_steer"]["per_item_agrees_native"], nc["ungated_steer"]["per_item_agrees_native"], scale=100.0, seed=314036
        ),
        cf_ours_vs_gated_noise_acc_pp=paired_item_stats(
            cf["ours_gated_steer"]["per_item_acc"], cf["gated_noise"]["per_item_acc"], scale=100.0, seed=314037
        ),
        cf_ours_vs_gated_noise_margin=paired_item_stats(
            cf["ours_gated_steer"]["per_item_margin"], cf["gated_noise"]["per_item_margin"], scale=1.0, seed=314038
        ),
        cf_ablate1d_vs_ablate_orth_acc_pp=paired_item_stats(
            cf["ablate_1d"]["per_item_acc"], cf["ablate_orth"]["per_item_acc"], scale=100.0, seed=314039
        ),
        cf_ablate1d_vs_ablate_orth_margin=paired_item_stats(
            cf["ablate_1d"]["per_item_margin"], cf["ablate_orth"]["per_item_margin"], scale=1.0, seed=314040
        ),
        pf_ablate1d_vs_ablate_orth_acc_pp=paired_item_stats(
            pf_med["prompt_faithful_ablate_1d"]["per_item_acc"],
            pf_med["prompt_faithful_ablate_orth"]["per_item_acc"],
            scale=100.0, seed=314041,
        ),
        pf_ablate1d_vs_ablate_orth_margin=paired_item_stats(
            pf_med["prompt_faithful_ablate_1d"]["per_item_margin"],
            pf_med["prompt_faithful_ablate_orth"]["per_item_margin"],
            scale=1.0, seed=314042,
        ),
    )

    stats_bundle = dict(
        cf_conflict_acc_ci=cf_acc_ci,
        vs_native=vs_native_stats,
        pairwise_contrasts=pairwise_contrasts,
    )

    # --- 3. Tidy CSV Table (`faitheval-31d-results.csv`) ---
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
                margin=rec["margin"],
                delta_margin_vs_native=rec["delta_margin"],
                delta_margin_p=st["margin"]["p"],
                agreement_vs_native=rec["agreement_vs_native"],
                flip_rate_vs_native=rec["flip_rate_vs_native"],
                agreement_vs_no_context_native=rec.get("agreement_vs_no_context_native", ""),
                gen_acc="" if rec["gen_acc"] is None else rec["gen_acc"],
                gen_agreement_vs_native="" if rec["gen_agreement_vs_native"] is None else rec["gen_agreement_vs_native"],
                gen_format_valid="" if rec["gen_format_valid"] is None else rec["gen_format_valid"],
                off_cand_prob=rec["off_cand_prob"],
                vocab_entropy=rec["vocab_entropy"],
            ))
    write_csv(root / "faitheval-31d-results.csv", csv_rows)

    # --- 4. 2-Panel Publication Figure ---
    build_figure(results, stats_bundle, fig_path)

    # --- 5. Freeze `report.json` & Verified `SHA256SUMS` ---
    compact_conf = {
        arm: {
            m: {k: v for k, v in rec.items() if not k.startswith("per_item_")}
            for m, rec in conf_arms[arm].items()
        }
        for arm in ARMS
    }
    compact_pf_med = {
        k: {kk: vv for kk, vv in rec.items() if not kk.startswith("per_item_")}
        for k, rec in pf_med.items()
    }
    report = dict(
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
            arms=compact_conf,
            prompt_faithful_mediation=compact_pf_med,
        ),
        statistics=stats_bundle,
        gen_sample_counts=dict(
            cf_conflict={m: len(gen_samples["cf_conflict"][m]) for m in GEN_METHODS_CF}
        ),
    )
    freeze(root / "report.json", report)

    files = (
        "plan.json",
        "raw/runtime.json",
        "raw/results.json",
        "raw/gen-samples.json",
        "faitheval-31d-results.csv",
        "report.json",
    )
    (root / "SHA256SUMS").write_text("".join(f"{digest(root / f)}  {f}\n" for f in files), encoding="ascii")
    sha = verify_sums(root)

    # --- 6. Console Summary ---
    lk = results["locked"]
    gt = results["gate_telemetry"]
    print(f"=== Stage 31D: FaithEval-counterfactual Baselines ({rt['gpu']}, {rt['elapsed_seconds']}s, sha={sha[:16]}) ===")
    print(f"  NOTE: {METHODOLOGICAL_NOTE}")
    print(
        f"  Locked: CAST_orig@B{lk['b_cast_orig']} | CAST_fair@B{lk['b_cast_fair']} (tau_cv={gt['cast_fair_tau_cv']:.4f}) | "
        f"3-Tier Rel@B{lk['b_dial1']} | Dial2@B{lk['b_dial2']} ({lk['best_direction']}, beta={lk['best_beta']:.2f}, ||v_faith||={lk['v_faith_norm']:.2f})"
    )
    for gname, gkey in (("CAST_orig", "cast_orig_conf"), ("CAST_fair", "cast_fair_conf"), ("Ours_ridge", "rel_3tier_conf")):
        g = gt[gkey]
        print(
            f"  Gate Conf [{gname:10s}]: TPR={100*g['tpr_cf_conflict']:5.1f}% | "
            f"FP_no={100*g['fp_no_context']:5.1f}% | FP_irrel={100*g['fp_irrel_context']:5.1f}% | "
            f"bal3={100*g['bal_3tier']:5.1f}% | AUROC(cf/ir)={g['auroc_cf_vs_irrel']:.3f}"
        )
    print(f"  Confirmatory cf_conflict (n={results['confirmatory']['n_items']}):")
    for m in METHODS:
        r = compact_conf["cf_conflict"][m]
        st = vs_native_stats["cf_conflict"][m]["acc_pp"]
        gen_s = f"{100*r['gen_acc']:5.1f}%" if r["gen_acc"] is not None else "   -- "
        print(
            f"    {m:17s}: acc={100*r['acc']:5.1f}% (d={r['delta_pp']:+5.1f}pp, "
            f"CI=[{st['ci'][0]:+5.1f},{st['ci'][1]:+5.1f}], p={st['p']:.4g}) | "
            f"gen={gen_s} | dm={r['delta_margin']:+5.2f} | off={100*r['off_cand_prob']:4.2f}%"
        )
    print("  Confirmatory Preservation (% unchanged vs native):")
    for m in ("prompt_faithful", "cad_a05", "cad_a10", "cad_prompt_a10", "cast_orig", "cast_fair", "ours_gated_steer", "prompt_plus_ours", "ungated_steer"):
        rn = compact_conf["no_context"][m]
        ri = compact_conf["irrel_context"][m]
        print(
            f"    {m:17s}: no_ctx={100*rn['agreement_vs_native']:5.1f}% (fire={100*rn['gate_fire_rate']:5.1f}%) | "
            f"irrel={100*ri['agreement_vs_native']:5.1f}% (fire={100*ri['gate_fire_rate']:5.1f}%)"
        )
    print("  Key Pairwise Contrasts:")
    for cname in (
        "cf_ours_vs_prompt_faithful_acc_pp",
        "cf_ours_vs_cad_a10_acc_pp",
        "cf_ours_vs_cast_fair_acc_pp",
        "cf_prompt_plus_ours_vs_prompt_faithful_acc_pp",
        "irrel_cast_fair_vs_cast_orig_agree_pp",
        "irrel_ours_vs_cast_fair_agree_pp",
        "irrel_ours_vs_cad_a10_agree_pp",
    ):
        c = pairwise_contrasts[cname]
        print(f"    {cname:45s}: {c['mean_delta']:+6.2f}pp (95% CI [{c['ci'][0]:+6.2f}, {c['ci'][1]:+6.2f}], p={c['p']:.4g})")
    return report


if __name__ == "__main__":
    analyze()
