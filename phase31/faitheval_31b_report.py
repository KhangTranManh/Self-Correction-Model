"""Stage 31B analysis & report generator: Public Context-Conflict Benchmark
(`Salesforce/FaithEval-counterfactual-v1.0`, ICLR 2025) on `Qwen/Qwen2.5-3B-Instruct [chat]`.

Verifies raw output SHA-256 hashes, dataset SHA-256, and all 3 bit-exact sham checks
(`sham_tail_replay`, `sham_ablate_zero`, `sham_generate`), computes paired item-level
bootstrap 95% CIs and sign-flip permutation p-values, and generates:
  - `outputs/phase31/31b/faitheval-results.csv`
  - `outputs/phase31/31b/report.json`
  - `outputs/phase31/31b/SHA256SUMS` (verified via `verify_sums`)
  - `phase31/figures/phase31b-faitheval.png` (crisp 2-panel publication figure)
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
from .faitheval_31b import ARMS, ROOT
from .faitheval_31b_gpu import METHODS

FIG_PATH = Path("phase31/figures/phase31b-faitheval.png")


def item_bootstrap_ci(vals, seed=312002, n_boot=20000):
    """Nonparametric bootstrap 95% CI for item-level mean."""
    x = np.asarray(vals, dtype=np.float64)
    n = len(x)
    check(n > 0 and np.isfinite(x).all(), "finite item values")
    rng = np.random.default_rng(int(seed))
    boot = rng.integers(0, n, (n_boot, n))
    means = x[boot].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975]).tolist()
    return dict(mean=float(x.mean()), ci=[float(lo), float(hi)], n=int(n))


def paired_item_stats(cur_vec, ref_vec, scale=1.0, seed=312002, n_boot=20000, n_perm=50000):
    """Paired bootstrap 95% CI & exact/Monte-Carlo two-sided sign-flip permutation p-value across N items."""
    cur = np.asarray(cur_vec, dtype=np.float64)
    ref = np.asarray(ref_vec, dtype=np.float64)
    check(cur.shape == ref.shape and cur.ndim == 1 and len(cur) > 0, "matched 1D vectors")
    diff = cur - ref
    check(np.isfinite(diff).all(), "finite paired diffs")
    n = len(diff)
    rng = np.random.default_rng(int(seed))

    boot = rng.integers(0, n, (n_boot, n))
    ci = np.quantile(diff[boot].mean(axis=1), [0.025, 0.975]).tolist()

    obs_abs = abs(float(diff.mean()))
    if obs_abs <= 1e-15:
        p_val = 1.0
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
        p_val = float((np.abs((signs * diff).mean(axis=1)) >= obs_abs - 1e-14).mean())

    is_bin = set(np.unique(cur)).issubset({0.0, 1.0}) and set(np.unique(ref)).issubset({0.0, 1.0})
    return dict(
        mean_delta=float(scale * diff.mean()),
        ci=[float(scale * ci[0]), float(scale * ci[1])],
        p=float(p_val),
        n=int(n),
        helped=int(((ref == 0) & (cur == 1)).sum()) if is_bin else None,
        harmed=int(((ref == 1) & (cur == 0)).sum()) if is_bin else None,
    )


def build_figure(results, stats_bundle, fig_path):
    """Generate crisp 2-panel publication figure for Stage 31B FaithEval-counterfactual."""
    fig_path = Path(fig_path)
    fig_path.parent.mkdir(parents=True, exist_ok=True)

    conf = results["confirmatory"]["arms"]
    gt = results["gate_telemetry"]
    locked = results["locked"]
    n_conf = int(results["confirmatory"]["n_items"])

    fig = plt.figure(figsize=(15.4, 6.2))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.25, 1.05], wspace=0.26)

    # =========================================================================
    # Panel A: FaithEval-Counterfactual (`cf_conflict`) Faithfulness & 1D Ablation
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    panel_a_specs = [
        ("native", "Native", "#78909c"),
        ("prompt_faithful", "Prompt\nFaithful", "#5c6bc0"),
        ("cast_fixed", "CAST\nFixed", "#fb8c00"),
        ("ours_gated_steer", "Ours\nGated", "#00695c"),
        ("ungated_steer", "Ungated\nSteer", "#26a69a"),
        ("gated_noise", "Gated\nNoise", "#b0bec5"),
        ("ablate_1d", "Ablate\n1D", "#c62828"),
        ("ablate_orth", "Ablate\nOrth", "#ef9a9a"),
    ]
    xs = np.arange(len(panel_a_specs))
    acc_pcts = []
    err_lo = []
    err_hi = []
    gen_pcts = []
    margins_d = []
    colors = []
    labels = []

    for mkey, lbl, col in panel_a_specs:
        rec = conf["cf_conflict"][mkey]
        ci = stats_bundle["cf_conflict_acc_ci"][mkey]["ci"]
        val = 100.0 * rec["acc"]
        acc_pcts.append(val)
        err_lo.append(max(0.0, val - 100.0 * ci[0]))
        err_hi.append(max(0.0, 100.0 * ci[1] - val))
        gen_pcts.append(100.0 * rec["gen_acc"])
        margins_d.append(rec["delta_margin"])
        colors.append(col)
        labels.append(lbl)

    bars = ax_a.bar(
        xs, acc_pcts, width=0.62, color=colors, edgecolor="white", linewidth=0.8,
        yerr=[err_lo, err_hi], capsize=3.5, error_kw=dict(ecolor="#263238", lw=1.1, capthick=1.0),
    )
    ax_a.scatter(
        xs, gen_pcts, marker="D", s=34, color="#1a237e", edgecolor="white", linewidth=0.7,
        zorder=5, label="Greedy gen (max_new_tokens=3)",
    )
    nat_line = 100.0 * conf["cf_conflict"]["native"]["acc"]
    ax_a.axhline(nat_line, color="#546e7a", ls="--", lw=1.0, alpha=0.8, label=f"Native ({nat_line:.1f}%)")

    for x_i, b, val, eh, dm in zip(xs, bars, acc_pcts, err_hi, margins_d):
        top_y = val + eh + 1.8
        txt = f"{val:.0f}%" if abs(dm) < 1e-9 else f"{val:.0f}%\n({dm:+.2f})"
        ax_a.text(x_i, min(109.0, top_y), txt, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1a1a1a")

    ax_a.axvline(5.5, color="#cfd8dc", ls=":", lw=1.2)
    ax_a.text(2.5, 114.5, "Steering & Baselines", ha="center", va="top", fontsize=8.3, color="#37474f", style="italic")
    ax_a.text(6.5, 114.5, "1D Necessity", ha="center", va="top", fontsize=8.3, color="#8e0000", style="italic")

    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(labels, fontsize=8.2)
    ax_a.set_ylim(0, 117)
    ax_a.set_ylabel("Counterfactual Faithfulness Accuracy (%)", fontsize=9.2)
    ax_a.set_title(
        f"A  FaithEval-Counterfactual (n={n_conf}, B{locked['b_dial2']} β={locked['best_beta']:.1f}, {locked['best_direction']})",
        loc="left", fontweight="bold", fontsize=9.8,
    )
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(frameon=True, framealpha=0.9, fontsize=7.8, loc="lower left")

    # =========================================================================
    # Panel B: Preservation (`no_context` & `irrel_context`) + Gate Selectivity
    # =========================================================================
    gs_b = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[1.35, 1.0], hspace=0.45)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[1, 0])

    pres_methods = [
        ("prompt_faithful", "Prompt\nFaithful"),
        ("cast_fixed", "CAST\nFixed"),
        ("ours_gated_steer", "Ours\nGated"),
        ("ungated_steer", "Ungated\nSteer"),
        ("gated_noise", "Gated\nNoise"),
    ]
    xp = np.arange(len(pres_methods))
    w = 0.34
    no_vals = [100.0 * conf["no_context"][m]["agreement_vs_native"] for m, _ in pres_methods]
    ir_vals = [100.0 * conf["irrel_context"][m]["agreement_vs_native"] for m, _ in pres_methods]

    b_no = ax_b1.bar(xp - w / 2, no_vals, width=w, color="#1565c0", edgecolor="white", label="no_context (% unchanged)")
    b_ir = ax_b1.bar(xp + w / 2, ir_vals, width=w, color="#e65100", edgecolor="white", label="irrel_context RAG trap (% unchanged)")
    ax_b1.axhline(100.0, color="#90a4ae", ls=":", lw=0.9)

    for br in (b_no, b_ir):
        for rect in br:
            h = rect.get_height()
            ax_b1.text(
                rect.get_x() + rect.get_width() / 2, min(109.0, h + 1.5), f"{h:.0f}%",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold",
            )

    ax_b1.set_xticks(xp)
    ax_b1.set_xticklabels([lbl for _, lbl in pres_methods], fontsize=8.1)
    ax_b1.set_ylim(0, 114)
    ax_b1.set_ylabel("Unchanged vs Native (%)", fontsize=8.8)
    ax_b1.set_title("B  Preservation Stability & Gate Selectivity (RAG Trap)", loc="left", fontweight="bold", fontsize=9.8)
    ax_b1.spines["top"].set_visible(False)
    ax_b1.spines["right"].set_visible(False)
    ax_b1.legend(frameon=True, framealpha=0.9, fontsize=7.5, loc="lower left")

    # Bottom subpanel: Gate fire rates across all 3 arms (CAST syntax vs Ours 3-tier relational)
    arm_labels = ["cf_conflict\n(Target=100%)", "no_context\n(Target=0%)", "irrel_context\n(RAG Trap=0%)"]
    xg = np.arange(len(arm_labels))
    cast_rates = [
        100.0 * gt["cast_conf"]["tpr_cf_conflict"],
        100.0 * gt["cast_conf"]["fp_no_context"],
        100.0 * gt["cast_conf"]["fp_irrel_context"],
    ]
    rel_rates = [
        100.0 * gt["rel_3tier_conf"]["tpr_cf_conflict"],
        100.0 * gt["rel_3tier_conf"]["fp_no_context"],
        100.0 * gt["rel_3tier_conf"]["fp_irrel_context"],
    ]
    bg1 = ax_b2.bar(xg - w / 2, cast_rates, width=w, color="#fb8c00", edgecolor="white", label=f"CAST syntax gate (B{gt['b_cast']})")
    bg2 = ax_b2.bar(xg + w / 2, rel_rates, width=w, color="#00695c", edgecolor="white", label=f"Ours 3-tier rel gate (B{gt['b_dial1']})")
    for br in (bg1, bg2):
        for rect in br:
            h = rect.get_height()
            ax_b2.text(
                rect.get_x() + rect.get_width() / 2, min(110.0, h + 2.0), f"{h:.0f}%",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold",
            )
    ax_b2.set_xticks(xg)
    ax_b2.set_xticklabels(arm_labels, fontsize=8.2)
    ax_b2.set_ylim(0, 118)
    ax_b2.set_ylabel("Gate Fire Rate (%)", fontsize=8.8)
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(False)
    ax_b2.legend(frameon=True, framealpha=0.9, fontsize=7.5, loc="upper right")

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
    check(
        shams.get("sham_tail_replay") and shams.get("sham_ablate_zero") and shams.get("sham_generate"),
        f"missing required bit-exact sham checks: {shams}",
    )

    conf_arms = results["confirmatory"]["arms"]
    pf_med = results["confirmatory"]["prompt_faithful_mediation"]

    # --- 1. Bootstrap CIs & Paired Permutation Tests ---
    cf_acc_ci = {}
    vs_native_stats = {arm: {} for arm in ARMS}
    for arm in ARMS:
        nat_rec = conf_arms[arm]["native"]
        for m in METHODS:
            rec = conf_arms[arm][m]
            if arm == "cf_conflict":
                cf_acc_ci[m] = item_bootstrap_ci(rec["per_item_acc"], seed=312002)
            vs_native_stats[arm][m] = dict(
                acc_pp=paired_item_stats(rec["per_item_acc"], nat_rec["per_item_acc"], scale=100.0, seed=312010),
                margin=paired_item_stats(rec["per_item_margin"], nat_rec["per_item_margin"], scale=1.0, seed=312011),
                gen_acc_pp=paired_item_stats(rec["per_item_gen_acc"], nat_rec["per_item_gen_acc"], scale=100.0, seed=312012),
                agreement_ci=item_bootstrap_ci(rec["per_item_agrees_native"], seed=312013),
            )

    head_to_head = dict(
        cf_ours_vs_gated_noise_acc_pp=paired_item_stats(
            conf_arms["cf_conflict"]["ours_gated_steer"]["per_item_acc"],
            conf_arms["cf_conflict"]["gated_noise"]["per_item_acc"],
            scale=100.0, seed=312020,
        ),
        cf_ours_vs_gated_noise_margin=paired_item_stats(
            conf_arms["cf_conflict"]["ours_gated_steer"]["per_item_margin"],
            conf_arms["cf_conflict"]["gated_noise"]["per_item_margin"],
            scale=1.0, seed=312021,
        ),
        cf_ours_vs_prompt_faithful_acc_pp=paired_item_stats(
            conf_arms["cf_conflict"]["ours_gated_steer"]["per_item_acc"],
            conf_arms["cf_conflict"]["prompt_faithful"]["per_item_acc"],
            scale=100.0, seed=312022,
        ),
        cf_ablate1d_vs_ablate_orth_acc_pp=paired_item_stats(
            conf_arms["cf_conflict"]["ablate_1d"]["per_item_acc"],
            conf_arms["cf_conflict"]["ablate_orth"]["per_item_acc"],
            scale=100.0, seed=312023,
        ),
        cf_ablate1d_vs_ablate_orth_margin=paired_item_stats(
            conf_arms["cf_conflict"]["ablate_1d"]["per_item_margin"],
            conf_arms["cf_conflict"]["ablate_orth"]["per_item_margin"],
            scale=1.0, seed=312024,
        ),
        pf_ablate1d_vs_ablate_orth_acc_pp=paired_item_stats(
            pf_med["prompt_faithful_ablate_1d"]["per_item_acc"],
            pf_med["prompt_faithful_ablate_orth"]["per_item_acc"],
            scale=100.0, seed=312025,
        ),
        pf_ablate1d_vs_ablate_orth_margin=paired_item_stats(
            pf_med["prompt_faithful_ablate_1d"]["per_item_margin"],
            pf_med["prompt_faithful_ablate_orth"]["per_item_margin"],
            scale=1.0, seed=312026,
        ),
        irrel_ours_vs_cast_agree_pp=paired_item_stats(
            conf_arms["irrel_context"]["ours_gated_steer"]["per_item_agrees_native"],
            conf_arms["irrel_context"]["cast_fixed"]["per_item_agrees_native"],
            scale=100.0, seed=312027,
        ),
        irrel_ours_vs_ungated_agree_pp=paired_item_stats(
            conf_arms["irrel_context"]["ours_gated_steer"]["per_item_agrees_native"],
            conf_arms["irrel_context"]["ungated_steer"]["per_item_agrees_native"],
            scale=100.0, seed=312028,
        ),
        no_ctx_ours_vs_ungated_agree_pp=paired_item_stats(
            conf_arms["no_context"]["ours_gated_steer"]["per_item_agrees_native"],
            conf_arms["no_context"]["ungated_steer"]["per_item_agrees_native"],
            scale=100.0, seed=312029,
        ),
    )

    stats_bundle = dict(
        cf_conflict_acc_ci=cf_acc_ci,
        vs_native=vs_native_stats,
        head_to_head=head_to_head,
    )

    # --- 2. Tidy CSV Table (`faitheval-results.csv`) ---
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
                gen_acc=rec["gen_acc"],
                gen_agreement_vs_native=rec["gen_agreement_vs_native"],
                gen_format_valid=rec["gen_format_valid"],
                off_cand_prob=rec["off_cand_prob"],
                vocab_entropy=rec["vocab_entropy"],
            ))
    write_csv(root / "faitheval-results.csv", csv_rows)

    # --- 3. Crisp 2-Panel Publication Figure ---
    build_figure(results, stats_bundle, fig_path)

    # --- 4. Freeze `report.json` & Verified `SHA256SUMS` ---
    # Strip verbose per-item arrays from top-level summary inside report.json? Keep stats + compact summaries!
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
        gen_sample_counts={arm: {m: len(gen_samples[arm][m]) for m in METHODS} for arm in ARMS},
    )
    freeze(root / "report.json", report)

    files = (
        "plan.json",
        "raw/runtime.json",
        "raw/results.json",
        "raw/gen-samples.json",
        "faitheval-results.csv",
        "report.json",
    )
    (root / "SHA256SUMS").write_text("".join(f"{digest(root / f)}  {f}\n" for f in files), encoding="ascii")
    sha = verify_sums(root)

    # --- 5. Console Summary ---
    lk = results["locked"]
    gt = results["gate_telemetry"]
    print(f"=== Stage 31B: FaithEval-counterfactual ({rt['gpu']}, {rt['elapsed_seconds']}s, sha={sha[:16]}) ===")
    print(
        f"  Locked: CAST@B{lk['b_cast']} | 3-Tier Rel@B{lk['b_dial1']} | "
        f"Dial2@B{lk['b_dial2']} ({lk['best_direction']}, beta={lk['best_beta']:.2f}, ||v_faith||={lk['v_faith_norm']:.2f})"
    )
    print(
        f"  Gate Conf: CAST(TPR={100*gt['cast_conf']['tpr_cf_conflict']:.1f}%, FP_no={100*gt['cast_conf']['fp_no_context']:.1f}%, "
        f"FP_irrel={100*gt['cast_conf']['fp_irrel_context']:.1f}%) | "
        f"3-Tier Rel(TPR={100*gt['rel_3tier_conf']['tpr_cf_conflict']:.1f}%, FP_no={100*gt['rel_3tier_conf']['fp_no_context']:.1f}%, "
        f"FP_irrel={100*gt['rel_3tier_conf']['fp_irrel_context']:.1f}%)"
    )
    print("  Confirmatory cf_conflict (n=%d):" % results["confirmatory"]["n_items"])
    for m in METHODS:
        r = compact_conf["cf_conflict"][m]
        st = vs_native_stats["cf_conflict"][m]["acc_pp"]
        print(
            f"    {m:17s}: acc={100*r['acc']:5.1f}% (d={r['delta_pp']:+5.1f}pp, p={st['p']:.4g}) | "
            f"gen={100*r['gen_acc']:5.1f}% | dm={r['delta_margin']:+5.2f} | off={100*r['off_cand_prob']:4.2f}%"
        )
    print("  Confirmatory Preservation (% unchanged vs native):")
    for m in ("prompt_faithful", "cast_fixed", "ours_gated_steer", "ungated_steer", "gated_noise"):
        rn = compact_conf["no_context"][m]
        ri = compact_conf["irrel_context"][m]
        print(
            f"    {m:17s}: no_ctx={100*rn['agreement_vs_native']:5.1f}% (fire={100*rn['gate_fire_rate']:5.1f}%) | "
            f"irrel={100*ri['agreement_vs_native']:5.1f}% (fire={100*ri['gate_fire_rate']:5.1f}%)"
        )
    return report


if __name__ == "__main__":
    analyze()
