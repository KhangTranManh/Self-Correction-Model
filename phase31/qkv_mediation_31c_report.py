"""Stage 31C analysis & report generator:
  High-N (n = 128, 64 paired subjects) Mediation Power + Exact Q vs. K vs. V
  Sub-Circuit Dissection on BOTH EleutherAI/pythia-6.9b (step 143,000) AND
  Qwen/Qwen2.5-3B-Instruct [chat].

Verifies SHA-256 checksums and all 10 bit-exact torch.equal shams (5 per model),
computes subject-clustered bootstrap 95% CIs (20,000 draws) & Monte Carlo sign-flip
permutation p-values (50,000 draws) on BOTH accuracy lift and logit margin, and writes:
  - outputs/phase31/31c/qkv-mediation.csv
  - outputs/phase31/31c/report.json
  - outputs/phase31/31c/SHA256SUMS (verified via verify_sums)
  - phase31/figures/phase31c-qkv-mediation.png (crisp 2-panel figure)
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase24.edges_report import write_csv
from phase24.prepare import check, digest, read, verify_sums
from phase25.prepare import freeze
from .qkv_mediation_31c import ROOT
from .qkv_mediation_31c_gpu import INTERVENTIONS

FIG_PATH = Path("phase31/figures/phase31c-qkv-mediation.png")
FREEZE_KEYS = (
    "freeze_out_top",
    "freeze_Q_top",
    "freeze_K_top",
    "freeze_V_top",
    "freeze_out_rand",
    "freeze_Q_rand",
)
REQUIRED_SHAMS = (
    "tail_zero",
    "freeze_out_top_zero",
    "freeze_Q_top_zero",
    "freeze_K_top_zero",
    "freeze_V_top_zero",
)


def subj_cluster_stats(vals_paired, seed=313401, n_boot=20000, n_perm=50000):
    """Subject-clustered statistics across N subjects (each has 2 paired trusted orders)."""
    arr = np.asarray(vals_paired, dtype=np.float64)
    check(arr.size >= 2 and arr.size % 2 == 0, f"expected even paired length, got {arr.size}")
    n_subj = arr.size // 2
    x = arr.reshape(n_subj, 2).mean(axis=1)
    check(np.isfinite(x).all(), "finite subject values")

    rng = np.random.default_rng(seed)
    boot = rng.integers(0, n_subj, (n_boot, n_subj))
    ci = np.quantile(x[boot].mean(axis=1), [0.025, 0.975]).tolist()

    signs = rng.choice([-1.0, 1.0], size=(n_perm, n_subj))
    p = float((np.abs((signs * x).mean(axis=1)) >= abs(x.mean()) - 1e-14).mean())
    return dict(
        mean=float(x.mean()),
        se=float(x.std(ddof=1) / np.sqrt(n_subj)) if n_subj > 1 else 0.0,
        ci=[float(ci[0]), float(ci[1])],
        p=p,
        n_cases=int(arr.size),
        n_subjects=int(n_subj),
        positive_subjects=int((x > 0).sum()),
        negative_subjects=int((x < 0).sum()),
    )


def subj_mediation_pct_stats(d_freeze_paired, d_steer_paired, seed=313402, n_boot=20000):
    """Subject-clustered ratio bootstrap 95% CI for mediation % = 100 * (1 - E[d_freeze] / E[d_steer])."""
    df = np.asarray(d_freeze_paired, dtype=np.float64)
    ds = np.asarray(d_steer_paired, dtype=np.float64)
    check(df.size == ds.size and df.size % 2 == 0, "paired arrays length match")
    n_subj = df.size // 2
    xf = df.reshape(n_subj, 2).mean(axis=1)
    xs = ds.reshape(n_subj, 2).mean(axis=1)

    denom = float(xs.mean())
    point = float(100.0 * (1.0 - float(xf.mean()) / denom)) if abs(denom) > 1e-8 else 0.0

    rng = np.random.default_rng(seed)
    boot = rng.integers(0, n_subj, (n_boot, n_subj))
    num_b = xf[boot].mean(axis=1)
    den_b = xs[boot].mean(axis=1)
    valid = np.abs(den_b) > 1e-8
    if np.any(valid):
        ratios = 100.0 * (1.0 - num_b[valid] / den_b[valid])
        ci = np.quantile(ratios, [0.025, 0.975]).tolist()
    else:
        ci = [0.0, 0.0]
    return dict(
        mediation_pct=point,
        ci_pct=[float(ci[0]), float(ci[1])],
        n_subjects=int(n_subj),
    )


def _analyze_model(mkey, mres, seed_offset=0):
    shams = mres["sham_checks"]
    for sk in REQUIRED_SHAMS:
        check(shams.get(sk) is True, f"{mkey}: missing or failed bit-exact sham {sk}: {shams}")
    check(mres["all_shams_ok"], f"{mkey}: all_shams_ok is False")

    pc = mres["per_case"]
    sids = pc["subject_ids"]
    n_cases = len(sids)
    check(n_cases >= 2 and n_cases % 2 == 0, f"{mkey}: invalid n_cases={n_cases}")
    for k in range(0, n_cases, 2):
        check(sids[k] == sids[k + 1], f"{mkey}: unpaired subjects at {k}: {sids[k]} vs {sids[k + 1]}")

    ok_nat = np.asarray(pc["ok"]["native"], dtype=np.float64)
    mg_nat = np.asarray(pc["margin"]["native"], dtype=np.float64)
    ok_st = np.asarray(pc["ok"]["steer"], dtype=np.float64)
    mg_st = np.asarray(pc["margin"]["steer"], dtype=np.float64)
    d_mg_st = mg_st - mg_nat
    d_ok_st = ok_st - ok_nat

    conditions = {}
    for idx_k, k in enumerate(INTERVENTIONS):
        ok_k = np.asarray(pc["ok"][k], dtype=np.float64)
        mg_k = np.asarray(pc["margin"][k], dtype=np.float64)
        d_ok = ok_k - ok_nat
        d_mg = mg_k - mg_nat

        st_acc = subj_cluster_stats(100.0 * d_ok, seed=313400 + seed_offset + 10 * idx_k + 1)
        st_mg = subj_cluster_stats(d_mg, seed=313400 + seed_offset + 10 * idx_k + 2)

        entry = dict(
            acc=float(ok_k.mean()),
            delta_pp=float(100.0 * d_ok.mean()),
            delta_pp_ci=st_acc["ci"],
            delta_pp_p=st_acc["p"],
            mean_margin=float(mg_k.mean()),
            delta_margin=float(d_mg.mean()),
            delta_margin_ci=st_mg["ci"],
            delta_margin_p=st_mg["p"],
            n_cases=int(n_cases),
            n_subjects=int(n_cases // 2),
        )

        if k in FREEZE_KEYS:
            med_mg = subj_mediation_pct_stats(d_mg, d_mg_st, seed=313600 + seed_offset + 10 * idx_k + 1)
            med_acc = subj_mediation_pct_stats(d_ok, d_ok_st, seed=313600 + seed_offset + 10 * idx_k + 2)
            # Paired blockade reduction relative to unblocked steer: (steer - freeze_k)
            blk_mg = subj_cluster_stats(mg_st - mg_k, seed=313600 + seed_offset + 10 * idx_k + 3)
            blk_acc = subj_cluster_stats(100.0 * (ok_st - ok_k), seed=313600 + seed_offset + 10 * idx_k + 4)
            entry.update(
                mediation_pct=med_mg["mediation_pct"],
                mediation_pct_ci=med_mg["ci_pct"],
                acc_mediation_pct=med_acc["mediation_pct"],
                acc_mediation_pct_ci=med_acc["ci_pct"],
                blockade_delta_margin=blk_mg["mean"],
                blockade_delta_margin_ci=blk_mg["ci"],
                blockade_delta_margin_p=blk_mg["p"],
                blockade_delta_pp=blk_acc["mean"],
                blockade_delta_pp_ci=blk_acc["ci"],
                blockade_delta_pp_p=blk_acc["p"],
            )
        conditions[k] = entry

    # Key head-to-head paired subject-clustered contrasts
    def _contrast(name_a, name_b, cseed):
        # Difference in blockade drop (steer - A) - (steer - B) == B - A on margin & acc
        # Positive means A blocks MORE of the steering gain than B (or for ablate: A drops more than B).
        mg_a = np.asarray(pc["margin"][name_a], dtype=np.float64)
        mg_b = np.asarray(pc["margin"][name_b], dtype=np.float64)
        ok_a = np.asarray(pc["ok"][name_a], dtype=np.float64)
        ok_b = np.asarray(pc["ok"][name_b], dtype=np.float64)
        st_m = subj_cluster_stats(mg_b - mg_a, seed=cseed + 1)
        st_a = subj_cluster_stats(100.0 * (ok_b - ok_a), seed=cseed + 2)
        return dict(
            lhs=name_a,
            rhs=name_b,
            extra_drop_margin=st_m["mean"],
            extra_drop_margin_ci=st_m["ci"],
            extra_drop_margin_p=st_m["p"],
            extra_drop_pp=st_a["mean"],
            extra_drop_pp_ci=st_a["ci"],
            extra_drop_pp_p=st_a["p"],
        )

    contrasts = dict(
        freeze_Q_top_vs_freeze_Q_rand=_contrast("freeze_Q_top", "freeze_Q_rand", 313800 + seed_offset),
        freeze_out_top_vs_freeze_out_rand=_contrast("freeze_out_top", "freeze_out_rand", 313810 + seed_offset),
        freeze_Q_top_vs_freeze_K_top=_contrast("freeze_Q_top", "freeze_K_top", 313820 + seed_offset),
        freeze_Q_top_vs_freeze_V_top=_contrast("freeze_Q_top", "freeze_V_top", 313830 + seed_offset),
        freeze_Q_top_vs_freeze_out_top=_contrast("freeze_Q_top", "freeze_out_top", 313840 + seed_offset),
        ablate_1d_vs_ablate_orth=_contrast("ablate_1d", "ablate_orth", 313850 + seed_offset),
    )

    out_med = conditions["freeze_out_top"]["mediation_pct"]
    q_med = conditions["freeze_Q_top"]["mediation_pct"]
    q_share_of_out = float(100.0 * q_med / out_med) if abs(out_med) > 1e-6 else 0.0

    return dict(
        model_id=mres["model_id"],
        prompt_format=mres["prompt_format"],
        b_dial1=mres["b_dial1"],
        b_dial2=mres["b_dial2"],
        beta=mres["beta"],
        token_variant=mres["token_variant"],
        v_norm=mres["v_norm"],
        sel_inf_mis_acc=mres["sel_inf_mis_acc"],
        n_discovery=mres["n_discovery"],
        n_confirmatory=n_cases,
        n_subjects=n_cases // 2,
        top_heads=mres["top_heads"],
        rand_heads=mres["rand_heads"],
        arch_info=mres["arch_info"],
        sham_checks=shams,
        conditions=conditions,
        contrasts=contrasts,
        q_share_of_out_mediation_pct=q_share_of_out,
    )


def _format_p(p):
    if p < 1e-4:
        return "p < 1e-4"
    return f"p = {p:.4f}"


def _plot_two_panel(pythia_rep, qwen_rep, fig_path):
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.2), sharey=False)

    panels = [
        (
            axes[0],
            pythia_rep,
            f"A  Pythia-6.9B (step 143k, MHA 32Q/32K/32V, n={pythia_rep['n_confirmatory']})",
            ["Full Out\n(Top-7)", "Q Only\n(Top-7)", "K Only\n(Top-7)", "V Only\n(Top-7)", "Full Out\n(Rand-7)", "Q Only\n(Rand-7)"],
        ),
        (
            axes[1],
            qwen_rep,
            f"B  Qwen2.5-3B-Instruct [chat] (GQA 16Q/2KV, n={qwen_rep['n_confirmatory']})",
            ["Full Out\n(Top-8)", "Q Only\n(Top-8)", "K Only*\n(GQA KV)", "V Only*\n(GQA KV)", "Full Out\n(Rand-8)", "Q Only\n(Rand-8)"],
        ),
    ]
    colors = ["#00695c", "#c62828", "#ef6c00", "#f9a825", "#546e7a", "#90a4ae"]

    for ax, rep, title, labels in panels:
        conds = rep["conditions"]
        vals = [conds[k]["mediation_pct"] for k in FREEZE_KEYS]
        ci_lo = [max(0.0, conds[k]["mediation_pct"] - conds[k]["mediation_pct_ci"][0]) for k in FREEZE_KEYS]
        ci_hi = [max(0.0, conds[k]["mediation_pct_ci"][1] - conds[k]["mediation_pct"]) for k in FREEZE_KEYS]

        xs = np.arange(len(FREEZE_KEYS))
        bars = ax.bar(xs, vals, width=0.60, color=colors, edgecolor="#263238", linewidth=0.6, zorder=3)
        ax.errorbar(xs, vals, yerr=[ci_lo, ci_hi], fmt="none", ecolor="#1a237e", elinewidth=1.3, capsize=4.0, zorder=4)
        ax.axhline(0.0, color="#263238", lw=0.9, zorder=2)
        ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=1)

        hi_vals = [v + h for v, h in zip(vals, ci_hi)]
        lo_vals = [v - l for v, l in zip(vals, ci_lo)]
        ymin = min(-10.0, min(lo_vals) - 10.0)
        ymax = max(105.0, max(hi_vals) + 22.0)
        span = max(ymax - ymin, 20.0)
        off = 0.025 * span

        for rect, v, l, h in zip(bars, vals, ci_lo, ci_hi):
            y_txt = (v + h + off) if v >= 0 else (v - l - off)
            va = "bottom" if v >= 0 else "top"
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                y_txt,
                f"{v:.1f}%",
                ha="center",
                va=va,
                fontsize=8.6,
                fontweight="bold",
                color="#1b262c",
            )

        st = conds["steer"]
        ab = conds["ablate_1d"]
        ao = conds["ablate_orth"]
        cq = rep["contrasts"]["freeze_Q_top_vs_freeze_Q_rand"]
        box_txt = (
            f"Steer (+1.5): Δacc={st['delta_pp']:+.1f}pp, Δm={st['delta_margin']:+.2f} ({_format_p(st['delta_margin_p'])})\n"
            f"1D Ablate: Δm={ab['delta_margin']:+.2f} ({_format_p(ab['delta_margin_p'])}) | "
            f"Orth sham: {ao['delta_margin']:+.2f}\n"
            f"Q(Top) vs Q(Rand): Δm={cq['extra_drop_margin']:+.2f} ({_format_p(cq['extra_drop_margin_p'])})"
        )
        ax.text(
            0.98, 0.97, box_txt, transform=ax.transAxes,
            ha="right", va="top", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fafafa", edgecolor="#cfd8dc", alpha=0.95),
        )

        ax.set_ylim(ymin, ymax)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=8.4)
        ax.set_ylabel("Mediation of +1.5 v_dial2 logit gain (%)")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Stage 31C: High-N (n = 128) Sub-Circuit Q vs. K vs. V Mediation Dissection (95% Subject-Clustered CIs)",
        fontsize=11.4, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    fig.savefig(fig_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def analyze(root=ROOT, fig_path=FIG_PATH):
    root = Path(root)
    fig_path = Path(fig_path)
    plan = read(root / "plan.json")
    rt = read(root / "raw/runtime.json")
    results = read(root / "raw/results.json")

    check(digest(root / "raw/results.json") == rt["results_sha256"], "results sha256")
    check(results["all_shams_ok"], "all bit-exact shams passed")

    pythia_rep = _analyze_model("pythia", results["models"]["pythia"], seed_offset=0)
    qwen_rep = _analyze_model("qwen", results["models"]["qwen"], seed_offset=1000)

    # Write flat CSV across both models & all 10 interventions
    csv_rows = []
    for mkey, rep in (("pythia", pythia_rep), ("qwen", qwen_rep)):
        for k in INTERVENTIONS:
            c = rep["conditions"][k]
            csv_rows.append(dict(
                model=mkey,
                model_id=rep["model_id"],
                prompt_format=rep["prompt_format"],
                intervention=k,
                n_cases=c["n_cases"],
                n_subjects=c["n_subjects"],
                acc=c["acc"],
                delta_pp=c["delta_pp"],
                delta_pp_ci_lo=c["delta_pp_ci"][0],
                delta_pp_ci_hi=c["delta_pp_ci"][1],
                delta_pp_p=c["delta_pp_p"],
                mean_margin=c["mean_margin"],
                delta_margin=c["delta_margin"],
                delta_margin_ci_lo=c["delta_margin_ci"][0],
                delta_margin_ci_hi=c["delta_margin_ci"][1],
                delta_margin_p=c["delta_margin_p"],
                mediation_pct=c.get("mediation_pct", ""),
                mediation_pct_ci_lo=c["mediation_pct_ci"][0] if "mediation_pct_ci" in c else "",
                mediation_pct_ci_hi=c["mediation_pct_ci"][1] if "mediation_pct_ci" in c else "",
                blockade_delta_margin=c.get("blockade_delta_margin", ""),
                blockade_delta_margin_p=c.get("blockade_delta_margin_p", ""),
            ))
    write_csv(root / "qkv-mediation.csv", csv_rows)

    _plot_two_panel(pythia_rep, qwen_rep, fig_path)

    report = dict(
        stage=plan["stage"],
        runtime=rt,
        all_shams_ok=results["all_shams_ok"],
        pythia_mha_info=pythia_rep["arch_info"],
        qwen_gqa_info=qwen_rep["arch_info"],
        models=dict(
            pythia=pythia_rep,
            qwen=qwen_rep,
        ),
    )
    freeze(root / "report.json", report)

    files = (
        "plan.json",
        "raw/runtime.json",
        "raw/results.json",
        "qkv-mediation.csv",
        "report.json",
    )
    (root / "SHA256SUMS").write_text("".join(f"{digest(root / f)}  {f}\n" for f in files), encoding="ascii")
    sha = verify_sums(root)

    print(f"=== Stage 31C: High-N Q/K/V Sub-Circuit Dissection ({rt['gpu']}, {rt['elapsed_seconds']}s, sha={sha[:16]}) ===")
    for mkey, rep in (("pythia", pythia_rep), ("qwen", qwen_rep)):
        print(
            f"\n--- {mkey.upper()}: {rep['model_id']} [{rep['prompt_format']}] "
            f"(n={rep['n_confirmatory']}, {rep['n_subjects']} paired subjects, "
            f"B{rep['b_dial1']}->B{rep['b_dial2']}, sel={100*rep['sel_inf_mis_acc']:.1f}%) ---"
        )
        print(f"  Locked Top-{len(rep['top_heads'])}: {', '.join(rep['top_heads'])}")
        print(f"  Control Rand-{len(rep['rand_heads'])}: {', '.join(rep['rand_heads'])}")
        if mkey == "qwen":
            gqa = rep["arch_info"]
            print(
                f"  GQA note: {gqa['num_q_heads']}Q / {gqa['num_kv_heads']}KV "
                f"(group={gqa['gqa_group_size']}), KV touched={','.join(gqa['qwen_kv_heads_touched'])}"
            )
        for k in INTERVENTIONS:
            c = rep["conditions"][k]
            med_s = (
                f" | med={c['mediation_pct']:5.1f}% [{c['mediation_pct_ci'][0]:5.1f}, {c['mediation_pct_ci'][1]:5.1f}]"
                if "mediation_pct" in c else ""
            )
            print(
                f"  {k:16s}: acc={100*c['acc']:5.1f}% ({c['delta_pp']:+5.1f}pp "
                f"[{c['delta_pp_ci'][0]:+5.1f},{c['delta_pp_ci'][1]:+5.1f}], p={c['delta_pp_p']:.4f}) | "
                f"Δm={c['delta_margin']:+6.3f} [{c['delta_margin_ci'][0]:+6.3f},{c['delta_margin_ci'][1]:+6.3f}] "
                f"(p={c['delta_margin_p']:.4f}){med_s}"
            )
        for ck, cv in rep["contrasts"].items():
            print(
                f"  Contrast {ck:32s}: extra Δm={cv['extra_drop_margin']:+6.3f} "
                f"[{cv['extra_drop_margin_ci'][0]:+6.3f},{cv['extra_drop_margin_ci'][1]:+6.3f}] "
                f"(p={cv['extra_drop_margin_p']:.4f}) | extra Δpp={cv['extra_drop_pp']:+5.1f}pp (p={cv['extra_drop_pp_p']:.4f})"
            )
    return report


if __name__ == "__main__":
    analyze()
