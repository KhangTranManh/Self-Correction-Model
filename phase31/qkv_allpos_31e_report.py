"""Stage 31E analysis & report generator:
  All-Position Full-Sequence Q / K / V / KV Mediation Dissection on
  EleutherAI/pythia-6.9b (step 143,000, B15..B32 exact replay, n = 64 / 32 paired subjects).

Verifies SHA-256 checksums and all 6 bit-exact torch.equal shams, computes
32-subject-clustered bootstrap 95% CIs (20,000 draws) & sign-flip permutation
p-values (50,000 draws) per regime (`R1_last_token`, `R2_all_pos`, `R3_query_span`)
plus pairwise contrasts (`Q vs K`, `Q vs V`, `KV vs Q`, `Top vs Rand`), and writes:
  - outputs/phase31/31e/qkv-allpos.csv
  - outputs/phase31/31e/report.json
  - outputs/phase31/31e/SHA256SUMS (verified via verify_sums)
  - phase31/figures/phase31e-qkv-allpos.png (grouped bar chart across regimes with 95% CIs)
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase24.edges_report import write_csv
from phase24.prepare import check, digest, read, verify_sums
from phase25.prepare import freeze
from .qkv_allpos_31e import ROOT
from .qkv_allpos_31e_gpu import CONDITIONS, REGIMES, STEERED_CONDITIONS
from .qkv_mediation_31c_report import subj_cluster_stats, subj_mediation_pct_stats

FIG_PATH = Path("phase31/figures/phase31e-qkv-allpos.png")
FREEZE_KEYS = (
    "freeze_out_top",
    "freeze_Q_top",
    "freeze_K_top",
    "freeze_V_top",
    "freeze_KV_top",
    "freeze_Q_rand",
    "freeze_out_rand",
)
PLOT_KEYS = (
    ("freeze_out_top", "Full Out"),
    ("freeze_Q_top", "Q Only"),
    ("freeze_K_top", "K Only"),
    ("freeze_V_top", "V Only"),
    ("freeze_KV_top", "KV Only"),
    ("freeze_Q_rand", "Rand Q"),
)
REGIME_LABELS = {
    "R1_last_token": "R1: Last Token Only\n(31C replication)",
    "R2_all_pos": "R2: All Positions\n(0..T-1, K & V steered)",
    "R3_query_span": "R3: Final Query Span\n(Item: .. T-1)",
}
REQUIRED_SHAMS = (
    "fullseq_zero",
    "freeze_out_top_zero",
    "freeze_Q_top_zero",
    "freeze_K_top_zero",
    "freeze_V_top_zero",
    "freeze_KV_top_zero",
)


def _analyze_regime(reg_name, ok_nat, mg_nat, reg_ok, reg_mg, seed_offset=0):
    n_cases = int(ok_nat.size)
    ok_st = np.asarray(reg_ok["steer"], dtype=np.float64)
    mg_st = np.asarray(reg_mg["steer"], dtype=np.float64)
    d_ok_st = ok_st - ok_nat
    d_mg_st = mg_st - mg_nat

    conditions = {}
    # Shared native baseline entry
    conditions["native"] = dict(
        acc=float(ok_nat.mean()),
        delta_pp=0.0,
        delta_pp_ci=[0.0, 0.0],
        delta_pp_p=1.0,
        mean_margin=float(mg_nat.mean()),
        delta_margin=0.0,
        delta_margin_ci=[0.0, 0.0],
        delta_margin_p=1.0,
        n_cases=n_cases,
        n_subjects=n_cases // 2,
    )

    for idx_k, k in enumerate(STEERED_CONDITIONS):
        ok_k = np.asarray(reg_ok[k], dtype=np.float64)
        mg_k = np.asarray(reg_mg[k], dtype=np.float64)
        d_ok = ok_k - ok_nat
        d_mg = mg_k - mg_nat

        st_acc = subj_cluster_stats(100.0 * d_ok, seed=315400 + seed_offset + 10 * idx_k + 1)
        st_mg = subj_cluster_stats(d_mg, seed=315400 + seed_offset + 10 * idx_k + 2)

        entry = dict(
            acc=float(ok_k.mean()),
            delta_pp=float(100.0 * d_ok.mean()),
            delta_pp_ci=st_acc["ci"],
            delta_pp_p=st_acc["p"],
            mean_margin=float(mg_k.mean()),
            delta_margin=float(d_mg.mean()),
            delta_margin_ci=st_mg["ci"],
            delta_margin_p=st_mg["p"],
            n_cases=n_cases,
            n_subjects=n_cases // 2,
        )

        if k in FREEZE_KEYS:
            med_mg = subj_mediation_pct_stats(d_mg, d_mg_st, seed=315600 + seed_offset + 10 * idx_k + 1)
            med_acc = subj_mediation_pct_stats(d_ok, d_ok_st, seed=315600 + seed_offset + 10 * idx_k + 2)
            blk_mg = subj_cluster_stats(mg_st - mg_k, seed=315600 + seed_offset + 10 * idx_k + 3)
            blk_acc = subj_cluster_stats(100.0 * (ok_st - ok_k), seed=315600 + seed_offset + 10 * idx_k + 4)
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

    def _contrast(name_a, name_b, cseed):
        # Positive extra_drop_margin means lhs (name_a) blocks MORE steering gain than rhs (name_b).
        mg_a = np.asarray(reg_mg[name_a], dtype=np.float64)
        mg_b = np.asarray(reg_mg[name_b], dtype=np.float64)
        ok_a = np.asarray(reg_ok[name_a], dtype=np.float64)
        ok_b = np.asarray(reg_ok[name_b], dtype=np.float64)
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
        Q_vs_K=_contrast("freeze_Q_top", "freeze_K_top", 315800 + seed_offset),
        Q_vs_V=_contrast("freeze_Q_top", "freeze_V_top", 315810 + seed_offset),
        KV_vs_Q=_contrast("freeze_KV_top", "freeze_Q_top", 315820 + seed_offset),
        Top_Q_vs_Rand_Q=_contrast("freeze_Q_top", "freeze_Q_rand", 315830 + seed_offset),
        Top_Out_vs_Rand_Out=_contrast("freeze_out_top", "freeze_out_rand", 315840 + seed_offset),
        Q_vs_Out=_contrast("freeze_Q_top", "freeze_out_top", 315850 + seed_offset),
    )

    out_med = conditions["freeze_out_top"]["mediation_pct"]
    q_med = conditions["freeze_Q_top"]["mediation_pct"]
    kv_med = conditions["freeze_KV_top"]["mediation_pct"]
    q_share = float(100.0 * q_med / out_med) if abs(out_med) > 1e-6 else 0.0
    kv_share = float(100.0 * kv_med / out_med) if abs(out_med) > 1e-6 else 0.0

    return dict(
        regime=reg_name,
        conditions=conditions,
        contrasts=contrasts,
        q_share_of_out_mediation_pct=q_share,
        kv_share_of_out_mediation_pct=kv_share,
    )


def _format_p(p):
    if p < 1e-4:
        return "p < 1e-4"
    return f"p = {p:.4f}"


def _plot_grouped_bars(regimes_rep, pythia_meta, fig_path):
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13.6, 5.6))

    n_reg = len(REGIMES)
    n_bars = len(PLOT_KEYS)
    group_x = np.arange(n_reg, dtype=np.float64)
    bar_w = 0.125
    offsets = (np.arange(n_bars) - (n_bars - 1) / 2.0) * bar_w
    colors = ["#00695c", "#c62828", "#ef6c00", "#f9a825", "#6a1b9a", "#78909c"]

    all_hi, all_lo = [], []
    bar_records = []

    for b_idx, ((cond_key, cond_lbl), color) in enumerate(zip(PLOT_KEYS, colors)):
        xs = group_x + offsets[b_idx]
        vals, ci_lo, ci_hi = [], [], []
        for reg in REGIMES:
            c = regimes_rep[reg]["conditions"][cond_key]
            v = c["mediation_pct"]
            lo = max(0.0, v - c["mediation_pct_ci"][0])
            hi = max(0.0, c["mediation_pct_ci"][1] - v)
            vals.append(v)
            ci_lo.append(lo)
            ci_hi.append(hi)
            all_hi.append(v + hi)
            all_lo.append(v - lo)

        rects = ax.bar(
            xs, vals, width=bar_w * 0.92, color=color, edgecolor="#263238",
            linewidth=0.6, label=cond_lbl, zorder=3,
        )
        ax.errorbar(
            xs, vals, yerr=[ci_lo, ci_hi], fmt="none", ecolor="#1a237e",
            elinewidth=1.1, capsize=2.8, zorder=4,
        )
        for rect, v, lo, hi in zip(rects, vals, ci_lo, ci_hi):
            bar_records.append((rect, v, lo, hi))

    ymin = min(-15.0, min(all_lo) - 12.0)
    ymax = max(110.0, max(all_hi) + 22.0)
    span = max(ymax - ymin, 25.0)
    off = 0.018 * span

    for rect, v, lo, hi in bar_records:
        y_txt = (v + hi + off) if v >= 0 else (v - lo - off)
        va = "bottom" if v >= 0 else "top"
        ax.text(
            rect.get_x() + rect.get_width() / 2.0,
            y_txt,
            f"{v:.1f}%",
            ha="center",
            va=va,
            fontsize=7.3,
            fontweight="bold",
            color="#1b262c",
            rotation=0,
        )

    # Annotate steering lift Δm for each regime at top of group
    for r_idx, reg in enumerate(REGIMES):
        st = regimes_rep[reg]["conditions"]["steer"]
        ax.text(
            group_x[r_idx],
            ymax - 0.03 * span,
            f"Steer: Δacc={st['delta_pp']:+.1f}pp, Δm={st['delta_margin']:+.2f} ({_format_p(st['delta_margin_p'])})",
            ha="center",
            va="top",
            fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#fafafa", edgecolor="#cfd8dc", alpha=0.95),
        )

    ax.axhline(0.0, color="#263238", lw=0.9, zorder=2)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=1)
    ax.set_ylim(ymin, ymax)
    ax.set_xticks(group_x)
    ax.set_xticklabels([REGIME_LABELS[r] for r in REGIMES], fontsize=9.4, fontweight="bold")
    ax.set_ylabel("Mediation of +1.5 v_B14 logit gain (%)", fontsize=10.0)
    ax.set_title(
        f"Stage 31E: All-Position Full-Sequence Q/K/V/KV Mediation on Pythia-6.9B "
        f"(n = {pythia_meta['n_confirmatory']}, {pythia_meta['n_subjects']} paired subjects, 95% CIs)",
        loc="left",
        fontweight="bold",
        fontsize=10.8,
    )
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.90), ncol=6, frameon=True, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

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

    mres = results["pythia"]
    shams = mres["sham_checks"]
    for sk in REQUIRED_SHAMS:
        check(shams.get(sk) is True, f"pythia: missing or failed bit-exact sham {sk}: {shams}")
    check(mres["all_shams_ok"], "pythia: all_shams_ok is False")

    pc = mres["per_case"]
    sids = pc["subject_ids"]
    n_cases = len(sids)
    check(n_cases >= 2 and n_cases % 2 == 0, f"invalid n_cases={n_cases}")
    for k in range(0, n_cases, 2):
        check(sids[k] == sids[k + 1], f"unpaired subjects at {k}: {sids[k]} vs {sids[k + 1]}")

    ok_nat = np.asarray(pc["native"]["ok"], dtype=np.float64)
    mg_nat = np.asarray(pc["native"]["margin"], dtype=np.float64)

    regimes_rep = {}
    for r_idx, reg in enumerate(REGIMES):
        reg_pc = pc["regimes"][reg]
        regimes_rep[reg] = _analyze_regime(
            reg, ok_nat, mg_nat, reg_pc["ok"], reg_pc["margin"], seed_offset=1000 * r_idx
        )

    # Write flat CSV across all regimes & conditions
    csv_rows = []
    for reg in REGIMES:
        rrep = regimes_rep[reg]
        for k in CONDITIONS:
            c = rrep["conditions"][k]
            csv_rows.append(dict(
                regime=reg,
                condition=k,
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
    write_csv(root / "qkv-allpos.csv", csv_rows)

    pythia_meta = dict(
        model_id=mres["model_id"],
        revision=mres["revision"],
        commit=mres["commit"],
        prompt_format=mres["prompt_format"],
        b_dial1=mres["b_dial1"],
        b_dial2=mres["b_dial2"],
        b_start=mres["b_start"],
        beta=mres["beta"],
        token_variant=mres["token_variant"],
        v_norm=mres["v_norm"],
        sel_inf_mis_acc=mres["sel_inf_mis_acc"],
        n_discovery=mres["n_discovery"],
        n_confirmatory=n_cases,
        n_subjects=n_cases // 2,
        mean_seq_len=mres["mean_seq_len"],
        mean_query_start_idx=mres["mean_query_start_idx"],
        mean_query_span_len=mres["mean_query_span_len"],
        top_heads=mres["top_heads"],
        rand_heads=mres["rand_heads"],
        arch_info=mres["arch_info"],
        sham_checks=shams,
    )

    _plot_grouped_bars(regimes_rep, pythia_meta, fig_path)

    report = dict(
        stage=plan["stage"],
        runtime=rt,
        all_shams_ok=results["all_shams_ok"],
        rotary_exactness_note=mres["arch_info"]["rotary_note"],
        pythia=pythia_meta,
        regimes=regimes_rep,
    )
    freeze(root / "report.json", report)

    files = (
        "plan.json",
        "raw/runtime.json",
        "raw/results.json",
        "qkv-allpos.csv",
        "report.json",
    )
    (root / "SHA256SUMS").write_text("".join(f"{digest(root / f)}  {f}\n" for f in files), encoding="ascii")
    sha = verify_sums(root)

    print(f"=== Stage 31E: All-Position Full-Sequence Q/K/V/KV Mediation ({rt['gpu']}, {rt['elapsed_seconds']}s, sha={sha[:16]}) ===")
    print(
        f"Pythia-6.9B ({mres['revision']}), n={n_cases} ({n_cases // 2} paired subjects), "
        f"B{mres['b_dial1']}->B{mres['b_dial2']}, sel={100*mres['sel_inf_mis_acc']:.1f}%, "
        f"mean_T={mres['mean_seq_len']:.1f}, mean_q_start={mres['mean_query_start_idx']:.1f}"
    )
    print(f"  Locked Top-7: {', '.join(mres['top_heads'])} | Rand-7: {', '.join(mres['rand_heads'])}")
    print(f"  RoPE note: {mres['arch_info']['rotary_note']}")

    for reg in REGIMES:
        rrep = regimes_rep[reg]
        print(f"\n--- {reg} (Q/Out={rrep['q_share_of_out_mediation_pct']:.1f}%, KV/Out={rrep['kv_share_of_out_mediation_pct']:.1f}%) ---")
        for k in CONDITIONS:
            c = rrep["conditions"][k]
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
        for ck, cv in rrep["contrasts"].items():
            print(
                f"  Contrast {ck:20s}: extra Δm={cv['extra_drop_margin']:+6.3f} "
                f"[{cv['extra_drop_margin_ci'][0]:+6.3f},{cv['extra_drop_margin_ci'][1]:+6.3f}] "
                f"(p={cv['extra_drop_margin_p']:.4f}) | extra Δpp={cv['extra_drop_pp']:+5.1f}pp (p={cv['extra_drop_pp_p']:.4f})"
            )
    return report


if __name__ == "__main__":
    analyze()
