"""Stage 31I analysis & report generator:
  All-Position Full-Sequence Q / K / V / KV Mediation Dissection on
  `Qwen/Qwen2.5-3B-Instruct [chat]` (Qwen2 GQA: 36L, 16 Q heads, 2 KV heads,
  B29..B36 exact post-`repeat_kv` per-head replay, `use_cache=False`, n = 64).

Verifies SHA-256 checksums and all 7 bit-exact `torch.equal` shams (including
wrapped attention `mode=None` vs stock `Qwen2Attention.forward`), computes
20,000-draw subject-level bootstrap 95% CIs and 50,000-draw paired sign-flip
permutation p-values per regime (`R1_last`, `R2_all_pos`, `R3_query_span`) plus
key contrasts (`Q_vs_K`, `Q_vs_V`, `KV_vs_Q`, `Top_Q_vs_Rand_Q`,
`Top_Out_vs_Rand_Out`, `Q_vs_Out`), and writes:
  - `outputs/phase31/31i/qkv-qwen-31i.csv`
  - `outputs/phase31/31i/summary.json`
  - `outputs/phase31/31i/report.md`
  - `outputs/phase31/31i/SHA256SUMS` (verified via `verify_sums`)
  - `phase31/figures/phase31i-qkv-qwen.png` (matching Stage 31E grouped bar style)
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase24.edges_report import write_csv
from phase24.prepare import check, digest, read, verify_sums
from phase25.prepare import freeze
from .qkv_qwen_31i import CONDITIONS, REGIMES, ROOT, STEERED_CONDITIONS

FIG_PATH = Path("phase31/figures/phase31i-qkv-qwen.png")

FREEZE_KEYS = (
    "freeze_Top8_Out",
    "freeze_Top8_Q",
    "freeze_Top8_K",
    "freeze_Top8_V",
    "freeze_Top8_KV",
    "freeze_Rand8_Out",
    "freeze_Rand8_Q",
)
PLOT_KEYS = (
    ("freeze_Top8_Out", "Full Out"),
    ("freeze_Top8_Q", "Q Only"),
    ("freeze_Top8_K", "K Only"),
    ("freeze_Top8_V", "V Only"),
    ("freeze_Top8_KV", "KV Only"),
    ("freeze_Rand8_Q", "Rand Q"),
)
REGIME_LABELS = {
    "R1_last": "R1: Last Token Only\n(T-1 only)",
    "R2_all_pos": "R2: All Positions\n(0..T-1, K & V steered)",
    "R3_query_span": "R3: Final Query Span\n(Item: .. T-1)",
}
REQUIRED_SHAMS = (
    "wrapped_noop_vs_stock",
    "fullseq_zero",
    "freeze_Out_zero",
    "freeze_Q_zero",
    "freeze_K_zero",
    "freeze_V_zero",
    "freeze_KV_zero",
)


def paired_subject_stats(vals, seed=319401, n_boot=20000, n_perm=50000):
    """Subject-level bootstrap 95% CI (20k) and paired sign-flip p-value (50k)."""
    x = np.asarray(vals, dtype=np.float64)
    n = int(x.size)
    check(n >= 2, f"expected n >= 2 subjects, got {n}")
    check(np.isfinite(x).all(), "finite subject values")

    rng = np.random.default_rng(seed)
    boot = rng.integers(0, n, (n_boot, n))
    ci = np.quantile(x[boot].mean(axis=1), [0.025, 0.975]).tolist()

    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    p = float((np.abs((signs * x).mean(axis=1)) >= abs(x.mean()) - 1e-14).mean())
    return dict(
        mean=float(x.mean()),
        se=float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
        ci=[float(ci[0]), float(ci[1])],
        p=p,
        n_subjects=n,
        positive_subjects=int((x > 0).sum()),
        negative_subjects=int((x < 0).sum()),
    )


def mediation_pct_stats(d_freeze, d_steer, seed=319402, n_boot=20000):
    """Subject-level ratio bootstrap 95% CI for mediation % = 100 * (1 - E[d_freeze] / E[d_steer])."""
    xf = np.asarray(d_freeze, dtype=np.float64)
    xs = np.asarray(d_steer, dtype=np.float64)
    check(xf.size == xs.size and xf.size >= 2, "paired arrays length match")
    n = int(xf.size)

    denom = float(xs.mean())
    point = float(100.0 * (1.0 - float(xf.mean()) / denom)) if abs(denom) > 1e-8 else 0.0

    rng = np.random.default_rng(seed)
    boot = rng.integers(0, n, (n_boot, n))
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
        n_subjects=n,
    )


def _analyze_regime(reg_name, ok_nat, mg_nat, reg_ok, reg_mg, seed_offset=0):
    n_subj = int(ok_nat.size)
    ok_st = np.asarray(reg_ok["steer_only"], dtype=np.float64)
    mg_st = np.asarray(reg_mg["steer_only"], dtype=np.float64)
    d_ok_st = ok_st - ok_nat
    d_mg_st = mg_st - mg_nat

    conditions = {}
    conditions["native"] = dict(
        acc=float(ok_nat.mean()),
        delta_pp=0.0,
        delta_pp_ci=[0.0, 0.0],
        delta_pp_p=1.0,
        mean_margin=float(mg_nat.mean()),
        delta_margin=0.0,
        delta_margin_ci=[0.0, 0.0],
        delta_margin_p=1.0,
        n_subjects=n_subj,
    )

    for idx_k, k in enumerate(STEERED_CONDITIONS):
        ok_k = np.asarray(reg_ok[k], dtype=np.float64)
        mg_k = np.asarray(reg_mg[k], dtype=np.float64)
        d_ok = ok_k - ok_nat
        d_mg = mg_k - mg_nat

        st_acc = paired_subject_stats(100.0 * d_ok, seed=319400 + seed_offset + 10 * idx_k + 1)
        st_mg = paired_subject_stats(d_mg, seed=319400 + seed_offset + 10 * idx_k + 2)

        entry = dict(
            acc=float(ok_k.mean()),
            delta_pp=float(100.0 * d_ok.mean()),
            delta_pp_ci=st_acc["ci"],
            delta_pp_p=st_acc["p"],
            mean_margin=float(mg_k.mean()),
            delta_margin=float(d_mg.mean()),
            delta_margin_ci=st_mg["ci"],
            delta_margin_p=st_mg["p"],
            n_subjects=n_subj,
        )

        if k in FREEZE_KEYS:
            med_mg = mediation_pct_stats(d_mg, d_mg_st, seed=319600 + seed_offset + 10 * idx_k + 1)
            med_acc = mediation_pct_stats(d_ok, d_ok_st, seed=319600 + seed_offset + 10 * idx_k + 2)
            blk_mg = paired_subject_stats(mg_st - mg_k, seed=319600 + seed_offset + 10 * idx_k + 3)
            blk_acc = paired_subject_stats(100.0 * (ok_st - ok_k), seed=319600 + seed_offset + 10 * idx_k + 4)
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
        st_m = paired_subject_stats(mg_b - mg_a, seed=cseed + 1)
        st_a = paired_subject_stats(100.0 * (ok_b - ok_a), seed=cseed + 2)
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
        Q_vs_K=_contrast("freeze_Top8_Q", "freeze_Top8_K", 319800 + seed_offset),
        Q_vs_V=_contrast("freeze_Top8_Q", "freeze_Top8_V", 319810 + seed_offset),
        KV_vs_Q=_contrast("freeze_Top8_KV", "freeze_Top8_Q", 319820 + seed_offset),
        Top_Q_vs_Rand_Q=_contrast("freeze_Top8_Q", "freeze_Rand8_Q", 319830 + seed_offset),
        Top_Out_vs_Rand_Out=_contrast("freeze_Top8_Out", "freeze_Rand8_Out", 319840 + seed_offset),
        Q_vs_Out=_contrast("freeze_Top8_Q", "freeze_Top8_Out", 319850 + seed_offset),
    )

    out_med = conditions["freeze_Top8_Out"]["mediation_pct"]
    q_med = conditions["freeze_Top8_Q"]["mediation_pct"]
    kv_med = conditions["freeze_Top8_KV"]["mediation_pct"]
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


def _plot_grouped_bars(regimes_rep, qwen_meta, fig_path):
    """Grouped bar chart matching Stage 31E's exact visual style."""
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

    for r_idx, reg in enumerate(REGIMES):
        st = regimes_rep[reg]["conditions"]["steer_only"]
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
    ax.set_ylabel(f"Mediation of +{qwen_meta['beta']:.1f} v_B{qwen_meta['b_dial2']} logit gain (%)", fontsize=10.0)
    ax.set_title(
        f"Stage 31I: All-Position Full-Sequence Q/K/V/KV Mediation on Qwen2.5-3B-Instruct [chat] "
        f"(GQA 16Q/2KV, n = {qwen_meta['n_confirmatory']}, 95% CIs)",
        loc="left",
        fontweight="bold",
        fontsize=10.5,
    )
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.90), ncol=6, frameon=True, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _render_report_md(summary, rt):
    qm = summary["qwen"]
    lines = [
        "# Stage 31I: All-Position Full-Sequence Q / K / V / KV Mediation on Qwen2.5-3B-Instruct [chat]",
        "",
        "## Overview",
        f"- **Model**: `{qm['model_id']}` (`{qm['prompt_format']}`, Qwen2 GQA: `{qm['arch_info']['num_layers']}L`, "
        f"`{qm['arch_info']['num_q_heads']}` Q heads, `{qm['arch_info']['num_kv_heads']}` KV heads, "
        f"`head_dim={qm['arch_info']['head_dim']}`)",
        f"- **Circuit**: Dial 1 = `B{qm['b_dial1']}` (Selector acc = `{100*qm['sel_inf_mis_acc']:.1f}%`), "
        f"Dial 2 = `B{qm['b_dial2']}` (`beta={qm['beta']:+.1f}`, `||v_B{qm['b_dial2']}||={qm['v_norm']:.3f}`), "
        f"downstream replay = `B{qm['b_start']}..B{qm['arch_info']['num_layers']}` (`use_cache=False`)",
        f"- **Locked Top-8 Heads (discovery `n={qm['n_discovery']}`)**: `{', '.join(qm['top_heads'])}`",
        f"- **Disjoint Rand-8 Control Heads**: `{', '.join(qm['rand_heads'])}`",
        f"- **Confirmatory Set**: `n = {qm['n_confirmatory']}` unopened subjects "
        f"(mean `T = {qm['mean_seq_len']:.1f}`, mean query start = `{qm['mean_query_start_idx']:.1f}`, "
        f"mean query span = `{qm['mean_query_span_len']:.1f}` tokens)",
        f"- **Runtime**: `{rt['gpu']}`, `{rt['dtype']}`, `{rt['elapsed_seconds']}s` "
        f"(PyTorch `{rt['torch_version']}`, Transformers `{rt['transformers_version']}`)",
        f"- **Bit-Exact Shams**: ALL `{len(qm['sham_checks'])}/{len(REQUIRED_SHAMS)}` passed (`torch.equal`, "
        f"max abs diff = `{max(qm['sham_max_abs_diff'].values()):.1e}`)",
        "",
        "## GQA Per-Head Post-`repeat_kv` Exactness",
        f"> {qm['arch_info']['intervention_design']}",
        "",
    ]

    for reg in REGIMES:
        rrep = summary["regimes"][reg]
        lines.extend([
            f"## Regime `{reg}` (Q/Out = `{rrep['q_share_of_out_mediation_pct']:.1f}%`, "
            f"KV/Out = `{rrep['kv_share_of_out_mediation_pct']:.1f}%`)",
            "",
            "| Condition | Acc (%) | ΔAcc (pp) | ΔMargin [95% CI] | p (ΔMargin) | Mediation (%) [95% CI] |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for k in CONDITIONS:
            c = rrep["conditions"][k]
            med_s = (
                f"{c['mediation_pct']:.1f}% [{c['mediation_pct_ci'][0]:.1f}, {c['mediation_pct_ci'][1]:.1f}]"
                if "mediation_pct" in c else "—"
            )
            lines.append(
                f"| `{k}` | {100*c['acc']:.1f}% | {c['delta_pp']:+.1f} | "
                f"{c['delta_margin']:+.3f} [{c['delta_margin_ci'][0]:+.3f}, {c['delta_margin_ci'][1]:+.3f}] | "
                f"{c['delta_margin_p']:.4f} | {med_s} |"
            )
        lines.extend([
            "",
            "**Key Paired Contrasts (50k sign-flip p-values, 20k bootstrap 95% CIs):**",
            "",
            "| Contrast | Extra Drop ΔMargin [95% CI] | p (ΔMargin) | Extra Drop Δpp | p (Δpp) |",
            "|---|---:|---:|---:|---:|",
        ])
        for ck, cv in rrep["contrasts"].items():
            lines.append(
                f"| `{ck}` (`{cv['lhs']}` vs `{cv['rhs']}`) | "
                f"{cv['extra_drop_margin']:+.3f} [{cv['extra_drop_margin_ci'][0]:+.3f}, {cv['extra_drop_margin_ci'][1]:+.3f}] | "
                f"{cv['extra_drop_margin_p']:.4f} | {cv['extra_drop_pp']:+.1f}pp | {cv['extra_drop_pp_p']:.4f} |"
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
    check(results["all_shams_ok"], "all bit-exact shams passed")

    mres = results["qwen"]
    shams = mres["sham_checks"]
    for sk in REQUIRED_SHAMS:
        check(shams.get(sk) is True, f"qwen: missing or failed bit-exact sham {sk}: {shams}")
    check(mres["all_shams_ok"], "qwen: all_shams_ok is False")

    pc = mres["per_case"]
    sids = pc["subject_ids"]
    n_subj = len(sids)
    check(n_subj >= 2, f"invalid n_subjects={n_subj}")
    check(len(set(sids)) == n_subj, "confirmatory subject_ids must be unique")

    ok_nat = np.asarray(pc["native"]["ok"], dtype=np.float64)
    mg_nat = np.asarray(pc["native"]["margin"], dtype=np.float64)

    regimes_rep = {}
    for r_idx, reg in enumerate(REGIMES):
        reg_pc = pc["regimes"][reg]
        regimes_rep[reg] = _analyze_regime(
            reg, ok_nat, mg_nat, reg_pc["ok"], reg_pc["margin"], seed_offset=1000 * r_idx
        )

    csv_rows = []
    for reg in REGIMES:
        rrep = regimes_rep[reg]
        for k in CONDITIONS:
            c = rrep["conditions"][k]
            csv_rows.append(dict(
                regime=reg,
                condition=k,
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
    write_csv(root / "qkv-qwen-31i.csv", csv_rows)

    qwen_meta = dict(
        model_id=mres["model_id"],
        prompt_format=mres["prompt_format"],
        b_dial1=mres["b_dial1"],
        b_dial2=mres["b_dial2"],
        b_start=mres["b_start"],
        beta=mres["beta"],
        token_variant=mres["token_variant"],
        v_norm=mres["v_norm"],
        sel_inf_mis_acc=mres["sel_inf_mis_acc"],
        n_discovery=mres["n_discovery"],
        n_confirmatory=n_subj,
        mean_seq_len=mres["mean_seq_len"],
        mean_query_start_idx=mres["mean_query_start_idx"],
        mean_query_span_len=mres["mean_query_span_len"],
        top_heads=mres["top_heads"],
        rand_heads=mres["rand_heads"],
        arch_info=mres["arch_info"],
        sham_checks=shams,
        sham_max_abs_diff=mres["sham_max_abs_diff"],
    )

    _plot_grouped_bars(regimes_rep, qwen_meta, fig_path)

    summary = dict(
        stage=plan["stage"],
        runtime=rt,
        all_shams_ok=results["all_shams_ok"],
        qwen=qwen_meta,
        regimes=regimes_rep,
    )
    freeze(root / "summary.json", summary)
    (root / "report.md").write_text(_render_report_md(summary, rt), encoding="utf8")

    files = (
        "plan.json",
        "raw/runtime.json",
        "raw/results.json",
        "qkv-qwen-31i.csv",
        "summary.json",
        "report.md",
    )
    (root / "SHA256SUMS").write_text("".join(f"{digest(root / f)}  {f}\n" for f in files), encoding="ascii")
    sha = verify_sums(root)

    print(
        f"=== Stage 31I: Qwen2.5-3B-Instruct [chat] All-Position Q/K/V/KV Mediation "
        f"({rt['gpu']}, {rt['elapsed_seconds']}s, sha={sha[:16]}) ==="
    )
    print(
        f"Qwen GQA, n={n_subj}, B{mres['b_dial1']}->B{mres['b_dial2']}, "
        f"sel={100*mres['sel_inf_mis_acc']:.1f}%, Top-8={','.join(mres['top_heads'])}"
    )
    for reg in REGIMES:
        rrep = regimes_rep[reg]
        print(
            f"  {reg:14s}: steer Δm={rrep['conditions']['steer_only']['delta_margin']:+.3f} | "
            f"Med% Out={rrep['conditions']['freeze_Top8_Out']['mediation_pct']:.1f}% "
            f"Q={rrep['conditions']['freeze_Top8_Q']['mediation_pct']:.1f}% "
            f"K={rrep['conditions']['freeze_Top8_K']['mediation_pct']:.1f}% "
            f"V={rrep['conditions']['freeze_Top8_V']['mediation_pct']:.1f}% "
            f"KV={rrep['conditions']['freeze_Top8_KV']['mediation_pct']:.1f}% "
            f"RandQ={rrep['conditions']['freeze_Rand8_Q']['mediation_pct']:.1f}%"
        )
    return summary


if __name__ == "__main__":
    analyze()
