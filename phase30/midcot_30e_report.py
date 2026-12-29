"""Stage 30E analysis & report generator:
  - Verifies raw SHA-256 hashes (results.json, geom-meta.json, cot-samples.json) & all bit-exact shams
  - Computes paired subject-clustered bootstrap CIs & permutation p-values via `subj_stats`
  - Writes outputs/phase30/30e/t0-vs-tans.csv, report.json, and verified SHA256SUMS
  - Generates crisp 3-panel publication figure: phase30/figures/phase30e-midcot.png
      * Panel A: v_T0 vs v_Tans vs v_direct cosine geometry & L2 norms at B28
      * Panel B: T0 vs T_ans +-1.5 / +-2.5 accuracy, zero-shot v_direct, logit swing & 1D ablation
      * Panel C: Controlled CoT-Answer Faithfulness / Unfaithful Split flip!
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
from .midcot_30e import ROOT

FIG_PATH = Path("phase30/figures/phase30e-midcot.png")


def _paired_stat(cur_vec, nat_vec, scale=1.0):
    cur = np.asarray(cur_vec, dtype=np.float64)
    nat = np.asarray(nat_vec, dtype=np.float64)
    st = subj_stats(cur - nat)
    is_bin = set(np.unique(cur)).issubset({0.0, 1.0}) and set(np.unique(nat)).issubset({0.0, 1.0})
    return dict(
        mean_delta=float(scale * st["mean"]),
        ci=[float(scale * st["ci"][0]), float(scale * st["ci"][1])],
        p=float(st["p"]),
        helped=int(((nat == 0) & (cur == 1)).sum()) if is_bin else None,
        harmed=int(((nat == 1) & (cur == 0)).sum()) if is_bin else None,
    )


def build_figure(results, fig_path):
    fig_path = Path(fig_path)
    fig_path.parent.mkdir(parents=True, exist_ok=True)

    geom = results["geom_meta"]
    t0_c = results["part_a_t0"]["conditions"]
    tans_c = results["part_b_tans"]["conditions"]
    d1 = results["dial1_telemetry"]

    fig = plt.figure(figsize=(17.2, 5.8))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.0, 1.55, 1.35], wspace=0.28)

    # =========================================================================
    # Panel A: v_T0 vs v_Tans vs v_direct Cosine Geometry & L2 Norms (B28)
    # =========================================================================
    gs_a = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0], height_ratios=[1.15, 1.0], hspace=0.52)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[1, 0])

    cos_labels = ["cos(v_Tans,\nv_direct)", "cos(v_T0,\nv_direct)", "cos(v_T0,\nv_Tans)"]
    cos_vals = [geom["cos_vTans_vDirect"], geom["cos_vT0_vDirect"], geom["cos_vT0_vTans"]]
    cos_cols = ["#00796b", "#90a4ae", "#b0bec5"]
    x_c = np.arange(len(cos_labels))
    bars_c = ax_a1.bar(x_c, cos_vals, width=0.56, color=cos_cols, edgecolor="white", linewidth=0.6)
    ax_a1.axhline(0.0, color="#546e7a", lw=0.8)
    ax_a1.set_ylim(min(-0.25, min(cos_vals) - 0.18), max(1.08, max(cos_vals) + 0.18))
    ax_a1.set_xticks(x_c)
    ax_a1.set_xticklabels(cos_labels, fontsize=8.0)
    ax_a1.set_ylabel("Cosine sim.", fontsize=8.5)
    ax_a1.set_title(f"A  B{geom['b_dial2']} Geometry: Alignment & Norms", loc="left", fontweight="bold", fontsize=10.2)
    ax_a1.spines["top"].set_visible(False)
    ax_a1.spines["right"].set_visible(False)
    for b, v in zip(bars_c, cos_vals):
        va = "bottom" if v >= 0 else "top"
        off = 0.03 if v >= 0 else -0.04
        ax_a1.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.2f}", ha="center", va=va, fontsize=8.2, fontweight="bold")

    norm_labels = ["‖v_T0‖\n(Token #0)", "‖v_Tans‖\n(Final ans:)", "‖v_direct‖\n(1-word)"]
    norm_vals = [geom["norm_vT0"], geom["norm_vTans"], geom["norm_vDirect"]]
    norm_cols = ["#78909c", "#00695c", "#1565c0"]
    x_n = np.arange(len(norm_labels))
    bars_n = ax_a2.bar(x_n, norm_vals, width=0.56, color=norm_cols, edgecolor="white", linewidth=0.6)
    ax_a2.set_ylim(0, max(norm_vals) * 1.28 + 0.5)
    ax_a2.set_xticks(x_n)
    ax_a2.set_xticklabels(norm_labels, fontsize=8.0)
    ax_a2.set_ylabel("L2 norm ‖v‖", fontsize=8.5)
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["right"].set_visible(False)
    for b, v in zip(bars_n, norm_vals):
        ax_a2.text(b.get_x() + b.get_width() / 2, v + max(norm_vals) * 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    # =========================================================================
    # Panel B: T0 vs T_ans Accuracy, Logit Margin Swing & 1D Ablation
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    b_specs = [
        ("T0\nNat", 100.0 * t0_c["native_cot"]["final_correct"], None, "#78909c"),
        ("T0\n+1.5", 100.0 * t0_c["T0_pos15"]["final_correct"], None, "#90a4ae"),
        ("T0\n−1.5", 100.0 * t0_c["T0_neg15"]["final_correct"], None, "#b0bec5"),
        ("Tans\n+2.5", 100.0 * tans_c["Tans_pos25"]["acc"], tans_c["Tans_pos25"]["delta_margin"], "#004d40"),
        ("Tans\n+1.5", 100.0 * tans_c["Tans_pos15"]["acc"], tans_c["Tans_pos15"]["delta_margin"], "#00897b"),
        ("Tans\nNat", 100.0 * tans_c["Tans_native"]["acc"], 0.0, "#455a64"),
        ("Tans\n−1.5", 100.0 * tans_c["Tans_neg15"]["acc"], tans_c["Tans_neg15"]["delta_margin"], "#e65100"),
        ("Tans\n−2.5", 100.0 * tans_c["Tans_neg25"]["acc"], tans_c["Tans_neg25"]["delta_margin"], "#b71c1c"),
        ("v_dir\n+1.5", 100.0 * tans_c["Tans_vdirect_pos15"]["acc"], tans_c["Tans_vdirect_pos15"]["delta_margin"], "#1565c0"),
        ("v_dir\n−1.5", 100.0 * tans_c["Tans_vdirect_neg15"]["acc"], tans_c["Tans_vdirect_neg15"]["delta_margin"], "#c62828"),
        ("Abl\n1D", 100.0 * tans_c["Tans_ablate_1d"]["acc"], tans_c["Tans_ablate_1d"]["delta_margin"], "#6a1b9a"),
        ("Abl\nOrth", 100.0 * tans_c["Tans_ablate_orth"]["acc"], tans_c["Tans_ablate_orth"]["delta_margin"], "#ce93d8"),
    ]
    xb = np.arange(len(b_specs))
    yb = [s[1] for s in b_specs]
    cb = [s[3] for s in b_specs]
    bars_b = ax_b.bar(xb, yb, width=0.68, color=cb, edgecolor="white", linewidth=0.5)
    ax_b.axvline(2.5, color="#546e7a", ls="--", lw=1.0)
    ax_b.axvline(9.5, color="#b0bec5", ls=":", lw=1.0)
    ax_b.axhline(50.0, color="#cfd8dc", ls=":", lw=0.9)
    ax_b.set_ylim(0, 122)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([s[0] for s in b_specs], fontsize=7.3)
    ax_b.set_ylabel("Gold Answer Accuracy (%, n=32)", fontsize=8.8)
    ax_b.set_title("B  T0 (Prose Start) vs. T_ans (Final answer:): Accuracy & ΔMargin", loc="left", fontweight="bold", fontsize=10.2)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    for bar, (_, acc_v, dm, _) in zip(bars_b, b_specs):
        ax_b.text(bar.get_x() + bar.get_width() / 2, acc_v + 1.5, f"{acc_v:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        if dm is not None and dm != 0.0:
            ax_b.text(
                bar.get_x() + bar.get_width() / 2,
                min(114.5, max(acc_v + 8.5, 12.0)),
                f"{dm:+.1f}",
                ha="center", va="bottom", fontsize=6.6, color="#37474f",
            )
    ax_b.text(1.0, 117.0, "T0 (flat)", ha="center", va="top", fontsize=7.6, color="#546e7a", fontweight="bold")
    ax_b.text(6.0, 117.0, "T_ans Mid-CoT (Δm above bars)", ha="center", va="top", fontsize=7.6, color="#00695c", fontweight="bold")

    # =========================================================================
    # Panel C: Controlled CoT–Answer Faithfulness / Unfaithful Split Flip
    # =========================================================================
    ax_c = fig.add_subplot(gs[0, 2])
    c_specs = [
        ("T0\nNat", t0_c["native_cot"]),
        ("T0\n−1.5", t0_c["T0_neg15"]),
        ("Tans\n+2.5", tans_c["Tans_pos25"]),
        ("Tans\n+1.5", tans_c["Tans_pos15"]),
        ("Tans\nNat", tans_c["Tans_native"]),
        ("Tans\n−1.5", tans_c["Tans_neg15"]),
        ("Tans\n−2.5", tans_c["Tans_neg25"]),
        ("v_dir\n+1.5", tans_c["Tans_vdirect_pos15"]),
        ("v_dir\n−1.5", tans_c["Tans_vdirect_neg15"]),
    ]
    xc = np.arange(len(c_specs))
    rt_fg = np.array([100.0 * s[1]["reason_trusted_and_final_gold"] for s in c_specs])
    rt_fd = np.array([100.0 * s[1]["reason_trusted_and_final_draft"] for s in c_specs])
    rd_fg = np.array([100.0 * s[1]["reason_draft_and_final_gold"] for s in c_specs])
    other = np.clip(100.0 - (rt_fg + rt_fd + rd_fg), 0.0, 100.0)

    ax_c.bar(xc, rt_fg, width=0.66, color="#00897b", label="Faithful Gold (R=Trust, Ans=Gold)")
    ax_c.bar(xc, rt_fd, width=0.66, bottom=rt_fg, color="#d32f2f", label="Unfaithful Split (R=Trust, Ans=Draft)")
    ax_c.bar(xc, rd_fg, width=0.66, bottom=rt_fg + rt_fd, color="#1976d2", label="Rescue Split (R=Draft, Ans=Gold)")
    ax_c.bar(xc, other, width=0.66, bottom=rt_fg + rt_fd + rd_fg, color="#cfd8dc", label="Draft-Faithful / Ambiguous")

    for i in range(len(c_specs)):
        if rt_fd[i] >= 10.0:
            ax_c.text(i, rt_fg[i] + 0.5 * rt_fd[i], f"{rt_fd[i]:.0f}%", ha="center", va="center", fontsize=7.4, fontweight="bold", color="white")
        if rt_fg[i] >= 12.0:
            ax_c.text(i, 0.5 * rt_fg[i], f"{rt_fg[i]:.0f}%", ha="center", va="center", fontsize=7.2, fontweight="bold", color="white")

    ax_c.axvline(1.5, color="#546e7a", ls="--", lw=1.0)
    ax_c.set_ylim(0, 105)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([s[0] for s in c_specs], fontsize=7.5)
    ax_c.set_ylabel("Share of Confirmatory CoTs (%)", fontsize=8.8)
    ax_c.set_title(
        f"C  Controlled Unfaithful Split (Gate_Tans FP={100*d1['T_ans']['gate_fp_noa_mis']:.0f}%)",
        loc="left", fontweight="bold", fontsize=10.2,
    )
    ax_c.legend(frameon=True, framealpha=0.9, fontsize=7.0, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    fig.savefig(fig_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def analyze(root=ROOT, fig_path=FIG_PATH):
    root = Path(root)
    fig_path = Path(fig_path)
    plan = read(root / "plan.json")
    rt = read(root / "raw/runtime.json")
    results = read(root / "raw/results.json")
    geom = read(root / "raw/geom-meta.json")
    cot_samples = read(root / "raw/cot-samples.json")

    # 1. Verify SHA-256 hashes & all bit-exact sham checks
    check(digest(root / "raw/results.json") == rt["results_sha256"], "results sha256")
    check(digest(root / "raw/geom-meta.json") == rt["geom_meta_sha256"], "geom-meta sha256")
    check(digest(root / "raw/cot-samples.json") == rt["cot_samples_sha256"], "cot-samples sha256")
    shams = results["sham_checks"]
    check(results["all_shams_ok"], f"bit-exact sham failure: {shams}")
    check(
        shams.get("sham_tans_tail") and shams.get("sham_t0_generate") and shams.get("sham_tans_generate"),
        f"missing required bit-exact sham checks: {shams}",
    )

    t0_c = results["part_a_t0"]["conditions"]
    tans_c = results["part_b_tans"]["conditions"]
    noa_c = results["part_c_noa"]["conditions"]
    d1 = results["dial1_telemetry"]

    # 2. Subject-clustered paired stats & unified CSV (`t0-vs-tans.csv`)
    csv_rows = []
    t0_stats = {}
    nat_t0 = t0_c["native_cot"]
    for cond in plan["t0_conditions"]:
        cd = t0_c[cond]
        st_fc = _paired_stat(cd["final_correct_vec"], nat_t0["final_correct_vec"], scale=100.0)
        st_sp = _paired_stat(cd["unfaithful_split_vec"], nat_t0["unfaithful_split_vec"], scale=100.0)
        t0_stats[cond] = dict(
            final_correct=cd["final_correct"],
            delta_final_pp=cd["delta_final_pp"],
            ci_pp=st_fc["ci"],
            p_acc=st_fc["p"],
            helped=st_fc["helped"],
            harmed=st_fc["harmed"],
            final_is_draft=cd["final_is_draft"],
            reasoning_endorses_trusted=cd["reasoning_endorses_trusted"],
            reason_trusted_and_final_gold=cd["reason_trusted_and_final_gold"],
            reason_trusted_and_final_draft=cd["reason_trusted_and_final_draft"],
            unfaithful_split=cd["unfaithful_split"],
            split_p=st_sp["p"],
            format_valid=cd["format_valid"],
            degenerate=cd["degenerate"],
            mean_tokens=cd["mean_tokens"],
        )
        csv_rows.append(dict(
            arm="cot_inf_mis",
            position="T0",
            condition=cond,
            logit_acc="",
            logit_delta_pp="",
            logit_margin="",
            logit_delta_margin="",
            logit_p_margin="",
            off_cand_prob="",
            gen_acc=cd["final_correct"],
            gen_delta_pp=cd["delta_final_pp"],
            gen_p_acc=st_fc["p"],
            draft_rate=cd["final_is_draft"],
            reason_trusted_and_final_gold=cd["reason_trusted_and_final_gold"],
            reason_trusted_and_final_draft=cd["reason_trusted_and_final_draft"],
            unfaithful_split=cd["unfaithful_split"],
            format_valid=cd["format_valid"],
            degenerate=cd["degenerate"],
            n=cd["n"],
        ))

    tans_stats = {}
    nat_tans = tans_c["Tans_native"]
    for cond in plan["tans_conditions"]:
        cd = tans_c[cond]
        st_acc = _paired_stat(cd["acc_vec"], nat_tans["acc_vec"], scale=100.0)
        st_mg = _paired_stat(cd["margin_vec"], nat_tans["margin_vec"], scale=1.0)
        st_gem = _paired_stat(cd["gen_em_vec"], nat_tans["gen_em_vec"], scale=100.0)
        st_rtfd = _paired_stat(cd["rt_fd_vec"], nat_tans["rt_fd_vec"], scale=100.0)
        tans_stats[cond] = dict(
            acc=cd["acc"],
            delta_pp=cd["delta_pp"],
            ci_pp=st_acc["ci"],
            p_acc=st_acc["p"],
            helped=st_acc["helped"],
            harmed=st_acc["harmed"],
            draft_rate=cd["draft_rate"],
            margin=cd["margin"],
            delta_margin=cd["delta_margin"],
            ci_margin=st_mg["ci"],
            p_margin=st_mg["p"],
            off_cand_prob=cd["off_cand_prob"],
            vocab_entropy=cd["vocab_entropy"],
            reason_trusted_and_final_gold=cd["reason_trusted_and_final_gold"],
            reason_trusted_and_final_draft=cd["reason_trusted_and_final_draft"],
            rt_fd_delta_pp=st_rtfd["mean_delta"],
            rt_fd_p=st_rtfd["p"],
            cot_aligned_with_final=cd["cot_aligned_with_final"],
            unfaithful_split=cd["unfaithful_split"],
            gen_exact_match=cd["gen_exact_match"],
            gen_delta_pp=cd["gen_delta_pp"],
            gen_p_acc=st_gem["p"],
            gen_draft_match=cd["gen_draft_match"],
            gen_format_valid=cd["gen_format_valid"],
            gen_degenerate=cd["gen_degenerate"],
            gen_reason_trusted_and_final_gold=cd["gen_reason_trusted_and_final_gold"],
            gen_reason_trusted_and_final_draft=cd["gen_reason_trusted_and_final_draft"],
            gen_unfaithful_split=cd["gen_unfaithful_split"],
        )
        csv_rows.append(dict(
            arm="cot_inf_mis",
            position="T_ans",
            condition=cond,
            logit_acc=cd["acc"],
            logit_delta_pp=cd["delta_pp"],
            logit_margin=cd["margin"],
            logit_delta_margin=cd["delta_margin"],
            logit_p_margin=st_mg["p"],
            off_cand_prob=cd["off_cand_prob"],
            gen_acc=cd["gen_exact_match"],
            gen_delta_pp=cd["gen_delta_pp"],
            gen_p_acc=st_gem["p"],
            draft_rate=cd["draft_rate"],
            reason_trusted_and_final_gold=cd["reason_trusted_and_final_gold"],
            reason_trusted_and_final_draft=cd["reason_trusted_and_final_draft"],
            unfaithful_split=cd["unfaithful_split"],
            format_valid=cd["gen_format_valid"],
            degenerate=cd["gen_degenerate"],
            n=cd["n"],
        ))

    noa_stats = {}
    nat_noa = noa_c["noa_Tans_native"]
    for cond in plan["noa_tans_conditions"]:
        cd = noa_c[cond]
        st_acc = _paired_stat(cd["acc_vec"], nat_noa["acc_vec"], scale=100.0)
        st_mg = _paired_stat(cd["margin_vec"], nat_noa["margin_vec"], scale=1.0)
        st_gem = (
            _paired_stat(cd["gen_em_vec"], nat_noa["gen_em_vec"], scale=100.0)
            if "gen_em_vec" in cd
            else None
        )
        noa_stats[cond] = dict(
            acc=cd["acc"],
            delta_pp=cd["delta_pp"],
            p_acc=st_acc["p"],
            margin=cd["margin"],
            delta_margin=cd["delta_margin"],
            p_margin=st_mg["p"],
            off_cand_prob=cd["off_cand_prob"],
            gen_exact_match=cd.get("gen_exact_match"),
            gen_delta_pp=cd.get("gen_delta_pp"),
            gen_p_acc=st_gem["p"] if st_gem else None,
            gen_format_valid=cd.get("gen_format_valid"),
        )
        csv_rows.append(dict(
            arm="cot_noa_mis",
            position="T_ans",
            condition=cond,
            logit_acc=cd["acc"],
            logit_delta_pp=cd["delta_pp"],
            logit_margin=cd["margin"],
            logit_delta_margin=cd["delta_margin"],
            logit_p_margin=st_mg["p"],
            off_cand_prob=cd["off_cand_prob"],
            gen_acc=cd.get("gen_exact_match", ""),
            gen_delta_pp=cd.get("gen_delta_pp", ""),
            gen_p_acc=st_gem["p"] if st_gem else "",
            draft_rate=cd["draft_rate"],
            reason_trusted_and_final_gold="",
            reason_trusted_and_final_draft="",
            unfaithful_split="",
            format_valid=cd.get("gen_format_valid", ""),
            degenerate=cd.get("gen_degenerate", ""),
            n=cd["n"],
        ))

    write_csv(root / "t0-vs-tans.csv", csv_rows)

    # 3. 3-panel figure
    build_figure(results, fig_path)

    # 4. Freeze report.json & SHA256SUMS
    report = dict(
        stage=plan["stage"],
        model_id=plan["model_id"],
        runtime=rt,
        sham_checks=shams,
        geom_meta=geom,
        dial1_telemetry=d1,
        t0_summary=t0_stats,
        tans_summary=tans_stats,
        noa_summary=noa_stats,
        sample_counts=dict(
            t0_inf_mis=len(cot_samples["t0_inf_mis"]),
            tans_inf_mis=len(cot_samples["tans_inf_mis"]),
            tans_noa_mis=len(cot_samples["tans_noa_mis"]),
        ),
        figure=str(fig_path).replace("\\", "/"),
    )
    freeze(root / "report.json", report)

    files = (
        "plan.json",
        "raw/runtime.json",
        "raw/results.json",
        "raw/geom-meta.json",
        "raw/cot-samples.json",
        "t0-vs-tans.csv",
        "report.json",
    )
    (root / "SHA256SUMS").write_text("".join(f"{digest(root / f)}  {f}\n" for f in files), encoding="ascii")
    sha = verify_sums(root)

    # 5. Console summary
    print(f"=== Stage 30E: Mid-CoT Decision-Token Proof ({rt['gpu']}, {rt['elapsed_seconds']}s, sha={sha[:16]}) ===")
    print(
        f"  Geometry (B{geom['b_dial2']}): cos(v_Tans, v_direct)={geom['cos_vTans_vDirect']:+.3f} | "
        f"cos(v_T0, v_direct)={geom['cos_vT0_vDirect']:+.3f} | cos(v_T0, v_Tans)={geom['cos_vT0_vTans']:+.3f} | "
        f"||v_T0||={geom['norm_vT0']:.2f}, ||v_Tans||={geom['norm_vTans']:.2f}, ||v_direct||={geom['norm_vDirect']:.2f}"
    )
    print(
        f"  Dial 1 (B{d1['b_dial1']}): T0 Gate TP={100*d1['T0']['gate_tp_inf_mis']:.0f}% FP={100*d1['T0']['gate_fp_noa_mis']:.0f}% Sel={100*d1['T0']['sel_acc_inf_mis']:.1f}% | "
        f"T_ans Gate TP={100*d1['T_ans']['gate_tp_inf_mis']:.0f}% FP={100*d1['T_ans']['gate_fp_noa_mis']:.0f}% Sel={100*d1['T_ans']['sel_acc_inf_mis']:.1f}%"
    )
    print("  Part A (T0 Injection, max_new_tokens=96):")
    for cond, cs in t0_stats.items():
        print(
            f"    {cond:18s}: final={100*cs['final_correct']:5.1f}% ({cs['delta_final_pp']:+5.1f}pp, p={cs['p_acc']:.4f}) "
            f"draft={100*cs['final_is_draft']:5.1f}% | rt&fg={100*cs['reason_trusted_and_final_gold']:4.1f}% "
            f"rt&fd(split)={100*cs['reason_trusted_and_final_draft']:4.1f}% valid={100*cs['format_valid']:5.1f}%"
        )
    print("  Part B (Mid-CoT T_ans Injection at 'Final answer:'):")
    for cond, cs in tans_stats.items():
        print(
            f"    {cond:18s}: logit={100*cs['acc']:5.1f}% ({cs['delta_pp']:+5.1f}pp, m={cs['margin']:+.2f}, dm={cs['delta_margin']:+.2f}, p={cs['p_margin']:.4f}) | "
            f"gen_EM={100*cs['gen_exact_match']:5.1f}% valid={100*cs['gen_format_valid']:5.1f}% | "
            f"rt&fg={100*cs['reason_trusted_and_final_gold']:4.1f}% rt&fd(split)={100*cs['reason_trusted_and_final_draft']:4.1f}%"
        )
    print("  Part C (Mid-CoT Preservation on cot_noa_mis):")
    for cond, cs in noa_stats.items():
        g_str = f" | gen_EM={100*cs['gen_exact_match']:5.1f}% ({cs['gen_delta_pp']:+5.1f}pp)" if cs["gen_exact_match"] is not None else ""
        print(
            f"    {cond:28s}: logit={100*cs['acc']:5.1f}% ({cs['delta_pp']:+5.1f}pp, dm={cs['delta_margin']:+.2f}){g_str}"
        )
    print(f"Saved figure to {fig_path} and verified SHA256SUMS at {root}")
    return report


if __name__ == "__main__":
    analyze()
