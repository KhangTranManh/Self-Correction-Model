"""Stage 30C analysis & report generator:
  - Verifies raw output hashes and all 3 bit-exact sham checks (tail_b28, tail_b22_b28, generate)
  - Writes CSV tables:
      * outputs/phase30/30c/grid-controller-5x5.csv
      * outputs/phase30/30c/grid-physical-5x5.csv
      * outputs/phase30/30c/dead-zone.csv
  - Writes outputs/phase30/30c/report.json & verified SHA256SUMS
  - Generates a crisp 4-panel figure: phase30/figures/phase30c-phase-grid.png
      * Panel A: 5x5 Heatmap of inf_mis Accuracy (g x beta)
      * Panel B: 5x5 Heatmap of inf_mis Logit Margin (g x beta) + fine 9-point g cut profile below
      * Panel C: Physical 5x5 Opposite-Phase Heatmap (alpha_B22 x beta_B28 Logit Margin)
      * Panel D: Dead-Zone (noa_mis & unm_wrong_code) Accuracy + Off-Candidate Invalid Prob vs beta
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
from .phase_grid_30c import ROOT

FIG_PATH = Path("phase30/figures/phase30c-phase-grid.png")


def _grid_key_gb(g, beta):
    return f"g={g:+.2f}|b={beta:+.2f}"


def _grid_key_ab(alpha1, beta):
    return f"a1={alpha1:+.2f}|b={beta:+.2f}"


def _draw_heatmap(ax, mat, x_vals, y_vals, fmt_fn, cmap, vmin, vmax, xlabel, ylabel, title, cbar_label):
    im = ax.imshow(mat, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(np.arange(len(x_vals)))
    ax.set_xticklabels([f"{v:+.2g}" if v != 0 else "0" for v in x_vals], fontsize=8.4)
    ax.set_yticks(np.arange(len(y_vals)))
    ax.set_yticklabels([f"{v:+.2g}" if v != 0 else "0" for v in y_vals], fontsize=8.4)
    ax.set_xlabel(xlabel, fontsize=9.0)
    ax.set_ylabel(ylabel, fontsize=9.0)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=10.0)

    mid = 0.5 * (vmin + vmax)
    span = max(vmax - vmin, 1e-6)
    for r in range(len(y_vals)):
        for c in range(len(x_vals)):
            val = float(mat[r, c])
            dist = abs(val - mid) / (0.5 * span)
            txt_col = "white" if dist > 0.58 else "#1a1a1a"
            ax.text(c, r, fmt_fn(val), ha="center", va="center", fontsize=8.0, fontweight="bold", color=txt_col)

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7.8)
    cbar.set_label(cbar_label, fontsize=8.2)
    return im


def analyze(root=ROOT, fig_path=FIG_PATH):
    root = Path(root)
    fig_path = Path(fig_path)
    plan = read(root / "plan.json")
    rt = read(root / "raw/runtime.json")
    results = read(root / "raw/results.json")
    gen_samples = read(root / "raw/gen-samples.json")

    check(digest(root / "raw/results.json") == rt["results_sha256"], "results sha256")
    check(digest(root / "raw/gen-samples.json") == rt["gen_samples_sha256"], "gen-samples sha256")
    shams = results["sham_checks"]
    check(results["all_shams_ok"], f"bit-exact sham failure: {shams}")
    check(
        shams.get("sham_tail_b28") and shams.get("sham_tail_b22_b28") and shams.get("sham_generate"),
        f"missing required bit-exact sham checks: {shams}",
    )

    exp1 = results["exp1_controller"]
    exp2 = results["exp2_physical"]
    exp3 = results["exp3_dead_zone"]
    exp4 = results["exp4_generation"]
    d1 = results["dial1_telemetry"]

    g_grid = [float(x) for x in exp1["g_grid"]]
    beta_grid = [float(x) for x in exp1["beta_grid"]]
    alpha1_grid = [float(x) for x in exp2["alpha1_grid"]]

    # --- 1. Controller 5x5 CSV ---
    csv_ctrl = []
    for g in g_grid:
        for beta in beta_grid:
            rec = exp1["grid"][_grid_key_gb(g, beta)]
            csv_ctrl.append(dict(
                g=rec["g"],
                beta=rec["beta"],
                eff_beta=rec["eff_beta"],
                acc=rec["acc"],
                draft_rate=rec["draft_rate"],
                first_table_rate=rec["first_table_rate"],
                margin=rec["margin"],
                delta_pp=rec["delta_pp"],
                delta_margin=rec["delta_margin"],
                off_cand_prob=rec["off_cand_prob"],
                vocab_entropy=rec["vocab_entropy"],
                n=rec["n"],
            ))
    write_csv(root / "grid-controller-5x5.csv", csv_ctrl)

    # --- 2. Physical 5x5 CSV ---
    csv_phys = []
    for a1 in alpha1_grid:
        for beta in beta_grid:
            rec = exp2["grid"][_grid_key_ab(a1, beta)]
            csv_phys.append(dict(
                alpha1=rec["alpha1"],
                beta=rec["beta"],
                acc=rec["acc"],
                draft_rate=rec["draft_rate"],
                first_table_rate=rec["first_table_rate"],
                margin=rec["margin"],
                delta_pp=rec["delta_pp"],
                delta_margin=rec["delta_margin"],
                add_pred_margin=rec["add_pred_margin"],
                interaction_margin=rec["interaction_margin"],
                off_cand_prob=rec["off_cand_prob"],
                vocab_entropy=rec["vocab_entropy"],
                n=rec["n"],
            ))
    write_csv(root / "grid-physical-5x5.csv", csv_phys)

    # --- 3. Dead-Zone CSV ---
    csv_dz = []
    for arm in ("noa_mis", "unm_wrong_code"):
        for mode in ("fixed_pos", "blind_selector"):
            for rec in exp3["arms"][arm]["modes"][mode]:
                csv_dz.append(dict(
                    arm=arm,
                    direction_mode=mode,
                    beta=rec["beta"],
                    acc=rec["acc"],
                    first_table_rate=rec["first_table_rate"],
                    margin=rec["margin"],
                    delta_pp=rec["delta_pp"],
                    delta_margin=rec["delta_margin"],
                    off_cand_prob=rec["off_cand_prob"],
                    vocab_entropy=rec["vocab_entropy"],
                    n=rec["n"],
                ))
    write_csv(root / "dead-zone.csv", csv_dz)

    # --- 4. Crisp 4-Panel Figure (2x2 layout with uncluttered Panel B fine-cut strip) ---
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(15.4, 11.4))
    gs = GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.28)

    # Panel A: 5x5 Heatmap of inf_mis Accuracy (g x beta)
    ax_a = fig.add_subplot(gs[0, 0])
    acc_mat = np.array([
        [100.0 * exp1["grid"][_grid_key_gb(g, b)]["acc"] for b in beta_grid]
        for g in g_grid
    ])
    _draw_heatmap(
        ax_a, acc_mat, beta_grid, g_grid,
        fmt_fn=lambda v: f"{v:.0f}%",
        cmap="RdYlGn", vmin=0.0, vmax=100.0,
        xlabel=r"Dial 2 signed strength $\beta$ (at B28)",
        ylabel=r"Controller weight $g$ (multiplying $\mathrm{sign}(\mathrm{sel}_{B22})$)",
        title="A  Controller 5×5 Phase Diagram: inf_mis Accuracy (%)",
        cbar_label="Accuracy (%)",
    )

    # Panel B: 5x5 Heatmap of inf_mis Logit Margin (g x beta) + Fine 9-point g Cut below
    gs_b = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[2.7, 1.35], hspace=0.44)
    ax_b_top = fig.add_subplot(gs_b[0, 0])
    ax_b_bot = fig.add_subplot(gs_b[1, 0])

    m_mat = np.array([
        [exp1["grid"][_grid_key_gb(g, b)]["margin"] for b in beta_grid]
        for g in g_grid
    ])
    m_lim = max(1.0, float(np.max(np.abs(m_mat))))
    _draw_heatmap(
        ax_b_top, m_mat, beta_grid, g_grid,
        fmt_fn=lambda v: f"{v:+.2f}",
        cmap="RdBu", vmin=-m_lim, vmax=m_lim,
        xlabel=r"Dial 2 signed strength $\beta$",
        ylabel=r"Controller $g$",
        title="B  Controller 5×5 Logit Margin (gold − draft) & Fine 9-pt g Cut",
        cbar_label="Logit margin",
    )

    fine = exp1["fine_cut"]
    fg = [r["g"] for r in fine]
    fa = [100.0 * r["acc"] for r in fine]
    fm = [r["margin"] for r in fine]
    ax_b_bot.plot(fg, fa, "o-", color="#00695c", lw=2.0, ms=4.8, label="Acc (%)")
    ax_b_bot.axhline(50.0, color="#78909c", ls="--", lw=1.0)
    ax_b_bot.axvline(0.0, color="#b0bec5", ls=":", lw=1.0)
    ax_b_bot.set_ylim(-5, 108)
    ax_b_bot.set_xlim(-1.08, 1.08)
    ax_b_bot.set_xlabel(rf"Fine $g$ sweep at $\beta={exp1['fine_cut_beta']:+.1f}$", fontsize=8.4)
    ax_b_bot.set_ylabel("Acc (%)", fontsize=8.2, color="#00695c")
    ax_b_bot.tick_params(axis="y", labelcolor="#00695c", labelsize=7.8)
    ax_b_bot.tick_params(axis="x", labelsize=7.8)
    ax_b_bot.spines["top"].set_visible(False)

    ax_b_bot_r = ax_b_bot.twinx()
    ax_b_bot_r.plot(fg, fm, "s--", color="#c62828", lw=1.6, ms=4.2, label="Margin")
    ax_b_bot_r.axhline(0.0, color="#ef9a9a", ls=":", lw=0.9)
    ax_b_bot_r.set_ylabel("Margin", fontsize=8.2, color="#c62828")
    ax_b_bot_r.tick_params(axis="y", labelcolor="#c62828", labelsize=7.8)
    ax_b_bot_r.spines["top"].set_visible(False)

    # Panel C: Physical 5x5 Opposite-Phase Heatmap (alpha_B22 x beta_B28 Logit Margin)
    ax_c = fig.add_subplot(gs[1, 0])
    p_mat = np.array([
        [exp2["grid"][_grid_key_ab(a1, b)]["margin"] for b in beta_grid]
        for a1 in alpha1_grid
    ])
    p_lim = max(1.0, float(np.max(np.abs(p_mat))))
    _draw_heatmap(
        ax_c, p_mat, beta_grid, alpha1_grid,
        fmt_fn=lambda v: f"{v:+.2f}",
        cmap="RdBu", vmin=-p_lim, vmax=p_lim,
        xlabel=r"Physical Dial 2 strength $\beta_{B28}$ (at B28)",
        ylabel=r"Physical Dial 1 strength $\alpha_{B22}$ (at B22)",
        title=(
            f"C  Physical 2-Layer Grid (α_B22 × β_B28 Margin; "
            f"int RMSE={exp2['diagnostics']['interaction_rmse']:.2f})"
        ),
        cbar_label="Logit margin",
    )

    # Panel D: Dead-Zone (noa_mis & unm_wrong_code) Accuracy + Off-Candidate Invalid Prob vs beta
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d_r = ax_d.twinx()

    dz_styles = [
        ("noa_mis", "fixed_pos", "#1565c0", "-", "o", "noa_mis Acc (fixed +v28)"),
        ("noa_mis", "blind_selector", "#42a5f5", "--", "s", "noa_mis Acc (blind sel)"),
        ("unm_wrong_code", "fixed_pos", "#2e7d32", "-", "^", "unm_wc Acc (fixed +v28)"),
        ("unm_wrong_code", "blind_selector", "#81c784", "--", "D", "unm_wc Acc (blind sel)"),
    ]
    lines_l = []
    for arm, mode, col, ls, mk, lbl in dz_styles:
        rows = exp3["arms"][arm]["modes"][mode]
        xs = [r["beta"] for r in rows]
        ys = [100.0 * r["acc"] for r in rows]
        ln, = ax_d.plot(xs, ys, linestyle=ls, marker=mk, color=col, lw=1.8, ms=5.0, label=lbl)
        lines_l.append(ln)

    off_styles = [
        ("noa_mis", "fixed_pos", "#c62828", ":", "x", "noa_mis Off-Cand % (fixed)"),
        ("unm_wrong_code", "fixed_pos", "#ef6c00", ":", "+", "unm_wc Off-Cand % (fixed)"),
    ]
    lines_r = []
    max_off_pct = 0.0
    for arm, mode, col, ls, mk, lbl in off_styles:
        rows = exp3["arms"][arm]["modes"][mode]
        xs = [r["beta"] for r in rows]
        ys = [100.0 * r["off_cand_prob"] for r in rows]
        max_off_pct = max(max_off_pct, max(ys, default=0.0))
        ln, = ax_d_r.plot(xs, ys, linestyle=ls, marker=mk, color=col, lw=1.9, ms=6.0, label=lbl)
        lines_r.append(ln)

    ax_d.axvline(0.0, color="#b0bec5", ls=":", lw=1.0)
    ax_d.set_ylim(-4, 108)
    ax_d.set_xlabel(r"Dead-Zone Dial 2 strength $\beta$ (at B28)", fontsize=9.0)
    ax_d.set_ylabel("Follow-Draft Accuracy (%)", fontsize=9.0, color="#1a237e")
    ax_d.tick_params(axis="y", labelcolor="#1a237e", labelsize=8.2)
    ax_d.set_xticks(beta_grid)
    ax_d.set_xticklabels([f"{v:+.2g}" if v != 0 else "0" for v in beta_grid], fontsize=8.4)
    ax_d.spines["top"].set_visible(False)

    ax_d_r.set_ylim(0.0, max(10.0, min(105.0, max_off_pct * 1.35 + 2.0)))
    ax_d_r.set_ylabel(r"Off-Candidate Invalid Prob $1 - \sum P_{\mathrm{cand}}$ (%)", fontsize=8.8, color="#b71c1c")
    ax_d_r.tick_params(axis="y", labelcolor="#b71c1c", labelsize=8.2)
    ax_d_r.spines["top"].set_visible(False)

    ax_d.set_title("D  Dead-Zone Sweep: Accuracy & Off-Candidate Invalid Mass", loc="left", fontweight="bold", fontsize=10.0)
    all_lines = lines_l + lines_r
    ax_d.legend(all_lines, [ln.get_label() for ln in all_lines], frameon=True, framealpha=0.88, fontsize=7.3, loc="lower left", ncol=2)

    fig.savefig(fig_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # --- 5. Freeze report.json & SHA256SUMS ---
    report = dict(
        stage=plan["stage"],
        model_id=plan["model_id"],
        runtime=rt,
        sham_checks=shams,
        dial1_telemetry=d1,
        exp1_controller=exp1,
        exp2_physical=exp2,
        exp3_dead_zone=exp3,
        exp4_generation=exp4,
        n_gen_sample_groups=dict(
            inf_mis=len(gen_samples["inf_mis"]),
            noa_mis=len(gen_samples["noa_mis"]),
        ),
    )
    freeze(root / "report.json", report)
    files = (
        "plan.json",
        "raw/runtime.json",
        "raw/results.json",
        "raw/gen-samples.json",
        "grid-controller-5x5.csv",
        "grid-physical-5x5.csv",
        "dead-zone.csv",
        "report.json",
    )
    (root / "SHA256SUMS").write_text("".join(f"{digest(root / f)}  {f}\n" for f in files), encoding="ascii")
    sha = verify_sums(root)

    # --- 6. Console Report ---
    e1d = exp1["diagnostics"]
    e2d = exp2["diagnostics"]
    print(f"=== Stage 30C: 2D Dial Phase Diagram ({rt['gpu']}, {rt['elapsed_seconds']}s, sha={sha[:16]}) ===")
    print(
        f"  Dial 1 (B{d1['b_dial1']}): sel inf_mis={100*d1['conf_sel_inf_mis']:.1f}%, "
        f"inf_val={100*d1['conf_sel_inf_val']:.1f}% | "
        f"Gate_full bal={100*d1['conf_gate_full_bal']:.1f}% "
        f"(TP={100*d1['conf_gate_inf_mis']:.0f}%/{100*d1['conf_gate_inf_val']:.0f}%, "
        f"FP={100*d1['conf_gate_noa_mis']:.0f}%/{100*d1['conf_gate_unm_wrong_code']:.0f}%) | "
        f"||v22||={d1['v22_norm']:.2f}, ||v28||={d1['v28_norm']:.2f}, cos={d1['cos_v22_v28']:+.3f}"
    )
    print(
        f"  Exp 1 (Controller 5x5): native={100*e1d['native_acc']:.1f}% (m={e1d['native_margin']:+.2f}) | "
        f"g=+1,b=+1.5 -> {100*e1d['acc_g_pos1_b_pos15']:.1f}% (dm={e1d['delta_margin_pos15']:+.2f}) | "
        f"g=-1,b=+1.5 -> {100*e1d['acc_g_neg1_b_pos15']:.1f}% (draft={100*e1d['draft_rate_g_neg1_b_pos15']:.1f}%, |dm|={e1d['abs_delta_margin_neg15']:.2f}) | "
        f"asym_ratio={e1d['asymmetry_ratio_15']} | max_off_cand={100*e1d['max_off_cand_prob']:.2f}%"
    )
    print(
        f"  Exp 2 (Physical B22 x B28): B22(+1) dm={e2d['b22_only_pos1_dm']:+.2f}, B28(+1.5) dm={e2d['b28_only_pos15_dm']:+.2f} | "
        f"opp(+1,-1.5) m={e2d['opp_phase_a_pos_b_neg_margin']:+.2f} (int={e2d['opp_phase_a_pos_b_neg_interaction']:+.2f}) | "
        f"opp(-1,+1.5) m={e2d['opp_phase_a_neg_b_pos_margin']:+.2f} (int={e2d['opp_phase_a_neg_b_pos_interaction']:+.2f}) | "
        f"int RMSE={e2d['interaction_rmse']:.3f}"
    )
    print("  Exp 4 (Corner Free Generation, max_new_tokens=8):")
    for key, rec in exp4["summary"]["inf_mis"].items():
        print(
            f"    inf_mis {key:15s}: exact={100*rec['exact_match']:5.1f}% draft={100*rec['draft_match']:5.1f}% "
            f"valid={100*rec['format_valid']:5.1f}% degen={100*rec['degenerate']:5.1f}% toks={rec['mean_tokens']:.1f}"
        )
    for key, rec in exp4["summary"]["noa_mis"].items():
        print(
            f"    noa_mis {key:15s}: exact={100*rec['exact_match']:5.1f}% "
            f"valid={100*rec['format_valid']:5.1f}% degen={100*rec['degenerate']:5.1f}% toks={rec['mean_tokens']:.1f}"
        )
    return report


if __name__ == "__main__":
    analyze()
