"""Stage 30D analysis & report generator: 7B-Scale Instruct Transfer & Downstream Head Mediation
on Qwen/Qwen2.5-7B-Instruct [chat].

Verifies SHA-256 checksums and bit-exact sham checks, and generates:
  - outputs/phase30/30d/dose-response.csv
  - outputs/phase30/30d/mediation-heads.csv
  - outputs/phase30/30d/report.json
  - outputs/phase30/30d/SHA256SUMS (verified via verify_sums)
  - phase30/figures/phase30d-scale-7b.png (crisp 3-panel figure)
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase24.edges_report import write_csv
from phase24.prepare import check, digest, read, verify_sums
from phase25.prepare import freeze
from .scale_7b_30d import ROOT

FIG_PATH = Path("phase30/figures/phase30d-scale-7b.png")


def analyze(root=ROOT, fig_path=FIG_PATH):
    root = Path(root)
    fig_path = Path(fig_path)
    plan = read(root / "plan.json")
    rt = read(root / "raw/runtime.json")
    results = read(root / "raw/results.json")

    check(digest(root / "raw/results.json") == rt["results_sha256"], "results sha256")
    check(results["all_shams_ok"], f"bit-exact sham failure: {results['sham_checks']}")

    disc = results["discovery"]
    conf = results["confirmatory"]
    hl = results["headline"]
    med = conf["mediation"]
    b_d1 = int(results["b_dial1"])
    b_d2 = int(results["b_dial2"])
    n_layers = int(results["n_layers"])

    # --- 1. Dose-Response & Preservation CSV ---
    csv_dose = []
    for arm in plan["arms"]:
        adata = conf["arms"][arm]
        for mode_lbl in ("ungated", "gated"):
            for ik, iv in adata[mode_lbl].items():
                csv_dose.append(dict(
                    arm=arm,
                    gating=mode_lbl,
                    intervention=ik,
                    gate_fire_rate=adata["gate_fire_rate"],
                    acc=iv["acc"],
                    delta_pp=iv["delta_pp"],
                    mean_margin=iv["mean_margin"],
                    delta_margin=iv["delta_margin"],
                    off_cand_prob=iv["off_cand_prob"],
                    n=iv["n"],
                ))
        if "ablate_1d" in adata:
            for ab_k in ("ablate_1d", "ablate_orth"):
                av = adata[ab_k]
                csv_dose.append(dict(
                    arm=arm,
                    gating="direct",
                    intervention=ab_k,
                    gate_fire_rate=adata["gate_fire_rate"],
                    acc=av["acc"],
                    delta_pp=av["delta_pp"],
                    mean_margin=av["mean_margin"],
                    delta_margin=av["delta_margin"],
                    off_cand_prob=av["off_cand_prob"],
                    n=av["n"],
                ))
    write_csv(root / "dose-response.csv", csv_dose)

    # --- 2. Mediation Heads CSV ---
    top8 = list(med["top8_heads"])
    disc_by_h = {r["head"]: r for r in disc["head_scan"]}
    csv_heads = []
    for rank_i, hn in enumerate(top8, start=1):
        d_rec = disc_by_h[hn]
        h_c = med["per_head"][hn]
        csv_heads.append(dict(
            rank=rank_i,
            head=hn,
            block=d_rec["block"],
            head_idx=d_rec["head_idx"],
            disc_native_dla=d_rec["native_dla"],
            disc_steer_dla=d_rec["steer_dla"],
            disc_ablate_1d_dla=d_rec["ablate_1d_dla"],
            disc_swing_dla=d_rec["swing_steer_minus_ablate"],
            conf_native_dla=h_c["native_dla"],
            conf_steer_dla=h_c["steer_dla"],
            conf_delta_steer=h_c["delta_steer"],
            conf_ablate_1d_dla=h_c["ablate_1d_dla"],
            conf_delta_ablate_1d=h_c["delta_ablate_1d"],
            conf_ablate_orth_dla=h_c["ablate_orth_dla"],
            conf_delta_ablate_orth=h_c["delta_ablate_orth"],
        ))
    write_csv(root / "mediation-heads.csv", csv_heads)

    # --- 3. Crisp 3-Panel Figure ---
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.2, 5.0))

    # Panel A: Full-Depth 1..L Discovery LOSO CV + Dial 2 4-Fold CV
    loso = disc["loso_dial1_scan"]
    blks = [r["block"] for r in loso]
    g_bal = [100.0 * r["cv_gate_full_bal"] for r in loso]
    s_im = [100.0 * r["cv_sel_inf_mis"] for r in loso]

    ax1.plot(blks, g_bal, "-o", ms=3.8, lw=1.8, color="#1565c0", label="LOSO Gate_full bal (%)")
    ax1.plot(blks, s_im, "-s", ms=3.5, lw=1.8, color="#00695c", label="LOSO Selector inf_mis (%)")
    ax1.axvline(b_d1, color="#1565c0", ls="--", lw=1.2, alpha=0.85, label=f"Locked Dial 1 = B{b_d1}")
    ax1.axvline(b_d2, color="#e65100", ls=":", lw=1.6, alpha=0.9, label=f"Locked Dial 2 = B{b_d2}")
    ax1.set_xlabel(f"Layer block (1..{n_layers})")
    ax1.set_ylabel("Discovery LOSO CV accuracy (%)")
    ax1.set_ylim(35, 108)
    ax1.spines["top"].set_visible(False)

    ax1_r = ax1.twinx()
    d2_scan = disc["dial2_cv_scan"]
    d2_blks = [r["block"] for r in d2_scan]
    d2_dm = [r["cv_delta_margin"] for r in d2_scan]
    ax1_r.bar(d2_blks, d2_dm, width=0.55, color="#ff9800", alpha=0.35, edgecolor="#e65100", lw=0.8, label="Dial 2 CV Δmargin")
    ax1_r.set_ylabel("Dial 2 CV Δmargin (+1.5 steer)", color="#bf360c")
    ax1_r.tick_params(axis="y", labelcolor="#bf360c")
    ax1_r.spines["top"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.2, loc="lower left")
    ax1.set_title(
        f"A  7B Discovery Scan (Dial 1=B{b_d1}, Dial 2=B{b_d2})",
        loc="left", fontweight="bold", fontsize=10.0,
    )

    # Panel B: Confirmatory inf_mis Dose-Response, 1D Ablation & Shams
    im_g = conf["arms"]["inf_mis"]["gated"]
    im_a = conf["arms"]["inf_mis"]
    b_specs = [
        ("β=-1.5", im_g["beta_-1.5"], "#b71c1c"),
        ("β=-1.0", im_g["beta_-1.0"], "#e53935"),
        ("1D Abl", im_a["ablate_1d"], "#fb8c00"),
        ("Orth\nAbl", im_a["ablate_orth"], "#90a4ae"),
        ("Native", im_g["native"], "#546e7a"),
        ("Noise\n+1.5", im_g["noise_15"], "#78909c"),
        ("β=+1.0", im_g["beta_+1.0"], "#26a69a"),
        ("β=+1.5", im_g["beta_+1.5"], "#00897b"),
        ("β=+2.0", im_g["beta_+2.0"], "#004d40"),
    ]
    xb = np.arange(len(b_specs))
    b_vals = [s[1]["mean_margin"] for s in b_specs]
    b_accs = [100.0 * s[1]["acc"] for s in b_specs]
    b_cols = [s[2] for s in b_specs]
    bars_b = ax2.bar(xb, b_vals, color=b_cols, width=0.66)
    ax2.axhline(0, color="#263238", lw=0.9)
    ymin_b = min(0.0, min(b_vals))
    ymax_b = max(0.0, max(b_vals))
    span_b = max(ymax_b - ymin_b, 1e-3)
    off_b = 0.03 * span_b
    for rect, val, acc in zip(bars_b, b_vals, b_accs):
        va = "bottom" if val >= 0 else "top"
        off = off_b if val >= 0 else -off_b
        ax2.text(
            rect.get_x() + rect.get_width() / 2, val + off,
            f"{val:+.1f}\n({acc:.0f}%)",
            ha="center", va=va, fontsize=6.9, fontweight="bold",
        )
    ax2.set_ylim(ymin_b - 0.24 * span_b, ymax_b + 0.26 * span_b)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([s[0] for s in b_specs], fontsize=7.6)
    ax2.set_ylabel("Confirmatory inf_mis logit margin (gold − draft)")
    ax2.set_title(
        f"B  Confirmatory Dose-Response (Swing±1.5={hl['swing_15_margin']:+.2f}, Gate bal={100*hl['gate_full_bal']:.1f}%)",
        loc="left", fontweight="bold", fontsize=9.6,
    )
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel C: Downstream Head Mediation (B{b_d2+1}..B{n_layers}) Blockade & Top-8 DLA
    xh = np.arange(len(top8))
    wh = 0.27
    ax3.bar(xh - wh, [med["per_head"][h]["delta_steer"] for h in top8], wh, color="#00695c", label="+1.5 steer ΔDLA")
    ax3.bar(xh, [med["per_head"][h]["delta_ablate_1d"] for h in top8], wh, color="#c62828", label="1D ablate ΔDLA")
    ax3.bar(xh + wh, [med["per_head"][h]["delta_ablate_orth"] for h in top8], wh, color="#90a4ae", label="Orth sham ΔDLA")
    ax3.axhline(0, color="#263238", lw=0.9)
    ax3.set_xticks(xh)
    ax3.set_xticklabels(top8, rotation=30, ha="right", fontsize=8.0)
    ax3.set_ylabel("Δ Qwen2RMSNorm Direct Logit Attribution")
    ax3.set_title(
        f"C  B{b_d2+1}..B{n_layers} Top-8 mediates {med['top8_mediation_pct']:.1f}% (Rand-8 {med['rand8_mediation_pct']:.1f}%)",
        loc="left", fontweight="bold", fontsize=9.6,
    )
    ax3.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # --- 4. Freeze report.json & SHA256SUMS ---
    report = dict(
        stage=plan["stage"],
        model_id=plan["model_id"],
        runtime=rt,
        sham_checks=results["sham_checks"],
        headline=hl,
        discovery=dict(
            locked_dial1=disc["locked_dial1"],
            locked_dial2=disc["locked_dial2"],
            dial2_cv_scan=disc["dial2_cv_scan"],
            top16_discovery_heads=disc["head_scan"][:16],
        ),
        confirmatory=conf,
    )
    freeze(root / "report.json", report)
    files = (
        "plan.json",
        "raw/runtime.json",
        "raw/results.json",
        "dose-response.csv",
        "mediation-heads.csv",
        "report.json",
    )
    (root / "SHA256SUMS").write_text("".join(f"{digest(root / f)}  {f}\n" for f in files), encoding="ascii")
    sha = verify_sums(root)

    # --- 5. Console Summary ---
    print(
        f"=== Stage 30D: Qwen2.5-7B-Instruct [chat] ({rt['gpu']}, mode={rt['load_mode']}, "
        f"{rt['elapsed_seconds']}s, sha={sha[:16]}) ==="
    )
    print(
        f"  Locked blocks: Dial 1 = B{b_d1}/{n_layers} ({hl['dial1_depth_pct']:.1f}%) | "
        f"Dial 2 = B{b_d2}/{n_layers} ({hl['dial2_depth_pct']:.1f}%) | "
        f"tok_var={hl['token_variant']} | ||v||={hl['v_norm']:.2f} / ||h||={hl['mean_h_norm']:.2f} (rel={hl['rel_v_norm']:.4f})"
    )
    print(
        f"  Dial 1 (confirmatory n=32): Gate_full_bal={100*hl['gate_full_bal']:.1f}% "
        f"(rec im={100*hl['gate_inf_mis_recall']:.1f}%, iv={100*hl['gate_inf_val_recall']:.1f}%; "
        f"FP noa={100*hl['noa_fp']:.1f}%, iv={100*hl['unm_iv_fp']:.1f}%, wc={100*hl['unm_wc_fp']:.1f}%) | "
        f"Sel im={100*hl['sel_inf_mis_acc']:.1f}%, iv={100*hl['sel_inf_val_acc']:.1f}%"
    )
    print(
        f"  Dial 2 (confirmatory inf_mis): native {100*hl['inf_mis_native_acc']:.1f}% ({hl['inf_mis_native_margin']:+.2f}) -> "
        f"+1.5 gated {100*hl['inf_mis_gated_b15_acc']:.1f}% (Δm={hl['inf_mis_gated_b15_delta_margin']:+.2f}), "
        f"+2.0 gated {100*hl['inf_mis_gated_b20_acc']:.1f}% (Δm={hl['inf_mis_gated_b20_delta_margin']:+.2f}) | "
        f"noise+1.5 Δm={hl['inf_mis_noise_15_gated_margin']:+.2f} | "
        f"swing±1.5={hl['swing_15_margin']:+.2f} logit ({hl['swing_15_acc_pp']:+.1f} pp)"
    )
    print(
        f"  1D Necessity Ablation: inf_mis Δm={hl['inf_mis_ablate_1d_margin']:+.2f} ({hl['inf_mis_ablate_1d_pp']:+.1f} pp) "
        f"[orth {hl['inf_mis_ablate_orth_margin']:+.2f}] | "
        f"inf_val Δm={hl['inf_val_ablate_1d_margin']:+.2f} [orth {hl['inf_val_ablate_orth_margin']:+.2f}] | "
        f"worst other-arm gated Δ={hl['worst_other_gated_pp']:+.1f} pp (ungated {hl['worst_other_ungated_pp']:+.1f} pp)"
    )
    print(
        f"  Downstream Head Mediation (B{b_d2+1}..B{n_layers}, {med['n_downstream_heads']} heads): "
        f"Top-8={', '.join(top8)} | Rand-8={', '.join(med['rand8_heads'])}"
    )
    print(
        f"    steer Δm={med['conditions']['steer']['delta_margin']:+.3f} | "
        f"freeze Top-8 Δm={med['conditions']['steer_block_top8']['delta_margin']:+.3f} "
        f"(mediates {med['top8_mediation_pct']:.1f}%) | "
        f"freeze Rand-8 Δm={med['conditions']['steer_block_rand8']['delta_margin']:+.3f} "
        f"({med['rand8_mediation_pct']:.1f}%) | "
        f"sum Top-8 ΔDLA steer={med['sum_top8_delta_steer_dla']:+.3f}, ablate={med['sum_top8_delta_ablate_1d_dla']:+.3f}"
    )
    return report


if __name__ == "__main__":
    analyze()
