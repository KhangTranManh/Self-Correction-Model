"""Stage 30B analysis & report generator:
  - Part 1: 4-Condition ChatML Component Ablation stair-step (C0_raw -> C1_raw_plus_marker ->
    C2_chat_no_sys -> C3_chat_full) + 4x4 v_B28 vector geometry
  - Part 2: Downstream head mediation on B29..B36 (Top-8 blockade vs Rand-8 control + per-head
    RMSNorm DLA in C3_chat_full vs C0_raw) + 2x2 cross-condition vector transfer

Generates:
  - outputs/phase30/30b/conditions-results.csv
  - outputs/phase30/30b/mediation-heads.csv
  - outputs/phase30/30b/cross-transfer.csv
  - outputs/phase30/30b/report.json
  - outputs/phase30/30b/SHA256SUMS (verified via verify_sums)
  - phase30/figures/phase30b-chat-dissect.png (crisp 3-panel figure)
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase24.edges_report import write_csv
from phase24.prepare import check, digest, read, verify_sums
from phase25.prepare import freeze
from .chat_dissect_30b import CONDITIONS, ROOT

FIG_PATH = Path("phase30/figures/phase30b-chat-dissect.png")
SHORT_LABELS = {
    "C0_raw": "C0\nraw",
    "C1_raw_plus_marker": "C1\n+marker",
    "C2_chat_no_sys": "C2\nno-sys",
    "C3_chat_full": "C3\nfull-chat",
}


def analyze(root=ROOT, fig_path=FIG_PATH):
    root = Path(root)
    fig_path = Path(fig_path)
    plan = read(root / "plan.json")
    rt = read(root / "raw/runtime.json")
    results = read(root / "raw/results.json")
    geom = read(root / "raw/geom-meta.json")

    check(digest(root / "raw/results.json") == rt["results_sha256"], "results sha256")
    check(digest(root / "raw/geom-meta.json") == rt["geom_meta_sha256"], "geom-meta sha256")
    check(results["all_shams_ok"], f"bit-exact sham failure: {results['sham_checks']}")

    conds = list(plan["conditions"])
    c0_swing = float(results["conditions"]["C0_raw"]["headline"]["swing_15_margin"])
    c0_ablate = float(results["conditions"]["C0_raw"]["headline"]["inf_mis_ablate_1d_margin"])

    # --- 1. Part 1 Stair-Step Summary & CSV ---
    stair_step = {}
    csv_conds = []
    for cond in conds:
        cr = results["conditions"][cond]
        hl = cr["headline"]
        gm = geom["per_condition"][cond]
        mult_swing = float(hl["swing_15_margin"] / c0_swing) if abs(c0_swing) > 1e-6 else None
        mult_ablate = float(hl["inf_mis_ablate_1d_margin"] / c0_ablate) if abs(c0_ablate) > 1e-6 else None
        cos_to_c0 = float(geom["v_b28_cos"][f"{cond}_vs_C0_raw"])
        cos_to_c3 = float(geom["v_b28_cos"][f"{cond}_vs_C3_chat_full"])

        stair_step[cond] = dict(
            **hl,
            cos_v28_to_C0=cos_to_c0,
            cos_v28_to_C3=cos_to_c3,
            swing_15_mult_vs_C0=mult_swing,
            ablate_1d_mult_vs_C0=mult_ablate,
            disc_proj_sep=gm["disc_proj_sep"],
            conf_proj_sep_units=gm["conf_proj_sep_units"],
        )

        for arm, adata in cr["arms"].items():
            for mode_lbl in ("ungated", "gated"):
                for ik, iv in adata[mode_lbl].items():
                    csv_conds.append(dict(
                        condition=cond,
                        token_variant=cr["token_variant"],
                        arm=arm,
                        gating=mode_lbl,
                        intervention=ik,
                        acc=iv["acc"],
                        delta_pp=iv["delta_pp"],
                        mean_margin=iv["mean_margin"],
                        delta_margin=iv["delta_margin"],
                        n=iv["n"],
                    ))
            if "ablate_1d" in adata:
                for ab_k in ("ablate_1d", "ablate_orth"):
                    av = adata[ab_k]
                    csv_conds.append(dict(
                        condition=cond,
                        token_variant=cr["token_variant"],
                        arm=arm,
                        gating="direct",
                        intervention=ab_k,
                        acc=av["acc"],
                        delta_pp=av["delta_pp"],
                        mean_margin=av["mean_margin"],
                        delta_margin=av["delta_margin"],
                        n=av["n"],
                    ))

    write_csv(root / "conditions-results.csv", csv_conds)

    # --- 2. Part 2 Mediation Heads CSV (C3_chat_full vs C0_raw side-by-side) ---
    p2 = results["part2"]
    top8 = list(p2["top8_heads"])
    disc_by_h = {r["head"]: r for r in p2["discovery_head_scan"]}
    med_c3 = p2["confirmatory_mediation"]["C3_chat_full"]
    med_c0 = p2["confirmatory_mediation"]["C0_raw"]

    csv_heads = []
    for hn in top8:
        d_rec = disc_by_h[hn]
        h3 = med_c3["per_head"][hn]
        h0 = med_c0["per_head"][hn]
        csv_heads.append(dict(
            head=hn,
            block=d_rec["block"],
            head_idx=d_rec["head_idx"],
            disc_c3_swing_dla=d_rec["swing_steer_minus_ablate"],
            c3_native_dla=h3["native_dla"],
            c3_steer_dla=h3["steer_dla"],
            c3_delta_steer=h3["delta_steer"],
            c3_ablate_1d_dla=h3["ablate_1d_dla"],
            c3_delta_ablate_1d=h3["delta_ablate_1d"],
            c3_delta_ablate_orth=h3["delta_ablate_orth"],
            c0_native_dla=h0["native_dla"],
            c0_steer_dla=h0["steer_dla"],
            c0_delta_steer=h0["delta_steer"],
            c0_ablate_1d_dla=h0["ablate_1d_dla"],
            c0_delta_ablate_1d=h0["delta_ablate_1d"],
            c0_delta_ablate_orth=h0["delta_ablate_orth"],
        ))
    write_csv(root / "mediation-heads.csv", csv_heads)

    # --- 3. Part 2 Cross-Condition Vector Transfer CSV ---
    xt = p2["cross_vector_transfer"]
    csv_xt = []
    for tgt_cond in ("C0_raw", "C3_chat_full"):
        for slot in ("self_vec", "other_raw", "other_norm_matched"):
            rec = xt[tgt_cond][slot]
            csv_xt.append(dict(
                target_condition=rec["target_condition"],
                vector_source=rec["vector_source"],
                scale_mode=rec["scale_mode"],
                native_acc=rec["native_acc"],
                native_margin=rec["native_margin"],
                pos15_acc=rec["pos15_acc"],
                pos15_delta_pp=rec["pos15_delta_pp"],
                pos15_margin=rec["pos15_margin"],
                pos15_delta_margin=rec["pos15_delta_margin"],
                neg15_acc=rec["neg15_acc"],
                neg15_margin=rec["neg15_margin"],
                swing_15_acc_pp=rec["swing_15_acc_pp"],
                swing_15_margin=rec["swing_15_margin"],
            ))
    write_csv(root / "cross-transfer.csv", csv_xt)

    # --- 4. Crisp 3-Panel Figure ---
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.8, 4.9))

    # Panel A: 4-Condition ChatML Component Ablation Stair-Step
    xs = np.arange(len(conds))
    w = 0.36
    swings = [stair_step[c]["swing_15_margin"] for c in conds]
    abs_ab = [abs(stair_step[c]["inf_mis_ablate_1d_margin"]) for c in conds]
    bar_cols_sw = ["#546e7a", "#26a69a", "#00897b", "#00695c"]
    bar_cols_ab = ["#b0bec5", "#ffcc80", "#fb8c00", "#e65100"]

    b1 = ax1.bar(xs - w / 2, swings, w, color=bar_cols_sw, label="Swing ±1.5 (Δlogit)")
    b2 = ax1.bar(xs + w / 2, abs_ab, w, color=bar_cols_ab, label="|1D Ablation drop| (Δlogit)")
    ymax_a = max(max(swings, default=0.0), max(abs_ab, default=0.0), 1e-3)
    ymin_a = min(0.0, min(swings, default=0.0))
    span_a = max(ymax_a - ymin_a, 1e-3)
    off_a = 0.025 * span_a
    for rect, c in zip(b1, conds):
        h_v = rect.get_height()
        m_v = stair_step[c]["swing_15_mult_vs_C0"]
        tag = f"{h_v:.2f}\n({m_v:.1f}×)" if m_v is not None else f"{h_v:.2f}"
        va = "bottom" if h_v >= 0 else "top"
        ax1.text(rect.get_x() + rect.get_width() / 2, h_v + (off_a if h_v >= 0 else -off_a), tag, ha="center", va=va, fontsize=7.6, fontweight="bold")
    for rect in b2:
        h_v = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h_v + off_a, f"{h_v:.2f}", ha="center", va="bottom", fontsize=7.4, color="#bf360c")
    ax1.axhline(0, color="#263238", lw=0.8)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([SHORT_LABELS.get(c, c) for c in conds], fontsize=8.6)
    ax1.set_ylabel("Logit effect magnitude (gold − draft)")
    ax1.set_ylim(ymin_a - (0.18 * span_a if ymin_a < 0 else 0.0), ymax_a + 0.28 * span_a)
    ax1.set_title("A  ChatML Component Ablation Stair-Step", loc="left", fontweight="bold", fontsize=10.2)
    ax1.legend(frameon=False, fontsize=7.8, loc="upper left")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Downstream Head Blockade (C3) & 2x2 Cross-Condition Vector Transfer
    p_lbls = [
        "C3 Steer\n(+1.5 v_C3)",
        "C3 Freeze\nTop-8",
        "C3 Freeze\nRand-8",
        "v_C0 → C3\n(raw)",
        "v_C0 → C3\n(norm-eq)",
        "v_C3 → C0\n(raw)",
        "C0 Steer\n(+1.5 v_C0)",
    ]
    p_vals = [
        med_c3["conditions"]["steer"]["delta_margin"],
        med_c3["conditions"]["steer_block_top8"]["delta_margin"],
        med_c3["conditions"]["steer_block_rand8"]["delta_margin"],
        xt["C3_chat_full"]["other_raw"]["pos15_delta_margin"],
        xt["C3_chat_full"]["other_norm_matched"]["pos15_delta_margin"],
        xt["C0_raw"]["other_raw"]["pos15_delta_margin"],
        med_c0["conditions"]["steer"]["delta_margin"],
    ]
    p_cols = ["#00695c", "#c62828", "#1565c0", "#00838f", "#26c6da", "#78909c", "#455a64"]
    xb = np.arange(len(p_lbls))
    bars_b = ax2.bar(xb, p_vals, color=p_cols, width=0.62)
    ax2.axhline(0, color="#263238", lw=0.9)
    ymin_b = min(0.0, min(p_vals))
    ymax_b = max(0.0, max(p_vals))
    span_b = max(ymax_b - ymin_b, 1e-3)
    off_b = 0.03 * span_b
    for rect, val in zip(bars_b, p_vals):
        va = "bottom" if val >= 0 else "top"
        off = off_b if val >= 0 else -off_b
        ax2.text(rect.get_x() + rect.get_width() / 2, val + off, f"{val:+.2f}", ha="center", va=va, fontsize=7.4, fontweight="bold")
    ax2.set_ylim(ymin_b - 0.18 * span_b, ymax_b + 0.22 * span_b)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(p_lbls, fontsize=7.5)
    ax2.set_ylabel("Δ Logit margin (+1.5 steer vs native)")
    ax2.set_title(
        f"B  Top-8 mediates {med_c3['top8_mediation_pct']:.1f}% (Rand-8 {med_c3['rand8_mediation_pct']:.1f}%) & Transfer",
        loc="left", fontweight="bold", fontsize=9.8,
    )
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel C: Per-Head RMSNorm DLA (C3_chat_full vs C0_raw)
    xh = np.arange(len(top8))
    wh = 0.27
    ax3.bar(xh - wh, [med_c3["per_head"][h]["delta_steer"] for h in top8], wh, color="#00695c", label="C3 +1.5 steer ΔDLA")
    ax3.bar(xh, [med_c3["per_head"][h]["delta_ablate_1d"] for h in top8], wh, color="#c62828", label="C3 1D ablate ΔDLA")
    ax3.bar(xh + wh, [med_c0["per_head"][h]["delta_steer"] for h in top8], wh, color="#78909c", label="C0 +1.5 steer ΔDLA")
    ax3.axhline(0, color="#263238", lw=0.9)
    ax3.set_xticks(xh)
    ax3.set_xticklabels(top8, rotation=30, ha="right", fontsize=8.2)
    ax3.set_ylabel("Δ RMSNorm Direct Logit Attribution")
    ax3.set_title("C  B29..B36 Top-8 Head DLA: C3 [chat] vs C0 [raw]", loc="left", fontweight="bold", fontsize=10.0)
    ax3.legend(frameon=False, fontsize=7.6, loc="upper right")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # --- 5. Freeze report.json & SHA256SUMS ---
    report = dict(
        stage=plan["stage"],
        model_id=plan["model_id"],
        runtime=rt,
        sham_checks=results["sham_checks"],
        geometry=geom,
        stair_step=stair_step,
        part2=dict(
            top8_heads=top8,
            rand8_heads=p2["rand8_heads"],
            confirmatory_mediation=p2["confirmatory_mediation"],
            cross_vector_transfer=xt,
            top16_discovery_heads=p2["discovery_head_scan"][:16],
        ),
    )
    freeze(root / "report.json", report)
    files = (
        "plan.json",
        "raw/runtime.json",
        "raw/results.json",
        "raw/geom-meta.json",
        "conditions-results.csv",
        "mediation-heads.csv",
        "cross-transfer.csv",
        "report.json",
    )
    (root / "SHA256SUMS").write_text("".join(f"{digest(root / f)}  {f}\n" for f in files), encoding="ascii")
    sha = verify_sums(root)

    # --- 6. Console Report ---
    print(f"=== Stage 30B: ChatML Dissection & B29..B36 Head Mediation ({rt['gpu']}, {rt['elapsed_seconds']}s, sha={sha[:16]}) ===")
    print("\n--- Part 1: 4-Condition ChatML Stair-Step (confirmatory n=32) ---")
    for cond in conds:
        s = stair_step[cond]
        ms = f"{s['swing_15_mult_vs_C0']:.2f}x" if s["swing_15_mult_vs_C0"] is not None else "n/a"
        print(
            f"  {cond:20s} [{s['token_variant']:13s}]: "
            f"B22 sel={100*s['b22_sel_inf_mis']:5.1f}% gate={100*s['b22_gate_full_bal']:5.1f}% "
            f"(B23 {100*s['b23_sel_inf_mis']:5.1f}%/{100*s['b23_gate_full_bal']:5.1f}%) | "
            f"inf_mis {100*s['inf_mis_native_acc']:5.1f}%->{100*s['inf_mis_gated_b15_acc']:5.1f}% "
            f"(+2.0={100*s['inf_mis_gated_b20_acc']:5.1f}%) | "
            f"swing±1.5={s['swing_15_margin']:+6.2f} ({ms}) | "
            f"1D-ablate={s['inf_mis_ablate_1d_margin']:+5.2f} (orth {s['inf_mis_ablate_orth_margin']:+.2f}) | "
            f"||v||={s['v_norm']:5.2f} cos(C3)={s['cos_v28_to_C3']:+.3f}"
        )

    print("\n--- 4x4 v_B28 Cosine Matrix ---")
    hdr = " " * 21 + " ".join(f"{c[:9]:>10s}" for c in conds)
    print(hdr)
    for ci in conds:
        row_s = " ".join(f"{geom['v_b28_cos'][f'{ci}_vs_{cj}']:+10.3f}" for cj in conds)
        print(f"  {ci:19s}{row_s}")

    print("\n--- Part 2: Downstream Head Blockade & DLA (B29..B36, Top-8 locked on C3 discovery) ---")
    print(f"  Top-8 Qwen heads: {', '.join(top8)}")
    print(f"  Rand-8 control:   {', '.join(p2['rand8_heads'])}")
    for cond in ("C3_chat_full", "C0_raw"):
        mc = p2["confirmatory_mediation"][cond]
        print(
            f"  [{cond:12s}] steer Δm={mc['conditions']['steer']['delta_margin']:+.3f} | "
            f"freeze Top-8 Δm={mc['conditions']['steer_block_top8']['delta_margin']:+.3f} "
            f"(mediates {mc['top8_mediation_pct']:.1f}%) | "
            f"freeze Rand-8 Δm={mc['conditions']['steer_block_rand8']['delta_margin']:+.3f} "
            f"({mc['rand8_mediation_pct']:.1f}%) | "
            f"sum Top-8 ΔDLA steer={mc['sum_top8_delta_steer_dla']:+.3f}, ablate={mc['sum_top8_delta_ablate_1d_dla']:+.3f}"
        )
    for hn in top8:
        h3 = med_c3["per_head"][hn]
        h0 = med_c0["per_head"][hn]
        print(
            f"    {hn:6s}: C3(d_steer={h3['delta_steer']:+.3f}, d_abl={h3['delta_ablate_1d']:+.3f}, d_orth={h3['delta_ablate_orth']:+.3f}) | "
            f"C0(d_steer={h0['delta_steer']:+.3f}, d_abl={h0['delta_ablate_1d']:+.3f})"
        )

    print("\n--- Part 2: 2x2 Cross-Condition Vector Transfer (confirmatory inf_mis n=32) ---")
    for tgt_cond in ("C3_chat_full", "C0_raw"):
        for slot in ("self_vec", "other_raw", "other_norm_matched"):
            r = xt[tgt_cond][slot]
            print(
                f"  target={tgt_cond:12s} | vec={r['vector_source']:12s} ({r['scale_mode']:12s}): "
                f"+1.5 acc={100*r['pos15_acc']:5.1f}% (Δm={r['pos15_delta_margin']:+6.2f}) | "
                f"swing±1.5={r['swing_15_margin']:+6.2f} logit ({r['swing_15_acc_pp']:+5.1f} pp)"
            )
    return report


if __name__ == "__main__":
    analyze()
