"""Stage 29G analysis: Post-Trained / Instruct transfer & Base-vs-Instruct comparison.

Generates:
  - outputs/phase29/29g/instruct-results.csv
  - outputs/phase29/29g/report.json
  - outputs/phase29/29g/SHA256SUMS (verified via verify_sums)
  - phase29/figures/phase29g-instruct.png (comparing Base [29D/29E] vs Instruct [29G])
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase24.edges_report import write_csv
from phase24.prepare import check, digest, read, verify_sums
from phase25.prepare import freeze
from .instruct_29g import ROOT

ROOT_29D = Path("outputs/phase29/29d")
ROOT_29E = Path("outputs/phase29/29e")
DOSE_XS = (-1.5, -1.0, 0.0, 1.0, 1.5, 2.0, 3.0)


def _load_base_references():
    r29d = read(ROOT_29D / "report.json")
    r29e = read(ROOT_29E / "report.json")

    def _pack(mid_29d, lbl_29e, display):
        s_d = r29d["summary"][mid_29d]
        m_e = r29e["models"][lbl_29e]
        hl_e = m_e["headline"]
        im_e = m_e["arms"]["inf_mis"]["conditions"]
        return dict(
            display=display,
            model_id=mid_29d,
            n_layers=s_d["n_layers"],
            hidden_size=s_d["hidden_size"],
            dial1_block=s_d["dial1_block"],
            dial1_depth_pct=s_d["dial1_depth_pct"],
            dial1_sel_inf_mis=s_d["dial1_sel_inf_mis"],
            dial1_gate_full_bal=s_d["dial1_gate_full_bal"],
            dial2_block=s_d["dial2_block"],
            dial2_depth_pct=s_d["dial2_depth_pct"],
            inf_mis_native_29d=s_d["inf_mis_native"],
            inf_mis_gated_29d=s_d["inf_mis_gated"],
            inf_mis_delta_pp_29d=s_d["inf_mis_delta_pp"],
            worst_other_gated_pp=s_d["worst_other_gated_pp"],
            worst_other_ungated_pp=s_d["worst_other_ungated_pp"],
            noa_fp=s_d["noa_fp"],
            unm_iv_fp=s_d["unm_iv_fp"],
            unm_wc_fp=s_d["unm_wc_fp"],
            inf_mis_native_29e=hl_e["inf_mis_native_acc"],
            peak_pos_key=hl_e["peak_pos_key"],
            peak_pos_acc=hl_e["peak_pos_acc"],
            peak_pos_delta_pp=hl_e["peak_pos_delta_pp"],
            inf_mis_ablate_1d_pp=hl_e["inf_mis_ablate_1d_pp"],
            inf_mis_ablate_1d_margin=hl_e["inf_mis_ablate_1d_margin"],
            inf_mis_ablate_orth_pp=hl_e["inf_mis_ablate_orth_pp"],
            inf_mis_ablate_orth_margin=hl_e["inf_mis_ablate_orth_margin"],
            inf_val_ablate_1d_pp=hl_e["inf_val_ablate_1d_pp"],
            inf_val_ablate_1d_margin=hl_e["inf_val_ablate_1d_margin"],
            swing_15_acc_pp=hl_e["swing_15_acc_pp"],
            swing_15_margin=hl_e["swing_15_margin"],
            dose_margins={
                str(b): im_e["native"]["mean_margin"] if b == 0.0 else im_e[f"beta_{b:+.1f}"]["mean_margin"]
                for b in DOSE_XS
            },
            dose_accs={
                str(b): im_e["native"]["acc"] if b == 0.0 else im_e[f"beta_{b:+.1f}"]["acc"]
                for b in DOSE_XS
            },
        )

    return dict(
        qwen_base=_pack("Qwen/Qwen2.5-3B", "Qwen2.5-3B (Qwen2.5)", "Qwen2.5-3B Base"),
        smol_base=_pack("HuggingFaceTB/SmolLM2-1.7B", "SmolLM2-1.7B (Llama)", "SmolLM2-1.7B Base"),
        phi2_base=_pack("microsoft/phi-2", "Phi-2 (Phi)", "Phi-2 Base"),
    )


def analyze():
    plan = read(ROOT / "plan.json")
    rt = read(ROOT / "raw/runtime.json")
    results = read(ROOT / "raw/results.json")
    check(digest(ROOT / "raw/results.json") == rt["results_sha256"], "results sha256")
    base_ref = _load_base_references()

    cond_labels = [c["label"] for g in plan["model_groups"] for c in g["conditions"]]
    summary = {}
    csv_rows = []

    for lbl in cond_labels:
        r = results[lbl]
        check(r["sham_ok"], f"sham failed on {lbl}")
        hl = r["headline"]
        im = r["dose_response"]["inf_mis"]["conditions"]
        summary[lbl] = dict(
            model_id=r["model_id"],
            format=r["format"],
            n_layers=r["n_layers"],
            hidden_size=r["hidden_size"],
            rel_v_norm=r["rel_v_norm"],
            **hl,
        )
        # Write condition-level dose-response & summary rows to CSV
        for arm, adata in r["dose_response"].items():
            for ck, cv in adata["conditions"].items():
                csv_rows.append(dict(
                    condition_label=lbl,
                    model_id=r["model_id"],
                    format=r["format"],
                    dial1_block=r["best_dial1_block"],
                    dial2_block=r["best_dial2_block"],
                    arm=arm,
                    intervention=ck,
                    acc=cv["acc"],
                    delta_pp=cv["delta_pp"],
                    mean_margin=cv["mean_margin"],
                    delta_margin=cv["delta_margin"],
                    n=cv["n"],
                ))
        for arm, pv in r["preservation"].items():
            csv_rows.append(dict(
                condition_label=lbl,
                model_id=r["model_id"],
                format=r["format"],
                dial1_block=r["best_dial1_block"],
                dial2_block=r["best_dial2_block"],
                arm=arm,
                intervention="preservation_gated_b15",
                acc=pv["gated_acc"],
                delta_pp=pv["gated_delta_pp"],
                mean_margin=None,
                delta_margin=None,
                n=plan["confirmatory_cases"],
            ))

    write_csv(ROOT / "instruct-results.csv", csv_rows)

    # Structured Base-vs-Instruct paired comparisons
    pairs = [
        ("Qwen2.5-3B", base_ref["qwen_base"], results["Qwen2.5-3B-Instruct [raw]"]),
        ("Qwen2.5-3B (chat)", base_ref["qwen_base"], results["Qwen2.5-3B-Instruct [chat]"]),
        ("SmolLM2-1.7B", base_ref["smol_base"], results["SmolLM2-1.7B-Instruct [raw]"]),
        ("Phi-2 vs Phi-3.5-mini", base_ref["phi2_base"], results["Phi-3.5-mini-instruct [raw]"]),
    ]
    base_vs_instruct = []
    for name, b, inst in pairs:
        ih = inst["headline"]
        base_vs_instruct.append(dict(
            comparison=name,
            base_model=b["display"],
            instruct_condition=inst["label"],
            base_dial1=f"B{b['dial1_block']}/{b['n_layers']} ({b['dial1_depth_pct']:.1f}%)",
            inst_dial1=f"B{ih['dial1_block']}/{inst['n_layers']} ({ih['dial1_depth_pct']:.1f}%)",
            dial1_depth_shift_pct=round(ih["dial1_depth_pct"] - b["dial1_depth_pct"], 1),
            base_dial2=f"B{b['dial2_block']}/{b['n_layers']} ({b['dial2_depth_pct']:.1f}%)",
            inst_dial2=f"B{ih['dial2_block']}/{inst['n_layers']} ({ih['dial2_depth_pct']:.1f}%)",
            dial2_depth_shift_pct=round(ih["dial2_depth_pct"] - b["dial2_depth_pct"], 1),
            base_inf_mis_native=b["inf_mis_native_29e"],
            inst_inf_mis_native=ih["inf_mis_native_acc"],
            base_peak_acc=b["peak_pos_acc"],
            inst_peak_acc=ih["peak_pos_acc"],
            base_ablate_1d_margin=b["inf_mis_ablate_1d_margin"],
            inst_ablate_1d_margin=ih["inf_mis_ablate_1d_margin"],
            base_swing_15_margin=b["swing_15_margin"],
            inst_swing_15_margin=ih["swing_15_margin"],
        ))

    # 3-panel Base vs Instruct figure
    fig_dir = Path("phase29/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.9))

    colors = {
        "Qwen2.5-3B-Instruct [raw]": "#00796b",
        "Qwen2.5-3B-Instruct [chat]": "#00acc1",
        "SmolLM2-1.7B-Instruct [raw]": "#1565c0",
        "Phi-3.5-mini-instruct [raw]": "#d84315",
    }
    short = {
        "Qwen2.5-3B-Instruct [raw]": "Qwen2.5-3B-Inst [raw]",
        "Qwen2.5-3B-Instruct [chat]": "Qwen2.5-3B-Inst [chat]",
        "SmolLM2-1.7B-Instruct [raw]": "SmolLM2-1.7B-Inst [raw]",
        "Phi-3.5-mini-instruct [raw]": "Phi-3.5-mini-Inst [raw]",
    }

    # Panel A: Dial 1 depth curves (solid = Selector, dashed = Gate_full) across Instruct conditions
    for lbl in cond_labels:
        ls = results[lbl]["layer_scan"]
        ds = [100.0 * x["depth_frac"] for x in ls]
        ax1.plot(ds, [100.0 * x["sel_inf_mis"] for x in ls], "-o", ms=2.6, lw=1.9, color=colors[lbl], label=short[lbl])
        ax1.plot(ds, [100.0 * x["gate_full_bal"] for x in ls], "--", lw=1.3, color=colors[lbl], alpha=0.75)
    ax1.axvline(base_ref["qwen_base"]["dial1_depth_pct"], color="#00796b", ls=":", lw=1.1, alpha=0.7)
    ax1.axvline(base_ref["smol_base"]["dial1_depth_pct"], color="#1565c0", ls=":", lw=1.1, alpha=0.7)
    ax1.set_xlabel("Relative depth (% of blocks)")
    ax1.set_ylabel("Unseen confirmatory accuracy (%)")
    ax1.set_ylim(40, 105)
    ax1.set_title("A  Instruct Dial 1 (solid=Sel, dash=Gate_full)", loc="left", fontweight="bold", fontsize=10)
    ax1.legend(frameon=False, fontsize=7.6, loc="lower right")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: 2-sided Dose-Response (logit margin vs beta on inf_mis) Base (dashed) vs Instruct (solid)
    for lbl in cond_labels:
        im = results[lbl]["dose_response"]["inf_mis"]["conditions"]
        ys = [im["native"]["mean_margin"] if b == 0.0 else im[f"beta_{b:+.1f}"]["mean_margin"] for b in DOSE_XS]
        ax2.plot(DOSE_XS, ys, "-o", lw=2.0, ms=4.0, color=colors[lbl], label=short[lbl])
    ax2.plot(
        DOSE_XS, [base_ref["qwen_base"]["dose_margins"][str(b)] for b in DOSE_XS],
        "--^", lw=1.4, ms=3.5, color="#00796b", alpha=0.65, label="Qwen2.5-3B Base (29E)",
    )
    ax2.plot(
        DOSE_XS, [base_ref["smol_base"]["dose_margins"][str(b)] for b in DOSE_XS],
        "--^", lw=1.4, ms=3.5, color="#1565c0", alpha=0.65, label="SmolLM2-1.7B Base (29E)",
    )
    ax2.axhline(0, color="#607d8b", lw=0.8, ls="--")
    ax2.axvline(0, color="#607d8b", lw=0.8, ls=":")
    ax2.set_xlabel("Steering dose β (units of v_B)")
    ax2.set_ylabel("Mean logit margin (gold − draft)")
    ax2.set_title("B  Base vs Instruct 2-sided dose–response", loc="left", fontweight="bold", fontsize=10)
    ax2.legend(frameon=False, fontsize=7.2, loc="upper left")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel C: 1D Necessity Ablation (Δlogit on inf_mis) Base vs Instruct vs Orth Sham
    bar_specs = [
        ("Qwen\nBase", base_ref["qwen_base"]["inf_mis_ablate_1d_margin"], base_ref["qwen_base"]["inf_mis_ablate_orth_margin"], "#80cbc4"),
        ("Qwen\nInst raw", results["Qwen2.5-3B-Instruct [raw]"]["headline"]["inf_mis_ablate_1d_margin"], results["Qwen2.5-3B-Instruct [raw]"]["headline"]["inf_mis_ablate_orth_margin"], "#00796b"),
        ("Qwen\nInst chat", results["Qwen2.5-3B-Instruct [chat]"]["headline"]["inf_mis_ablate_1d_margin"], results["Qwen2.5-3B-Instruct [chat]"]["headline"]["inf_mis_ablate_orth_margin"], "#00acc1"),
        ("Smol\nBase", base_ref["smol_base"]["inf_mis_ablate_1d_margin"], base_ref["smol_base"]["inf_mis_ablate_orth_margin"], "#90caf9"),
        ("Smol\nInst raw", results["SmolLM2-1.7B-Instruct [raw]"]["headline"]["inf_mis_ablate_1d_margin"], results["SmolLM2-1.7B-Instruct [raw]"]["headline"]["inf_mis_ablate_orth_margin"], "#1565c0"),
        ("Phi-3.5\nInst raw", results["Phi-3.5-mini-instruct [raw]"]["headline"]["inf_mis_ablate_1d_margin"], results["Phi-3.5-mini-instruct [raw]"]["headline"]["inf_mis_ablate_orth_margin"], "#d84315"),
    ]
    x = np.arange(len(bar_specs))
    w = 0.36
    ax3.bar(x - w / 2, [b[1] for b in bar_specs], w, color=[b[3] for b in bar_specs], label="1D dial ablation")
    ax3.bar(x + w / 2, [b[2] for b in bar_specs], w, color="#b0bec5", label="1D orth sham")
    ax3.axhline(0, color="#263238", lw=0.9)
    ax3.set_xticks(x)
    ax3.set_xticklabels([b[0] for b in bar_specs], fontsize=8)
    ax3.set_ylabel("Logit margin Δ(gold − draft)")
    ax3.set_title("C  1D necessity ablation (Base vs Instruct)", loc="left", fontweight="bold", fontsize=10)
    ax3.legend(frameon=False, fontsize=7.8, loc="lower left")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(fig_dir / "phase29g-instruct.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    report = dict(
        stage=plan["stage"],
        runtime=rt,
        base_references=base_ref,
        base_vs_instruct=base_vs_instruct,
        summary=summary,
        conditions=results,
    )
    freeze(ROOT / "report.json", report)
    files = ("plan.json", "raw/runtime.json", "raw/results.json", "instruct-results.csv", "report.json")
    (ROOT / "SHA256SUMS").write_text("".join(f"{digest(ROOT / f)}  {f}\n" for f in files), encoding="ascii")
    verify_sums(ROOT)

    print(f"=== 29G Post-Trained / Instruct Model Transfer ({rt['gpu']}) ===")
    for lbl in cond_labels:
        s = summary[lbl]
        print(
            f"  {lbl:32s} ({s['n_layers']:2d}L): "
            f"D1=B{s['dial1_block']:2d} ({s['dial1_depth_pct']:4.1f}%, sel={100*s['dial1_sel_inf_mis']:5.1f}%, gate={100*s['dial1_gate_full_bal']:5.1f}%) | "
            f"D2=B{s['dial2_block']:2d} ({s['dial2_depth_pct']:4.1f}%) | "
            f"inf_mis {100*s['inf_mis_native_acc']:5.1f}%->{100*s['inf_mis_gated_acc']:5.1f}% "
            f"(peak {s['peak_pos_key']}={100*s['peak_pos_acc']:5.1f}%) | "
            f"1D-ablate={s['inf_mis_ablate_1d_pp']:+5.1f} pp ({s['inf_mis_ablate_1d_margin']:+.2f} logit; orth {s['inf_mis_ablate_orth_margin']:+.2f}) | "
            f"swing±1.5={s['swing_15_acc_pp']:+5.1f} pp ({s['swing_15_margin']:+.2f} logit) | "
            f"worst_other g={s['worst_other_gated_pp']:+4.1f} u={s['worst_other_ungated_pp']:+4.1f} | "
            f"FP={100*s['noa_fp']:.0f}%/{100*s['unm_iv_fp']:.0f}%/{100*s['unm_wc_fp']:.0f}%"
        )
    print("\n=== Base vs Instruct Shifts ===")
    for row in base_vs_instruct:
        print(
            f"  {row['comparison']:22s}: D1 {row['base_dial1']} -> {row['inst_dial1']} ({row['dial1_depth_shift_pct']:+.1f}%) | "
            f"D2 {row['base_dial2']} -> {row['inst_dial2']} ({row['dial2_depth_shift_pct']:+.1f}%) | "
            f"ablate Δlogit {row['base_ablate_1d_margin']:+.2f} -> {row['inst_ablate_1d_margin']:+.2f} | "
            f"swing±1.5 Δlogit {row['base_swing_15_margin']:+.2f} -> {row['inst_swing_15_margin']:+.2f}"
        )


if __name__ == "__main__":
    analyze()
