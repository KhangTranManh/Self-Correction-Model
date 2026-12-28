"""Stage 29D analysis: compare Dial 1 (Gate + Selector) and Dial 2 (Steering) depth
across Qwen2.5-3B, SmolLM2-1.7B (Llama), Phi-2, and Pythia-6.9B."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase24.edges_report import write_csv
from phase24.prepare import check, digest, read, verify_sums
from phase25.prepare import freeze
from .cross_family import ROOT


def analyze():
    plan = read(ROOT / "plan.json")
    rt = read(ROOT / "raw/runtime.json")
    results = read(ROOT / "raw/results.json")
    check(digest(ROOT / "raw/results.json") == rt["results_sha256"], "results sha256")

    summary = {}
    csv_rows = []
    for mid in plan["models"]:
        r = results[mid]
        check(r["sham_ok"], f"sham failed on {mid}")
        pr = r["preservation"]
        worst_other = min(pr[a]["gated_delta_pp"] for a in ("inf_val", "noa_mis", "unm_invocab", "unm_wrong_code"))
        summary[mid] = dict(
            n_layers=r["n_layers"],
            hidden_size=r["hidden_size"],
            dial1_block=r["best_dial1_block"],
            dial1_depth_pct=round(100.0 * r["best_dial1_depth"], 1),
            dial1_sel_inf_mis=r["best_dial1_stats"]["sel_inf_mis"],
            dial1_gate_full_bal=r["best_dial1_stats"]["gate_full_bal"],
            dial1_gate_inv_bal=r["best_dial1_stats"]["gate_inv_bal"],
            dial2_block=r["best_dial2_block"],
            dial2_depth_pct=round(100.0 * r["best_dial2_depth"], 1),
            dial2_beta=r["best_dial2_beta"],
            inf_mis_native=pr["inf_mis"]["native_acc"],
            inf_mis_gated=pr["inf_mis"]["gated_acc"],
            inf_mis_delta_pp=pr["inf_mis"]["gated_delta_pp"],
            inf_mis_noise_pp=pr["inf_mis"]["noise_delta_pp"],
            worst_other_gated_pp=worst_other,
            worst_other_ungated_pp=min(pr[a]["ungated_delta_pp"] for a in ("inf_val", "noa_mis", "unm_invocab", "unm_wrong_code")),
            noa_fp=pr["noa_mis"]["gate_fire_rate"],
            unm_iv_fp=pr["unm_invocab"]["gate_fire_rate"],
            unm_wc_fp=pr["unm_wrong_code"]["gate_fire_rate"],
        )
        for row in r["layer_scan"]:
            csv_rows.append(dict(model=mid, **row))

    write_csv(ROOT / "layer-scan.csv", csv_rows)

    # 2-panel cross-family figure
    fig_dir = Path("phase29/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))
    colors = {"Qwen/Qwen2.5-3B": "#00796b", "HuggingFaceTB/SmolLM2-1.7B": "#1565c0", "microsoft/phi-2": "#c88a1e"}
    short = {"Qwen/Qwen2.5-3B": "Qwen2.5-3B (36L)", "HuggingFaceTB/SmolLM2-1.7B": "SmolLM2-1.7B / Llama (24L)", "microsoft/phi-2": "Phi-2 (32L)"}

    for mid in plan["models"]:
        ls = results[mid]["layer_scan"]
        depths = [100.0 * x["depth_frac"] for x in ls]
        ax1.plot(depths, [100.0 * x["sel_inf_mis"] for x in ls], "-o", ms=3, lw=2, color=colors[mid], label=f"{short[mid]} Selector")
        ax1.plot(depths, [100.0 * x["gate_full_bal"] for x in ls], "--", lw=1.6, color=colors[mid], alpha=0.8)
    ax1.axvline(37.5, color="#546e7a", ls=":", lw=1.3, label="Pythia-6.9B Dial 1 (B12 = 37.5%)")
    ax1.set_xlabel("Relative depth (% of blocks)")
    ax1.set_ylabel("Unseen confirmatory accuracy (%)")
    ax1.set_ylim(40, 105)
    ax1.set_title("A  Dial 1 (solid=Selector, dashed=Gate_full)", loc="left", fontweight="bold")
    ax1.legend(frameon=False, fontsize=8, loc="lower right")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Causal Dial 2 steering gain vs depth (best beta at each scanned block)
    for mid in plan["models"]:
        sw = results[mid]["steer_sweep"]
        by_b = {}
        for row in sw:
            b = row["block"]
            if b not in by_b or row["delta_pp"] > by_b[b]["delta_pp"]:
                by_b[b] = row
        pts = sorted(by_b.values(), key=lambda x: x["block"])
        ax2.plot([100.0 * x["depth_frac"] for x in pts], [x["delta_pp"] for x in pts], "-s", ms=4.5, lw=2, color=colors[mid], label=short[mid])
    ax2.axvline(43.75, color="#546e7a", ls=":", lw=1.3, label="Pythia-6.9B Dial 2 (B14 = 43.8%)")
    ax2.axhline(0, color="#263238", lw=0.8)
    ax2.set_xlabel("Relative steering depth (% of blocks)")
    ax2.set_ylabel("Gated inf_mis gain (pp)")
    ax2.set_title("B  Dial 2 causal steering gain across depth", loc="left", fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.2, loc="upper right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(fig_dir / "phase29d-cross-family.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    report = dict(stage=plan["stage"], runtime=rt, summary=summary, models=results)
    freeze(ROOT / "report.json", report)
    files = ("plan.json", "raw/runtime.json", "raw/results.json", "layer-scan.csv", "report.json")
    (ROOT / "SHA256SUMS").write_text("".join(f"{digest(ROOT / f)}  {f}\n" for f in files), encoding="ascii")
    verify_sums(ROOT)

    print(f"=== 29D Cross-Family Dial Localization ({rt['gpu']}) ===")
    for mid, s in summary.items():
        print(f"  {mid:28s} ({s['n_layers']:2d}L): "
              f"Dial1=B{s['dial1_block']:2d} ({s['dial1_depth_pct']:4.1f}%, sel={100*s['dial1_sel_inf_mis']:5.1f}%, gate_full={100*s['dial1_gate_full_bal']:5.1f}%) | "
              f"Dial2=B{s['dial2_block']:2d} ({s['dial2_depth_pct']:4.1f}%, b={s['dial2_beta']}) | "
              f"inf_mis {100*s['inf_mis_native']:5.1f}%->{100*s['inf_mis_gated']:5.1f}% ({s['inf_mis_delta_pp']:+5.1f} pp; noise {s['inf_mis_noise_pp']:+4.1f}) | "
              f"worst_other gated={s['worst_other_gated_pp']:+4.1f} ungated={s['worst_other_ungated_pp']:+4.1f} | "
              f"FP noa/iv/wc={100*s['noa_fp']:.0f}%/{100*s['unm_iv_fp']:.0f}%/{100*s['unm_wc_fp']:.0f}%")


if __name__ == "__main__":
    analyze()
