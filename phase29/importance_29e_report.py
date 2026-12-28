"""Stage 29E analysis: compare Dial 2 necessity (1D ablation) and 2-sided causal strength
(dose-response accuracy & logit swing) across all 4 model families."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase24.edges_report import write_csv
from phase24.prepare import check, digest, read, verify_sums
from phase25.prepare import freeze
from .importance_29e import ROOT
from .importance_29e_gpu import BETAS


def analyze():
    plan = read(ROOT / "plan.json")
    rt = read(ROOT / "raw/runtime.json")
    results = read(ROOT / "raw/results.json")
    check(digest(ROOT / "raw/results.json") == rt["results_sha256"], "results sha256")

    csv_rows = []
    for spec in plan["model_specs"]:
        lbl = spec["label"]
        r = results[lbl]
        check(r["sham_ok"], f"sham failed on {lbl}")
        for arm, adata in r["arms"].items():
            for ck, cv in adata["conditions"].items():
                csv_rows.append(dict(model=lbl, arm=arm, condition=ck, **cv))
    write_csv(ROOT / "importance-dose-response.csv", csv_rows)

    fig_dir = Path("phase29/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9))
    palette = {
        "Pythia-6.9B (GPT-NeoX)": "#263238",
        "Phi-2 (Phi)": "#c88a1e",
        "Qwen2.5-3B (Qwen2.5)": "#00796b",
        "SmolLM2-1.7B (Llama)": "#1565c0",
    }

    # Panel A: 2-sided Dose-Response (logit margin vs beta on inf_mis)
    xs = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    for spec in plan["model_specs"]:
        lbl = spec["label"]
        im = results[lbl]["arms"]["inf_mis"]["conditions"]
        ys = [im["native"]["mean_margin"] if b == 0.0 else im[f"beta_{b:+.1f}"]["mean_margin"] for b in xs]
        ax1.plot(xs, ys, "-o", lw=2.1, ms=4.5, color=palette[lbl], label=f"{lbl} (B{spec['dial2_block']})")
    ax1.axhline(0, color="#607d8b", lw=0.9, ls="--")
    ax1.axvline(0, color="#607d8b", lw=0.8, ls=":")
    ax1.set_xlabel("Steering dose β (units of discovery half-gap v_B)")
    ax1.set_ylabel("Mean logit margin (gold − draft)")
    ax1.set_title("A  2-sided causal strength on inf_mis (n=32)", loc="left", fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.2, loc="upper left")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: 1D Necessity Ablation (removing ONLY 1 of H dimensions!) vs Orthogonal 1D sham
    labels = [s["label"].split(" ")[0] for s in plan["model_specs"]]
    x = np.arange(len(labels))
    w = 0.24
    ab_im = [results[s["label"]]["headline"]["inf_mis_ablate_1d_margin"] for s in plan["model_specs"]]
    ab_iv = [results[s["label"]]["headline"]["inf_val_ablate_1d_margin"] for s in plan["model_specs"]]
    ab_or = [results[s["label"]]["headline"]["inf_mis_ablate_orth_margin"] for s in plan["model_specs"]]
    ax2.bar(x - w, ab_im, w, color="#c62828", label="Ablate 1D dial (inf_mis)")
    ax2.bar(x, ab_iv, w, color="#ef6c00", label="Ablate 1D dial (inf_val)")
    ax2.bar(x + w, ab_or, w, color="#9e9e9e", label="Ablate 1D orth sham")
    ax2.axhline(0, color="#263238", lw=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel("Logit margin change Δ(gold − draft)")
    ax2.set_title("B  1D necessity ablation (1 of 2048–4096 dims)", loc="left", fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.3, loc="lower left")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(fig_dir / "phase29e-importance.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    report = dict(stage=plan["stage"], runtime=rt, models=results)
    freeze(ROOT / "report.json", report)
    files = ("plan.json", "raw/runtime.json", "raw/results.json", "importance-dose-response.csv", "report.json")
    (ROOT / "SHA256SUMS").write_text("".join(f"{digest(ROOT / f)}  {f}\n" for f in files), encoding="ascii")
    verify_sums(ROOT)

    print(f"=== 29E Cross-Family Dial Importance & Strength ({rt['gpu']}) ===")
    for spec in plan["model_specs"]:
        lbl = spec["label"]
        r = results[lbl]
        hl = r["headline"]
        im = r["arms"]["inf_mis"]["conditions"]
        print(f"  {lbl:24s} [B{spec['dial1_block']}->B{spec['dial2_block']}, rel_v={100*r['rel_v_norm']:.1f}%]:")
        print(f"    Necessity (1D ablate): inf_mis {hl['inf_mis_ablate_1d_pp']:+5.1f} pp ({hl['inf_mis_ablate_1d_margin']:+.2f} logit; orth {hl['inf_mis_ablate_orth_margin']:+.2f}) | "
              f"inf_val {hl['inf_val_ablate_1d_pp']:+5.1f} pp ({hl['inf_val_ablate_1d_margin']:+.2f} logit)")
        print(f"    Strength (2-sided):    -1.5->{100*im['beta_-1.5']['acc']:4.1f}% | 0->{100*im['native']['acc']:4.1f}% | +1.5->{100*im['beta_+1.5']['acc']:4.1f}% | "
              f"peak {hl['peak_pos_key']}->{100*hl['peak_pos_acc']:4.1f}% ({hl['peak_pos_delta_pp']:+5.1f} pp) | "
              f"swing±1.5={hl['swing_15_acc_pp']:+5.1f} pp ({hl['swing_15_margin']:+.2f} logit) | noise={hl['noise_10_pp']:+.1f} pp")


if __name__ == "__main__":
    analyze()
