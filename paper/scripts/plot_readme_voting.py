"""Render the README comparison from the saved Phase 14 paired estimates."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "llama31_8b": "Llama 3.1 8B",
    "mistral_7b": "Mistral 7B",
    "original_solver": "Self_Correction_v1",
    "qwen25_instruct": "Qwen2.5-7B-Instruct",
}
DATASETS = {"asdiv": "ASDiv", "math13": "MATH 1–3", "gsm8k13": "GSM8K", "svamp12": "SVAMP"}


def main():
    source = ROOT / "results/phase14_paper_tables.json"
    cells = json.loads(source.read_text(encoding="utf-8"))["cells"]
    fig, panels = plt.subplots(2, 2, figsize=(9.4, 5.2), sharex=True, layout="constrained")
    fig.suptitle("Two-answer judging vs. voting over three answers", fontsize=17, fontweight="bold", color="#172b3a")
    fig.supxlabel("Accuracy difference from vote@3 (percentage points)", fontsize=11)

    for panel, (model, name) in zip(panels.flat, MODELS.items(), strict=True):
        for row, dataset in enumerate(DATASETS):
            strategies = cells[f"{model}/{dataset}"]["practical"]["strategies"]
            estimate, (low, high) = strategies["judge_lenient"]["vs_maj3"]
            if not low <= estimate <= high:
                raise ValueError(f"Invalid interval for {model}/{dataset}")
            panel.errorbar(
                100 * estimate, row, xerr=[[100 * (estimate - low)], [100 * (high - estimate)]],
                fmt="o", color="#20647a", markersize=5, elinewidth=1.5, capsize=3, zorder=3,
            )
        panel.set_title(name, loc="left", fontsize=12, fontweight="bold", color="#172b3a")
        panel.set_xlim(-12, 2)
        panel.set_xticks(range(-12, 3, 3))
        panel.set_yticks(list(range(len(DATASETS))), list(DATASETS.values()))
        panel.set_ylim(len(DATASETS) - .5, -.5)
        panel.set_facecolor("#f6f8fa")
        panel.grid(axis="x", color="#dce4ea", linewidth=.8)
        panel.axvline(0, color="#405360", linewidth=1.2, zorder=2)
        panel.tick_params(axis="both", length=0, labelbottom=True, labelsize=10)
        for spine in panel.spines.values():
            spine.set_visible(False)

    fig.savefig(ROOT / "figures/readme_judging_vs_voting.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
