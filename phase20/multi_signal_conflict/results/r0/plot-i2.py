from collections import defaultdict
from csv import DictReader
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
curves = defaultdict(list)
with (root / "layer_metrics.csv").open(encoding="utf-8") as stream:
    for row in DictReader(stream):
        if (row["item_id"] != "all" and row["split"] == "tune" and row["outcome"] == "all"):
            curves[row["item_id"], row["condition"]].append(row)
items = sorted({item for item, _ in curves})
fig, axes = plt.subplots(2, 4, figsize=(12, 5.3), sharex=True, sharey=True, layout="constrained")
colors = {"conflict":"#bb4c3b", "agreement":"#267f6f", "neutral":"#28496a"}
for axis, item in zip(axes.flat, items, strict=True):
    for condition, color in colors.items():
        rows = sorted(curves[item, condition], key=lambda row:int(row["state"]))
        axis.plot([int(row["state"]) for row in rows], [float(row["mean_margin"]) for row in rows],
                  label=condition.capitalize(), color=color, linewidth=1.6)
        if condition == "conflict":
            axis.fill_between([int(row["state"]) for row in rows], [float(row["q25"]) for row in rows],
                              [float(row["q75"]) for row in rows], color=color, alpha=.15)
    axis.axhline(0,color="#888888",linewidth=.8)
    axis.set_title(item)
    axis.grid(axis="y",alpha=.17)
    axis.spines[["top","right"]].set_visible(False)
handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
fig.supylabel("Gold minus alternative logit")
fig.supxlabel("Residual state")
fig.savefig(root / "layer_metrics.png",dpi=180)