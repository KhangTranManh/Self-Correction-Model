"""Part 3 of the leak-free control addendum: recovery, intervals and labels per selected cell."""

import argparse
import json
from pathlib import Path

import numpy as np

from .round1_report import ALPHA, ratio_bootstrap
from .round1_run import MIN_GAP, SEED

CONTROLS = ("cross", "mean", "noise")


def summarize(records, round1_heldout):
    rng = np.random.default_rng(SEED)
    old = {r["pair_id"]: r for contrast in ("S", "P") for r in round1_heldout["records"][contrast]}
    out = {}
    for contrast in ("S", "P"):
        kept = [r for r in records if r["contrast"] == contrast and r["d_clean"] - r["d_corrupted"] >= MIN_GAP]
        clusters = [r["cluster"] for r in kept]
        den = [r["d_clean"] - r["d_corrupted"] for r in kept]
        rows = []
        for label in (kept[0]["cells"] if kept else []):
            state, name = label.split("|")
            kinds = ("patch", *CONTROLS)
            nums = [[r["cells"][label][k] - r["d_corrupted"] for r in kept] for k in kinds]
            old_key = f"own|{state}|{name}"
            nums.append([old[r["pair_id"]]["cells"][old_key]["sham"] - r["d_corrupted"] for r in kept])
            point, boot = ratio_bootstrap(clusters, nums, den, rng)
            row = {"state": int(state), "name": name, "R_patch": float(point[0]),
                   "R_old_sham": float(point[-1])}
            for k, kind in enumerate(CONTROLS, 1):
                row[f"R_{kind}"] = float(point[k])
                row[f"lower_{kind}"] = float(np.quantile(boot[:, 0] - boot[:, k], ALPHA))
            if row["R_patch"] >= 0.30 and all(row[f"lower_{kind}"] > 0 for kind in CONTROLS):
                row["label"] = "content-specific"
            elif row["R_patch"] >= 0.30:
                row["label"] = "location-only (disruption)"
            else:
                row["label"] = "below 0.30"
            rows.append(row)
        out[contrast] = {"kept": len(kept), "pairs": sum(r["contrast"] == contrast for r in records),
                         "clusters": len(set(clusters)), "cells": rows}
    return out


def markdown(summary, meta, audit):
    lines = ["## Addendum: leak-free controls (post-hoc, descriptive)", "",
             "This section was added after the Round 1 gate and does not change it. The cells are the same ones selected on "
             "discovery, and the held-out pairs are the same. No donor prompt contains either candidate word of its target "
             f"(audit: {json.dumps(audit)}). [Addendum protocol](../round1_sham_protocol.md)", "",
             f"Run: {meta['gpu']}, torch {meta['torch']}, transformers {meta['transformers']}; "
             f"control manifest {meta['controls_sha256'][:12]}….", "",
             "| Contrast | Cell | R patch | R old sham | R cross-item | R mean | R noise | Lower: patch − cross | patch − mean | patch − noise | Label |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for contrast, data in summary.items():
        for c in data["cells"]:
            lines.append(f"| {contrast} | state {c['state']} `{c['name']}` | {c['R_patch']:.2f} | {c['R_old_sham']:.2f} | "
                         f"{c['R_cross']:.2f} | {c['R_mean']:.2f} | {c['R_noise']:.2f} | {c['lower_cross']:+.2f} | "
                         f"{c['lower_mean']:+.2f} | {c['lower_noise']:+.2f} | {c['label']} |")
    for contrast, data in summary.items():
        lines.append(f"\n{contrast}: {data['kept']} of {data['pairs']} held-out pairs kept in {data['clusters']} clusters.")
    lines.append(f"\nLower limits are one-sided at α = {ALPHA:.4f} from 10,000 cluster resamples.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--round1-heldout", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    run = json.loads(args.run.read_text(encoding="utf-8"))
    controls = json.loads(args.controls.read_text(encoding="utf-8"))
    heldout = json.loads(args.round1_heldout.read_text(encoding="utf-8"))
    summary = summarize(run["records"], heldout)
    (args.report_dir / "round1-leakfree-summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (args.report_dir / "round1-leakfree.md").write_text(markdown(summary, run["meta"], controls["audit"]), encoding="utf-8")
    for contrast, data in summary.items():
        for c in data["cells"]:
            print(contrast, c["state"], c["name"], c["label"])


if __name__ == "__main__":
    main()
