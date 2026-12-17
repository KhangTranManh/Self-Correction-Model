"""Analyze B20, B23 and B32 interventions paired within discovery original."""

from pathlib import Path

import numpy as np

from phase20.conflict_map.design import digest, read, write
from .discovery_report import paired_statistics
from .trajectory import CONDITIONS, load_lines, score_paths
from .trajectory_report import adjusted_holm


def analyze(root):
    for line in (root / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ")
        if digest(root / name) != checksum:
            raise ValueError(name)
    plan = read(root / "manifest.json")
    cases, rows = [], []
    for _, path, group in score_paths(root, plan):
        cases.extend(group)
        rows.extend(load_lines(path))
    stat, family = paired_statistics(cases)
    for case, row in zip(cases, rows, strict=True):
        if row["id"] != case["id"]:
            raise ValueError("Mismatched original")
    output = {}
    for side in CONDITIONS:
        data = [row["sides"][side] for row in rows]
        logits = {name: np.asarray([record[name] for record in data]) for name in data[0]}
        if len(logits) != 30 or not all(np.isfinite(v).all() for v in logits.values()):
            raise ValueError("Missing or invalid scores")
        margins = {name: value[:, 0] - value[:, 1] for name, value in logits.items()}
        by_pair = ["/".join(c["cells"][side]["candidates"]) for c in cases[::12]]
        gold = np.asarray([c["cells"][side]["gold_index"] for c in cases])
        correct = {k: (v > 0) | ((v == 0) & (gold == 0)) for k, v in margins.items()}
        effects = {}
        for key, baseline in (("B20_attention", "full"), ("B20_mlp", "full"), ("B20_both", "full"),
                              ("remainder_B23", "remainder"), ("full_B32", "full"),
                              ("sham_B23", "sham"), ("sham_B32", "sham")):
            delta = margins[key] - margins[baseline]
            pair_means = delta.reshape(8, 12).mean(axis=1)
            effect = dict(change=stat(delta, True), by_pair=dict(zip(by_pair, pair_means.tolist())),
                          leave_one_out=dict(zip(by_pair, ((delta.sum() - 12 * pair_means) / 84).tolist())),
                          fixes=int((correct[key] & ~correct[baseline]).sum()),
                          harms=int((~correct[key] & correct[baseline]).sum()),
                          ties=int((margins[key] == 0).sum()))
            if not key.startswith("B20"):
                np.testing.assert_array_equal(logits[key + "_restore"], logits[baseline])
                noise = np.mean([margins[f"{key}_noise{i}"] for i in range(3)], axis=0)
                effect["vs_noise"] = stat(margins[key] - noise, True)
                effect["vs_adjacent"] = stat(margins[key] - margins[key + "_adjacent"], True)
            effects[key] = effect
        effects["B20_interaction"] = stat(margins["B20_both"] - margins["B20_attention"]
                                          - margins["B20_mlp"] + margins["full"], True)
        output[side] = effects
    for test, p in zip(family, adjusted_holm([t["p"] for t in family]), strict=True):
        test["p_holm"] = float(p)
    return dict(report_sha256=digest(root / "report.json"), tests=len(family), directions=output)


if __name__ == "__main__":
    root = Path("outputs/phase22/iip/r22-3-be")
    results = analyze(root)
    write(root / "paired-analysis.json", results)
    for side, effects in results["directions"].items():
        for key, row in effects.items():
            print(side, key, [(name, round(row[name]["mean"], 6), round(row[name]["p_holm"], 6))
                              for name in ("change", "vs_noise", "vs_adjacent") if name in row],
                  row.get("leave_one_out", {}).get("on/off"), row.get("fixes"), row.get("harms"))
