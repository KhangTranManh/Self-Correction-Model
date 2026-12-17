"""Analyze the source-choice follow-up using matched prompts and original-level resampling."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from phase20.conflict_map.design import digest, read, write

from .source_followup import EXPECTED, FACTORS, load_chunk


SWAPS = ("label", "order", "registry", "wording", "dose", "active")
BASELINES = {"label_A": "label", "label_B": "label", "first_rule": "order", "last_rule": "order",
             "first_registry_entry": "registry", "last_registry_entry": "registry"}


def load_run(root):
    path = root / "manifest.json"
    manifest = read(path)
    identity = read(root / "scores/pair-01.json")["identity"]
    if identity["manifest_sha256"] != digest(path):
        raise ValueError("Score identity differs from the manifest")
    rows = []
    for pair in range(8):
        expected = [row for row in manifest["trials"] if row["pair"] == pair]
        rows.extend(load_chunk(expected, root / "scores" / f"pair-{pair + 1:02}.jsonl", identity))
    if Counter(row["arm"] for row in rows) != EXPECTED:
        raise ValueError("Missing scored rows")
    return rows, identity


def x_margin(row):
    index = row["x_index"]
    return row["logits"][index] - row["logits"][1 - index]


def choose_x(row):
    return row["chosen"] == row["candidates"][row["x_index"]]


def center_interval(values, original_pairs, *, seed=21, resamples=10_000):
    by_pair = defaultdict(list)
    for original, value in values.items():
        by_pair[original_pairs[original]].append(value)
    rng = np.random.default_rng(seed)
    samples = []
    for pair in sorted(by_pair):
        group = np.asarray(by_pair[pair], dtype=float)
        indices = rng.integers(len(group), size=(resamples, len(group)))
        samples.append(group[indices].mean(axis=1))
    draws = np.mean(samples, axis=0)
    return {"mean": float(np.mean(list(values.values()))), "ci95": np.quantile(draws, [.025, .975]).tolist()}


def switch_results(rows):
    pairs = defaultdict(dict)
    for row in rows:
        key = (row["item_id"], *(row[factor] for factor in FACTORS if factor != "active"))
        pairs[key][row["active"]] = "X" if choose_x(row) else "Y"
    if any(pair.keys() != {0, 1} for pair in pairs.values()):
        raise ValueError("Incomplete validity pairs")
    counts = Counter(pair[0] + pair[1] for pair in pairs.values())
    return {"pairs": len(pairs), "both_correct": counts["XY"] / len(pairs),
            "counts": {state: counts[state] for state in ("XX", "XY", "YX", "YY")}}


def effects(rows):
    grid = {(row["item_id"], tuple(row[factor] for factor in FACTORS)): row for row in rows}
    original_pairs = {row["item_id"]: row["pair"] for row in rows}
    results = {}
    by_wording = {}
    wording_index = FACTORS.index("wording")
    for factor in SWAPS:
        index = FACTORS.index(factor)
        differences = defaultdict(list)
        conditioned = defaultdict(lambda: defaultdict(list))
        for (item, values), row in grid.items():
            if values[index] == 0:
                swap = (*values[:index], 1, *values[index + 1:])
                other = grid[item, swap]
                delta = x_margin(other) - x_margin(row)
                differences[item].append(delta)
                conditioned[values[wording_index]][item].append(delta)
        results[factor] = center_interval({item: np.mean(deltas) for item, deltas in differences.items()}, original_pairs)
        if factor != "wording":
            means = {level: {item: np.mean(deltas) for item, deltas in group.items()}
                     for level, group in conditioned.items()}
            by_wording[factor] = {str(level): center_interval(values, original_pairs) for level, values in means.items()}
            by_wording[factor]["wording_interaction"] = center_interval(
                {item: means[1][item] - means[0][item] for item in original_pairs}, original_pairs)
    return results, by_wording


def baselines(rows):
    results = {}
    for baseline, factor in BASELINES.items():
        reverse = baseline in ("label_B", "last_rule", "last_registry_entry")
        follows = [row["candidates"][row["x_index"] ^ row[factor] ^ int(reverse)] for row in rows]
        results[baseline] = {"accuracy": float(np.mean([selected == row["gold"] for selected, row in zip(follows, rows)])),
                             "agreement_with_model": float(np.mean([selected == row["chosen"]
                                                                     for selected, row in zip(follows, rows)]))}
    return results


def accuracy(rows):
    return float(np.mean([row["chosen"] == row["gold"] for row in rows]))


def compare_readouts(core):
    groups = defaultdict(dict)
    for row in core:
        cell = (row["item_id"], *(row[factor] for factor in FACTORS if factor != "readout"))
        groups[cell][row["readout"]] = row["chosen"] == row["gold"]
    count = Counter((cell[1], cell[0]) for cell in groups.values())
    return {"matched_cells": len(groups), "same_rule_chosen": (count[True, True] + count[False, False]) / len(groups),
            "both_correct": count[True, True], "status_only_correct": count[True, False],
            "answer_only_correct": count[False, True], "neither_correct": count[False, False]}


def competence(rows):
    item_margins = defaultdict(list)
    for row in rows:
        if row["arm"] == "single":
            item_margins[row["item_id"]].append(x_margin(row) * (1 - 2 * row["active"]))
    means = {item: float(np.mean(values)) for item, values in item_margins.items()}
    boundaries = np.quantile(list(means.values()), [1 / 3, 2 / 3]).tolist()
    tiers = {item: int(np.searchsorted(boundaries, margin)) for item, margin in means.items()}
    groups = defaultdict(list)
    for row in rows:
        if row["arm"] in ("single", "oracle"):
            groups[row["arm"], tiers[row["item_id"]], row["order"]].append(row)
    return {"cutpoints": boundaries, "groups": [{"arm": arm, "tier": tier, "order": order, "rows": len(group),
                                                   "accuracy": accuracy(group)}
                                                  for (arm, tier, order), group in sorted(groups.items())]}


def summarize(rows):
    core = [row for row in rows if row["arm"] == "core"]
    output = {"rows_by_arm": dict(Counter(row["arm"] for row in rows)), "readouts": {},
              "matched_readouts": compare_readouts(core), "competence": competence(rows)}
    for readout, index in (("status", 1), ("answer", 0)):
        selected = [row for row in core if row["readout"] == index]
        slices = {key: {level: [row for row in selected if row[key] == level] for level in (0, 1)}
                  for key in SWAPS}
        controls = {arm: [row for row in rows if row["arm"] == arm and row["readout"] == index]
                    for arm in ("no_rule", "no_status")}
        contrasts, by_wording = effects(selected)
        output["readouts"][readout] = {
            "core_accuracy": accuracy(selected), "switches": switch_results(selected),
            "swap_effects_on_x_margin": contrasts, "swap_effects_by_wording": by_wording, "baselines": baselines(selected),
            "factor_cells": {key: {level: {"accuracy": accuracy(group), "rows": len(group),
                                           "x_choice_rate": float(np.mean([choose_x(row) for row in group]))}
                                   for level, group in levels.items()} for key, levels in slices.items()},
            "switches_by_wording": {level: switch_results(group) for level, group in slices["wording"].items()},
            "controls": {arm: {"rows": len(group), "first_candidate_choice": float(
                np.mean([row["chosen"] == row["candidates"][0] for row in group])),
                "mean_first_candidate_margin": float(np.mean([row["logits"][0] - row["logits"][1] for row in group]))}
                for arm, group in controls.items()},
        }
    status = output["readouts"]["status"]
    groups = output["competence"]["groups"]
    output["gate_checks"] = {
        "tier_order_coverage": len(groups) == 12,
        "single": all(group["accuracy"] >= .8 for group in groups if group["arm"] == "single"),
        "oracle": all(group["accuracy"] >= .9 for group in groups if group["arm"] == "oracle"),
        "status": status["core_accuracy"] >= .8,
        "both_assignments": status["switches"]["both_correct"] >= .7,
    }
    return output


def markdown(results):
    records = results["rows_by_arm"]
    lines = ["# Phase 21 source-choice follow-up", "",
             f"Scored {sum(records.values()):,} rows including {records['core']:,} core rows on 32 fresh originals.", "",
             "| Readout | Accuracy | Both assignments correct | Both assignments correct / pairs |",
             "| --- | ---: | ---: | ---: |"]
    for readout, values in results["readouts"].items():
        switch = values["switches"]
        lines.append(f"| {readout} | {values['core_accuracy']:.2%} | {switch['both_correct']:.2%} | "
                     f"{switch['counts']['XY']:,} / {switch['pairs']:,} |")
    matched = results["matched_readouts"]
    lines.extend(["", f"Across {matched['matched_cells']:,} matched cells, the two readouts chose the same "
                  f"underlying rule in {matched['same_rule_chosen']:.2%} of cases.", "",
                  "## Effects of changing one prompt factor", "",
                  "Each effect is the change in rule X's margin over Y. Brackets give 95% bootstrap intervals over "
                  "originals. For the validity swap, the negative direction favors the newly active rule Y.", "",
                  "| Swap | Source label readout | Rule answer readout |", "| --- | ---: | ---: |"])
    descriptions = {"label": "X label A → B", "order": "X rule first → second",
                    "registry": "X registry entry first → second", "wording": "First → second status wording",
                    "dose": "One → two X records", "active": "X active → Y active"}
    for factor, name in descriptions.items():
        columns = []
        for values in results["readouts"].values():
            contrast = values["swap_effects_on_x_margin"][factor]
            lo, hi = contrast["ci95"]
            columns.append(f"{contrast['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        lines.append(f"| {name} | {' | '.join(columns)} |")
    lines.extend(["", "## G21-0 checks", "", "| Check | Outcome |", "| --- | --- |"])
    names = {"tier_order_coverage": "All strength tiers and rule orders", "single": "Single rule ≥80% per group",
             "oracle": "Oracle ≥90% per group", "status": "Status accuracy ≥80%",
             "both_assignments": "Both status assignments correct ≥70%"}
    for check, passed in results["gate_checks"].items():
        lines.append(f"| {names[check]} | {'Pass' if passed else 'Fail'} |")
    lines.extend(["", "[Full statistics](report.json) · [Experiment manifest](manifest.json) · [Checksums](SHA256SUMS)"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    rows, identity = load_run(args.run)
    results = {**summarize(rows), "identity": identity}
    write(args.run / "report.json", results)
    pending = args.run / "report.md.pending"
    pending.write_text(markdown(results), encoding="utf-8", newline="\n")
    pending.replace(args.run / "report.md")
    for readout, values in results["readouts"].items():
        print(f"{readout} {values['core_accuracy']:.2%}; both {values['switches']['both_correct']:.2%}")
        for factor, result in values["swap_effects_on_x_margin"].items():
            lo, hi = result["ci95"]
            print(f"{factor:8} {result['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(results["gate_checks"])


if __name__ == "__main__":
    main()
