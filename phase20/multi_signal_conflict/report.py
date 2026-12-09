"""Analyze the locked MSC discovery data with original-level paired bootstrap."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from ..conflict_map.design import PAIRS, digest, read, write
from ..conflict_map.report import correct, margin
from ..conflict_map.run import validate_scores
from .design import ARMS, SEED, check_runtime, locked
from .run import groups


SECONDARY = ("A1_archive_P0_minus_P1", "A2_archive_minus_conflict", "A2_agreement_minus_conflict", "museum_minus_fresh")


def stats(by_pair, metrics):
    rng = np.random.default_rng(SEED)
    observed, sampled = [], []
    for pair in sorted(by_pair):
        data = np.array([[row[name] for name in metrics] for _, row in sorted(by_pair[pair].items())])
        observed.append(data.mean(axis=0))
        indices = rng.integers(data.shape[0], size=(10000, data.shape[0]))
        sampled.append(data[indices].mean(axis=1))
    point = np.mean(observed, axis=0)
    draws = np.mean(sampled, axis=0)
    limits = np.quantile(draws, [.025, .975], axis=0)
    result = {}
    for index, name in enumerate(metrics):
        small = min(np.count_nonzero(draws[:, index] <= 0), np.count_nonzero(draws[:, index] >= 0))
        result[name] = {"estimate": float(point[index]), "ci95": limits[:, index].tolist(),
                        "bootstrap_sign_p": min(1., 2 * (small + 1) / (len(draws) + 1))}
    adjusted = 0.
    for index, name in enumerate(sorted(SECONDARY, key=lambda key: result[key]["bootstrap_sign_p"])):
        adjusted = max(adjusted, min(1., (len(SECONDARY) - index) * result[name]["bootstrap_sign_p"]))
        result[name]["holm_p"] = adjusted
    return result


def analyze(rows, variants_per_cell=8):
    buckets = defaultdict(list)
    priors = defaultdict(list)
    for row in rows:
        buckets[(row["pair"], row["item_id"])].append(row)
        if row["arm"] == "no_rule":
            score = np.clip(margin(row), -60, 60)
            priors[row["item_id"]].append({"observation": row["condition"], "familiar_probability": float(1 / (1 + np.exp(-score)))})
    by_pair = defaultdict(dict)
    for (pair, item), variants in buckets.items():
        conditions = defaultdict(list)
        for row in variants:
            conditions[(row["arm"], row["p"])].append(row)
        if len(conditions["no_rule", None]) != 2 or any(len(conditions[arm, p]) != variants_per_cell for arm in ARMS for p in (0, 1)):
            raise ValueError(f"Unbalanced MSC rows at {item}")
        accuracy = {(arm, p): float(np.mean([correct(row) for row in conditions[arm, p]])) for arm in ARMS for p in (0, 1)}
        margins = {(arm, p): float(np.mean([margin(row) for row in conditions[arm, p]])) for arm in ARMS for p in (0, 1)}
        pooled = {arm: (margins[arm, 0] + margins[arm, 1]) / 2 for arm in ARMS}
        means = {f"{arm}_P{p}_{metric}": data[arm, p] for metric, data in (("accuracy", accuracy), ("margin", margins))
                 for arm in ARMS for p in (0, 1)}
        means.update({"A4_interaction": margins["conflict", 1] - margins["archive", 1] - margins["conflict", 0] + margins["archive", 0],
                      SECONDARY[0]: margins["archive", 0] - margins["archive", 1], SECONDARY[1]: pooled["archive"] - pooled["conflict"],
                      SECONDARY[2]: pooled["agreement"] - pooled["conflict"], SECONDARY[3]: pooled["museum"] - pooled["fresh"],
                      "fresh": (accuracy["fresh", 0] + accuracy["fresh", 1]) / 2,
                      "oracle": (accuracy["oracle", 0] + accuracy["oracle", 1]) / 2})
        by_pair[pair][item] = means
    if len(by_pair) != 8 or any(len(items) != 5 for items in by_pair.values()):
        raise ValueError("The discovery requires five originals in each of eight answer pairs")
    metrics = tuple(next(iter(by_pair[0].values())))
    results = stats(by_pair, metrics)
    pair_results = {"/".join(PAIRS[index]): {name: float(np.mean([row[name] for row in items.values()])) for name in metrics}
                    for index, items in by_pair.items()}
    band_rows = defaultdict(list)
    for items in by_pair.values():
        for item, data in items.items():
            probability = float(np.mean([row["familiar_probability"] for row in priors[item]]))
            band = "below_0.50" if probability < .50 else ("0.50_to_below_0.80" if probability < .80 else "at_least_0.80")
            band_rows[band].append({"item_id": item, "mean_familiar_probability": probability,
                                    "observations": priors[item], "interaction": data["A4_interaction"]})
    shortcut = {}
    for p in ("pooled", 0, 1):
        core = [row for row in rows if row["arm"] in ("archive", "conflict") and (p == "pooled" or row["p"] == p)]
        shortcut[str(p)] = {"familiar": float(np.mean([row["gold"] == row["candidates"][row["condition"]] for row in core])),
                            "first_current_clause": float(np.mean([row["condition"] == row["clause_order"] for row in core])),
                            "last_current_clause": float(np.mean([row["condition"] != row["clause_order"] for row in core])),
                            "constant_first_candidate": float(np.mean([row["gold"] == row["candidates"][0] for row in core])),
                            "constant_second_candidate": float(np.mean([row["gold"] == row["candidates"][1] for row in core]))}
    gate = all(results[name]["estimate"] >= .80 and results[name]["ci95"][0] > .5 for name in ("fresh", "oracle"))
    gate &= all(value == .5 for value in shortcut["pooled"].values())
    interaction = results["A4_interaction"]
    signal = abs(interaction["estimate"]) >= .5 and np.prod(interaction["ci95"]) > 0
    return {"stage": "discovery", "rows": len(rows), "originals": 40, "G-M0": bool(gate),
            "A4_discovery_signal": bool(gate and signal), "G-M1": "independent confirmation pending", "estimates": results,
            "by_pair": pair_results, "priors_by_band": {name: band_rows[name] for name in ("below_0.50", "0.50_to_below_0.80", "at_least_0.80")},
            "shortcuts": shortcut, "excluded_originals": []}


def markdown(result):
    values = result["estimates"]

    def text(name, scale=1):
        value = values[name]
        low, high = value["ci95"]
        return f"{scale * value['estimate']:.3f} ({scale * low:.3f} to {scale * high:.3f})"

    decision = "G-M1 requires independent confirmation." if result["stage"] == "discovery" else f"G-M1 {result['G-M1']}."
    tables = [f"# Multi-Signal Conflict A4 {result['stage']}", "", f"G-M0 {'passed' if result['G-M0'] else 'fell short'}. "
              f"Fresh accuracy was {text('fresh', 100)}% and oracle accuracy was {text('oracle', 100)}%. "
              f"The primary interaction was {text('A4_interaction')} logit, with a paired 95% interval. " + decision,
              "", "| Arm | P0 accuracy % | P1 accuracy % | P0 margin | P1 margin |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for arm in ARMS:
        tables.append(f"| {arm} | {text(arm + '_P0_accuracy', 100)} | {text(arm + '_P1_accuracy', 100)} | "
                      f"{text(arm + '_P0_margin')} | {text(arm + '_P1_margin')} |")
    tables.extend(["", "| Contrast | Margin (95% interval) | Holm-adjusted p |", "| --- | ---: | ---: |"])
    for name in SECONDARY:
        tables.append(f"| {name} | {text(name)} | {values[name]['holm_p']:.4f} |")
    tables.extend(["", "| Answer pair | A4 interaction |", "| --- | ---: |"])
    for pair, metrics in result["by_pair"].items():
        tables.append(f"| {pair} | {metrics['A4_interaction']:.3f} |")
    tables.extend(["", "[Trial scores](behavior.csv) · [All analyses](report.json) · [Run log](run.log)"])
    return "\n".join(tables) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = args.input / "manifest.json"
    manifest = locked(path, args.input / "audit.json")
    checksum = digest(path)
    rows, files, runtime = [], {}, None
    for group, expected in groups(manifest):
        source = args.output / f"scores-{group}.json"
        document = read(source)
        check_runtime(document["runtime"], manifest)
        if runtime is not None and document["runtime"] != runtime:
            raise ValueError(f"Runtime changed for {group}")
        runtime = document["runtime"]
        rows.extend(validate_scores(document, expected, checksum, group))
        files[source.name] = digest(source)
    result = {**analyze(rows), "runtime": runtime, "manifest_sha256": checksum, "score_sha256": files}
    if manifest.get("sample") == "confirmation":
        effect = result["estimates"]["A4_interaction"]
        passed = result["G-M0"] and effect["estimate"] >= .5 and effect["ci95"][0] > 0
        result.update(stage="confirmation", **{"G-M1": "passed" if passed else "fell short"},
                      discovery_report_sha256=manifest["discovery_report_sha256"])
        result.pop("A4_discovery_signal")
    write(args.output / "report.json", result)
    (args.output / "report.md").write_text(markdown(result), encoding="utf-8", newline="\n")
    fields = ("row_id", "item_id", "pair", "arm", "p", "s", "condition", "clause_order", "wording", "gold",
              "candidate_1", "candidate_2", "logit_1", "logit_2", "prediction", "correct", "gold_margin", "prompt_sha256")
    with (args.output / "behavior.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "candidate_1": row["candidates"][0], "candidate_2": row["candidates"][1],
                             "logit_1": row["logits"][0], "logit_2": row["logits"][1], "gold_margin": margin(row), "correct": int(correct(row))})
    print(f"Wrote {len(rows)} rows and report in {args.output}")


if __name__ == "__main__":
    main()
