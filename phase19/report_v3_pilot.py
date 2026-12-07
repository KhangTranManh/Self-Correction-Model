"""Summarize the registered Phase 19 v3 discovery checkpoint grid."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from .v3_pilot import MODELS, STEPS, SWITCHES


FAMILIES = ("switch", "order")
GRID = tuple(product(MODELS, STEPS))
MIN_ACCURACY = 0.70
CHANCE = 0.50
SETTINGS = tuple(product(SWITCHES, repeat=2))


def switch_scores(rows: list[dict]) -> dict:
    grouped = {setting: {} for setting in SETTINGS}
    for row in rows:
        if row["family"] == "switch" and row["arm"] == "B":
            evidence = row["evidence"]
            setting = (evidence["Left"], evidence["Right"])
            item_outcomes = grouped[setting].setdefault(row["item_id"], [])
            item_outcomes.append(row["gold"] == row["prediction"])
    return {
        "/".join(setting): {
            "source_items": len(items),
            "accuracy": sum(sum(row) / len(row) for row in items.values()) / len(items),
        }
        for setting, items in grouped.items()
    }


def summarize(directory: Path, manifest: Path) -> dict:
    manifest_bytes = manifest.read_bytes()
    digest = sha256(manifest_bytes).hexdigest()
    trial_count = len(json.loads(manifest_bytes)["trials"])
    results = []
    missing = []
    invalid = []
    hashes = set()
    for model, step in GRID:
        label = f"pythia-{model}-step{step}"
        path = directory / f"{label}.json"
        if not path.is_file():
            missing.append(label)
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        checkpoint = result["checkpoint"]
        key = (model, checkpoint["weights_sha256"])
        if (checkpoint["repo"], checkpoint["step"]) != (f"EleutherAI/pythia-{model}", step):
            invalid.append({"checkpoint": label, "reason": "Identity mismatch"})
            continue
        if key in hashes:
            invalid.append({"checkpoint": label, "reason": "Repeated weights within model size"})
            continue
        hashes.add(key)
        if result["mode"] != "discovery" or result["manifest_sha256"] != digest or len(result["rows"]) != trial_count:
            invalid.append({"checkpoint": label, "reason": "Incorrect manifest or incomplete rows"})
            continue
        if not result["batch_invariance"]["passed"]:
            invalid.append({"checkpoint": label, "reason": "Batch/scalar comparison failed"})
            continue
        metrics = {(x["family"], x["arm"]): x for x in result["accuracy"]}
        if set(metrics) != set(product(FAMILIES, ("B", "E"))):
            invalid.append({"checkpoint": label, "reason": "Missing per-family B/E metrics"})
            continue
        passing = [
            family for family in FAMILIES
            if all(metrics[family, arm]["accuracy"] >= MIN_ACCURACY
                   and metrics[family, arm]["item_bootstrap_ci95"][0] > CHANCE
                   for arm in ("B", "E"))
        ]
        results.append({
            "checkpoint": label,
            "dtype": result["dtype"],
            "batch_size": result["batch_size"],
            "accuracy": result["accuracy"],
            "switch_by_setting": switch_scores(result["rows"]),
            "passing_families_under_proposed_rule": passing,
        })
    return {
        "manifest_sha256": digest,
        "scored": len(results),
        "planned": len(GRID),
        "missing": missing,
        "invalid": invalid,
        "proposed_gate1_rule": {"min_accuracy": MIN_ACCURACY, "lower_ci_strictly_above": CHANCE},
        "checkpoints": results,
    }


METHOD = (
    "B measures whether the model answers the task with the evidence in front of it. "
    "E checks whether it can read the evidence on its own. The interval next to each "
    "score shows its uncertainty when whole questions are resampled.\n\n"
    "The proposed rule requires both scores to reach 70% at one checkpoint for the "
    "same task, with both lower 95% confidence limits above 50%."
)


def to_markdown(result: dict, *, heading="# Phase 19 v3 pilot results", show_method=True) -> str:
    lines = [
        heading,
        "",
        f"Completed **{result['scored']} of {result['planned']}** checkpoints.",
        "",
    ]
    if show_method:
        lines.extend([METHOD, ""])
    lines.extend([
        "| Checkpoint | Task | B accuracy (95% interval) | E accuracy (95% interval) | Meets proposed rule |",
        "| --- | --- | ---: | ---: | --- |",
    ])
    names = {"switch": "Switches and light color", "order": "Arrival order"}

    def format_accuracy(metric):
        lower, upper = metric["item_bootstrap_ci95"]
        return f"{metric['accuracy']:.1%} ({lower:.1%}–{upper:.1%})"

    for run in result["checkpoints"]:
        metrics = {(item["family"], item["arm"]): item for item in run["accuracy"]}
        for family in FAMILIES:
            fits = family in run["passing_families_under_proposed_rule"]
            lines.append(
                f"| {run['checkpoint']} | {names[family]} | "
                f"{format_accuracy(metrics[family, 'B'])} | "
                f"{format_accuracy(metrics[family, 'E'])} | {'Yes' if fits else 'No'} |"
            )
    if result["scored"] == result["planned"]:
        qualifying = [
            f"{names[family]} at {run['checkpoint']}"
            for run in result["checkpoints"]
            for family in run["passing_families_under_proposed_rule"]
        ]
        if qualifying:
            lines.extend(["", "Runs that meet the proposed rule", ""])
            lines.extend(f"- {match}" for match in qualifying)
        else:
            lines.extend(["", "Neither task met the proposed rule at any checkpoint."])
    if result["checkpoints"]:
        lines.extend([
            "",
            "For the switch task, the table below shows B accuracy for each pair of switch positions.",
            "",
            "| Checkpoint | Up / Up | Up / Down | Down / Up | Down / Down |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for run in result["checkpoints"]:
            values = [f"{stat['accuracy']:.1%}" for stat in run["switch_by_setting"].values()]
            lines.append(f"| {run['checkpoint']} | {' | '.join(values)} |")
    if result["missing"]:
        lines.extend(["", "Pending checkpoints", ""])
        lines.extend(f"- {checkpoint}" for checkpoint in result["missing"])
    if result["invalid"]:
        lines.extend(["", "Runs excluded from the comparison", ""])
        lines.extend(f"- {row['checkpoint']} ({row['reason']})" for row in result["invalid"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    result = summarize(args.directory, args.manifest)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(to_markdown(result), encoding="utf-8")
    print(f"Completed {result['scored']}/{result['planned']} valid checkpoints")
    for checkpoint in result["checkpoints"]:
        print(f"{checkpoint['checkpoint']} ({checkpoint['dtype']}, batch {checkpoint['batch_size']})")
        for metric in checkpoint["accuracy"]:
            lower, upper = metric["item_bootstrap_ci95"]
            print(f"  {metric['family']} {metric['arm']}: {metric['accuracy']:.1%} [{lower:.1%}, {upper:.1%}]")
    for invalid in result["invalid"]:
        print(f"Invalid {invalid['checkpoint']}: {invalid['reason']}")


if __name__ == "__main__":
    main()
