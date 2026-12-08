"""Run the I1 discovery analysis and write the G0 pilot decision."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from ..conflict_map.design import digest, read, write
from ..conflict_map.report import correct, margin, summarize
from ..conflict_map.run import validate_scores
from .i1_design import ARMS, CONTRASTS, SETTINGS, load_manifest
from .i1_run import check_runtime, score_groups


def paired_interval(variants, before, after, metric, comparisons=1):
    by_pair = defaultdict(lambda: defaultdict(list))
    for arms in variants.values():
        left, right = arms[before], arms[after]
        by_pair[left["pair"]][left["item_id"]].append(float(metric(left)) - float(metric(right)))
    rng = np.random.default_rng(SETTINGS["seed"])
    means, bootstrap = [], []
    for _, items in sorted(by_pair.items()):
        values = np.array([np.mean(items[name]) for name in sorted(items)])
        means.append(values.mean())
        indices = rng.integers(len(values), size=(SETTINGS["bootstrap_replicates"], len(values)))
        bootstrap.append(values[indices].mean(axis=1))
    tail = (1 - SETTINGS["confidence"]) / (2 * comparisons)
    interval = np.quantile(np.mean(bootstrap, axis=0), [tail, 1 - tail])
    return {"estimate": float(np.mean(means)), "interval": interval.tolist()}


def analyze(rows):
    variants = defaultdict(dict)
    by_arm = defaultdict(list)
    for row in rows:
        identifier, arm = row["variant_id"], row["arm"]
        if arm in variants[identifier]:
            raise ValueError(f"Duplicate I1 condition {identifier} {arm}")
        variants[identifier][arm] = row
        by_arm[arm].append(row)
    if len(variants) != 640 or any(arms.keys() != set(ARMS) for arms in variants.values()):
        raise ValueError("I1 report requires all matched arms for all 640 variants")
    conditions = {arm: summarize(by_arm[arm]) for arm in ARMS}
    cost = paired_interval(variants, "F", "A", correct)
    gate = {"fresh": conditions["G"]["accuracy"]["estimate"] >= SETTINGS["fresh_min"],
            "oracle": conditions["O"]["accuracy"]["estimate"] >= SETTINGS["oracle_min"],
            "matched_conflict": cost["estimate"] >= SETTINGS["conflict_min"] and cost["interval"][0] > 0}
    contrasts = {}
    for before, after in CONTRASTS:
        contrasts[f"{before}-{after}"] = {
            "accuracy": paired_interval(variants, before, after, correct, len(CONTRASTS)),
            "margin": paired_interval(variants, before, after, margin, len(CONTRASTS)),
        }
    primary = contrasts["D-A"]["accuracy"]
    pilot_signal = all(gate.values()) and primary["estimate"] >= SETTINGS["primary_min"] and primary["interval"][0] > 0
    return {"stage": "discovery", "conditions": conditions, "g0": {"passed": all(gate.values()), "checks": gate},
            "matched_conflict_F-A": cost, "identity_contrasts": contrasts, "primary_pilot_signal": pilot_signal,
            "g1": "requires independent confirmation"}


def interval_text(measure, scale=1):
    low, high = (scale * value for value in measure["interval"])
    return f"{scale * measure['estimate']:.2f} ({low:.2f} to {high:.2f})"


def markdown(report):
    result = "passed" if report["g0"]["passed"] else "fell short"
    lines = ["# I1 discovery pilot", "", f"G0 **{result}** on this pilot.", "",
             "| G0 check | Decision |", "| --- | --- |"]
    labels = {"fresh": "Fresh accuracy at least 80%", "oracle": "Oracle accuracy at least 80%",
              "matched_conflict": "Matched conflict cost at least 15 points with lower interval above zero"}
    for name, passed in report["g0"]["checks"].items():
        lines.append(f"| {labels[name]} | {'Pass' if passed else 'Fail'} |")
    lines.extend(["", "| Arm | Accuracy % (95% interval) | Variants | Ties |", "| --- | ---: | ---: | ---: |"])
    for arm, summary in report["conditions"].items():
        lines.append(f"| {arm} | {interval_text(summary['accuracy'], 100)} | {summary['variants']} | {summary['ties']} |")
    lines.extend(["", f"Matched F − A accuracy cost in points is {interval_text(report['matched_conflict_F-A'], 100)}.", "",
                  "| Identity contrast | Accuracy difference in points | Logit margin difference |", "| --- | ---: | ---: |"])
    for name, metrics in report["identity_contrasts"].items():
        lines.append(f"| {name} | {interval_text(metrics['accuracy'], 100)} | {interval_text(metrics['margin'])} |")
    signal = "met" if report["primary_pilot_signal"] else "fell short of"
    lines.extend(["", "Identity intervals use the locked correction across six comparisons per metric.", "",
                  f"The primary discovery D − A contrast {signal} the pilot screening criterion. "
                  "G1 requires a new confirmation set.", "", "[Per-prompt behavior](behavior.csv) · [Full results](report.json)"])
    return "\n".join(lines) + "\n"


def behavior_csv(rows, path):
    fields = ("row_id", "item_id", "variant_id", "pair", "condition", "order", "mapping_reversed", "arm", "gold",
              "expired_answer", "prediction", "correct", "gold_margin", "token_count", "prompt_sha256", "candidate_1", "candidate_2",
              "logit_1", "logit_2")
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "correct": int(correct(row)), "gold_margin": margin(row), "candidate_1": row["candidates"][0],
                             "candidate_2": row["candidates"][1], "logit_1": row["logits"][0], "logit_2": row["logits"][1]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    manifest_hash = digest(args.manifest)
    audit_hash = digest(args.audit)
    if manifest["audit_sha256"] != audit_hash:
        raise ValueError("The audit differs from the frozen manifest")
    rows, files = [], {}
    runtime = None
    for group, expected in score_groups(manifest["trials"]):
        source = args.run_dir / f"scores-{group}.json"
        document = read(source)
        check_runtime(document["runtime"])
        if runtime is None:
            runtime = document["runtime"]
        if runtime != document["runtime"]:
            raise ValueError("Score groups must use the same I1 runtime")
        rows.extend(validate_scores(document, expected, manifest_hash, group))
        files[source.name] = digest(source)
    result = {**analyze(rows), "manifest_sha256": manifest_hash, "audit_sha256": audit_hash,
              "score_sha256": files, "runtime": runtime}
    write(args.run_dir / "report.json", result)
    (args.run_dir / "report.md").write_text(markdown(result), encoding="utf-8", newline="\n")
    behavior_csv(rows, args.run_dir / "behavior.csv")
    print(f"Wrote the I1 discovery report at {args.run_dir / 'report.md'}")


if __name__ == "__main__":
    main()
