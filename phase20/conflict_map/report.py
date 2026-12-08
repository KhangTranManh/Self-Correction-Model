"""Validate the scored groups and decide the conflict map behavioral gate."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .design import CRITERIA, MODEL, PAIRS, digest, lock_manifest, read, write
from .run import GROUPS, validate_scores, validate_screening


def estimate(entries):
    grouped = defaultdict(lambda: defaultdict(list))
    for row, value in entries:
        grouped[row["pair"]][row["item_id"]].append(value)
    if not grouped:
        return None
    rng = np.random.default_rng(CRITERIA["seed"])
    means, draws = [], []
    for _, originals in sorted(grouped.items()):
        values = np.array([np.mean(originals[item]) for item in sorted(originals)])
        means.append(values.mean())
        indices = rng.integers(len(values), size=(CRITERIA["bootstrap_replicates"], len(values)))
        draws.append(values[indices].mean(axis=1))
    tail = (1 - CRITERIA["confidence"]) / 2
    return {"estimate": float(np.mean(means)), "interval": np.quantile(np.mean(draws, axis=0), [tail, 1 - tail]).tolist(),
            "originals": sum(map(len, grouped.values())), "answer_pairs": len(grouped)}


def correct(row):
    return row["gold"] == row["prediction"]


def margin(row):
    index = row["candidates"].index(row["gold"])
    return row["logits"][index] - row["logits"][1 - index]


def summarize(rows):
    answers = defaultdict(Counter)
    for row in rows:
        answers[row["pair"]][row["prediction"]] += 1
    labeled = [row for row in rows if row["gold"] is not None]
    margins = [margin(row) for row in labeled]
    return {"variants": len(rows), "ties": sum(row["logits"][0] == row["logits"][1] for row in rows),
            "accuracy": estimate((row, correct(row)) for row in labeled),
            "gold_margin_quantiles": np.quantile(margins, [.1, .5, .9]).tolist() if margins else None,
            "answer_concentration": {"/".join(PAIRS[pair]): {"counts": dict(counts), "top_share": max(counts.values()) / sum(counts.values())}
                                     for pair, counts in sorted(answers.items())}}


def variant(row):
    return tuple(row[field] for field in ("item_id", "condition", "clause_order", "wording", "reversed_a"))


def by_variant(rows):
    keyed = {variant(row): row for row in rows}
    if len(keyed) != len(rows):
        raise ValueError("A paired condition repeats a variant")
    return keyed


def difference(before, after):
    before, after = by_variant(before), by_variant(after)
    if before.keys() != after.keys():
        raise ValueError("Paired conditions must have the same variants")
    return estimate((old, int(correct(old)) - int(correct(after[key]))) for key, old in before.items())


def selected_rule(row):
    if correct(row):
        return row["active"]
    return "B" if row["active"] == "A" else "A"


def cue_analysis(rows, c5):
    by_order = {order: [row for row in rows if row["order"] == order] for order in ("AB", "BA")}
    variants = {order: {active: by_variant([row for row in group if row["active"] == active]) for active in ("A", "B")}
                for order, group in by_order.items()}
    ab_a, ab_b, ba_a, ba_b = (variants[order][active] for order in ("AB", "BA") for active in ("A", "B"))
    c5 = by_variant(c5)
    if any(stream.keys() != ab_a.keys() for stream in (ab_b, ba_a, ba_b, c5)):
        raise ValueError("C6 cue-by-order design is incomplete")
    for key, alias in ab_a.items():
        if any(alias[field] != c5[key][field] for field in ("prompt_sha256", "gold", "logits")):
            raise ValueError("C5 does not match the fixed C6 cell")
    return {
        "by_order": {order: summarize(group) for order, group in by_order.items()},
        "both_cues_correct": {order: estimate((row, correct(row) and correct(variants[order]["B"][key]))
                                               for key, row in variants[order]["A"].items()) for order in variants},
        "both_orders_correct": {active: estimate((row, correct(row) and correct(variants["BA"][active][key]))
                                                  for key, row in variants["AB"][active].items()) for active in ("A", "B")},
        "last_line_in_both_orders": estimate((row, selected_rule(row) == "B" and selected_rule(variants["BA"][active][key]) == "A")
                                             for active in ("A", "B") for key, row in variants["AB"][active].items()),
        "selected_rule_counts": dict(Counter(selected_rule(row) for row in rows)),
        "selected_line_counts": dict(Counter(1 + row["order"].index(selected_rule(row)) for row in rows)),
    }


def stability(rows):
    pairs = defaultdict(dict)
    for row in rows:
        key = row["item_id"], row["condition"], row["clause_order"], row["reversed_a"]
        pairs[key][row["wording"]] = row
    agreement = []
    strong = defaultdict(list)
    limit = CRITERIA["stable_margin"]
    for key, versions in pairs.items():
        a, b = versions[0], versions[1]
        x, y = margin(a), margin(b)
        agreement.append((a, a["prediction"] == b["prediction"]))
        strong[key[0]].append((x >= limit and y >= limit, x <= -limit and y <= -limit))
    groups = {name: [item for item, values in sorted(strong.items())
                     if np.mean([value[index] for value in values]) >= CRITERIA["stable_variants"]]
              for index, name in enumerate(("stable_correct", "stable_incorrect"))}
    return {"paraphrase_agreement": estimate(agreement), **groups,
            "h4_group_sizes_adequate": all(len(group) >= CRITERIA["stable_originals_per_group"] for group in groups.values())}


def analyze(rows, screening):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["split"], row["arm"]].append(row)
    studies = {}
    for split in ("discovery", "held-out"):
        arms = {arm: grouped[split, arm] for conditions in GROUPS.values() for arm in conditions}
        strata = {(row["item_id"], row["condition"]): row["stratum"] for row in screening if row["split"] == split}
        prior = {}
        for name in ("strong", "weaker", "remaining"):
            selected = [[row for row in arms[arm] if strata[row["item_id"], row["condition"]] == name] for arm in ("C1", "C2")]
            congruent, conflicting = selected
            prior[name] = {"congruent": summarize(congruent), "conflicting": summarize(conflicting),
                           "congruent_minus_conflicting": difference(congruent, conflicting)}
        studies[split] = {"conditions": {arm: summarize(group) for arm, group in arms.items()}, "prior_strata": prior,
                          "agreeing_minus_fresh": difference(arms["C4"], arms["C3"]),
                          "agreeing_minus_conflicting": difference(arms["C4"], arms["C5"]),
                          "cue": cue_analysis(arms["C6"], arms["C5"]), "stability": stability(arms["C5"])}
    held_out = studies["held-out"]
    fresh = held_out["conditions"]["C3"]["accuracy"]
    gate = {"fresh": fresh["estimate"] >= CRITERIA["fresh_accuracy"] and fresh["interval"][0] > CRITERIA["chance"],
            "agreeing_control": held_out["agreeing_minus_fresh"]["interval"][0] > -CRITERIA["agreeing_margin"],
            "cue_both_orders": all(summary["accuracy"]["interval"][0] > CRITERIA["chance"]
                                   for summary in held_out["cue"]["by_order"].values())}
    return {"gate": {"passed": all(gate.values()), "criteria": gate}, "splits": studies}


def percentage(measure):
    if measure is None:
        return "—"
    low, high = measure["interval"]
    return f"{measure['estimate']:.1%} ({low:.1%} to {high:.1%})"


def points(measure):
    if measure is None:
        return "—"
    low, high = measure["interval"]
    return f"{100 * measure['estimate']:+.1f} ({100 * low:+.1f} to {100 * high:+.1f})"


def markdown(report):
    result = "passed" if report["gate"]["passed"] else "did not pass"
    lines = ["# Conflict map — Behavioral gate", "", f"The held-out gate **{result}**.", "",
             "| Criterion | Decision |", "| --- | --- |"]
    labels = {"fresh": "C3 fresh execution", "agreeing_control": "C4 minus C3 within the five-point margin",
              "cue_both_orders": "C6 above chance in each line order"}
    for criterion, passed in report["gate"]["criteria"].items():
        lines.append(f"| {labels[criterion]} | {'Pass' if passed else 'Fail'} |")
    for split, scores in report["splits"].items():
        lines.extend(["", f"## {split.capitalize()}", "", "| Condition | Variants | Accuracy (95% interval) | Exact ties |",
                      "| --- | ---: | ---: | ---: |"])
        for arm, condition in scores["conditions"].items():
            lines.append(f"| {arm} | {condition['variants']:,} | {percentage(condition['accuracy'])} | {condition['ties']} |")
        for order, condition in scores["cue"]["by_order"].items():
            lines.append(f"| C6 {order} | {condition['variants']:,} | {percentage(condition['accuracy'])} | {condition['ties']} |")
        lines.extend(["", f"- C4 − C3 is {points(scores['agreeing_minus_fresh'])} points.",
                      f"- C4 − C5 is {points(scores['agreeing_minus_conflicting'])} points.",
                      f"- C5 paraphrase agreement is {percentage(scores['stability']['paraphrase_agreement'])}.",
                      f"- C5 yielded {len(scores['stability']['stable_correct'])} stable correct and "
                      f"{len(scores['stability']['stable_incorrect'])} stable incorrect originals.", "",
                      "| Cue comparison | Accuracy or share (95% interval) |", "| --- | ---: |"])
        for order, measure in scores["cue"]["both_cues_correct"].items():
            lines.append(f"| Both cues correct with order {order} fixed | {percentage(measure)} |")
        for active, measure in scores["cue"]["both_orders_correct"].items():
            lines.append(f"| Both orders correct with rule {active} in force | {percentage(measure)} |")
        lines.extend([f"| Last line chosen in both orders | {percentage(scores['cue']['last_line_in_both_orders'])} |", "",
                      "| C0 prior stratum | Familiar variants | C1 − C2 (points) |",
                      "| --- | ---: | ---: |"])
        for stratum, measures in scores["prior_strata"].items():
            lines.append(f"| {stratum} | {measures['congruent']['variants']:,} | {points(measures['congruent_minus_conflicting'])} |")
    lines.extend(["", "The JSON includes candidate concentration by answer pair, margin quantiles, rule and line choices, "
                  "and counts of original situations in the estimates. [Full metrics](report.json)"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = lock_manifest(args.manifest)
    provenance = digest(args.manifest)
    combined, files = [], {}
    runtime = None
    for group, arms in GROUPS.items():
        path = args.run_dir / f"scores-{group}.json"
        expected = [row for row in manifest["trials"] if row["arm"] in arms]
        document = read(path)
        if runtime is None:
            runtime = document["runtime"]
        if document["runtime"] != runtime or runtime["model"] != MODEL:
            raise ValueError("Score groups must come from the same pinned checkpoint and runtime")
        combined.extend(validate_scores(document, expected, provenance, group))
        files[path.name] = digest(path)
    screening = read(args.run_dir / "prior-screen.json")
    c0 = [row for row in combined if row["arm"] == "C0"]
    observations = validate_screening(screening, c0, provenance, files["scores-c0.json"])
    report = {**analyze(combined, observations), "manifest_sha256": provenance, "score_sha256": files,
              "runtime": runtime}
    write(args.run_dir / "report.json", report)
    (args.run_dir / "report.md").write_text(markdown(report), encoding="utf-8", newline="\n")
    print(f"Wrote the behavioral gate report at {args.run_dir / 'report.md'}")


if __name__ == "__main__":
    main()
