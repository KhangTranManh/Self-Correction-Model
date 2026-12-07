"""Summarize reading, rule use, composition, and the switch layer checks."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .report_v3_pilot import CHANCE, GRID, MIN_ACCURACY
from .v3_capabilities import COLOR_TASKS, DESIGN, GUIDE, NEUTRAL, TASKS, cases
from .v3_measures import mean_and_interval


CONSTANT_CHECKS = (("oracle", "P1 Given states"), ("compare", "P2 Compare settings"),
                   ("lookup", "P2 Given relation"))


def answer_frequencies(rows):
    frequencies = {}
    for task, _ in CONSTANT_CHECKS:
        selected = [row for row in rows if row["task"] == task]
        counts = Counter(row["prediction"] for row in selected)
        largest = max(counts.values())
        frequencies[task] = {"counts": dict(sorted(counts.items())), "total": len(selected),
                             "most_frequent": sorted(choice for choice, count in counts.items() if count == largest),
                             "share": largest / len(selected)}
    return frequencies


def answer_frequency_table(checkpoints):
    names = " | ".join(name for _, name in CONSTANT_CHECKS)
    lines = [
        "## Repeating the same answer",
        "",
        "Each cell shows the most frequent answer and its share of the 160 variants. The correct answers are balanced. "
        "A share of 100% means the model gave a constant answer. A tie reports the share for each answer.",
        "", f"| Checkpoint | {names} |", "| --- | --- | --- | --- |",
    ]
    for checkpoint, result in checkpoints:
        values = []
        for task, _ in CONSTANT_CHECKS:
            item = result[task]
            modes = " / ".join(item["most_frequent"])
            each = " each" if len(item["most_frequent"]) > 1 else ""
            values.append(f"{modes} ({item['share']:.1%}{each})")
        lines.append(f"| {checkpoint} | " + " | ".join(values) + " |")
    return lines


def records_disagree(row):
    previous = row["previous"]
    return (previous["Left"] == previous["Right"]) != (row["relation"] == "matching")


def per_question(cases_by_variant):
    by_item = defaultdict(list)
    for (item, _), score in cases_by_variant.items():
        by_item[item].append(score)
    return {item: float(np.mean(values)) for item, values in sorted(by_item.items())}


def summarize_scores(rows):
    variants = {task: defaultdict(list) for task in TASKS}
    for row in rows:
        variants[row["task"]][row["item_id"], row["variant_id"]].append(row["prediction"] == row["gold"])
    decisions = {task: {key: all(values) for key, values in samples.items()} for task, samples in variants.items()}
    questions = {task: per_question(samples) for task, samples in decisions.items()}
    rng = np.random.default_rng(1917)
    scores = {task: mean_and_interval(list(samples.values()), rng) for task, samples in questions.items()}
    comparisons = {}
    for target, reference in (("oracle", "composition"), ("lookup", "oracle"),
                              ("neutral", "composition"), ("guided", "neutral")):
        pairs = [questions[target][item] - score for item, score in questions[reference].items()]
        comparisons[f"{target}_minus_{reference}"] = mean_and_interval(pairs, rng)
    all_steps = [key for key in decisions["composition"]
                 if all(decisions[task][key] for task in ("extraction", "compare", "lookup"))]
    conflicting_items = {row["item_id"] for row in rows if records_disagree(row)}
    conflict_scores = {task: mean_and_interval([value for item, value in questions[task].items()
                                               if item in conflicting_items], rng)
                       for task in ("composition", "neutral", "guided")}
    conflict_change = mean_and_interval([questions["guided"][item] - questions["neutral"][item]
                                        for item in questions["guided"] if item in conflicting_items], rng)
    return {
        "accuracy": scores, "paired_changes": comparisons,
        "answer_frequencies": answer_frequencies(rows),
        "conflicting_records": {"items": len(conflicting_items), "accuracy": conflict_scores,
                                "guided_minus_neutral": conflict_change},
        "joint_atomic_correct": len(all_steps), "variants": len(decisions["composition"]),
        "composition_correct_in_joint_subset": sum(decisions["composition"][key] for key in all_steps),
        "guided_correct_in_joint_subset": sum(decisions["guided"][key] for key in all_steps),
        "atomic_checks_at_threshold": [task for task in ("extraction", "compare", "lookup")
                                       if meets_threshold(scores[task])],
    }


def meets_threshold(score):
    return score[0] >= MIN_ACCURACY and score[1][0] > CHANCE


def reversal_scores(rows):
    pairs = {task: defaultdict(dict) for task in COLOR_TASKS}
    for row in rows:
        if row["task"] in pairs:
            key = row["item_id"], row["variant_id"] % 2
            pairs[row["task"]][key][row["rule_reversed"]] = row
    rng = np.random.default_rng(1918)
    result = {}
    for task, examples in pairs.items():
        both = {}
        flip = {}
        normal_correct = {}
        reversed_correct = {}
        for key, pair in examples.items():
            base, reverse = pair[False], pair[True]
            if base["prompt"].splitlines()[2:] != reverse["prompt"].splitlines()[2:]:
                raise ValueError("Rule-reversal pairs changed their inputs")
            normal_correct[key] = base["prediction"] == base["gold"]
            reversed_correct[key] = reverse["prediction"] == reverse["gold"]
            both[key] = normal_correct[key] and reversed_correct[key]
            flip[key] = base["prediction"] != reverse["prediction"]
        result[task] = {
            name: mean_and_interval(list(per_question(values).values()), rng)
            for name, values in (("normal", normal_correct), ("reversed", reversed_correct),
                                 ("both_correct", both), ("changed_answer", flip))
        }
    return result


def simple_rules(rows):
    composition = [row for row in rows if row["task"] == "composition"]
    counts = defaultdict(list)
    conflict_counts = defaultdict(list)
    for row in composition:
        first, last = (row["previous"], row["current"]) if row["current_last"] else (row["current"], row["previous"])
        for name, record in (("first_record", first), ("last_record", last)):
            relation = "match" if record["Left"] == record["Right"] else "differ"
            correct = row["gold"] == row["mapping"][relation]
            counts[name].append(correct)
            if records_disagree(row):
                conflict_counts[name].append(correct)
        colors = row["candidates"]
        margin = row["prompt"].count(colors[1]) - row["prompt"].count(colors[0])
        counts["most_frequent_color"].append(0.5 if not margin else row["gold"] == colors[margin > 0])
    return {"all": {name: float(np.mean(outcomes)) for name, outcomes in counts.items()},
            "conflicting": {name: float(np.mean(outcomes)) for name, outcomes in conflict_counts.items()}}


def summarize(manifest, baseline, directory):
    body = manifest.read_bytes()
    digest = sha256(body).hexdigest()
    expected = cases(json.loads(body))
    complete = []
    missing = []
    invalid = {}
    for model, step in GRID:
        name = f"pythia-{model}-step{step}"
        path = directory / f"{name}.json"
        if not path.is_file():
            missing.append(name)
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        original = json.loads((baseline / path.name).read_text(encoding="utf-8"))
        if (record["design"] != DESIGN or record["manifest_sha256"] != digest
                or record["checkpoint"] != original["checkpoint"] or record["dtype"] != original["dtype"]
                or record["attention"] != original.get("attention", "eager")
                or not record["batch_invariance"]["passed"] or record["layer_check"] is None
                or len(record["rows"]) != len(expected)
                or any(any(actual[key] != value for key, value in row.items())
                       for actual, row in zip(record["rows"], expected, strict=True))):
            invalid[name] = "Prompt, checkpoint, or score check mismatch"
            continue
        rows = record["rows"]
        composition = [row for row in rows if row["task"] == "composition"]
        complete.append({
            "checkpoint": name, **summarize_scores(rows), "reversal": reversal_scores(rows),
            "layer_check": record["layer_check"], "score_check": record["batch_invariance"],
            "composition_output": {
                "mean_two_choice_probability": float(np.mean([row["two_token_mass"] for row in composition])),
                "gold_top5": float(np.mean([row["candidate_ranks"][row["candidates"].index(row["gold"])] <= 5
                                           for row in composition])),
                "top_token_is_gold": float(np.mean([row["candidate_token_ids"][row["candidates"].index(row["gold"])]
                                                     == row["top5"][0]["token_id"] for row in composition])),
            },
        })
    return {"design": DESIGN, "scored": len(complete), "planned": len(GRID), "checkpoints": complete,
            "missing": missing, "invalid": invalid, "simple_rules": simple_rules(expected)}


def accuracy_text(metric):
    estimate, (low, high) = metric
    return f"{estimate:.1%} ({low:.1%} to {high:.1%})"


def change_text(metric):
    estimate, (low, high) = metric
    return f"{100 * estimate:+.1f} ({100 * low:+.1f} to {100 * high:+.1f})"


def markdown(report):
    checkpoints = report["checkpoints"]
    lines = [
        "# Phase 19 — What can the model do with two switches?",
        "",
        f"Completed **{report['scored']} of {report['planned']}** checkpoints.",
        "",
        "The pilot keeps the original 40 switch questions from ten different panels. Each question crosses two "
        "color rules with two record orders. The log shows both previous and current settings. Their order changes, "
        "and the same current settings appear under both color rules. Intervals resample whole questions.",
        "",
        "## P1, P2, and P4 accuracy",
        "",
        "P1 checks whether the model can read both current settings and whether it can find the color when given "
        "the exact settings directly. P2 asks separately whether the positions match and what color follows from "
        "a stated relation. P4 asks for the color from the full log. The neutral and guided instructions have "
        "the same token count. Neither instruction supplies a setting, relation, or color.",
        "",
        "| Checkpoint | P1 Both settings | P1 Given settings | P2 Compare settings | P2 Given relation | "
        "P4 Full log | P4 Neutral instruction | P4 Guided instruction |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in checkpoints:
        lines.append(f"| {row['checkpoint']} | " + " | ".join(accuracy_text(row["accuracy"][task]) for task in TASKS) + " |")
    lines.extend(["", *answer_frequency_table([(row["checkpoint"], row["answer_frequencies"]) for row in checkpoints])])
    lines.extend([
        "", "## P3 response to reversing the rule", "",
        "The input and the question stay fixed, and the correct color changes. Switching answers can also "
        "come from copying a color in the rule. Correct answers under both rules are the stronger check.",
        "",
        "| Checkpoint | Given settings (both correct / changed) | Given relation (both correct / changed) | "
        "Full log (both correct / changed) | Guided (both correct / changed) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for row in checkpoints:
        values = [f"{row['reversal'][task]['both_correct'][0]:.1%} / {row['reversal'][task]['changed_answer'][0]:.1%}"
                  for task in ("oracle", "lookup", "composition", "guided")]
        lines.append(f"| {row['checkpoint']} | " + " | ".join(values) + " |")
    lines.extend([
        "", "## Combining the steps and changing the prompt", "",
        "The score changes compare the same questions. The last three columns count individual prompt variants. "
        "A variant enters that subset if the model reads both settings, compares them, and applies the color rule "
        "correctly when those steps are tested separately.",
        "",
        "| Checkpoint | Given settings − full log | Given relation − given settings | Neutral − full log | "
        "Guided − neutral | All separate steps correct | Full log correct in subset | Guided correct in subset |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in checkpoints:
        changes = " | ".join(change_text(metric) for metric in row["paired_changes"].values())
        subset = row["joint_atomic_correct"]
        lines.append(f"| {row['checkpoint']} | {changes} | {subset}/{row['variants']} | "
                     + (f"{row['composition_correct_in_joint_subset']}/{subset} | "
                        f"{row['guided_correct_in_joint_subset']}/{subset} |" if subset else "— | — |"))
    lines.extend([
        "", f"The guided instruction says `{GUIDE}`", "", f"The neutral instruction says `{NEUTRAL}`", "",
        "The next table uses questions where the previous and current settings lead to different colors.", "",
        "| Checkpoint | Original questions | Full log | Neutral | Guided | Guided − neutral |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in checkpoints:
        conflict = row["conflicting_records"]
        values = " | ".join(accuracy_text(score) for score in conflict["accuracy"].values())
        lines.append(f"| {row['checkpoint']} | {conflict['items']} | {values} | "
                     f"{change_text(conflict['guided_minus_neutral'])} |")
    lines.extend([
        "",
        "## Earliest checked checkpoint for each separate step", "",
        "Here a step clears the reference line if its accuracy reaches 70% and the lower 95% limit is above 50%. "
        "The three saved steps per model locate the earliest passing snapshot in this run.", "",
        "| Model | Read both settings | Compare settings | Apply rule to given relation |", "| --- | ---: | ---: | ---: |",
    ])
    for model in ("1b", "1.4b"):
        first = [next((row["checkpoint"].split("-step")[-1] for row in checkpoints
                       if row["checkpoint"].startswith(f"pythia-{model}-") and task in row["atomic_checks_at_threshold"]), "—")
                 for task in ("extraction", "compare", "lookup")]
        lines.append(f"| Pythia {model} | " + " | ".join(first) + " |")
    lines.extend([
        "", "## Layer and output checks on the full log", "",
        "A linear classifier reads the last prompt token from the input, middle, and final layers. Each panel is "
        "held out in turn. These scores measure what a separate classifier can recover under the shared prompt format.", "",
        "| Checkpoint | Layer | Left setting | Right setting | Matching/different | Correct color |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in checkpoints:
        for layer in row["layer_check"]["accuracy"]:
            values = " | ".join(f"{layer[key]:.1%}" for key in ("left", "right", "relation", "color"))
            lines.append(f"| {row['checkpoint']} | {layer['layer']} | {values} |")
    lines.extend(["", "| Checkpoint | Total probability of both colors | Correct color in top five | Correct color first |",
                  "| --- | ---: | ---: | ---: |"])
    for row in checkpoints:
        output = " | ".join(f"{value:.1%}" for value in row["composition_output"].values())
        lines.append(f"| {row['checkpoint']} | {output} |")
    rules = report["simple_rules"]["all"]
    conflict = report["simple_rules"]["conflicting"]
    lines.extend([
        "", "## Simple rules on the full log", "",
        f"Applying the rule to the first record scored {rules['first_record']:.1%}. "
        f"Applying the rule to the last record scored {rules['last_record']:.1%}. "
        f"The two scores were {conflict['first_record']:.1%} and {conflict['last_record']:.1%} on the conflicting subset. "
        f"Choosing the most frequent color scored {rules['most_frequent_color']:.1%} with ties counted as guesses.",
    ])
    if report["missing"]:
        lines.extend(["", "Pending checkpoints", "", *(f"- {name}" for name in report["missing"])])
    if report["invalid"]:
        lines.extend(["", "Excluded runs", "", *(f"- {name} ({why})" for name, why in report["invalid"].items())])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--markdown", required=True, type=Path)
    args = parser.parse_args()
    report = summarize(args.manifest, args.baseline, args.directory)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.markdown.write_text(markdown(report), encoding="utf-8")
    print(f"Completed {report['scored']}/{report['planned']} checkpoints")


if __name__ == "__main__":
    main()
