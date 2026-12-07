"""Compare the same questions with and without four examples."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from .report_v3_pilot import (
    CHANCE, FAMILIES, GRID, METHOD, MIN_ACCURACY, summarize as pilot_summary, to_markdown,
)
from .tasks import BASELINES
from .v3_few_shot import example_prefixes, prompt_type, with_examples
from .v3_measures import mean_and_interval, source_outcomes
from .v3_pilot import COLORS


CONDITIONS = (
    ("zero_shot", "Zero-shot"),
    ("format_only", "Format-only few-shot"),
    ("four_shot", "Task-specific few-shot"),
)
TASK_NAMES = {"switch": "Switches and light color", "order": "Arrival order"}


def simple_choices(row):
    candidates = {choice.casefold(): choice for choice in row["candidates"]}
    *context, query = row["prompt"].casefold().splitlines()
    exact = [line[len(query) + 1:] for line in context if line.startswith(f"{query} ")]
    tokens = re.findall(r"\b[a-z]+\b", "\n".join(context))
    all_mentions = [candidates[token] for token in tokens if token in candidates]
    exact_tokens = re.findall(r"\b[a-z]+\b", "\n".join(exact))
    mentions = [candidates[token] for token in exact_tokens if token in candidates] or all_mentions
    color = None
    if tuple(row["candidates"]) == COLORS:
        counts = Counter(all_mentions)
        if counts[COLORS[0]] != counts[COLORS[1]]:
            color = max(COLORS, key=counts.get)
    return (mentions[-1], mentions[0], color) if mentions else (None, None, color)


def controls(manifest, *, include_format=False):
    rows = [row for row in json.loads(manifest.read_bytes())["trials"] if row["arm"] in {"B", "E"}]
    conditions = [("zero_shot", rows)]
    for label, kind in (("four_shot", "task-specific"), ("format_only", "format-only")):
        if kind == "task-specific" or include_format:
            prefixes = example_prefixes(kind)
            conditions.append((label, [with_examples(row, prefixes[prompt_type(row)]) for row in rows]))
    metrics = {}
    for label, questions in conditions:
        scored = [{**row, "rules": simple_choices(row)} for row in questions]
        for index, rule in enumerate(BASELINES):
            outcomes = source_outcomes(scored, lambda row: 0.5 if row["rules"][index] is None
                                       else row["rules"][index] == row["gold"])
            for (family, arm), values in sorted(outcomes.items()):
                result = metrics.setdefault((family, arm), {})
                applies = rule != "most_frequent_color" or (family, arm) == ("switch", "B")
                result.setdefault(label, {})[rule] = float(np.mean(list(values.values()))) if applies else None
    return [{"family": family, "arm": arm, **values} for (family, arm), values in metrics.items()]


def paired_changes(reference, updated):
    rng = np.random.default_rng(1907)
    changes = {}
    for key, old_scores in sorted(reference.items()):
        new_scores = updated[key]
        if old_scores.keys() != new_scores.keys():
            raise ValueError("The two runs must include the same original questions")
        delta, interval = mean_and_interval([new_scores[item] - value for item, value in old_scores.items()], rng)
        changes[key] = {
            "reference_accuracy": float(np.mean(list(old_scores.values()))),
            "change": delta,
            "paired_change_ci95": interval,
        }
    return changes


def compare(baseline, result, manifest_sha256, *, kind="task-specific"):
    prefixes = example_prefixes(kind)
    if (
        baseline.get("shots", 0) != 0
        or result.get("shots") != 4
        or result.get("example_kind", "task-specific") != kind
        or baseline["checkpoint"] != result["checkpoint"]
        or baseline["dtype"] != result["dtype"]
        or baseline.get("attention", "eager") != result["attention"]
        or baseline["manifest_sha256"] != manifest_sha256
        or result["manifest_sha256"] != manifest_sha256
        or not baseline["batch_invariance"]["passed"]
        or not result["batch_invariance"]["passed"]
        or result["examples"] != {"/".join(key): prefix for key, prefix in prefixes.items()}
    ):
        raise ValueError("Checkpoints, prompts, or comparison checks do not match")
    for old, new in zip(baseline["rows"], result["rows"], strict=True):
        expected = old if old["arm"] == "I" else with_examples(old, prefixes[prompt_type(old)])
        fields = ("item_id", "variant_id", "arm", "probe", "gold", "candidates",
                  "candidate_token_ids", "prompt_sha256")
        if any(expected[key] != new[key] for key in fields):
            raise ValueError(f"Prompt or scoring choices do not match for {old['item_id']}")

    reference = source_outcomes(baseline["rows"])
    updated = source_outcomes(result["rows"])
    metrics = {(row["family"], row["arm"]): row for row in result["accuracy"]}
    changes = []
    for key, comparison in paired_changes(reference, updated).items():
        reference_accuracy = comparison.pop("reference_accuracy")
        changes.append({
            **metrics[key],
            "zero_shot_accuracy": reference_accuracy,
            **comparison,
        })
    passed = [
        family for family in FAMILIES
        if all(metrics[family, arm]["accuracy"] >= MIN_ACCURACY
               and metrics[family, arm]["item_bootstrap_ci95"][0] > CHANCE for arm in ("B", "E"))
    ]
    return {"metrics": changes, "passing_families": passed, "attention": result["attention"]}


def summarize(base, few, manifest, *, kind="task-specific"):
    digest = sha256(manifest.read_bytes()).hexdigest()
    rows = []
    missing = []
    invalid = {}
    for model, step in GRID:
        name = f"pythia-{model}-step{step}"
        result = few / f"{name}.json"
        if not result.is_file():
            missing.append(name)
            continue
        baseline = json.loads((base / result.name).read_text(encoding="utf-8"))
        scored = json.loads(result.read_text(encoding="utf-8"))
        try:
            rows.append({"checkpoint": name, **compare(baseline, scored, digest, kind=kind)})
        except ValueError as error:
            invalid[name] = str(error)
    return {"shots": 4, "scored": len(rows), "planned": len(GRID), "missing": missing,
            "invalid": invalid, "checkpoints": rows, "simple_rules": controls(manifest)}


def markdown(result):
    lines = [
        "# Phase 19 — Four examples before each question",
        "",
        f"Completed **{result['scored']} of {result['planned']}** checkpoints.",
        "",
        "The model scored the same questions before and after adding four solved examples. "
        "B measures whether it answers the task correctly. E checks whether it can read "
        "the evidence. The change intervals compare the same original questions in both runs. "
        "The proposed rule still requires both scores to reach 70%, with both lower 95% "
        "confidence limits above 50%, at one checkpoint for the same task.",
        "",
        "| Checkpoint | Task | Measure | No examples | Four examples (95% interval) | Change in points (95% interval) |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for row in result["checkpoints"]:
        for item in row["metrics"]:
            low, high = item["item_bootstrap_ci95"]
            lower_change, upper_change = item["paired_change_ci95"]
            lines.append(f"| {row['checkpoint']} | {TASK_NAMES[item['family']]} | {item['arm']} | "
                         f"{item['zero_shot_accuracy']:.1%} | {item['accuracy']:.1%} ({low:.1%} to {high:.1%}) | "
                         f"{100 * item['change']:+.1f} ({100 * lower_change:+.1f} to {100 * upper_change:+.1f}) |")
    passing = [(row["checkpoint"], TASK_NAMES[family])
               for row in result["checkpoints"] for family in row["passing_families"]]
    if passing:
        lines.extend(["", "Runs that meet the proposed rule", ""])
        lines.extend(f"- {checkpoint}, {family}" for checkpoint, family in passing)
    else:
        lines.extend(["", "Neither task met the proposed rule in the completed runs."])
    lines.extend(["", simple_rules_markdown(result["simple_rules"])])
    if result["missing"]:
        lines.extend(["", "Pending checkpoints", "", *(f"- {name}" for name in result["missing"])])
    if result["invalid"]:
        lines.extend(["", "Runs excluded from the comparison", ""])
        lines.extend(f"- {name} ({why})" for name, why in result["invalid"].items())
    return "\n".join(lines) + "\n"


def simple_rules_markdown(rules):
    lines = [
        "## Simple rules",
        "",
        "The copy rules use the first or last answer choice after the exact question wording. "
        "When there is no match, they use the first or last mention of an answer choice in the context. "
        "The color rule counts both answer colors in the context, including the examples. "
        "A tie or missing choice counts as a random guess. Both switch readings must be correct for E.",
        "",
        "| Task | Measure | Condition | Copy last | Copy first | Most frequent color |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for rule_row in rules:
        for label, title in CONDITIONS:
            if label not in rule_row:
                continue
            scores = rule_row[label]
            display = [f"{scores[rule]:.1%}" if scores[rule] is not None else "—" for rule in BASELINES]
            lines.append(f"| {TASK_NAMES[rule_row['family']]} | {rule_row['arm']} | {title} | "
                         + " | ".join(display) + " |")
    return "\n".join(lines)


def compare_conditions(task_specific, format_only, task_summary, format_summary, manifest):
    matched = []
    format_runs = {row["checkpoint"]: row for row in format_summary["checkpoints"]}
    for task_run in task_summary["checkpoints"]:
        name = task_run["checkpoint"]
        if name not in format_runs:
            continue
        task_file = json.loads((task_specific / f"{name}.json").read_text(encoding="utf-8"))
        format_file = json.loads((format_only / f"{name}.json").read_text(encoding="utf-8"))
        deltas = paired_changes(source_outcomes(format_file["rows"]), source_outcomes(task_file["rows"]))
        format_metrics = {(row["family"], row["arm"]): row for row in format_runs[name]["metrics"]}
        for task_metric in task_run["metrics"]:
            family, arm = key = task_metric["family"], task_metric["arm"]
            matched.append({"checkpoint": name, "family": family, "arm": arm,
                            "format_only": format_metrics[key], "task_specific": task_metric,
                            "task_minus_format": deltas[key]})
    return {
        "task_specific": task_summary, "format_only": format_summary,
        "matched": matched, "simple_rules": controls(manifest, include_format=True),
    }


def three_way_markdown(result):
    format_summary = result["format_only"]
    lines = [
        "# Phase 19 — Same questions with three prompt formats",
        "",
        f"Completed **{format_summary['scored']} of {format_summary['planned']}** format-only checkpoints. "
        f"Completed **{result['task_specific']['scored']} of {format_summary['planned']}** task-specific checkpoints.",
        "",
        "Both sets use four examples with the same question endings and answers. Format-only examples show a "
        "direct record of the answer. Task-specific examples show the facts and how their answers follow. "
        "The comparison covers these particular examples, including differences in wording and length.",
        "",
        "| Checkpoint | Task | Measure | Zero-shot | Format-only | Task-specific | "
        "Format − zero (points, 95% interval) | Task − zero (points, 95% interval) | "
        "Task − format (points, 95% interval) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def change(metric):
        low, high = metric["paired_change_ci95"]
        return f"{100 * metric['change']:+.1f} ({100 * low:+.1f} to {100 * high:+.1f})"

    for row in result["matched"]:
        form, task = row["format_only"], row["task_specific"]
        lines.append(f"| {row['checkpoint']} | {TASK_NAMES[row['family']]} | {row['arm']} | "
                     f"{form['zero_shot_accuracy']:.1%} | {form['accuracy']:.1%} | {task['accuracy']:.1%} | "
                     f"{change(form)} | {change(task)} | {change(row['task_minus_format'])} |")
    for kind, caption in (("format-only", "Format-only"), ("task-specific", "Task-specific")):
        example = example_prefixes(kind)["switch", "B", "outcome"].split("\n\n", 1)[0]
        lines.extend(["", f"## {caption} switch example", "", "```text", example, "```"])
    lines.extend(["", simple_rules_markdown(result["simple_rules"])])
    return "\n".join(lines) + "\n"


def combined_markdown(zero_shot, four_shot, result, comparison_path, *, format_only=None):
    blocks = [
        "# Phase 19 v3 pilot results",
        METHOD,
        to_markdown(zero_shot, heading="## Zero-shot (no examples)", show_method=False).rstrip(),
    ]
    if format_only is not None:
        blocks.extend([
            to_markdown(format_only, heading="## Format-only few-shot", show_method=False).rstrip(),
            "Four examples show the question and answer format using an explicit record of the answer.",
        ])
    blocks.extend([
        to_markdown(four_shot, heading="## Task-specific few-shot", show_method=False).rstrip(),
        "Four examples use the evidence and rules of the task. All runs used the same test questions, "
        "answer choices, and saved models. The comparison report gives paired changes and their uncertainty "
        f"for each checkpoint. [Paired comparison](<{comparison_path.as_posix()}>)",
        simple_rules_markdown(result["simple_rules"]),
    ])
    return "\n\n".join(blocks) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--four-shot", required=True, type=Path)
    parser.add_argument("--format-only", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--markdown", required=True, type=Path)
    parser.add_argument("--pilot-markdown", type=Path)
    args = parser.parse_args()
    task_summary = summarize(args.baseline, args.four_shot, args.manifest)
    format_summary = None
    if args.format_only:
        format_summary = summarize(args.baseline, args.format_only, args.manifest, kind="format-only")
        result = compare_conditions(args.four_shot, args.format_only, task_summary, format_summary, args.manifest)
        report = three_way_markdown(result)
    else:
        result = task_summary
        report = markdown(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.markdown.write_text(report, encoding="utf-8")
    if args.pilot_markdown:
        zero_shot = pilot_summary(args.baseline, args.manifest)
        four_shot = pilot_summary(args.four_shot, args.manifest)
        tables = [task_summary, zero_shot, four_shot]
        format_only = None
        if format_summary is not None:
            format_only = pilot_summary(args.format_only, args.manifest)
            tables.extend([format_summary, format_only])
        if any(run["scored"] != run["planned"] for run in tables):
            parser.error("The combined pilot report requires all six matching checkpoints in each condition")
        report_dir = args.pilot_markdown.parent.resolve()
        comparison = args.markdown.resolve()
        if comparison.is_relative_to(report_dir):
            comparison = comparison.relative_to(report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)
        contents = combined_markdown(zero_shot, four_shot, result, comparison, format_only=format_only)
        args.pilot_markdown.write_text(contents, encoding="utf-8")
    latest = format_summary if format_summary is not None else task_summary
    print(f"Completed {latest['scored']}/{latest['planned']} checkpoints")
    for invalid, why in latest["invalid"].items():
        print(f"Excluded {invalid}: {why}")


if __name__ == "__main__":
    main()
