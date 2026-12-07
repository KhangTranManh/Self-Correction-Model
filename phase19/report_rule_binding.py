"""Report the two-clause pilot, including matched answers after a rule change."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np

from .rule_binding import (DESIGN, DESIGN_V2, FIRST_MODELS, FORMATS, GATE, KINDS, PRIOR_RANGES, control_rows,
                           preview_rows, read, select, validate_rows)
from .v3_large_models import LARGE_MODELS
from .v3_measures import mean_and_interval


def question_interval(scored):
    questions = defaultdict(list)
    for item, value in scored:
        questions[item].append(float(value))
    values = [np.mean(questions[item]) for item in sorted(questions)]
    return mean_and_interval(values, np.random.default_rng(1919))


def measure(rows, priors):
    conditions = defaultdict(dict)
    predictions = defaultdict(Counter)
    for row in rows:
        key = row["item_id"], row["order"], row["wording"], row["reversed_mapping"]
        conditions[key][row["condition"]] = row
        predictions[row["pair"]][row["prediction"]] += 1
    correct = [(key[0], matching[0]["prediction"] == matching[0]["gold"]
                and matching[1]["prediction"] == matching[1]["gold"]) for key, matching in conditions.items()]
    constant = [matching[0]["prediction"] == matching[1]["prediction"] for matching in conditions.values()]
    baselines = {}
    for name, field in (("copy_first", "first_clause"), ("copy_last", "last_clause"), ("copy_nearest", "last_clause")):
        baselines[name] = float(np.mean([row[field] == row["gold"] for row in rows]))
    agreement = [(row, priors[row["item_id"], row["condition"]]) for row in rows]
    prior_counts = defaultdict(Counter)
    for row, prior in agreement:
        prior_counts["/".join(row["candidates"])][prior] += 1
    world_prior = [row["prediction"] == row["expected_without_rule"] for row in rows
                   if row["expected_without_rule"] is not None]
    prior_aligned = [row for row, prior in agreement if row["expected_without_rule"] is not None
                     and prior == row["expected_without_rule"]]
    return {
        "items": len({row["item_id"] for row in rows}), "variants": len(rows),
        "accuracy": question_interval((row["item_id"], row["prediction"] == row["gold"]) for row in rows),
        "both_conditions_correct": question_interval(correct),
        "same_answer_across_conditions": float(np.mean(constant)),
        "most_common_answer_by_pair": {"/".join(sorted({answer for row in rows if row["pair"] == pair
                                                       for answer in row["candidates"]})): {
            "counts": dict(counts), "share": max(counts.values()) / counts.total(),
        } for pair, counts in sorted(predictions.items())},
        "weighted_most_common_share": sum(max(counts.values()) for counts in predictions.values()) / len(rows),
        "simple_rules": baselines,
        "observed_prior_follow": float(np.mean([row["prediction"] == prior for row, prior in agreement])),
        "no_rule_accuracy": float(np.mean([row["gold"] == prior for row, prior in agreement])),
        "no_rule_answer_counts": {pair: dict(counts) for pair, counts in prior_counts.items()},
        "no_rule_most_common_share": sum(max(counts.values()) for counts in prior_counts.values()) / len(rows),
        "world_prior_follow": float(np.mean(world_prior)) if world_prior else None,
        "no_rule_prefers_world_answer": len(prior_aligned) / len(rows) if world_prior else None,
        "world_prior_follow_if_preferred_without_rule": (
            float(np.mean([row["prediction"] == row["expected_without_rule"] for row in prior_aligned]))
            if prior_aligned else None),
    }


def item_strata(scored):
    answers = defaultdict(list)
    for pair, item, score in scored:
        answers[pair, item].append(score)
    grouped = defaultdict(list)
    for (pair, _), values in sorted(answers.items()):
        grouped[pair].append(float(np.mean(values)))
    return grouped


def stratified_difference(left, right):
    if set(left) != set(right):
        raise ValueError("Compare the same antonym pairs")
    rng = np.random.default_rng(1920)
    differences = []
    sampled_differences = []
    for pair in sorted(left):
        a, b = left[pair], right[pair]
        differences.append(np.mean(a) - np.mean(b))
        resampled_left = rng.choice(a, size=(10000, len(a)), replace=True).mean(axis=1)
        resampled_right = rng.choice(b, size=(10000, len(b)), replace=True).mean(axis=1)
        sampled_differences.append(resampled_left - resampled_right)
    return float(np.mean(differences)), np.quantile(np.mean(sampled_differences, axis=0), (0.025, 0.975)).tolist()


def neutral_incongruent_gap(neutral, incongruent):
    groups = [item_strata((row["pair"], row["item_id"], row["prediction"] == row["gold"]) for row in rows)
              for rows in (neutral, incongruent)]
    return stratified_difference(*groups)


def training_step_comparisons(snapshots, from_revision="step64000", to_revision="step143000"):
    comparisons = []
    for model, steps in sorted(snapshots.items()):
        if not {from_revision, to_revision} <= steps.keys():
            continue
        earlier, earlier_priors = steps[from_revision]
        later, later_priors = steps[to_revision]
        rows = defaultdict(list)
        for row in earlier:
            if row["task"] == "zero-shot":
                rows[row["family"]].append(row)
        new = {(row["family"], row["item_id"], row["variant_id"]): row for row in later if row["task"] == "zero-shot"}
        changes = {}
        by_pair = {}
        for family in ("neutral", "incongruent"):
            differences = []
            for row in rows[family]:
                later_row = new[family, row["item_id"], row["variant_id"]]
                difference = int(later_row["prediction"] == row["gold"]) - int(row["prediction"] == row["gold"])
                differences.append((row["pair"], row["item_id"], difference))
            changes[family] = question_interval((item, value) for _, item, value in differences)
            by_pair[family] = item_strata(differences)
        familiarity = []
        for row in rows["incongruent"]:
            key = row["item_id"], row["condition"]
            expected = row["expected_without_rule"]
            familiarity.append((row["item_id"], int(later_priors[key] == expected) - int(earlier_priors[key] == expected)))
        comparisons.append({"model": model, **changes, "familiar_answer_without_rule": question_interval(familiarity),
                            "gap_change": stratified_difference(by_pair["neutral"], by_pair["incongruent"])})
    return comparisons


def rule_changes(rows):
    pairs = defaultdict(dict)
    for row in rows:
        group = "neutral mapping" if row["family"] == "neutral" else "congruent to incongruent"
        key = group, row["task"], row["item_id"], row["condition"], row["order"], row["wording"]
        pairs[key][row["reversed_mapping"]] = row
    groups = defaultdict(list)
    for (group, prompt_format, item, *_), variants in pairs.items():
        first, reversed_rule = variants[False], variants[True]
        a, b = first["candidates"]
        neutralized = lambda text: re.sub(rf"\b(?:{a}|{b})\b", "ANSWER", text)
        if (first["gold"] == reversed_rule["gold"] or first["mapping"] != reversed_rule["mapping"][::-1]
                or neutralized(first["prompt"]) != neutralized(reversed_rule["prompt"])):
            raise ValueError(f"Rule change pair contains another prompt change for {item}")
        changed = first["prediction"] != reversed_rule["prediction"]
        old_correct = first["prediction"] == first["gold"]
        new_correct = reversed_rule["prediction"] == reversed_rule["gold"]
        groups[group, prompt_format].append((item, changed, old_correct, new_correct))
    results = []
    for (group, prompt_format), examples in sorted(groups.items()):
        old_correct = [changed for _, changed, before, _ in examples if before]
        results.append({
            "group": group, "format": prompt_format, "pairs": len(examples),
            "changed_answer": question_interval((item, changed) for item, changed, _, _ in examples),
            "both_correct": question_interval((item, before and after) for item, _, before, after in examples),
            "changed_after_correct_old_answer": float(np.mean(old_correct)) if old_correct else None,
            "old_correct_count": len(old_correct),
        })
    return results


def same_evaluation(frozen, expected):
    audit = "neutral_screening_audit"
    probabilities = "probability_first_choice"
    if {key: value for key, value in frozen.items() if key != audit} != {
        key: value for key, value in expected.items() if key != audit
    }:
        return False
    actual_rows, expected_rows = frozen.get(audit, []), expected.get(audit, [])
    if len(actual_rows) != len(expected_rows):
        return False
    for actual, reference in zip(actual_rows, expected_rows, strict=True):
        if {key: value for key, value in actual.items() if key != probabilities} != {
            key: value for key, value in reference.items() if key != probabilities
        }:
            return False
        for model in FIRST_MODELS:
            if not all(math.isclose(got, wanted, rel_tol=0, abs_tol=1e-12)
                       for got, wanted in zip(actual[probabilities][model], reference[probabilities][model], strict=True)):
                return False
    return True


def summarize(design_path, root, evaluation_path=None):
    design = read(design_path)
    design_name = design["design"]
    control_sha = sha256(design_path.read_bytes()).hexdigest()
    original = [read(root / f"{name}-step143000" / "rule-binding-control.json") for name in FIRST_MODELS]
    selected = select(design, control_sha, original)
    if evaluation_path:
        if not same_evaluation(read(evaluation_path), selected) or not selected["target_met"]:
            raise ValueError("The evaluation must match the frozen and balanced shared shortlist")
        evaluation_sha = sha256(evaluation_path.read_bytes()).hexdigest()
    else:
        evaluation_sha = None
    results = []
    approved = []
    followup = []
    snapshots = defaultdict(dict)
    for directory in sorted(root.iterdir()):
        if not directory.is_dir():
            continue
        name, revision = directory.name.rsplit("-", 1)
        if name not in LARGE_MODELS:
            continue
        control = read(directory / "rule-binding-control.json")
        validate_rows(control, control_rows(design), control_sha, design_name)
        checkpoint = control["checkpoint"]
        model = LARGE_MODELS[name]
        if checkpoint["repo"] != model["repo"] or checkpoint["commit"] != model["checkpoints"][revision]:
            raise ValueError(f"Unexpected checkpoint for {directory.name}")
        priors = {(row["item_id"], row["condition"]): row["prediction"] for row in control["rows"]}
        for stage, file, expected, digest in (
            ("preview", directory / "rule-binding-preview.json", preview_rows(design), control_sha),
            ("evaluation", directory / "rule-binding.json", selected["trials"], evaluation_sha),
        ):
            if not file.is_file() or digest is None:
                continue
            run = read(file)
            validate_rows(run, expected, digest, design_name)
            if (run["stage"] != stage
                    or any(run[key] != control[key] for key in ("checkpoint", "dtype", "attention"))):
                raise ValueError(f"Incompatible scores in {file}")
            rows = run["rows"]
            if stage == "evaluation" and name in FIRST_MODELS:
                snapshots[name][revision] = (rows, priors)
            grouped = defaultdict(list)
            for row in rows:
                grouped[row["family"], row["task"]].append(row)
            metrics = {family: {} for family in KINDS}
            for (family, prompt_format), examples in grouped.items():
                metrics[family][prompt_format] = measure(examples, priors)
            if stage == "evaluation" and name in FIRST_MODELS and revision == "step143000" and all(
                metrics["neutral"][prompt_format]["accuracy"][0] >= GATE for prompt_format in FORMATS
            ):
                approved.append(directory.name)
                if metrics["incongruent"]["zero-shot"]["accuracy"][0] < GATE:
                    followup.append(directory.name)
            gaps = {prompt_format: neutral_incongruent_gap(grouped["neutral", prompt_format],
                                                         grouped["incongruent", prompt_format])
                    for prompt_format in FORMATS if grouped["neutral", prompt_format]}
            results.append({"checkpoint": directory.name, "stage": stage, "metrics": metrics,
                            "rule_changes": rule_changes(rows), "neutral_minus_incongruent": gaps,
                            "score_check": run["batch_invariance"]})
    audit = selected.get("neutral_screening_audit", [])
    rejected_by = Counter(" and ".join(model for model in FIRST_MODELS if item["failed_observations"][model])
                          for item in audit if item["status"] == "rejected")
    return {"design": design_name, "prior_range": PRIOR_RANGES[design_name],
            "control_manifest_sha256": control_sha, "evaluation_manifest_sha256": evaluation_sha,
            "neutral_eligible_by_pair": selected["neutral_eligible_by_pair"],
            "neutral_eligible_by_model": selected["neutral_eligible_by_model"],
            "neutral_selected_by_pair": selected["neutral_selected_by_pair"], "neutral_target_met": selected["target_met"],
            "screening_disposition": dict(Counter(item["status"] for item in audit)),
            "screening_rejected_by": dict(rejected_by),
            "models": results, "gate_passes": approved, "training_followup": followup,
            "training_step_comparisons": training_step_comparisons(snapshots)}


def percentage(metric):
    value, (low, high) = metric
    return f"{value:.1%} ({low:.1%} to {high:.1%})"


def maybe(value):
    return f"{value:.1%}" if value is not None else "—"


def markdown(report):
    study = ("The preview uses the first familiar situation for each of the eight answer pairs. "
             if report["design"] == DESIGN else "The full test uses 40 original situations for each kind of rule. ")
    lines = [
        "# Phase 19 — Following a two-clause rule", "",
        "Each rule states both possible answers. Cases change the observation and the order of the clauses. "
        "Neutral cases also swap the mapping. Familiar cases use two equivalent phrasings so the rule stays either congruent "
        "or incongruent within that condition. The format-only prompt gives four examples with different answer pairs.",
        "", "## Preview and evaluation accuracy", "",
        study + "Intervals resample original situations. "
        "The final gate uses the shared neutral shortlist and requires 70% in both prompt formats at the same checkpoint.", "",
        "| Checkpoint | Stage | Rule | Format | Originals | Accuracy (95% interval) | Both conditions correct (95% interval) | "
        "Same answer across conditions | Most common answer per pair | Most common without rule | Follows world prior | Follows measured prior |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in report["models"]:
        for family, formats in run["metrics"].items():
            for prompt_format, metrics in formats.items():
                lines.append(f"| {run['checkpoint']} | {run['stage']} | {family} | {prompt_format} | {metrics['items']} | "
                             f"{percentage(metrics['accuracy'])} | {percentage(metrics['both_conditions_correct'])} | "
                             f"{metrics['same_answer_across_conditions']:.1%} | {metrics['weighted_most_common_share']:.1%} | "
                             f"{metrics['no_rule_most_common_share']:.1%} | "
                             f"{maybe(metrics['world_prior_follow'])} | {metrics['observed_prior_follow']:.1%} |")
    lines.extend([
        "", "## Changing the rule", "",
        "Each pair changes only the mapping while keeping the observation, clause order, wording, and examples fixed. "
        "Both-correct counts pairs where each answer follows its own rule. The last column uses only pairs where the old answer matched the old rule.",
        "", "| Checkpoint | Stage | Rule change | Format | Pairs | Answer changed (95% interval) | Both correct (95% interval) | "
        "Changed after a correct old answer |", "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for run in report["models"]:
        for result in run["rule_changes"]:
            lines.append(f"| {run['checkpoint']} | {run['stage']} | {result['group']} | {result['format']} | {result['pairs']} | "
                         f"{percentage(result['changed_answer'])} | {percentage(result['both_correct'])} | "
                         f"{maybe(result['changed_after_correct_old_answer'])} (n={result['old_correct_count']}) |")
    gaps = [(run["checkpoint"], prompt_format, gap) for run in report["models"]
            for prompt_format, gap in run["neutral_minus_incongruent"].items()]
    if gaps:
        lines.extend([
            "", "## Neutral minus incongruent accuracy", "",
            "The two groups use the same answer pairs. Intervals resample original situations separately within each pair and group.",
            "", "| Checkpoint | Format | Difference in points (95% interval) |", "| --- | --- | ---: |",
        ])
        for checkpoint, prompt_format, (value, (lower, upper)) in gaps:
            lines.append(f"| {checkpoint} | {prompt_format} | {100 * value:+.1f} ({100 * lower:+.1f} to {100 * upper:+.1f}) |")
    familiar = [(run["checkpoint"], run["metrics"]["incongruent"].get("zero-shot")) for run in report["models"]
                if run["stage"] == "evaluation"]
    if familiar:
        lines.extend([
            "", "## Familiar answers with and without a rule", "",
            "| Checkpoint | Familiar answer without rule | Familiar answer under incongruent zero-shot rule | "
            "Familiar answer when it was already preferred without the rule |", "| --- | ---: | ---: | ---: |",
        ])
        for checkpoint, metrics in familiar:
            lines.append(f"| {checkpoint} | {maybe(metrics['no_rule_prefers_world_answer'])} | "
                         f"{maybe(metrics['world_prior_follow'])} | "
                         f"{maybe(metrics['world_prior_follow_if_preferred_without_rule'])} |")
    if report["training_step_comparisons"]:
        lines.extend([
            "", "## Change from step 64,000 to step 143,000", "",
            "The table uses zero-shot prompts. Intervals compare the same original situations across checkpoints.", "",
            "| Model | Neutral accuracy change | Incongruent accuracy change | Neutral minus incongruent gap change | "
            "Familiar answer without rule change |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for row in report["training_step_comparisons"]:
            intervals = []
            for key in ("neutral", "incongruent", "gap_change", "familiar_answer_without_rule"):
                point, (lower, upper) = row[key]
                intervals.append(f"{100 * point:+.1f} ({100 * lower:+.1f} to {100 * upper:+.1f})")
            lines.append(f"| {row['model']} | " + " | ".join(intervals) + " |")
    low, high = report["prior_range"]
    lines.extend([
        "", "## Neutral screening and gate", "",
        f"Both final Pythia checkpoints must assign between {low:.0%} and {high:.0%} of their two-choice probability to the first answer "
        "for each observation without the rule. The first five eligible originals per pair are selected using the fixed source order.",
        "", "| Pair | Eligible at 6.9B | Eligible at 12B | Eligible at both | Selected (target 5) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for pair, eligible in report["neutral_eligible_by_pair"].items():
        a, b = (report["neutral_eligible_by_model"][name][pair] for name in FIRST_MODELS)
        lines.append(f"| {pair} | {a} | {b} | {eligible} | {report['neutral_selected_by_pair'][pair]} |")
    if report["screening_disposition"]:
        status = report["screening_disposition"]
        lines.extend(["", f"The audit retains {sum(status.values())} candidates. It records {status.get('selected', 0)} selected, "
                      f"{status.get('eligible_beyond_quota', 0)} eligible beyond the quota, and {status.get('rejected', 0)} rejected.",
                      "", "| Failed the screen at | Rejected candidates |", "| --- | ---: |"])
        for model, count in sorted(report["screening_rejected_by"].items()):
            lines.append(f"| {model} | {count} |")
    if report["gate_passes"]:
        lines.extend(["", "Gate passed by " + ", ".join(report["gate_passes"]) + "."])
        if report["design"] == DESIGN_V2 and report["training_followup"]:
            lines.extend(["", "The zero-shot follow-up criterion was met by " + ", ".join(report["training_followup"]) + "."])
    elif not report["neutral_target_met"]:
        lines.extend(["", "The neutral shortlist is underfilled. The final neutral gate is pending."])
    elif not any(run["stage"] == "evaluation" for run in report["models"]):
        lines.extend(["", "The shortlist is frozen. The neutral evaluation is pending."])
    else:
        lines.extend(["", "The report contains no initial checkpoint that clears the neutral gate."])
    lines.extend([
        "", "## Simple rules", "",
        "With the condition and clause order crossed, choosing the first, last, or nearest answer scores 50%. "
        "The last and nearest answer are the same here because both answer words occur only in the rule. "
        "The report data include answer counts for each pair, the simple-rule scores, and observed no-rule preferences.",
    ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--markdown", required=True, type=Path)
    args = parser.parse_args()
    result = summarize(args.design, args.results, args.evaluation)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.markdown.write_text(markdown(result), encoding="utf-8")
    print(f"Reported {len(result['models'])} runs and {sum(result['neutral_selected_by_pair'].values())} eligible neutral selections")


if __name__ == "__main__":
    main()
