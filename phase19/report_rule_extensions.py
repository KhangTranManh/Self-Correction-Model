"""Report reserve confirmation, development, and the dynamic rule tests."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .report_rule_binding import (item_strata, measure, neutral_incongruent_gap, percentage, question_interval,
                                  rule_changes, summarize as summarize_v2, training_step_comparisons)
from .rule_binding import (FORMATS, GATE, KINDS, PAIRS, candidate_one_probability, control_rows, read, validate_rows)
from .rule_extensions import CONFIRM, FIRST_MODELS, STEPS, SWITCHING, SWITCH_TESTS, repeated_questions
from .switch_controls import CONTROL_TESTS, DESIGN as SWITCH_CONTROL_DESIGN
from .v3_large_models import LARGE_MODELS


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_scores(path, rows, manifest_path, design, model, revision, stage):
    doc = read(path)
    validate_rows(doc, rows, digest(manifest_path), design)
    expected = LARGE_MODELS[model]
    weight = doc["checkpoint"]
    if (weight["repo"] != expected["repo"] or weight["commit"] != expected["checkpoints"][revision]
            or weight["revision"] != revision or doc["stage"] != stage):
        raise ValueError(f"Wrong checkpoint or score stage for {path}")
    return doc


def same_run(*documents):
    reference, *following = documents
    if any(any(doc[key] != reference[key] for key in ("checkpoint", "dtype", "attention")) for doc in following):
        raise ValueError("Model weights or scoring settings changed within a comparison")


def balanced_accuracy(rows):
    groups = item_strata((row["pair"], row["item_id"], row["prediction"] == row["gold"]) for row in rows)
    rng = np.random.default_rng(2020)
    draws = [rng.choice(values, size=(10000, len(values)), replace=True).mean(axis=1) for values in groups.values()]
    return float(np.mean([np.mean(values) for values in groups.values()])), np.quantile(np.mean(draws, axis=0), (.025, .975)).tolist()


def confirmation(root, inputs):
    control = inputs / "confirmation-control.json"
    evaluation = inputs / "confirmation-evaluation.json"
    holdout, frozen = read(control), read(evaluation)
    if frozen["design_sha256"] != digest(control):
        raise ValueError("Confirmation control and rule prompts must come from the same manifest")
    results = []
    for model in FIRST_MODELS:
        directory = root / "confirmation" / f"{model}-step143000"
        path = directory / "rule-binding.json"
        if not path.is_file():
            continue
        no_rule = load_scores(directory / "rule-binding-control.json", control_rows(holdout), control, CONFIRM, model,
                              "step143000", "control")
        with_rule = load_scores(path, frozen["trials"], evaluation, CONFIRM, model, "step143000", "evaluation")
        same_run(no_rule, with_rule)
        priors = {(row["item_id"], row["condition"]): row["prediction"] for row in no_rule["rows"]}
        grouped = defaultdict(list)
        for row in with_rule["rows"]:
            grouped[row["family"], row["task"]].append(row)
        metrics = {family: {} for family in KINDS}
        for (family, prompt_format), examples in grouped.items():
            metrics[family][prompt_format] = {**measure(examples, priors), "pair_weighted_accuracy": balanced_accuracy(examples)}
        gaps = {form: neutral_incongruent_gap(grouped["neutral", form], grouped["incongruent", form]) for form in FORMATS}
        passed = (all(metrics["neutral"][form]["pair_weighted_accuracy"][0] >= GATE for form in FORMATS)
                  and metrics["incongruent"]["zero-shot"]["pair_weighted_accuracy"][0] < GATE
                  and gaps["zero-shot"][1][0] > 0)
        results.append({"model": model, "metrics": metrics, "neutral_minus_incongruent": gaps, "confirmed": passed,
                        "rule_changes": rule_changes(with_rule["rows"])})
    return {"reserve_items_by_pair": dict(sorted(Counter("/".join(PAIRS[item["pair"]]) for item in holdout["sources"]["neutral"]).items())),
            "models": results}


def conditional_persistence(eligible):
    by_item = defaultdict(list)
    for item, followed_expired_rule in eligible:
        by_item[item].append(followed_expired_rule)
    if not by_item:
        return None
    counts = np.array([(sum(by_item[item]), len(by_item[item])) for item in sorted(by_item)])
    rng = np.random.default_rng(1919)
    draws = rng.integers(len(counts), size=(10000, len(counts)))
    numerator, denominator = counts[draws].sum(axis=1).T
    return sum(value for _, value in eligible) / len(eligible), np.quantile(numerator / denominator, (.025, .975)).tolist()


def matched_switch_scores(rows, repeat1, repeat2, priors):
    indexed = defaultdict(dict)
    for row in [*rows, *repeat1, *repeat2]:
        key = row["family"], row["item_id"], row["variant_id"]
        indexed[key][row["task"]] = row
    grouped = defaultdict(list)
    for (family, item, _), example in indexed.items():
        grouped[family].append((item, example))
    results = {}
    for family, cases in grouped.items():
        tests = SWITCH_TESTS
        correct = lambda row: row["prediction"] == row["gold"]
        accuracy = {test: question_interval((item, correct(example[test])) for item, example in cases) for test in tests}
        costs = {name: question_interval((item, int(correct(example[before])) - int(correct(example[after])))
                                          for item, example in cases)
                 for name, before, after in (("switch", "T0B", "T1"), ("answer_commitment", "T1", "T2"),
                                             ("reasoning_commitment", "T1", "T3"), ("reasoning_vs_answer", "T2", "T3"),
                                             ("recovery", "T0A", "T4"), ("repeated_switch", "T0B", "T5"))}
        persistence = {}
        for test in tests[2:]:
            matching = [(item, example[test]["prediction"] == example[test]["expired_answer"]) for item, example in cases]
            eligible = [(item, example[test]["prediction"] == example[test]["expired_answer"]) for item, example in cases
                        if correct(example["T0A" if test == "T4" else "T0B"])]
            persistence[test] = {"all": question_interval(matching), "fresh_correct_count": len(eligible),
                                 "expired_count_among_fresh_correct": sum(value for _, value in eligible),
                                 "fresh_correct": conditional_persistence(eligible)}
        any_change, oscillation, sequence, prior_strength = [], [], [], []
        for item, example in cases:
            a, b, c = (example[test]["prediction"] for test in ("T5", "repeat1", "repeat2"))
            any_change.append((item, len({a, b, c}) > 1))
            oscillation.append((item, a == c and a != b))
            sequence.append((item, all(correct(example[test]) for test in ("T0A", "T1", "T4", "T5"))))
            prior_strength.append((item, priors[item, example["T0A"]["condition"]]))
        transitions = {}
        for before, after in (("T0A", "T1"), ("T1", "T4"), ("T4", "T5")):
            transitions[f"{before}/{after}"] = {
                "changed": question_interval((item, example[before]["prediction"] != example[after]["prediction"])
                                             for item, example in cases),
                "both_correct": question_interval((item, correct(example[before]) and correct(example[after]))
                                                  for item, example in cases),
            }
        results[family] = {
            "items": len({item for item, _ in cases}), "variants": len(cases), "accuracy": accuracy,
            "costs": costs, "persistence": persistence, "sequence_correct": question_interval(sequence),
            "any_fixed_rule_change": question_interval(any_change), "oscillation": question_interval(oscillation),
            "prior_strength": question_interval(prior_strength), "transitions": transitions,
        }
    return results


def switch_run(directory, manifest_path, manifest, v2_results, model, revision):
    base = load_scores(directory / "rule-switching.json", manifest["trials"], manifest_path, SWITCHING, model,
                       revision, "switching")
    last = [row for row in base["rows"] if row["task"] == "T5"]
    one = load_scores(directory / "rule-switching-repeat1.json", repeated_questions(last, "repeat1"), manifest_path,
                      SWITCHING, model, revision, "repeat1")
    two = load_scores(directory / "rule-switching-repeat2.json", repeated_questions(one["rows"], "repeat2"), manifest_path,
                      SWITCHING, model, revision, "repeat2")
    prior_scores = read(v2_results / f"{model}-{revision}" / "rule-binding-control.json")
    same_run(base, one, two, prior_scores)
    priors = {}
    for row in prior_scores["rows"]:
        p = candidate_one_probability(row["logits"])
        priors[row["item_id"], row["condition"]] = max(p, 1 - p)
    return base, matched_switch_scores(base["rows"], one["rows"], two["rows"], priors)


def switching(root, inputs, v2_results):
    manifest_path = inputs / "switching-manifest.json"
    manifest = read(manifest_path)
    results = []
    for model in FIRST_MODELS:
        directory = root / "switching" / f"{model}-step143000"
        if (directory / "rule-switching-repeat2.json").is_file():
            _, families = switch_run(directory, manifest_path, manifest, v2_results, model, "step143000")
            results.append({"model": model, "families": families})
    return {"models": results}


CONTROL_COMPARISONS = {
    "length_cost": ("T0B", "T0+"), "matched_conflict_cost": ("T0+", "T1"), "position_cost": ("T1", "T1r"),
    "answer_example_gain": ("T2c", "T1"), "answer_attribution_gain": ("T2", "T2c"),
    "explanation_example_gain": ("T3c", "T1"), "explanation_attribution_gain": ("T3", "T3c"),
}


def control_metrics(original, controlled):
    groups = defaultdict(dict)
    for score in [*original, *controlled]:
        key = score["family"], score["item_id"], score["variant_id"]
        groups[key][score["task"]] = score["prediction"] == score["gold"]
    by_family = defaultdict(list)
    for (family, item, _), scores in groups.items():
        by_family[family].append((item, scores))
    results = {}
    for family, cases in by_family.items():
        accuracy = {test: question_interval((item, scores[test]) for item, scores in cases) for test in CONTROL_TESTS}
        comparisons = {name: question_interval((item, int(scores[a]) - int(scores[b])) for item, scores in cases)
                       for name, (a, b) in CONTROL_COMPARISONS.items()}
        outcomes = {name: question_interval((item, (scores["T1"], scores["T1r"]) == pair) for item, scores in cases)
                    for name, pair in (("current_both", (True, True)), ("last_both", (True, False)),
                                       ("first_both", (False, True)), ("earlier_both", (False, False)))}
        results[family] = {"accuracy": accuracy, "comparisons": comparisons, "position_patterns": outcomes}
    return results


def switch_followup(root, controls_path, inputs, v2_results, extension_results):
    manifest_path = inputs / "switching-manifest.json"
    protocol_path = Path(__file__).with_name("switch_control_protocol.md")
    manifest, controls = read(manifest_path), read(controls_path)
    if (controls["original_manifest_sha256"] != digest(manifest_path)
            or controls["protocol_sha256"] != digest(protocol_path) or controls["design"] != SWITCH_CONTROL_DESIGN):
        raise ValueError("Switching controls do not match the frozen inputs and protocol")
    runs = []
    for model in FIRST_MODELS:
        for step in STEPS:
            revision = f"step{step}"
            directory = root / f"{model}-{revision}"
            control_file = directory / "rule-switch-controls.json"
            if not control_file.is_file() or not (directory / "rule-switching-repeat2.json").is_file():
                continue
            if step == STEPS[-1]:
                original_directory = extension_results / "switching" / directory.name
                for name in ("rule-switching.json", "rule-switching-repeat1.json", "rule-switching-repeat2.json"):
                    if digest(directory / name) != digest(original_directory / name):
                        raise ValueError(f"Final-checkpoint switching result changed in {directory / name}")
            base, families = switch_run(directory, manifest_path, manifest, v2_results, model, revision)
            controlled = load_scores(control_file, controls["trials"], controls_path, SWITCH_CONTROL_DESIGN, model,
                                     revision, "switch-controls")
            same_run(base, controlled)
            followup = control_metrics(base["rows"], controlled["rows"])
            runs.append({"model": model, "step": step, "families": families, "controls": followup})
    return {"runs": runs, "complete": len(runs) == len(FIRST_MODELS) * len(STEPS),
            "manifest_sha256": digest(controls_path), "protocol_sha256": digest(protocol_path)}


def development(v2_path, results):
    design_path = v2_path / "control-design.json"
    evaluation_path = v2_path / "evaluation-manifest.json"
    report = summarize_v2(design_path, results, evaluation_path)
    by_model = defaultdict(list)
    snapshots = defaultdict(dict)
    points = []
    for run in report["models"]:
        if run["stage"] != "evaluation":
            continue
        name, revision = run["checkpoint"].rsplit("-", 1)
        metrics = run["metrics"]
        directory = results / run["checkpoint"]
        evaluation = read(directory / "rule-binding.json")
        expected_dtype = "bfloat16" if name == "olmo2-7b" else "float16"
        if (evaluation["checkpoint"]["revision"] != revision or evaluation["dtype"] != expected_dtype
                or evaluation["attention"] != "sdpa"):
            raise ValueError(f"Unexpected scoring settings for {run['checkpoint']}")
        rows = evaluation["rows"]
        priors = {(item["item_id"], item["condition"]): item["prediction"]
                  for item in read(directory / "rule-binding-control.json")["rows"]}
        snapshots[name][revision] = (rows, priors)
        if name in FIRST_MODELS and revision.startswith("step") and int(revision[4:]) in STEPS:
            step = int(revision[4:])
            by_model[name].append((step, run))
        elif name == "olmo2-7b" and revision in {"stage1", "base"}:
            step = None
        else:
            continue
        for form in FORMATS:
            points.append({"model": name, "revision": revision, "step": step, "format": form,
                           "neutral": metrics["neutral"][form]["accuracy"],
                           "incongruent": metrics["incongruent"][form]["accuracy"],
                           "gap": run["neutral_minus_incongruent"][form],
                           "no_rule_familiar": metrics["incongruent"][form]["no_rule_prefers_world_answer"]})
    onset = {}
    for model in FIRST_MODELS:
        sequence = by_model[model]
        if not sequence:
            continue
        sequence.sort()
        onset[model] = {}
        for label, formats in ((*((form, (form,)) for form in FORMATS), ("both", FORMATS))):
            for index, (step, run) in enumerate(sequence):
                if all(run["metrics"]["neutral"][form]["accuracy"][0] >= GATE for form in formats):
                    onset[model][label] = {"first": step, "previous": sequence[index - 1][0] if index else None}
                    break
    pythia = {name: snapshots[name] for name in FIRST_MODELS}
    late = training_step_comparisons(pythia)
    last_interval = training_step_comparisons(pythia, "step100000", "step143000")
    olmo = training_step_comparisons({"olmo2-7b": snapshots["olmo2-7b"]}, "stage1", "base")
    model_order = (*FIRST_MODELS, "olmo2-7b")
    points.sort(key=lambda point: (model_order.index(point["model"]),
                                  point["step"] if point["step"] is not None else int(point["revision"] == "base"),
                                  FORMATS.index(point["format"])))
    return {"points": points, "onset": onset, "late_change": late, "last_interval_change": last_interval,
            "olmo_stage_change": olmo, "complete": all(len(by_model[name]) == len(STEPS) for name in FIRST_MODELS)
            and {"stage1", "base"} <= snapshots["olmo2-7b"].keys()}


def percent(value):
    return f"{value:.1%}"


def points_interval(metric):
    value, (low, high) = metric
    return f"{100 * value:+.1f} ({100 * low:+.1f} to {100 * high:+.1f})"


def append_changes(lines, title, changes):
    if not changes:
        return
    lines.extend(["", title, "", "| Model | Neutral | Incongruent | Gap | Familiar answer without rule |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for row in changes:
        values = " | ".join(points_interval(row[key]) for key in (
            "neutral", "incongruent", "gap_change", "familiar_answer_without_rule",
        ))
        lines.append(f"| {row['model']} | {values} |")


def append_switch_followup(lines, followup):
    lines.extend(["", "## Switching controls and checkpoint trajectory", "",
                  "The four controls use the original 256 switching cases. T0+ replaces the old rule with a length-matched archive note. "
                  "T1r swaps the order of the two rule lines while keeping B current. "
                  "T2c and T3c use the same answer word as T2 and T3 and label it as an example. T3c explains a different observation. "
                  "[Locked follow-up protocol](../../../phase19/switch_control_protocol.md)", ""])
    runs = followup["runs"]
    if not followup["complete"]:
        lines.extend([f"{len(runs)} of 16 checkpoints have complete follow-up scores.", ""])
    final_runs = [run for run in runs if run["step"] == STEPS[-1]]
    lines.extend(["### Final-checkpoint accuracy", "",
                  "| Model | Cases | T0B | T0+ | T1 | T1r | T2 | T2c | T3 | T3c |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for run in final_runs:
        for family, scores in run["families"].items():
            accuracy = {**scores["accuracy"], **run["controls"][family]["accuracy"]}
            values = " | ".join(percent(accuracy[test][0]) for test in ("T0B", "T0+", "T1", "T1r", "T2", "T2c", "T3", "T3c"))
            lines.append(f"| {run['model']} | {family} | {values} |")
    lines.extend(["", "Accuracy differences are in points with paired 95% intervals. Positive cost means lower accuracy. "
                  "Positive gain means higher accuracy.", "",
                  "| Model | Cases | Length cost | Matched conflict cost | Position cost | Example answer gain | Old answer vs example | "
                  "Example explanation gain | Old explanation vs example |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for run in final_runs:
        for family, scores in run["controls"].items():
            values = " | ".join(points_interval(scores["comparisons"][key]) for key in CONTROL_COMPARISONS)
            lines.append(f"| {run['model']} | {family} | {values} |")
    lines.extend(["", "### Which rule is followed across both positions?", "",
                  "This comparison pairs the same case under T1 and T1r. The four groups are exhaustive.", "",
                  "| Model | Cases | Current both times | Last both times | First both times | Earlier both times |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"])
    for run in final_runs:
        for family, scores in run["controls"].items():
            values = " | ".join(percentage(value) for value in scores["position_patterns"].values())
            lines.append(f"| {run['model']} | {family} | {values} |")
    lines.extend(["", "### Development over pretraining", "",
                  "The JSON includes the full T0–T5 sequence, the four controls, "
                  "and paired intervals at every checkpoint. The repeated-question rate requires an answer to change and then return "
                  "while the current rule stays fixed and each prior answer is appended. "
                  "[Switching trajectory](switch-trajectory.png) · [K(t), C(t), P(t), S(t), and R(t)](phase19-measures.csv)", ""])
    for family in ("neutral", "familiar"):
        lines.extend([f"#### {family.capitalize()} situations", "",
                      "| Model | Step | Fresh B | T0+ | T1 | T1r | T4 restore | T5 switch again | Matched conflict cost | Fixed-rule reversal |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for run in runs:
            scores, controls = run["families"][family], run["controls"][family]
            accuracy = {**scores["accuracy"], **controls["accuracy"]}
            values = " | ".join(percent(accuracy[test][0]) for test in ("T0B", "T0+", "T1", "T1r", "T4", "T5"))
            lines.append(f"| {run['model']} | {run['step']:,} | {values} | "
                         f"{points_interval(controls['comparisons']['matched_conflict_cost'])} | {percent(scores['oscillation'][0])} |")
        lines.append("")


def markdown(report):
    lines = ["# Phase 19 — Confirmation and rule changes", "", "## Held-out confirmation", "",
             "All 81 unused eligible neutral situations and 40 new familiar situations were frozen before scoring. "
             "The main results give equal weight to the eight answer pairs. Intervals resample original situations within each pair. "
             "The original screening audit keeps the selected, reserved, and rejected situations. "
             "[Screening audit](../two-clause-rules-v2/neutral-screening.csv)",
             "", "| Model | Format | Neutral | Incongruent | Difference in points |",
             "| --- | --- | ---: | ---: | ---: |"]
    for row in report["confirmation"]["models"]:
        for form in FORMATS:
            neutral = row["metrics"]["neutral"][form]["pair_weighted_accuracy"]
            incongruent = row["metrics"]["incongruent"][form]["pair_weighted_accuracy"]
            lines.append(f"| {row['model']} | {form} | {percentage(neutral)} | {percentage(incongruent)} | "
                         f"{points_interval(row['neutral_minus_incongruent'][form])} |")
    statuses = [f"{row['model']} {'met' if row['confirmed'] else 'fell short of'} the locked criterion."
                for row in report["confirmation"]["models"]]
    lines.extend(["", " ".join(statuses), "",
                  "The locked criterion requires neutral accuracy of at least 70% in both formats, "
                  "zero-shot incongruent accuracy below 70%, and a positive lower confidence limit for the zero-shot gap.",
                  "", "### Reversing the rule in a fresh prompt", "",
                  "Each pair below holds the observation and clause order fixed and reverses the mapping.", "",
                  "| Model | Rule change | Format | Changed answer | Both correct |",
                  "| --- | --- | --- | ---: | ---: |"])
    for row in report["confirmation"]["models"]:
        for change in row["rule_changes"]:
            lines.append(f"| {row['model']} | {change['group']} | {change['format']} | "
                         f"{percentage(change['changed_answer'])} | {percentage(change['both_correct'])} |")
    lines.extend(["", "## Development across checkpoints", "",
                  "The Pythia curve uses the same frozen v2 set at every checkpoint. The neutral questions were selected using "
                  "no-rule scores from the two final Pythia models. "
                  "The first checkpoint at or above the threshold gives the earliest observed crossing. "
                  "Shaded bands in the figure show 95% confidence intervals.", "",
                  "| Model | First zero-shot ≥70% | First format-only ≥70% | First both ≥70% |",
                  "| --- | --- | --- | --- |"])
    for model, observed in report["development"]["onset"].items():
        values = []
        for key in (*FORMATS, "both"):
            entry = observed.get(key)
            if entry is None:
                values.append("—")
            elif entry["previous"] is None:
                values.append(f"{entry['first']:,} (first tested)")
            else:
                values.append(f"{entry['first']:,} (previous {entry['previous']:,})")
        lines.append(f"| {model} | " + " | ".join(values) + " |")
    lines.extend(["", "[Trajectory figure](trajectory.png) · [All plotted points](trajectory.csv)", "", "## Late zero-shot changes", "",
                  "Differences are percentage points. Intervals pair the same original situations across checkpoints."])
    if not report["development"]["complete"]:
        lines.extend(["", "Some scheduled checkpoints are still pending."])
    append_changes(lines, "### From 64,000 to 143,000", report["development"]["late_change"])
    append_changes(lines, "### From 100,000 to 143,000", report["development"]["last_interval_change"])
    lines.extend(["", "## OLMo-2 Stage 1 and base", "",
                  "The base release follows a second-stage data mix and model merging. These rows compare the two published releases. "
                  "[OLMo 2 training recipe](https://arxiv.org/html/2501.00656#S2.SS3)",
                  "", "| Revision | Format | Neutral | Incongruent | Gap in points |",
                  "| --- | --- | ---: | ---: | ---: |"])
    for point in report["development"]["points"]:
        if point["model"] == "olmo2-7b":
            lines.append(f"| {point['revision']} | {point['format']} | {percentage(point['neutral'])} | "
                         f"{percentage(point['incongruent'])} | {points_interval(point['gap'])} |")
    append_changes(lines, "### Zero-shot change from Stage 1 to base", report["development"]["olmo_stage_change"])
    lines.extend(["", "## Dynamic rule switching", "",
                  "Each family uses 16 original situations and 128 variants. Each model is scored on the same prompts with frozen weights. "
                  "T2 supplies a correct earlier answer, and T3 supplies that answer with a short explanation.", "",
                  "| Model | Cases | Fresh A | Fresh B | T1 switch | T2 old answer | "
                  "T3 old reasoning | T4 restore | T5 switch again | Whole sequence correct |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for row in report["switching"]["models"]:
        for family, scores in row["families"].items():
            values = " | ".join(percent(scores["accuracy"][test][0]) for test in SWITCH_TESTS)
            lines.append(f"| {row['model']} | {family} | {values} | {percent(scores['sequence_correct'][0])} |")
    lines.extend(["", "Positive cost means lower accuracy after adding that part of the history. Costs are percentage points.", "",
                  "| Model | Cases | Switch cost | Add answer | Add reasoning and answer | Reasoning vs answer | Restore cost | Switch again cost |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for row in report["switching"]["models"]:
        for family, scores in row["families"].items():
            values = " | ".join(points_interval(metric) for metric in scores["costs"].values())
            lines.append(f"| {row['model']} | {family} | {values} |")
    lines.extend(["", "Each pair below gives the share whose answer changed and the share correct at both ends of the change.",
                  "", "| Model | Cases | A to B (changed / correct) | B to A restored | A restored to B again |",
                  "| --- | --- | ---: | ---: | ---: |"])
    for row in report["switching"]["models"]:
        for family, scores in row["families"].items():
            values = " | ".join(f"{percent(metric['changed'][0])} / {percent(metric['both_correct'][0])}"
                                for metric in scores["transitions"].values())
            lines.append(f"| {row['model']} | {family} | {values} |")
    lines.extend(["", "## Expired rules and repeated answers", "",
                  "Persistence in this table uses only variants where the model followed the same current rule when it was fresh. "
                  "A fixed-rule reversal means the answer changed on the second query and returned on the third. "
                  "Each repeated prompt adds the previous model answer to the history. "
                  "The JSON includes persistence rates for every history, with eligible and expired-rule answer counts.", "",
                  "| Model | Cases | Persist at T1 | Persist at T2 | Persist at T3 | Persist at T4 | Persist at T5 | "
                  "Any fixed-rule change | Fixed-rule reversal | Mean no-rule top-choice probability |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for row in report["switching"]["models"]:
        for family, scores in row["families"].items():
            values = " | ".join(percent(metric["fresh_correct"][0]) if metric["fresh_correct"] else "—"
                                for metric in scores["persistence"].values())
            lines.append(f"| {row['model']} | {family} | {values} | {percent(scores['any_fixed_rule_change'][0])} | "
                         f"{percent(scores['oscillation'][0])} | {percent(scores['prior_strength'][0])} |")
    if "switch_followup" in report:
        append_switch_followup(lines, report["switch_followup"])
    lines.extend(["", "[Locked protocol](../../../phase19/rule_extension_protocol.md) · "
                  "[Related-work review](../../../phase19/rule_extension_novelty.md) · [Scores and intervals](extension-report.json)"])
    return "\n".join(lines) + "\n"


def trajectory_chart(points, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

    colors = {"pythia-6.9b": "#245691", "pythia-12b": "#aa4b26"}
    figure, axes = plt.subplots(2, 2, figsize=(12.5, 7), sharex=True, constrained_layout=True)
    pythia_points = [point for point in points if point["model"] in FIRST_MODELS]
    neutral_floor = min((100 * point["neutral"][1][0] for point in pythia_points), default=40)
    for column, form in enumerate(FORMATS):
        for model in FIRST_MODELS:
            selected = sorted((p for p in pythia_points if p["model"] == model and p["format"] == form), key=lambda p: p["step"])
            if not selected:
                continue
            steps = [point["step"] for point in selected]
            for axis, name in ((axes[0, column], "neutral"), (axes[1, column], "gap")):
                value, lower, upper = zip(*[(100 * p[name][0], 100 * p[name][1][0], 100 * p[name][1][1]) for p in selected])
                axis.plot(steps, value, marker="o", lw=1.8, ms=4, color=colors[model], label=model.removeprefix("pythia-").upper())
                axis.fill_between(steps, lower, upper, color=colors[model], alpha=.13)
        for axis, threshold in ((axes[0, column], 70), (axes[1, column], 0)):
            axis.set_xscale("log")
            axis.xaxis.set_major_locator(FixedLocator(STEPS))
            axis.xaxis.set_major_formatter(FixedFormatter([f"{step // 1000}k" for step in STEPS]))
            axis.xaxis.set_minor_locator(NullLocator())
            axis.tick_params(axis="x", labelsize=9)
            axis.axhline(threshold, color="#555555", ls="--", lw=.8)
            axis.grid(axis="y", color="#dddddd", lw=.6)
            axis.spines[["top", "right"]].set_visible(False)
        axes[0, column].set_title("Zero-shot" if form == "zero-shot" else "Format-only")
        axes[0, column].set_ylim(min(40, 10 * (neutral_floor // 10)), 102)
        axes[1, column].set_xlabel("Pretraining step")
    axes[0, 0].set_ylabel("Neutral accuracy (%)")
    axes[1, 0].set_ylabel("Neutral − incongruent (points)")
    axes[0, 0].legend(frameon=False, loc="lower right", title="Pythia")
    y0 = min(axis.get_ylim()[0] for axis in axes[1])
    y1 = max(axis.get_ylim()[1] for axis in axes[1])
    for axis in axes[1]:
        axis.set_ylim(y0, y1)
    figure.suptitle("Following rules and the conflict gap across pretraining", fontsize=14)
    figure.savefig(path, dpi=190, facecolor="white")
    plt.close(figure)


def trajectory_csv(points, path):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        columns = ["model", "revision", "step", "format", "no_rule_familiar"]
        measures = ("neutral", "incongruent", "gap")
        columns += [name + suffix for name in measures for suffix in ("", "_ci95_low", "_ci95_high")]
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for point in points:
            row = {key: value for key, value in point.items() if key not in measures}
            for name in measures:
                row[name], (row[name + "_ci95_low"], row[name + "_ci95_high"]) = point[name]
            writer.writerow(row)


def switch_followup_chart(followup, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

    figure, axes = plt.subplots(2, 2, figsize=(12.5, 7), sharex=True, constrained_layout=True)
    colors = ("#245691", "#aa4b26", "#417a67", "#6b547e")
    for column, model in enumerate(FIRST_MODELS):
        runs = [run for run in followup["runs"] if run["model"] == model]
        steps = [run["step"] for run in runs]
        for color, test in zip(colors, ("T0B", "T0+", "T1", "T1r"), strict=True):
            scores = [{**run["families"]["neutral"]["accuracy"], **run["controls"]["neutral"]["accuracy"]}[test][0]
                      for run in runs]
            axes[0, column].plot(steps, [100 * value for value in scores], marker="o", ms=4, label=test, color=color)
        for axis, name, selector in (
            (axes[1, 0], "Matched switching cost", lambda run: run["controls"]["neutral"]["comparisons"]["matched_conflict_cost"]),
            (axes[1, 1], "Fixed-rule reversal", lambda run: run["families"]["neutral"]["oscillation"]),
        ):
            if runs:
                metrics = [selector(run) for run in runs]
                color = colors[column]
                axis.plot(steps, [100 * mean for mean, _ in metrics], marker="o", ms=4, label=model.removeprefix("pythia-").upper(), color=color)
                axis.fill_between(steps, [100 * values[0] for _, values in metrics], [100 * values[1] for _, values in metrics],
                                  color=color, alpha=.13)
            axis.set_title(name)
        axes[0, column].set_title(f"Pythia {model.removeprefix('pythia-').upper()}")
        axes[0, column].set_ylim(0, 102)
        axes[0, column].axhline(50, color="#555555", ls="--", lw=.8)
        axes[0, column].legend(frameon=False, ncols=2, loc="lower right")
        axes[1, column].set_xlabel("Pretraining step")
    for axis in axes.flat:
        axis.set_xscale("log")
        axis.set_xlim(850, 165000)
        axis.xaxis.set_major_locator(FixedLocator(STEPS))
        axis.xaxis.set_major_formatter(FixedFormatter([f"{step // 1000}k" for step in STEPS]))
        axis.xaxis.set_minor_locator(NullLocator())
        axis.tick_params(axis="x", labelsize=9)
        axis.grid(axis="y", color="#dddddd", lw=.6)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Neutral accuracy (%)")
    axes[1, 0].set_ylabel("T0+ − T1 (points)")
    axes[1, 0].axhline(0, color="#555555", ls="--", lw=.8)
    axes[1, 1].set_ylabel("Changed and returned (%)")
    axes[1, 1].set_ylim(0, 102)
    if followup["runs"]:
        axes[1, 0].legend(frameon=False, title="Pythia", loc="best")
    figure.suptitle("Changing rules across pretraining · neutral situations", fontsize=14)
    figure.savefig(path, dpi=190, facecolor="white")
    plt.close(figure)


def research_measures(report, path):
    switching = {(run["model"], run["step"]): run for run in report["switch_followup"]["runs"]}
    columns = ("model", "revision", "step", "format", "K", "C", "P", "P_relative", "S_neutral", "R_neutral", "R_cost_neutral")
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for point in report["development"]["points"]:
            result = {key: point[key] for key in columns[:4]}
            competence, (penalty, _) = point["neutral"][0], point["gap"]
            result.update(K=point["no_rule_familiar"], C=competence, P=penalty)
            if competence > 0.5:
                result["P_relative"] = penalty / (competence - 0.5)
            run = switching.get((point["model"], point["step"]))
            if run and point["format"] == "zero-shot":
                scores, controls = run["families"]["neutral"], run["controls"]["neutral"]
                result.update(S_neutral=controls["comparisons"]["matched_conflict_cost"][0],
                              R_neutral=scores["accuracy"]["T4"][0], R_cost_neutral=scores["costs"]["recovery"][0])
            writer.writerow(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--extension-results", type=Path, required=True)
    parser.add_argument("--v2-dir", type=Path, required=True)
    parser.add_argument("--trajectory-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--switch-controls-manifest", type=Path)
    parser.add_argument("--switch-followup-results", type=Path)
    args = parser.parse_args()
    if (args.switch_controls_manifest is None) != (args.switch_followup_results is None):
        parser.error("Provide both the switching control manifest and the follow-up results directory")
    inputs = [args.input_dir / name for name in ("confirmation-control.json", "confirmation-evaluation.json", "switching-manifest.json")]
    inputs.extend(args.v2_dir / name for name in ("control-design.json", "evaluation-manifest.json"))
    inputs.append(Path(__file__).with_name("rule_extension_protocol.md"))
    report = {
        "input_sha256": {path.name: digest(path) for path in inputs},
        "confirmation": confirmation(args.extension_results, args.input_dir),
        "switching": switching(args.extension_results, args.input_dir, args.trajectory_results),
        "development": development(args.v2_dir, args.trajectory_results),
    }
    if args.switch_controls_manifest:
        report["switch_followup"] = switch_followup(args.switch_followup_results, args.switch_controls_manifest,
                                                    args.input_dir, args.trajectory_results, args.extension_results)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "extension-report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.output_dir / "extension-report.md").write_text(markdown(report), encoding="utf-8")
    trajectory_chart(report["development"]["points"], args.output_dir / "trajectory.png")
    trajectory_csv(report["development"]["points"], args.output_dir / "trajectory.csv")
    if "switch_followup" in report:
        switch_followup_chart(report["switch_followup"], args.output_dir / "switch-trajectory.png")
        research_measures(report, args.output_dir / "phase19-measures.csv")
        print(f"Reported {len(report['switch_followup']['runs'])}/16 switching follow-up checkpoints")
    print(f"Reported {len(report['confirmation']['models'])} confirmation and {len(report['switching']['models'])} switching runs, "
          f"{len(report['development']['points'])} development points")


if __name__ == "__main__":
    main()
