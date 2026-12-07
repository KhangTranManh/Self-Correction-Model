"""Compare response patterns and step execution across the Phase 19 checkpoints."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .report_v3_capabilities import answer_frequency_table, reversal_scores, summarize_scores
from .report_v3_few_shot import compare, paired_changes, simple_choices
from .report_v3_pilot import CHANCE, GRID, MIN_ACCURACY
from .v3_capabilities import DESIGN, TASKS, cases
from .v3_large_models import LARGE_MODELS
from .v3_measures import source_accuracy, source_outcomes


CONDITIONS = ("zero-shot", "format-only", "task-specific")
PROFILES = ("copying", "pattern_matching", "rule_execution", "ambiguous", "unmatched")
FINAL_PYTHIA = ("pythia-1.4b-step143000", "pythia-6.9b-step143000", "pythia-12b-step143000")


def response_patterns(row):
    first, last = row["candidates"]
    latest, earliest, _ = simple_choices(row)
    matching = {"candidate_one": first, "candidate_two": last}
    if row["family"] == "switch":
        state = row["evidence"]
        for name, positive in (("left_up", state["Left"] == "up"), ("right_up", state["Right"] == "up"),
                               ("positions_match", state["Left"] == state["Right"])):
            matching[name] = first if positive else last
            matching[f"inverse_{name}"] = last if positive else first
    return {"copying": {"first_mention": earliest, "last_mention": latest}, "pattern_matching": matching,
            "rule_execution": {"apply_supplied_rule": row["gold"]}}


def selections(rows, family):
    groups = defaultdict(list)
    items = defaultdict(dict)
    for row in rows:
        if row["family"] != family or row["arm"] != "B":
            continue
        if family == "switch":
            key = row["prompt"].splitlines()[-5], row["variant_id"] % 2
        else:
            key = (row["item_id"],)
        groups[key].append((row, response_patterns(row)))
        items[row["item_id"]][row["variant_id"]] = row["prediction"] == row["gold"]
    counts = Counter()
    for group in groups.values():
        observed = [row["prediction"] for row, _ in group]
        matching = [category for category, strategies in group[0][1].items()
                    if any(observed == [predictions[category][rule] for _, predictions in group] for rule in strategies)]
        label = matching[0] if len(matching) == 1 else "ambiguous" if matching else "unmatched"
        counts[label] += 1
    semantic_bit, format_bit = (2, 1) if family == "switch" else (1, 2)
    paired = {}
    for label, bit in (("semantic_pairs_correct", semantic_bit), ("format_pairs_correct", format_bit)):
        paired[label] = float(np.mean([result and item[variant ^ bit] for item in items.values()
                                      for variant, result in item.items() if not variant & bit]))
    return {"groups": len(groups), "profiles": {name: counts[name] for name in PROFILES}, **paired}


def validate_prompts(zero, candidate, source, digest, condition):
    if (zero["manifest_sha256"] != digest or not zero["batch_invariance"]["passed"]
            or len(source) != len(zero["rows"])):
        raise ValueError("Zero-shot source or score check mismatch")
    for original, measured in zip(source, zero["rows"], strict=True):
        if any(original[key] != measured[key] for key in ("item_id", "variant_id", "arm", "probe", "prompt", "gold", "candidates")):
            raise ValueError("Zero-shot prompt details do not match the manifest")
    if condition != "zero-shot":
        compare(zero, candidate, digest, kind=condition)
    if source_accuracy(candidate["rows"]) != candidate["accuracy"]:
        raise ValueError("Reported scores do not match the scored rows")


def execution_file(path, checkpoint, expected, digest):
    if not path.is_file():
        return None
    result = json.loads(path.read_text(encoding="utf-8"))
    if (result["design"] != DESIGN or result["checkpoint"] != checkpoint
            or result["manifest_sha256"] != digest or not result["batch_invariance"]["passed"]
            or len(result["rows"]) != len(expected)
            or any(any(measured[key] != value for key, value in row.items())
                   for measured, row in zip(result["rows"], expected, strict=True))):
        raise ValueError(f"Invalid step-execution result at {path}")
    return {**summarize_scores(result["rows"]), "reversal": reversal_scores(result["rows"]),
            "layer_check": result["layer_check"]}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def natural_check(path, baseline):
    if not path.is_file():
        return None
    from .v3_score_large import SANITY_DESIGN, SANITY_QUESTIONS

    document = read_json(path)
    rows = document["rows"]
    actual = tuple((row["item_id"], row["prompt"], row["gold"]) for row in rows)
    if (document["design"] != SANITY_DESIGN or actual != SANITY_QUESTIONS
            or any(document[key] != baseline[key] for key in ("checkpoint", "manifest_sha256", "dtype", "attention"))
            or not document["batch_invariance"]["passed"]
            or any(row["candidates"] != ["wet", "dry"] for row in rows)
            or document["total"] != len(rows)
            or document["correct"] != sum(row["prediction"] == row["gold"] for row in rows)):
        raise ValueError("The natural-language check does not match the tested 12B checkpoint and questions")
    return document


def summarize(run_dir, remote_dir):
    manifest_bytes = (run_dir / "discovery-ibe.json").read_bytes()
    digest = sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes)
    expected = cases(manifest)
    local_folders = ("pilot", "format-only", "four-shot")
    files = []
    for size, step in GRID:
        name = f"pythia-{size}-step{step}"
        files.append((name, [run_dir / folder / f"{name}.json" for folder in local_folders],
                      run_dir / "switch-capabilities" / f"{name}.json"))
    for model, revision in (("pythia-6.9b", "step143000"), ("pythia-12b", "step143000"), ("olmo2-7b", "base")):
        name = f"{model}-{revision}"
        folder = remote_dir / name
        files.append((name, [folder / f"{condition}.json" for condition in CONDITIONS], folder / "capabilities.json"))
    models = []
    paired = defaultdict(dict)
    for name, prompts, capabilities in files:
        measures = {}
        if prompts[0].is_file():
            zero = read_json(prompts[0])
            checkpoint = zero["checkpoint"]
            model = name.rsplit("-", 1)[0]
            if model in LARGE_MODELS:
                entry = LARGE_MODELS[model]
                if checkpoint["repo"] != entry["repo"] or checkpoint["commit"] != entry["checkpoints"][name.rsplit("-", 1)[1]]:
                    raise ValueError(f"Large checkpoint identity mismatch for {name}")
            for condition, path in zip(CONDITIONS, prompts, strict=True):
                if path.is_file():
                    record = zero if condition == "zero-shot" else read_json(path)
                    validate_prompts(zero, record, manifest["trials"], digest, condition)
                    if name in FINAL_PYTHIA:
                        paired[condition][name] = source_outcomes(record["rows"])
                    measures[condition] = {"accuracy": record["accuracy"],
                                           "selection": {family: selections(record["rows"], family)
                                                         for family in ("switch", "order")}}
            steps = execution_file(capabilities, checkpoint, expected, digest)
        else:
            checkpoint, steps = None, None
        models.append({"checkpoint": name, "weights": checkpoint, "prompts": measures, "execution": steps})
    size_changes = []
    for condition, runs in paired.items():
        if all(name in runs for name in FINAL_PYTHIA):
            small, middle, large = [runs[name] for name in FINAL_PYTHIA]
            reference = paired_changes(small, large)
            incremental = paired_changes(middle, large)
            for (family, arm), result in reference.items():
                size_changes.append({"condition": condition, "family": family, "arm": arm,
                                     "12b_minus_1.4b": result, "12b_minus_6.9b": incremental[family, arm]})
    final_12b = remote_dir / FINAL_PYTHIA[-1]
    sanity_file = final_12b / "natural-one-step.json"
    sanity = natural_check(sanity_file, read_json(final_12b / "zero-shot.json")) if sanity_file.is_file() else None
    return {"manifest_sha256": digest, "models": models, "final_pythia_size_changes": size_changes,
            "natural_one_step": sanity}


def change_text(change):
    low, high = change["paired_change_ci95"]
    return f"{100 * change['change']:+.1f} ({100 * low:+.1f} to {100 * high:+.1f})"


def markdown(report):
    lines = [
        "# Phase 19 — Response patterns and the steps needed to answer",
        "",
        "Every score uses the same discovery questions. For the switch task, the meaning changes when the color rule is "
        "reversed. The format changes when the left and right readings trade places. For arrival order, asking for the "
        "earlier or later arrival changes the answer. Expressing the same evidence as before or after changes the wording. "
        "Each of these is measured with no demonstrations, four format-only demonstrations, and four demonstrations that apply the task rule.",
        "",
        "## Behavioral selection",
        "",
        "Copying predicts the first or last matching mention of an answer choice. Pattern matching includes always choosing "
        "one candidate and, for switches, using one position or using a fixed color for matching settings. Rule execution predicts "
        "the requested answer under the given evidence and rule. Each row counts groups whose full response pattern matches "
        "one of these profiles. Groups matching multiple profiles are ambiguous. The counts describe observed responses. "
        "The switch groups cover all settings and both rules for one panel and reading order. Arrival groups cover all four variants of one question.",
        "",
        "| Checkpoint | Task | Prompt | Copying | Pattern matching | Rule execution | Ambiguous | Unmatched | "
        "Both meanings correct | Both formats correct |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in report["models"]:
        for condition, block in run["prompts"].items():
            for family, result in block["selection"].items():
                count = result["groups"]
                values = " | ".join(f"{result['profiles'][profile]}/{count}" for profile in PROFILES)
                lines.append(f"| {run['checkpoint']} | {family} | {condition} | {values} | "
                             f"{result['semantic_pairs_correct']:.1%} | {result['format_pairs_correct']:.1%} |")
    lines.extend([
        "", "## Capability execution", "",
        "B is the main answer. E checks whether the model can read the evidence. The two switch readings must both be correct "
        "for E. The pilot rule requires B and E to reach 70% on the same task, with both lower 95% limits above 50%.",
        "", "| Checkpoint | Prompt | Switch B | Switch E | Arrival B | Arrival E | Tasks meeting the pilot rule |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ])
    for run in report["models"]:
        for condition, block in run["prompts"].items():
            metric = {(item["family"], item["arm"]): item for item in block["accuracy"]}
            values = " | ".join(f"{metric[family, arm]['accuracy']:.1%}"
                                for family in ("switch", "order") for arm in ("B", "E"))
            passed = [family for family in ("switch", "order")
                      if all(metric[family, arm]["accuracy"] >= MIN_ACCURACY
                             and metric[family, arm]["item_bootstrap_ci95"][0] > CHANCE for arm in ("B", "E"))]
            lines.append(f"| {run['checkpoint']} | {condition} | {values} | {', '.join(passed) or '—'} |")
    if report["final_pythia_size_changes"]:
        lines.extend([
            "", "These size differences use step 143,000 for all three Pythia models. The 95% intervals compare the same "
            "questions. The smaller model ran on the local GPU and both larger models ran on Vultr.",
            "", "| Prompt | Task | Measure | 12B − 1.4B (points) | 12B − 6.9B (points) |",
            "| --- | --- | --- | ---: | ---: |",
        ])
        for row in report["final_pythia_size_changes"]:
            lines.append(f"| {row['condition']} | {row['family']} | {row['arm']} | "
                         f"{change_text(row['12b_minus_1.4b'])} | {change_text(row['12b_minus_6.9b'])} |")
    lines.extend([
        "", "P1 and P2 give separate scores for extracting and applying steps. P3 requires correct colors under both rules "
        "on the same input. P4 asks for the color given the full log, with or without an instruction to do the steps in order.",
        "", "| Checkpoint | P1 Read both | P1 Given states | P2 Compare | P2 Given relation | P4 Full log | "
        "P4 Neutral | P4 Guided | P3 Full log both rules correct | P4 Correct when each step was correct |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for run in report["models"]:
        if run["execution"] is not None:
            result = run["execution"]
            values = " | ".join(f"{result['accuracy'][task][0]:.1%}" for task in TASKS)
            subset = result["joint_atomic_correct"]
            joint = f"{result['composition_correct_in_joint_subset']}/{subset}" if subset else "—"
            lines.append(f"| {run['checkpoint']} | {values} | {result['reversal']['composition']['both_correct'][0]:.1%} | {joint} |")
    frequencies = [(run["checkpoint"], run["execution"]["answer_frequencies"])
                   for run in report["models"] if run["execution"] is not None]
    lines.extend(["", *answer_frequency_table(frequencies)])
    if report["natural_one_step"] is not None:
        test = report["natural_one_step"]
        lines.extend([
            "", "## Natural-language check on Pythia 12B", "",
            f"The final checkpoint answered **{test['correct']}/{test['total']}** correctly using the same two-choice scorer, "
            "precision and attention calculation as the switch test. The four prompts have two `wet` and two `dry` answers.",
            "", "| Prompt | Correct answer | Model answer | `wet` score | `dry` score |",
            "| --- | --- | --- | ---: | ---: |",
        ])
        for row in test["rows"]:
            wet, dry = row["logits"]
            lines.append(f"| {row['prompt']} | {row['gold']} | {row['prediction']} | {wet:.3f} | {dry:.3f} |")
    lines.extend([
        "", "A separate linear classifier reads the last layer on panels held out from its training. It measures what can "
        "be recovered from the model's representation under this format. The final column is the model's own P4 answer score.",
        "", "| Checkpoint | Left setting | Right setting | Matching/different | Correct color | Model P4 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for run in report["models"]:
        if run["execution"] is not None:
            result = run["execution"]
            layer = result["layer_check"]["accuracy"][-1]
            values = " | ".join(f"{layer[label]:.1%}" for label in ("left", "right", "relation", "color"))
            lines.append(f"| {run['checkpoint']} | {values} | {result['accuracy']['composition'][0]:.1%} |")
    lines.extend([
        "", "## Run coverage", "", "| Checkpoint | Earlier prompt conditions | P1–P4 |", "| --- | ---: | --- |",
    ])
    for run in report["models"]:
        count = len(run["prompts"])
        state = "Complete" if run["execution"] is not None else "Pending"
        lines.append(f"| {run['checkpoint']} | {count}/3 | {state} |")
    lines.extend([
        "", "The two large Pythia comparisons use the final base checkpoints. The OLMo-2 comparison is defined for its base release. "
        "These comparisons measure model and prompt differences at the saved checkpoints tested.",
        "", "[Pythia 6.9B model card](https://huggingface.co/EleutherAI/pythia-6.9b) · "
        "[Pythia 12B model card](https://huggingface.co/EleutherAI/pythia-12b) · "
        "[OLMo 2 7B model card](https://huggingface.co/allenai/OLMo-2-1124-7B)",
    ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--remote-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.run_dir, args.remote_results)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.markdown.write_text(markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
