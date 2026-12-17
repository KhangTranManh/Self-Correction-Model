"""Classify saved clause-access errors by the evidence in their layer readouts."""

import argparse
from collections import Counter
import csv
from itertools import product
from pathlib import Path

import numpy as np

from phase20.conflict_map.design import write

from .clause_access import CUES, RELATIONS
from .report_clause_access import load_run, response
from .report_source_followup import center_interval


THRESHOLDS = (.10, .25, .50)
MIN_CANDIDATE_MASS = .10
DELTA_DEADBAND = .02


def characterize(row, tuned_states, threshold):
    gold = row["gold_index"]
    raw = np.asarray(row["raw"], dtype=float)[:, [gold, 1 - gold]]
    tuned = np.asarray(row["tuned"], dtype=float)[:, [gold, 1 - gold]]
    raw_margin, tuned_margin = (value[:, 0] - value[:, 1] for value in (raw, tuned))
    raw_signal = (raw_margin > threshold) & (np.asarray(row["raw_candidate_mass"]) >= MIN_CANDIDATE_MASS)
    tuned_signal = (tuned_margin > threshold) & (np.asarray(row["tuned_candidate_mass"]) >= MIN_CANDIDATE_MASS)
    # Require both reads at neighboring tuned checkpoints. The raw read must also hold between them.
    states = tuned_states[:-1]
    intervals = [(left, right) for i, (left, right) in enumerate(zip(states, states[1:]))
                 if tuned_signal[i] and tuned_signal[i + 1] and raw_signal[left:right + 1].all()]
    correct = response(row) == gold
    if correct:
        category = "correct"
    elif intervals:
        category = "formed_then_lost"
    elif not (raw_signal[:-1].any() or tuned_signal[:-1].any()):
        category = "no_strong_readout"
    else:
        category = "uncertain"
    result = {"row_id": row["row_id"], "item_id": row["item_id"], "cue": row["cue"], "relation": row["relation"],
              "category": category, "final_margin": float(raw_margin[-1]), "correct": correct,
              "first_supported_state": intervals[0][0] if intervals else None,
              "last_supported_state": intervals[-1][1] if intervals else None,
              "peak_raw_margin": float(raw_margin[:-1].max()), "peak_tuned_margin": float(tuned_margin[:-1].max()),
              "delta_correct_logit": None, "delta_alternative_logit": None, "loss_pattern": "",
              "persistent_loss_state": None, "loss_step_pattern": "", "supported_correct_probability": None,
              "final_correct_probability": None}
    if category == "formed_then_lost":
        last_supported = intervals[-1][1]
        loss_state = int(np.flatnonzero(raw_margin[:-1] > 0)[-1]) + 1
        delta_gold, delta_other = (raw[-1] - raw[last_supported]).tolist()
        probabilities = np.asarray(row["raw_candidate_mass"]) / (1 + np.exp(-raw_margin))
        result.update(delta_correct_logit=delta_gold, delta_alternative_logit=delta_other,
                      loss_pattern=loss_pattern(delta_gold, delta_other), persistent_loss_state=loss_state,
                      loss_step_pattern=loss_pattern(*(raw[loss_state] - raw[loss_state - 1])),
                      supported_correct_probability=float(probabilities[last_supported]),
                      final_correct_probability=float(probabilities[-1]))
    return result


def loss_pattern(delta_gold, delta_other):
    patterns = {(True, True): "both", (True, False): "correct_fell", (False, True): "alternative_rose",
                (False, False): "below_deadband"}
    return patterns[delta_gold < -DELTA_DEADBAND, delta_other > DELTA_DEADBAND]


def summarize(records):
    correct = sum(row["correct"] for row in records)
    stable = [row for row in records if row["first_supported_state"] is not None]
    lost = [row for row in stable if not row["correct"]]
    strong_wrong = [row for row in records if not row["correct"] and row["final_margin"] < -.10]
    return {"rows": len(records), "correct": correct, "stable_formation": len(stable), "stable_but_wrong": len(lost),
            "error_categories": dict(Counter(row["category"] for row in records if not row["correct"])),
            "strong_error_categories": dict(Counter(row["category"] for row in strong_wrong)),
            "loss_patterns": dict(Counter(row["loss_pattern"] for row in lost)),
            "last_supported_states": dict(Counter(row["last_supported_state"] for row in lost)),
            "persistent_loss_states": dict(Counter(row["persistent_loss_state"] for row in lost)),
            "loss_step_patterns": dict(Counter(row["loss_step_pattern"] for row in lost)),
            "loss_means": {field: float(np.mean([row[field] for row in lost])) if lost else None
                           for field in ("delta_correct_logit", "delta_alternative_logit", "supported_correct_probability",
                                         "final_correct_probability")}}


def paired_formation(rows, result):
    lookup = {(row["item_id"], tuple(row["settings"]), row["cue"], row["relation"]): entry["first_supported_state"] is not None
              for row, entry in zip(rows, result, strict=True)}
    keys = {(row["item_id"], tuple(row["settings"])) for row in rows}
    original_pairs = {row["item_id"]: row["pair"] for row in rows}
    pairs = {"agreement_vs_conflict": (("pointer", "agreement"), ("pointer", "conflict")),
             "quoted_vs_pointer_under_conflict": (("balanced_quotes", "conflict"), ("pointer", "conflict"))}
    output = {}
    for name, (left, right) in pairs.items():
        outcomes = Counter()
        deltas = {item: [] for item in original_pairs}
        for item, settings in keys:
            a, b = lookup[(item, settings, *left)], lookup[(item, settings, *right)]
            outcomes[f"{int(a)}{int(b)}"] += 1
            deltas[item].append(int(a) - int(b))
        output[name] = {"counts": dict(sorted(outcomes.items())), "difference_left_minus_right":
                        center_interval({item: np.mean(values) for item, values in deltas.items()}, original_pairs)}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    rows, identity, _ = load_run(args.run)
    states = identity["tuned_lens"]["states"]
    result = {"criteria": {"margin_thresholds": THRESHOLDS, "candidate_mass": MIN_CANDIDATE_MASS,
                           "logit_deadband": DELTA_DEADBAND, "tuned_states": states, "terminal_strong_error": -.10},
              "manifest_sha256": identity["manifest_sha256"], "comparisons": {}}
    for index, threshold in enumerate(THRESHOLDS):
        classified = [characterize(row, states, threshold) for row in rows]
        groups = {(cue, relation): [entry for entry in classified if (entry["cue"], entry["relation"]) == (cue, relation)]
                  for cue, relation in product(CUES, RELATIONS)}
        if any(len(group) != 512 for group in groups.values()):
            raise ValueError("Unexpected number of clause-access rows per condition")
        result["comparisons"][str(threshold)] = {"cells": {f"{cue}:{relation}": summarize(group)
                                                         for (cue, relation), group in groups.items()},
                                                  "paired_formation": paired_formation(rows, classified)}
        if index == 0:
            path = args.run / "signal-failures.csv"
            temporary = path.with_suffix(".pending")
            with temporary.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(classified[0]))
                writer.writeheader()
                writer.writerows(classified)
            temporary.replace(path)
    write(args.run / "signal-failures.json", result)
    print(f"Analyzed {len(rows):,} verified rows at {len(THRESHOLDS)} margin thresholds.")


if __name__ == "__main__":
    main()
