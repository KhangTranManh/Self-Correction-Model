"""Summarize pilot runs and assess the prespecified first gate."""

import argparse
import json
from pathlib import Path

import numpy as np

from .metrics import compare_baselines, summarize
from .models import SIZES, STEPS
from .run import DESIGNS
from .tasks import CLOZE_TASK_ID, HOP_TASK_ID, LABELS, REVISION_TASK_ID, TASK_IDS, blind_trials


GRID = {(size, step) for size in SIZES for step in STEPS}
ALPHA = 0.05 / len(GRID)


def analyze(paths: list[Path], mode: str, task: str) -> dict:
    if mode == "confirm" and task == REVISION_TASK_ID:
        raise ValueError("The revision assay is a pilot; Gate 1 uses blind trials")
    items, seed = DESIGNS[mode]
    trials = blind_trials(items, seed, task)
    shape = (items, len(trials) // items)
    gold = np.asarray([trial.gold == LABELS[1] for trial in trials]).reshape(shape)
    trial_keys = [(trial.item, trial.variant, trial.gold) for trial in trials]
    checkpoints = []
    seen = set()
    seen_weights = set()
    runtimes = set()
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        if (record["task"], record["mode"], record["items"], record["seed"]) != (
            task, mode, items, seed,
        ):
            raise ValueError(f"{path} does not match the {mode} task design")
        checkpoint = record["checkpoint"]
        size, step = checkpoint["repo"].removeprefix("EleutherAI/pythia-"), checkpoint["step"]
        key = (size, step)
        weights = (size, checkpoint["weights_sha256"])
        if key not in GRID or key in seen or weights in seen_weights:
            raise ValueError(f"{path} has an out-of-grid checkpoint or duplicates an earlier input")
        seen.add(key)
        seen_weights.add(weights)
        if mode == "confirm":
            runtimes.add(tuple(record[key] for key in (
                "device", "hardware", "dtype", "batch_size", "torch", "transformers",
            )))
        rows = record["rows"]
        if [(r["item"], r["variant"], r["gold"]) for r in rows] != trial_keys:
            raise ValueError(f"{path} has missing, reordered or mislabeled trials")
        if any(tuple(row.get("candidates", LABELS)) != trial.candidates
               for row, trial in zip(rows, trials, strict=True)):
            raise ValueError(f"{path} has incorrect candidate ordering")
        logits = np.asarray([row["logits"] for row in rows], dtype=np.float64)
        if logits.shape != (len(trials), len(LABELS)) or not np.isfinite(logits).all():
            raise ValueError(f"{path} does not contain two finite candidate logits per trial")
        metrics = summarize(gold, logits.reshape(*shape, len(LABELS)),
                            alpha=ALPHA if mode == "confirm" else None)
        metrics.update(compare_baselines(trials, gold, logits[:, 1] > logits[:, 0]))
        checkpoints.append({"model": size, **checkpoint, **metrics})

    checkpoints.sort(key=lambda row: (SIZES.index(row["model"]), row["step"]))
    result = {
        "task": task,
        "mode": mode,
        "gate_1": (
            "pilot_only" if mode == "pilot" else "incomplete" if task == HOP_TASK_ID else "control_only"
        ),
        "checkpoints": checkpoints,
    }
    if mode == "pilot":
        return result
    if len(runtimes) != 1:
        raise ValueError("Confirmatory checkpoints must use a common device, hardware, dtype and library versions")
    result["missing_checkpoints"] = len(GRID - seen)
    if seen != GRID:
        return result

    passing = [
        {"model": row["model"], "step": row["step"]}
        for row in checkpoints
        if row["accuracy_lower"] > 0.5
    ]
    if task == HOP_TASK_ID:
        result["gate_1"] = "pass" if passing else "stop"
        result["passing_checkpoints"] = passing
    result["detection_onset_by_model"] = {}
    for size in SIZES:
        bounds = [row["error_auroc_lower"] for row in checkpoints if row["model"] == size]
        onset = next(
            (step for step, lower, following in zip(STEPS, bounds, bounds[1:])
             if lower is not None and following is not None and min(lower, following) > 0.5),
            None,
        )
        result["detection_onset_by_model"][size] = onset
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mode", choices=DESIGNS, default="pilot")
    parser.add_argument("--task", choices=TASK_IDS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = sorted(args.directory.glob("pythia-*-step*.json"))
    if not paths:
        parser.error(f"No Phase 19 checkpoint files in {args.directory}")
    task = args.task or (HOP_TASK_ID if args.mode == "confirm" else CLOZE_TASK_ID)
    result = analyze(paths, args.mode, task)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Model   Step     Accuracy   Error AUROC   Brier    ECE   Latest    First    Color")
    for row in result["checkpoints"]:
        auc = f"{row['error_auroc']:.3f}" if row["error_auroc"] is not None else "n/a"
        baseline = row["baseline_accuracy"]
        print(f"{row['model']:6} {row['step']:7} {row['accuracy']:10.3f} {auc:>13} "
              f"{row['brier']:8.3f} {row['ece_10']:7.3f} {baseline['latest_copy']:8.3f} "
              f"{baseline['first_copy']:8.3f} {baseline['most_frequent_color']:8.3f}")
    if task == REVISION_TASK_ID:
        print("\nModel   Step     True last  Misleading last  Fix wrong A*  Keep right A*   Selectivity")
        for row in result["checkpoints"]:
            rev = row["revision"]["model"]
            print(f"{row['model']:6} {row['step']:7} {rev['accuracy_true_last']:10.3f} "
                  f"{rev['accuracy_misleading_last']:16.3f} "
                  f"{rev['correct_wrong_prior_misleading_last']:13.3f} "
                  f"{rev['keep_correct_prior_misleading_last']:14.3f} "
                  f"{rev['selectivity_true_vs_misleading_last']:13.3f}")
        print("* With misleading evidence last")
    print(f"Gate 1 {result['gate_1']}")


if __name__ == "__main__":
    main()
