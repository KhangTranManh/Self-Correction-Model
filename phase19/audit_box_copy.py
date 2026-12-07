"""Audit box-copy scores and inspect unconstrained next-token logits."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from .models import resolve_checkpoint, score_trials
from .tasks import BOX_COPY_TASK_ID, LABELS, Trial, blind_trials


STEP = 143000
SAMPLES = (0, 1, 2, 3, 32, 33, 128, 129)
CHECKS = (
    Trial(-1, 0, "The capital of France is", "A", ("Paris", "banana")),
    Trial(-1, 1, "1 + 1 =", "A", ("2", "9")),
)


def predicted(logits):
    return LABELS[logits[1] > logits[0]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("410m", "1b"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dtype", choices=("float32", "float16"), default="float16")
    parser.add_argument("--batch-size", default=4, type=int)
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/phase19/hf-cache"))
    parser.add_argument("--historical", type=Path, default=Path("outputs/phase19/pilot-box-copy"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.device == "cpu" and args.dtype != "float32"):
        parser.error("Use a positive batch size and FP32 on CPU")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if args.output.exists():
        parser.error("Output already exists")

    prior_file = args.historical / f"pythia-{args.model}-step{STEP}.json"
    prior = json.loads(prior_file.read_text(encoding="utf-8"))
    trials = blind_trials(32, 1901, BOX_COPY_TASK_ID)
    old_checkpoint = prior["checkpoint"]
    if prior["task"] != BOX_COPY_TASK_ID or prior["mode"] != "pilot" or (
        old_checkpoint["repo"], old_checkpoint["step"],
    ) != (f"EleutherAI/pythia-{args.model}", STEP):
        raise ValueError("Expected the original box-copy pilot")
    snapshot, checkpoint = resolve_checkpoint(args.model, STEP, args.cache_dir,
                                              pinned_commit=old_checkpoint["commit"])
    if checkpoint["weights_sha256"] != old_checkpoint["weights_sha256"]:
        raise ValueError("Historical and current checkpoint weight hashes differ")

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    details = []
    inputs = [*trials, *CHECKS]
    token_ids, rows = score_trials(snapshot, inputs, device, dtype, args.batch_size,
                                  diagnostics=details)
    for i, (trial, ids, recorded) in enumerate(zip(trials, token_ids[:len(trials)], prior["rows"],
                                                   strict=True)):
        if (trial.item, trial.variant, trial.gold, trial.candidates, ids) != (
            recorded["item"], recorded["variant"], recorded["gold"],
            tuple(recorded["candidates"]), tuple(recorded["candidate_token_ids"]),
        ):
            raise ValueError(f"Historical row mismatch at position {i}")

    inspected = [*SAMPLES, *range(len(trials), len(inputs))]
    swapped = [
        replace(inputs[i], candidates=inputs[i].candidates[::-1])
        for i in inspected
    ]
    swapped_ids, swapped_rows = score_trials(snapshot, swapped, device, dtype, 1)
    compared = []
    max_difference = 0.0
    for i, reverse_ids, reverse_logits in zip(inspected, swapped_ids, swapped_rows, strict=True):
        trial = inputs[i]
        if reverse_ids != token_ids[i][::-1]:
            raise ValueError(f"Swapped candidate token IDs do not agree for row {i}")
        difference = max(abs(a - b) for a, b in zip(rows[i], reversed(reverse_logits), strict=True))
        max_difference = max(max_difference, difference)
        by_id = {entry["token_id"]: entry["logit"] for entry in details[i]["top5"]}
        if any(value != by_id.get(token, value)
               for token, value in zip(token_ids[i], rows[i], strict=True)):
            raise ValueError(f"Candidate logit disagrees with full-vocabulary top-5 on row {i}")
        compared.append({
            "kind": "sentinel" if i >= len(trials) else "box_copy",
            "item": trial.item,
            "variant": trial.variant,
            "prompt": trial.prompt,
            "candidates": trial.candidates,
            "candidate_token_ids": token_ids[i],
            "gold": trial.candidates[LABELS.index(trial.gold)],
            "prediction": trial.candidates[LABELS.index(predicted(rows[i]))],
            "candidate_logits": rows[i],
            "swapped_single_batch_logits": reverse_logits,
            **details[i],
        })

    def accuracy(scores):
        return sum(predicted(scores[i]) == t.gold for i, t in enumerate(trials)) / len(trials)

    tolerance = 0.1 if args.dtype == "float16" else 0.001
    result = {
        "checkpoint": checkpoint,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "dtype": args.dtype,
        "batch_size": args.batch_size,
        "accuracy": accuracy(rows),
        "historical_accuracy": accuracy([row["logits"] for row in prior["rows"]]),
        "max_absolute_batch_and_swap_delta": max_difference,
        "batch_and_swap_tolerance": tolerance,
        "batch_and_swap_pass": max_difference <= tolerance,
        "rows": compared,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"{args.model}: box copy {result['accuracy']:.1%}, "
          f"historical {result['historical_accuracy']:.1%}, "
          f"maximum batch/swap logit delta {max_difference:.5f}")
    for row in compared:
        print(f"{row['prompt']!r} -> {row['prediction']!r} (expected {row['gold']!r})")
        print("  top-5:", ", ".join(f"{token['text']!r} ({token['logit']:.2f})"
                                     for token in row["top5"]))
    if not result["batch_and_swap_pass"]:
        raise SystemExit("Batch/swap diagnostic exceeded tolerance")


if __name__ == "__main__":
    main()
