"""Run read-only inference for Phase 19's blind arm."""

import argparse
import json
from pathlib import Path

import torch
import transformers

from .models import SIZES, STEPS, resolve_checkpoint, score_trials
from .tasks import CLOZE_TASK_ID, HOP_TASK_ID, REVISION_TASK_ID, TASK_IDS, blind_trials


DESIGNS = {"pilot": (32, 1901), "confirm": (256, 1902)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=SIZES)
    parser.add_argument("--task", choices=TASK_IDS)
    parser.add_argument("--steps", nargs="+", type=int, choices=STEPS)
    parser.add_argument("--mode", choices=DESIGNS, default="pilot")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dtype", choices=("float32", "float16"), default="float32")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/phase19/hf-cache"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    task = args.task or (HOP_TASK_ID if args.mode == "confirm" else CLOZE_TASK_ID)
    if args.mode == "confirm" and task == REVISION_TASK_ID:
        parser.error("The revision assay is a pilot; Gate 1 uses blind trials")
    steps = args.steps or ((0, 1000, 143000) if args.mode == "pilot" else STEPS)
    if len(set(steps)) != len(steps) or args.batch_size < 1:
        parser.error("Use unique steps and a positive batch size")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")
    if args.device == "cpu" and args.dtype != "float32":
        parser.error("CPU runs use float32")

    def output_file(step: int) -> Path:
        return args.output / f"pythia-{args.model}-step{step}.json"

    if any(output_file(step).exists() for step in steps):
        parser.error("Output already exists for a requested step; pass only the remaining steps")
    args.output.mkdir(parents=True, exist_ok=True)
    items, seed = DESIGNS[args.mode]
    trials = blind_trials(items, seed, task)
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    weight_hashes = set()
    for step in steps:
        print(f"Pythia {args.model} step {step} on {hardware} ({args.mode})", flush=True)
        snapshot, checkpoint = resolve_checkpoint(args.model, step, args.cache_dir)
        digest = checkpoint["weights_sha256"]
        if digest in weight_hashes:
            raise ValueError(f"Identical weights at distinct training steps ({digest})")
        weight_hashes.add(digest)
        candidate_ids, scores = score_trials(snapshot, trials, device, dtype, args.batch_size)
        rows = [
            {"item": t.item, "variant": t.variant, "gold": t.gold, "candidates": t.candidates,
             "candidate_token_ids": ids, "logits": logits}
            for t, ids, logits in zip(trials, candidate_ids, scores, strict=True)
        ]
        record = {
            "task": task, "mode": args.mode, "seed": seed, "items": items,
            "checkpoint": checkpoint,
            "device": args.device, "hardware": hardware, "dtype": args.dtype,
            "batch_size": args.batch_size,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "rows": rows,
        }
        path = output_file(step)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(record, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(path)
        print(f"Saved {len(rows)} comparisons to {path}", flush=True)


if __name__ == "__main__":
    main()
