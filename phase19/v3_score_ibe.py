"""Score v3 I/B/E discovery prompts without opening a confirmatory run."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers

from .models import resolve_checkpoint, score_trials
from .tasks import LABELS, Trial
from .v3_few_shot import EXAMPLE_KINDS, example_prefixes, prompt_type, with_examples
from .v3_measures import source_accuracy
from .v3_pilot import MODELS, STEPS, build_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--model", required=True, choices=("160m", *MODELS))
    parser.add_argument("--step", type=int, choices=STEPS, default=143000)
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--attention", choices=("eager", "sdpa"), default="eager")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--same-length-batches", action="store_true")
    parser.add_argument("--four-shot-baseline", type=Path)
    parser.add_argument("--examples", choices=EXAMPLE_KINDS, default="task-specific")
    parser.add_argument("--uncached", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/phase19/hf-cache"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("This runner requires a CUDA-enabled PyTorch environment")
    if args.batch_size < 1 or args.output.exists():
        parser.error("Use a positive batch size and a fresh output file")
    if args.four_shot_baseline and args.model == "160m":
        parser.error("Use a completed discovery checkpoint as the four-shot comparison")
    if args.examples == "format-only" and not args.four_shot_baseline:
        parser.error("Format-only examples require --four-shot-baseline")

    body = args.manifest.read_bytes()
    manifest = json.loads(body)
    expected = json.loads(json.dumps(build_manifest()))
    if manifest.get("design") != "phase19-v3-discovery-ibe" or manifest["trials"] != expected:
        raise ValueError("Manifest does not match the current v3 discovery generator")
    selected = manifest["trials"]
    smoke = args.model == "160m"
    if smoke:
        selected = [row for row in selected if row["item_id"].endswith(("-000", "-001"))]
    original = selected
    manifest_sha = sha256(body).hexdigest()
    baseline = None
    prefixes = None
    if args.four_shot_baseline:
        baseline = json.loads(args.four_shot_baseline.read_text(encoding="utf-8"))
        if (baseline["mode"] != "discovery" or baseline.get("shots", 0) != 0
                or baseline["manifest_sha256"] != manifest_sha
                or not baseline["batch_invariance"]["passed"]):
            raise ValueError("Use the completed zero-shot run from the same discovery manifest")
        for row, scored in zip(original, baseline["rows"], strict=True):
            if any(row[key] != scored[key] for key in ("item_id", "variant_id", "arm", "probe", "prompt_sha256")):
                raise ValueError("Baseline records do not match this question list")
        by_type = example_prefixes(args.examples)
        selected = [row for row in original if row["arm"] in {"B", "E"}]
        prefixes = [by_type[prompt_type(row)] for row in selected]
        selected = [with_examples(row, intro) for row, intro in zip(selected, prefixes, strict=True)]
    trials = [
        Trial(i, row["variant_id"], row["prompt"],
              LABELS[row["candidates"].index(row["gold"])], tuple(row["candidates"]))
        for i, row in enumerate(selected)
    ]
    pinned = baseline["checkpoint"]["commit"] if baseline is not None else None
    snapshot, checkpoint = resolve_checkpoint(args.model, args.step, args.cache_dir, pinned_commit=pinned)
    if baseline is not None and checkpoint != baseline["checkpoint"]:
        raise ValueError("Use the same checkpoint and weights as the zero-shot run")
    for record_file in args.output.parent.glob(f"pythia-{args.model}-step*.json"):
        previous = json.loads(record_file.read_text(encoding="utf-8"))["checkpoint"]
        if (previous["step"] != args.step
                and previous["weights_sha256"] == checkpoint["weights_sha256"]):
            raise ValueError(f"Checkpoint weights repeat those in {record_file}")
    device = torch.device("cuda")
    dtype = getattr(torch, args.dtype)
    details = []
    ids, logits = score_trials(snapshot, trials, device, dtype, args.batch_size,
                               diagnostics=details, same_length_batches=args.same_length_batches,
                               attention=args.attention,
                               prompt_prefixes=prefixes if not args.uncached else None,
                               show_progress=baseline is not None and args.uncached)
    # Compare representative production scores with full prompts scored one at a time.
    # Keep complete results even on failure.
    indices = {0, len(trials) // 3, len(trials) // 2, len(trials) - 1}
    if prefixes:
        indices.update(prefixes.index(prefix) for prefix in set(prefixes))
    indices = sorted(indices)
    single_ids, single_logits = score_trials(snapshot, [trials[i] for i in indices],
                                            device, dtype, 1, attention=args.attention)
    max_delta = max(abs(value - reference)
                    for index, individual in zip(indices, single_logits, strict=True)
                    for value, reference in zip(logits[index], individual, strict=True))
    tolerance = {"float16": 0.1, "bfloat16": 0.25, "float32": 0.001}[args.dtype]
    batch_ok = (
        single_ids == [ids[i] for i in indices]
        and max_delta <= tolerance
        and all((single[1] > single[0]) == (logits[i][1] > logits[i][0])
                for i, single in zip(indices, single_logits, strict=True))
    )
    rows = [
        {**row, "candidate_token_ids": pair, "logits": scores,
         "prediction": row["candidates"][scores[1] > scores[0]],
         "log_z_vocab": diagnostic["log_z_vocab"],
         "two_token_mass": diagnostic["two_token_mass"],
         "status": "scored"}
        for row, pair, scores, diagnostic in zip(selected, ids, logits, details, strict=True)
    ]
    if baseline is not None:
        scored = iter(rows)
        rows = [
            {**old, "status": "reused_without_examples"}
            if row["arm"] == "I" else next(scored)
            for row, old in zip(original, baseline["rows"], strict=True)
        ]
    result = {
        "design": manifest["design"],
        "manifest_sha256": manifest_sha,
        "mode": "pipeline_smoke" if smoke else "discovery",
        "checkpoint": checkpoint,
        "hardware": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "dtype": args.dtype,
        "attention": args.attention,
        "batch_size": args.batch_size,
        "batch_layout": (
            "cached_prefix_same_length" if prefixes and not args.uncached else
            "same_length" if args.same_length_batches else "left_padded"
        ),
        "batch_invariance": {"passed": batch_ok, "max_delta": max_delta, "tolerance": tolerance},
        "accuracy": [] if smoke or not batch_ok else source_accuracy(rows),
        "rows": rows,
    }
    if baseline is not None:
        result["shots"] = 4
        result["example_kind"] = args.examples
        result["examples"] = {"/".join(key): prefix for key, prefix in by_type.items()}
        result["zero_shot_checkpoint_file"] = args.four_shot_baseline.name
        result["rescored_rows"] = len(selected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
    print(f"{result['mode']}: {len(rows)} rows, batch max delta {max_delta:.5f}")
    if not batch_ok:
        raise SystemExit("Single/batched score comparison failed")


if __name__ == "__main__":
    main()
