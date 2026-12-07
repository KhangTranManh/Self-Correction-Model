"""Score the four switch diagnostics on a pinned local checkpoint."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from .models import resolve_checkpoint, score_trials
from .tasks import LABELS, Trial
from .v3_capabilities import DESIGN, TASKS, cases


def decode_states(rows, positions, vectors):
    indices = list(vectors)
    layers = vectors[indices[0]][0]
    matrices = np.stack([vectors[index][1] for index in indices], axis=1).astype(np.float64)
    selected = [rows[positions[index]] for index in indices]
    panels = np.array([row["device"] for row in selected])
    labels = np.array([
        [row["current"]["Left"] == "up", row["current"]["Right"] == "up",
         row["relation"] == "matching", row["gold"] == "red"]
        for row in selected
    ], dtype=np.float64)
    predictions = np.empty_like(labels, dtype=bool)
    scores = []
    for layer, matrix in zip(layers, matrices, strict=True):
        if not np.isfinite(matrix).all():
            raise FloatingPointError("Non-finite vectors in the layer check")
        for panel in np.unique(panels):
            test = panels == panel
            training = matrix[~test]
            center = training.mean(axis=0)
            transform = training - center
            scale = np.sqrt(np.square(transform).sum(axis=1).mean()) or 1.0
            x = transform / scale
            y = labels[~test]
            intercept = y.mean(axis=0)
            dual = np.linalg.solve(x @ x.T + np.eye(len(x)), y - intercept)
            predictions[test] = (((matrix[test] - center) / scale) @ x.T @ dual + intercept) >= 0.5
        accuracy = (predictions == labels).mean(axis=0)
        scores.append({"layer": layer, **dict(zip(("left", "right", "relation", "color"),
                                                   accuracy.tolist(), strict=True))})
    return {"held_out": "panel", "rows": len(selected), "accuracy": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--uncached", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available() or args.batch_size < 1 or args.output.exists():
        parser.error("Use CUDA, a positive batch size and a new output file")
    body = args.manifest.read_bytes()
    manifest_sha = sha256(body).hexdigest()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    if (baseline["mode"] != "discovery" or baseline.get("shots", 0) != 0
            or baseline["manifest_sha256"] != manifest_sha or not baseline["batch_invariance"]["passed"]):
        raise ValueError("Use an accepted zero-shot result from this discovery manifest")
    rows = cases(json.loads(body))
    unique = {}
    for index, row in enumerate(rows):
        unique.setdefault((row["prompt"], tuple(row["candidates"])), index)
    positions = list(unique.values())
    order = {key: index for index, key in enumerate(unique)}
    trials = [Trial(index, row["variant_id"], row["prompt"],
                    LABELS[row["candidates"].index(row["gold"])], tuple(row["candidates"]))
              for index, row in enumerate(rows[position] for position in positions)]
    prefixes = ["\n".join(trial.prompt.splitlines()[:1 if rows[index]["task"] == "compare" else 2]) + "\n"
                for trial, index in zip(trials, positions, strict=True)]
    vectors = {index: [] for index, position in enumerate(positions) if rows[position]["task"] == "composition"}
    pinned = baseline["checkpoint"]
    size = pinned["repo"].split("-")[-1]
    model_path, checkpoint = resolve_checkpoint(size, pinned["step"], args.cache_dir, pinned_commit=pinned["commit"])
    if checkpoint != pinned:
        raise ValueError("Model weights do not match the accepted pilot")
    device = torch.device("cuda")
    dtype = getattr(torch, baseline["dtype"])
    attention = baseline.get("attention", "eager")
    diagnostics = []
    ids, logits = score_trials(model_path, trials, device, dtype, args.batch_size,
                               diagnostics=diagnostics, attention=attention, same_length_batches=True,
                               prompt_prefixes=None if args.uncached else prefixes,
                               show_progress=True, probe_states=vectors)
    print(f"Scored {len(trials)} distinct prompts, validating against full prompts", flush=True)
    indices = {0, len(trials) // 3, len(trials) // 2, len(trials) - 1}
    task_names = [rows[index]["task"] for index in positions]
    indices.update(task_names.index(task) for task in TASKS)
    indices = sorted(indices)
    verify_ids, verify_logits = score_trials(model_path, [trials[index] for index in indices], device, dtype, 1,
                                            attention=attention)
    max_delta = max(abs(value - reference) for index, single in zip(indices, verify_logits, strict=True)
                    for value, reference in zip(logits[index], single, strict=True))
    tolerance = {"float16": 0.1, "bfloat16": 0.25, "float32": 0.001}[baseline["dtype"]]
    mismatches = [index for index, single in zip(indices, verify_logits, strict=True)
                  if (single[1] > single[0]) != (logits[index][1] > logits[index][0])]
    passed = max_delta <= tolerance and not mismatches and verify_ids == [ids[index] for index in indices]
    for row in rows:
        index = order[row["prompt"], tuple(row["candidates"])]
        scores = logits[index]
        row.update(candidate_token_ids=ids[index], logits=scores, **diagnostics[index],
                   prediction=row["candidates"][scores[1] > scores[0]])
    result = {
        "design": DESIGN, "manifest_sha256": manifest_sha, "checkpoint": checkpoint,
        "hardware": torch.cuda.get_device_name(device), "dtype": baseline["dtype"], "attention": attention,
        "batch_size": args.batch_size, "cached": not args.uncached, "distinct_prompts": len(trials),
        "batch_invariance": {"passed": passed, "max_delta": max_delta, "tolerance": tolerance,
                             "prediction_mismatches": mismatches},
        "layer_check": decode_states(rows, positions, vectors) if passed else None, "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    temporary.replace(args.output)
    print(f"{len(rows)} records, {len(trials)} unique prompts, max delta {max_delta:.5f}", flush=True)
    if not passed:
        raise SystemExit("Grouped and individual score comparison failed")


if __name__ == "__main__":
    main()
