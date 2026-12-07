"""Run the same prompt and switch tests on larger base checkpoints."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM

from .models import score_trials
from . import rule_binding
from .rule_extensions import CONFIRM, SWITCHING, repeated_questions
from .switch_controls import DESIGN as SWITCH_CONTROL_DESIGN
from .tasks import LABELS, Trial
from .v3_capabilities import DESIGN, cases
from .v3_few_shot import example_prefixes, prompt_type, with_examples
from .v3_large_models import LARGE_MODELS, resolve_large_checkpoint
from .v3_measures import source_accuracy
from .v3_score_capabilities import decode_states


PROMPT_CONDITIONS = ("zero-shot", "format-only", "task-specific")
ATTENTION = "sdpa"
SANITY_DESIGN = "phase19-v3-natural-one-step-v1"
SANITY_QUESTIONS = (
    ("rain", "If it rains, the ground is wet. It rains. The ground is", "wet"),
    ("sponge", "A sponge becomes wet whenever it is soaked in water. This sponge is soaked in water. The sponge is", "wet"),
    ("soil", "If soil gets no water for weeks, it stays dry. The soil gets no water for weeks. The soil is", "dry"),
    ("towel", "If a towel loses all its water in the sun, it becomes dry. A towel loses all its water in the sun. The towel is", "dry"),
)


def score_rows(snapshot, model, dtype, rows, batch_size, *, layers=False):
    unique = {}
    for index, row in enumerate(rows):
        unique.setdefault((row["prompt"], tuple(row["candidates"])), index)
    positions = list(unique.values())
    trials = [Trial(index, row["variant_id"], row["prompt"],
                    LABELS[row["candidates"].index(row["gold"])] if row["gold"] is not None else LABELS[0],
                    tuple(row["candidates"]))
              for index, row in enumerate(rows[position] for position in positions)]
    vectors = {index: [] for index, source in enumerate(positions)
               if layers and rows[source].get("task") == "composition"}
    device = model.get_input_embeddings().weight.device
    common = {"attention": ATTENTION, "loaded_model": model, "same_length_batches": True}
    first_by_type = {}
    for index, source in enumerate(positions):
        row = rows[source]
        first_by_type.setdefault((row.get("task", row.get("arm")), row.get("family"), row["probe"]), index)
    check_indices = sorted({0, len(trials) // 3, len(trials) // 2, len(trials) - 1, *first_by_type.values()})
    check_ids, check_logits = score_trials(snapshot, [trials[index] for index in check_indices], device, dtype, 1,
                                          **common)
    tolerance = 0.1 if dtype == torch.float16 else 0.25
    for batch in dict.fromkeys((batch_size, min(batch_size, 8), 1)):
        details = []
        try:
            ids, logits = score_trials(snapshot, trials, device, dtype, batch, diagnostics=details,
                                       show_progress=True, probe_states=vectors if layers else None, **common)
        except torch.OutOfMemoryError:
            if batch == 1:
                raise
            print(f"Batch {batch} exceeded GPU memory. Retrying in a smaller batch", flush=True)
            torch.cuda.empty_cache()
            continue
        delta = max(abs(value - single) for index, ref in zip(check_indices, check_logits, strict=True)
                    for value, single in zip(logits[index], ref, strict=True))
        disagree = [index for index, ref in zip(check_indices, check_logits, strict=True)
                    if (ref[1] > ref[0]) != (logits[index][1] > logits[index][0])]
        if delta <= tolerance and not disagree and [ids[index] for index in check_indices] == check_ids:
            break
        print(f"Score check with batch {batch}: delta {delta:.5f}, {len(disagree)} answer changes", flush=True)
    else:
        raise RuntimeError("Individual and grouped scores did not agree")
    check = {"passed": True, "max_delta": delta, "tolerance": tolerance, "prediction_mismatches": disagree}
    lookup = {key: index for index, key in enumerate(unique)}
    scored = []
    for row in rows:
        index = lookup[row["prompt"], tuple(row["candidates"])]
        scores = logits[index]
        scored.append({**row, **details[index], "candidate_token_ids": ids[index], "logits": scores,
                       "prediction": row["candidates"][scores[1] > scores[0]], "status": "scored"})
    layer_check = decode_states(scored, positions, vectors) if layers else None
    return {"rows": scored, "batch_size": batch, "batch_invariance": check,
            "distinct_prompts": len(trials), "layer_check": layer_check}


def write_result(path, result):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(f"Saved {path} ({len(result['rows'])} rows, delta {result['batch_invariance']['max_delta']:.5f})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=LARGE_MODELS, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--suite", choices=("prompts", "capabilities", "both", "sanity", "rule-control", "rule-binding", "rule-preview", "rule-switching"),
                        default="both")
    parser.add_argument("--rule-control-manifest", type=Path)
    parser.add_argument("--switch-controls-manifest", type=Path)
    parser.add_argument("--gate-report", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    config = LARGE_MODELS[args.model]
    if args.revision not in config["checkpoints"] or args.batch_size < 1:
        parser.error("Use a defined checkpoint and a positive batch size")
    cards = config["gpus"]
    if torch.cuda.device_count() < cards:
        parser.error(f"This placement requires {cards} CUDA devices")
    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    manifest_sha = sha256(manifest_bytes).hexdigest()
    control_manifest = None
    if args.rule_control_manifest:
        control_bytes = args.rule_control_manifest.read_bytes()
        control_sha = sha256(control_bytes).hexdigest()
        control_manifest = json.loads(control_bytes)
        if (args.suite != "rule-binding" or manifest.get("design_sha256") != control_sha
                or control_manifest.get("stage") != "control" or control_manifest.get("design") != manifest.get("design")):
            parser.error("Use the matching control manifest with rule-binding")
    starting_checkpoint = args.model in rule_binding.FIRST_MODELS and args.revision == "step143000"
    if args.suite in ("rule-control", "rule-binding", "rule-preview"):
        stage = "evaluation" if args.suite == "rule-binding" else "control"
        design_name = manifest.get("design")
        if design_name not in (*rule_binding.PRIOR_RANGES, CONFIRM) or manifest.get("stage") != stage:
            parser.error(f"Use a two-clause {stage} manifest for this suite")
        if design_name == CONFIRM and (not starting_checkpoint or args.suite == "rule-preview"):
            parser.error("Confirmation uses the two final Pythia checkpoints")
        if stage == "evaluation" and not manifest["target_met"]:
            parser.error("The shared neutral shortlist has fewer than five items for at least one answer pair")
        if not starting_checkpoint:
            if args.gate_report is None:
                parser.error("A passing initial neutral report is required for later checkpoints")
            gate = rule_binding.read(args.gate_report)
            fingerprint = "control_manifest_sha256" if stage == "control" else "evaluation_manifest_sha256"
            passed = "training_followup" if design_name == rule_binding.DESIGN_V2 else "gate_passes"
            if gate.get("design") != design_name or gate.get(fingerprint) != manifest_sha or not gate.get(passed):
                parser.error("Use the passing initial report for this same manifest")
            if control_manifest is not None and gate.get("control_manifest_sha256") != control_sha:
                parser.error("The control manifest does not match the passing report")
    if args.suite == "rule-switching" and (args.model not in rule_binding.FIRST_MODELS or manifest.get("design") != SWITCHING
                                          or manifest.get("stage") != "switching"):
        parser.error("Use the frozen switching cases with a Pythia checkpoint")
    if args.switch_controls_manifest:
        controls_bytes = args.switch_controls_manifest.read_bytes()
        controls_sha = sha256(controls_bytes).hexdigest()
        switch_controls = json.loads(controls_bytes)
        if (args.suite != "rule-switching" or switch_controls.get("design") != SWITCH_CONTROL_DESIGN
                or switch_controls.get("original_manifest_sha256") != manifest_sha):
            parser.error("Use the control manifest frozen for this rule-switching list")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    snapshot, checkpoint = resolve_large_checkpoint(args.model, args.revision, args.cache_dir, offline=args.offline)
    device_map = {"": 0} if cards == 1 else "balanced"
    dtype = getattr(torch, args.dtype)
    print(f"Loading {checkpoint['repo']}@{checkpoint['commit']} across {cards} GPU(s)", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, use_safetensors=config["weights"] == "safetensors",
        weights_only=True, dtype=dtype, attn_implementation=ATTENTION, device_map=device_map,
        max_memory={index: "13.5GiB" for index in range(cards)} if cards > 1 else None,
    ).eval()
    if any(str(value) in {"cpu", "disk", "meta"} for value in model.hf_device_map.values()):
        raise RuntimeError("The selected placement would move weights off the GPUs")
    print(f"Placement: {sorted(set(map(str, model.hf_device_map.values())))}", flush=True)
    metadata = {"checkpoint": checkpoint, "mode": "discovery", "manifest_sha256": manifest_sha,
                "hardware": [torch.cuda.get_device_name(i) for i in range(cards)], "dtype": args.dtype,
                "attention": ATTENTION, "torch": torch.__version__, "transformers": transformers.__version__}

    def existing(path, expected_manifest_sha=manifest_sha):
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if (data["manifest_sha256"] != expected_manifest_sha
                or any(data[key] != metadata[key] for key in ("checkpoint", "dtype", "attention"))):
            raise ValueError(f"Existing result does not match this run: {path}")
        return data

    if args.suite in ("prompts", "both"):
        reference_rows = None
        for condition in PROMPT_CONDITIONS:
            output = args.output_dir / f"{condition}.json"
            previous = existing(output)
            if previous is not None:
                if condition == "zero-shot":
                    reference_rows = previous["rows"]
                continue
            print(f"Scoring {condition}", flush=True)
            rows = manifest["trials"]
            fields = {"shots": 0}
            if condition != "zero-shot":
                prefixes = example_prefixes(condition)
                rows = [with_examples(row, prefixes[prompt_type(row)]) for row in rows if row["arm"] in {"B", "E"}]
                fields = {"shots": 4, "example_kind": condition, "rescored_rows": len(rows),
                          "examples": {"/".join(key): prefix for key, prefix in prefixes.items()}}
            result = score_rows(snapshot, model, dtype, rows, args.batch_size)
            if condition == "zero-shot":
                reference_rows = result["rows"]
            else:
                rescored = iter(result["rows"])
                result["rows"] = [{**row, "status": "reused_without_examples"} if row["arm"] == "I"
                                  else next(rescored) for row in reference_rows]
            write_result(output, {**metadata, **fields, **result, "design": manifest["design"],
                                  "accuracy": source_accuracy(result["rows"])})

    if args.suite in ("capabilities", "both"):
        output = args.output_dir / "capabilities.json"
        if existing(output) is None:
            print("Scoring P1–P4", flush=True)
            result = score_rows(snapshot, model, dtype, cases(manifest), args.batch_size, layers=True)
            write_result(output, {**metadata, **result, "design": DESIGN})

    if args.suite == "sanity":
        output = args.output_dir / "natural-one-step.json"
        if existing(output) is None:
            rows = [{"item_id": item, "variant_id": 0, "task": "one_step", "probe": "answer", "prompt": prompt,
                     "candidates": ["wet", "dry"], "gold": gold} for item, prompt, gold in SANITY_QUESTIONS]
            result = score_rows(snapshot, model, dtype, rows, args.batch_size)
            correct = sum(row["prediction"] == row["gold"] for row in result["rows"])
            write_result(output, {**metadata, **result, "design": SANITY_DESIGN,
                                  "correct": correct, "total": len(rows)})

    if args.suite in ("rule-control", "rule-binding", "rule-preview"):
        if control_manifest is not None:
            control_output = args.output_dir / "rule-binding-control.json"
            if existing(control_output, control_sha) is None:
                print("Scoring no-rule controls", flush=True)
                controls = score_rows(snapshot, model, dtype, rule_binding.control_rows(control_manifest), args.batch_size)
                write_result(control_output, {**metadata, **controls, "manifest_sha256": control_sha,
                                              "design": control_manifest["design"], "stage": "control"})
        basename = {"rule-control": "rule-binding-control", "rule-binding": "rule-binding",
                    "rule-preview": "rule-binding-preview"}[args.suite]
        output = args.output_dir / f"{basename}.json"
        if existing(output) is None:
            if args.suite == "rule-preview":
                rows = rule_binding.preview_rows(manifest)
            else:
                rows = rule_binding.control_rows(manifest) if args.suite == "rule-control" else manifest["trials"]
            result = score_rows(snapshot, model, dtype, rows, args.batch_size)
            stage = "preview" if args.suite == "rule-preview" else manifest["stage"]
            write_result(output, {**metadata, **result, "design": manifest["design"], "stage": stage})

    if args.suite == "rule-switching":
        if args.switch_controls_manifest:
            output = args.output_dir / "rule-switch-controls.json"
            if existing(output, controls_sha) is None:
                print("Scoring the length, position, and example controls", flush=True)
                result = score_rows(snapshot, model, dtype, switch_controls["trials"], args.batch_size)
                write_result(output, {**metadata, **result, "design": SWITCH_CONTROL_DESIGN, "stage": "switch-controls",
                                      "manifest_sha256": controls_sha})
        output = args.output_dir / "rule-switching.json"
        previous = existing(output)
        if previous is None:
            print("Scoring T0–T5", flush=True)
            base = score_rows(snapshot, model, dtype, manifest["trials"], args.batch_size)
            write_result(output, {**metadata, **base, "design": SWITCHING, "stage": "switching"})
        else:
            base = previous
        history = [row for row in base["rows"] if row["task"] == "T5"]
        for task in ("repeat1", "repeat2"):
            repeat_output = args.output_dir / f"rule-switching-{task}.json"
            previous = existing(repeat_output)
            if previous is None:
                print(f"Scoring fixed-rule {task}", flush=True)
                repeat = score_rows(snapshot, model, dtype, repeated_questions(history, task), args.batch_size)
                write_result(repeat_output, {**metadata, **repeat, "design": SWITCHING, "stage": task})
            else:
                repeat = previous
            history = repeat["rows"]


if __name__ == "__main__":
    main()
