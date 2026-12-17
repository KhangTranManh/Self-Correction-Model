"""Replay the B18H21 swap and measure its trajectory on the same runtime."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from phase20.conflict_map.design import MODEL, digest, read, write
from phase20.conflict_map.run import check_weights
from phase21.calibration import append_attempt, write_lines
from phase21.design import TOKENIZER_HASH


CONDITIONS = ("conflict", "agreement")
CORE = ("native", "self_sham", "donor_head_context")
NOISE = tuple(f"noise_{i}" for i in range(5))
ARMS = (*CORE, "half_dose", *NOISE, "head7_control")
HEAD = 21
CONTROL_HEAD = 7


def load_manifest(run):
    path = run / "manifest.json"
    document = read(path)
    if (document["model"] != MODEL or document["tokenizer_sha256"] != TOKENIZER_HASH
            or document["readout_states"] != [17, 18, 32] or document["gpu_replay_tolerance_logits"] != .02
            or len(document["cases"]) != 24):
        raise ValueError("Expected the validated R22-0 replay manifest")
    return document, digest(path)


def collect_pair(model, case, *, controls):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from phase20.multi_signal_conflict.token_lens import read_layer_states
    from phase20.multi_signal_conflict.window_path_patch import columns
    from phase21.component_patch import ComponentSite, component_hook

    query = case["cells"]["conflict"]["anchors"]["query_end"]
    ids = case["cells"]["conflict"]["candidate_ids"]
    sites = {head: ComponentSite(18, (query,), head) for head in (HEAD, CONTROL_HEAD)}
    attn = model.gpt_neox.layers[17].attention
    regions = {head: columns(attn, head) for head in sites}
    weights = {head: attn.dense.weight[:, region].float() for head, region in regions.items()}

    def read_condition(condition, head=None, patch=None):
        cell = case["cells"][condition]
        if cell["anchors"]["query_end"] != query or cell["candidate_ids"] != ids:
            raise ValueError("Replay cells are misaligned")
        captured = []
        # Registered after the replacement so the capture observes the actual dense input.
        with component_hook(model, sites[head if head is not None else HEAD], lambda _: patch):
            hook = attn.dense.register_forward_pre_hook(lambda _module, args: captured.append(args[0][0, query].clone()))
            try:
                states, native = read_layer_states(model, cell["tokens"])
            finally:
                hook.remove()
        context, = captured
        state = states[:, query]
        normalized = model.gpt_neox.final_layer_norm(state)
        projected = model.embed_out(normalized).float()
        # Preserve the three-row projection used in the Phase 21 archive.
        endpoint = model.embed_out(model.gpt_neox.final_layer_norm(state[[17, 18, 32]])).float()
        projection_error = (endpoint[-1, ids] - native[ids]).abs().max().item()
        if projection_error > .10 or endpoint[-1, ids].argmax() != native[ids].argmax():
            raise ValueError("The S32 projected readout failed native parity")
        projected[[17, 18]] = endpoint[:2]
        projected[32] = native
        candidate = projected[:, ids]
        probabilities = (candidate - projected.logsumexp(dim=-1, keepdim=True)).exp()
        if not torch.isfinite(candidate).all() or not torch.isfinite(probabilities).all():
            raise ValueError("Nonfinite trajectory")
        return ({"logits": candidate.tolist(), "probabilities": probabilities.tolist(),
                 "residual_l2": state.float().norm(dim=-1).tolist(), "projection_error": projection_error}, context)

    def norm(vector, head):
        return (weights[head] @ vector.float()).norm()

    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        baseline = {condition: read_condition(condition) for condition in CONDITIONS}
        result = {}
        for condition, donor in (CONDITIONS, CONDITIONS[::-1]):
            native, base_context = baseline[condition]
            donor_context = baseline[donor][1]
            base = base_context[regions[HEAD]].float()
            direction = donor_context[regions[HEAD]].float() - base
            requested_norm = norm(direction, HEAD)
            seeds = []
            replacements = {"self_sham": (HEAD, base), "donor_head_context": (HEAD, base + direction)}
            if controls:
                replacements["half_dose"] = (HEAD, base + .5 * direction)
                for i, arm in enumerate(NOISE):
                    seed = int(sha256(f"22/{case['id']}/{condition}/{i}".encode()).hexdigest()[:8], 16)
                    seeds.append(seed)
                    noise = torch.randn(len(base), generator=torch.Generator().manual_seed(seed), device="cpu").to(model.device)
                    replacements[arm] = (HEAD, base + noise * requested_norm / norm(noise, HEAD))
                other = base_context[regions[CONTROL_HEAD]].float()
                other_delta = donor_context[regions[CONTROL_HEAD]].float() - other
                other_norm = norm(other_delta, CONTROL_HEAD)
                if other_norm == 0:
                    raise ValueError("The fixed comparator has no donor difference")
                replacements["head7_control"] = (CONTROL_HEAD, other + other_delta * requested_norm / other_norm)
            arms = {"native": {**native, "patch_norm": 0.}}
            for arm, (head, target) in replacements.items():
                score, context = read_condition(condition, head, target[None, None, :])
                expected = base_context.clone()
                region = regions[head]
                expected[region] = target.to(expected.dtype)
                if (not torch.equal(context, expected) or score["logits"][:18] != native["logits"][:18]
                        or score["residual_l2"][:18] != native["residual_l2"][:18]):
                    raise ValueError("A swap changed an uncontrolled head or an upstream state")
                if arm == "self_sham" and score != native:
                    raise ValueError("The GPU self-sham did not reproduce its native trajectory")
                arms[arm] = {**score, "patch_norm": norm(context[region].float() - base_context[region].float(), head).item()}
            result[condition] = {"arms": arms, "noise_seeds": seeds}
    return {"id": case["id"], "item_id": case["item_id"], "pair": case["pair"],
            "gold_index": case["cells"]["conflict"]["gold_index"], "directions": result}


def replay_check(rows, document):
    checks = []
    for row, case in zip(rows, document["cases"], strict=True):
        if row["id"] != case["id"]:
            raise ValueError("Unexpected replay row order")
        for condition in CONDITIONS:
            for arm in CORE:
                current = np.asarray(row["directions"][condition]["arms"][arm]["logits"])[[17, 18, 32]]
                reference = np.asarray(case["reference_scores"][condition][arm]["logits"])
                for index, state in enumerate((17, 18, 32)):
                    checks.append({"id": row["id"], "condition": condition, "arm": arm, "state": state,
                                   "max_candidate_delta": float(np.max(np.abs(current[index] - reference[index]))),
                                   "choice_changed": bool(current[index].argmax() != reference[index].argmax())})
    tolerance = document["gpu_replay_tolerance_logits"]
    return {"pairs": len(rows), "tolerance": tolerance, "comparisons": len(checks),
            "max_candidate_delta": max(check["max_candidate_delta"] for check in checks),
            "outside_tolerance": sum(check["max_candidate_delta"] > tolerance for check in checks),
            "choice_changes": sum(check["choice_changed"] for check in checks), "per_comparison": checks}


def score(args):
    import torch
    import transformers

    document, checksum = load_manifest(args.run)
    if transformers.__version__ != "4.57.1" or not torch.cuda.is_available():
        raise ValueError("Use CUDA and Transformers 4.57.1")
    identity = {"manifest_sha256": checksum, "collector_sha256": digest(Path(__file__)),
                "weights": check_weights(args.snapshot, TOKENIZER_HASH), "gpu": torch.cuda.get_device_name(0),
                "torch": str(torch.__version__), "transformers": transformers.__version__, "dtype": "float16", "attention": "sdpa-math"}
    if identity["weights"] != document["reference_runtime"]["weights"]:
        raise ValueError("The snapshot differs from the Phase 21 checkpoint")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.snapshot, weights_only=True, local_files_only=True, use_safetensors=False,
        dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0}).eval().requires_grad_(False)
    replay_path = args.run / "replay-scores.jsonl"
    replay_index = replay_path.with_suffix(".json")
    if replay_index.exists():
        if read(replay_index) != {"identity": identity, "sha256": digest(replay_path)}:
            raise ValueError("Replay snapshot and runtime differ")
        replay_rows = load_lines(replay_path)
    else:
        replay_rows = [collect_pair(model, case, controls=False) for case in document["cases"]]
        write_lines(replay_path, replay_rows)
        write(replay_index, {"identity": identity, "sha256": digest(replay_path)})
    replay = replay_check(replay_rows, document)
    print(f"Replayed 24 pairs. Archive max drift {replay['max_candidate_delta']:.6f}, "
          f"{replay['outside_tolerance']} over tolerance, {replay['choice_changes']} choice changes.", flush=True)

    for pair, path, cases in score_paths(args.run, document):
        index = path.with_suffix(".json")
        if index.exists():
            verify_index(path, identity)
        else:
            rows = [collect_pair(model, case, controls=True) for case in cases]
            path.parent.mkdir(exist_ok=True)
            write_lines(path, rows)
            write(index, {"identity": identity, "sha256": digest(path), "parity": {"passed": True}})
            append_attempt(args.run, {"pair": pair, "status": "scored", "cases": len(cases)})
        print(f"Phase 22 trajectories verified for pair {pair + 1}/8", flush=True)


def load_lines(path):
    with path.open(encoding="utf-8") as stream:
        return list(map(json.loads, stream))


def score_paths(root, document):
    for pair in range(8):
        yield pair, root / "scores" / f"pair-{pair + 1:02}.jsonl", [case for case in document["cases"] if case["pair"] == pair]


def verify_index(path, identity):
    found = read(path.with_suffix(".json"))
    if found != {"identity": identity, "sha256": digest(path), "parity": {"passed": True}}:
        raise ValueError(f"Invalid trajectory shard at {path}")


def report(args):
    from .trajectory_report import summarize, export

    document, checksum = load_manifest(args.run)
    identity = read(args.run / "scores/pair-01.json")["identity"]
    if identity["manifest_sha256"] != checksum or identity["collector_sha256"] != digest(Path(__file__)):
        raise ValueError("The results use a different manifest or collector")
    replay_path = args.run / "replay-scores.jsonl"
    if read(replay_path.with_suffix(".json")) != {"identity": identity, "sha256": digest(replay_path)}:
        raise ValueError("The replay and trajectories use different runtimes")
    replay_rows = load_lines(replay_path)
    results = {}
    for _, path, cases in score_paths(args.run, document):
        verify_index(path, identity)
        for row, case in zip(load_lines(path), cases, strict=True):
            if (row["id"], row["item_id"], row["pair"], row["gold_index"]) != (
                    case["id"], case["item_id"], case["pair"], case["cells"]["conflict"]["gold_index"]):
                raise ValueError("Trajectory shard identity differs")
            if any(set(row["directions"][side]["arms"]) != set(ARMS) for side in CONDITIONS):
                raise ValueError("Missing trajectory arm")
            results[row["id"]] = row
    rows = [results[case["id"]] for case in document["cases"]]
    for original, measured in zip(replay_rows, rows, strict=True):
        if original["id"] != measured["id"] or any(
                original["directions"][condition]["arms"][arm] != measured["directions"][condition]["arms"][arm]
                for condition in CONDITIONS for arm in CORE):
            raise ValueError("The local replay and trajectory passes disagree")
    output = {"identity": identity, "replay": replay_check(replay_rows, document), **summarize(rows)}
    write(args.run / "report.json", output)
    if args.export:
        export(args.run, rows, output)
    print(f"Verified {len(rows)} paired trajectories across S0–S32.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    for name, callback in (("score", score), ("report", report)):
        command = modes.add_parser(name)
        command.add_argument("--run", required=True, type=Path)
        command.set_defaults(callback=callback)
        if name == "score":
            command.add_argument("--snapshot", required=True, type=Path)
        if name == "report":
            command.add_argument("--export", action="store_true")
    args = parser.parse_args()
    args.callback(args)


if __name__ == "__main__":
    main()
