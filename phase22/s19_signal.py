"""Test the isolated answer-direction component of the B18H21 effect at S19."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from phase20.conflict_map.design import MODEL, digest, read, write
from phase20.conflict_map.run import check_weights
from phase21.calibration import append_attempt, write_lines
from phase21.design import TOKENIZER_HASH

from .branch_trace import T1_REPORT_HASH
from .trajectory import CONDITIONS, HEAD, load_lines, load_manifest, score_paths


STATES = tuple(range(18, 33))
NOISE = tuple(f"orthogonal_noise_{i}" for i in range(5))
ARMS = ("native", "upstream", "self_sham", "full_s19", "answer_axis", "orthogonal_remainder", "axis_fixed_scale", *NOISE)


def prepare(args):
    base, checksum = load_manifest(args.trajectory)
    for line in (args.trajectory / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if digest(args.trajectory / name) != expected:
            raise ValueError("T1 archive checksum mismatch")
    if digest(args.trajectory / "report.json") != T1_REPORT_HASH:
        raise ValueError("Expected the verified T1 run")
    reference = read(args.trajectory / "report.json")
    indexed = {row["id"]: row for _, path, _ in score_paths(args.trajectory, base) for row in load_lines(path)}
    cases = []
    for case in base["cases"]:
        recorded = indexed[case["id"]]
        expected = {}
        for condition in CONDITIONS:
            arms = recorded["directions"][condition]["arms"]
            expected[condition] = {key: [arms[name]["logits"][state] for state in STATES]
                                   for key, name in (("native", "native"), ("upstream", "donor_head_context"))}
        cases.append({key: case[key] for key in ("id", "item_id", "pair", "cells")} | {"t1_logits": expected})
    plan = {"model": MODEL, "tokenizer_sha256": TOKENIZER_HASH, "states": list(STATES), "arms": list(ARMS),
            "t1_manifest_sha256": checksum, "t1_report_sha256": T1_REPORT_HASH, "t1_runtime": reference["identity"],
            "tolerance": .02, "collector_sha256": digest(Path(__file__)), "cases": cases}
    target = args.run / "manifest.json"
    if target.exists() and read(target) != plan:
        raise ValueError("The S19 manifest is immutable")
    if not target.exists():
        write(target, plan)
    print(f"Prepared {len(cases)} S19 originals. SHA-256 {digest(target)}.")


def locked(root):
    path = root / "manifest.json"
    manifest = read(path)
    if (manifest["model"], manifest["tokenizer_sha256"], manifest["t1_report_sha256"], manifest["collector_sha256"],
            tuple(manifest["arms"]), tuple(manifest["states"])) != (
            MODEL, TOKENIZER_HASH, T1_REPORT_HASH, digest(Path(__file__)), ARMS, STATES):
        raise ValueError("Unexpected S19 split inputs")
    return manifest, digest(path)


def split(base, upstream, direction):
    """Divide the residual change along a unit answer direction and its complement."""
    delta = upstream.float() - base.float()
    numerator = delta @ direction
    aligned = numerator * direction
    return aligned, delta - aligned


def fixed_scale(base, aligned, direction):
    """Set the same answer projection while preserving the old mean and variance."""
    mean = base.mean()
    centered = base - mean
    original_projection = centered @ direction
    new_projection = original_projection + aligned @ direction
    perpendicular = centered - original_projection * direction
    budget = centered.square().sum() - new_projection.square()
    if budget < 0 or perpendicular.norm() == 0:
        raise ValueError("The required projection exceeds the fixed-scale budget")
    return mean + new_projection * direction + perpendicular * budget.sqrt() / perpendicular.norm()


def collect_pair(model, case):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from phase20.multi_signal_conflict.token_lens import read_layer_states
    from phase20.multi_signal_conflict.window_trace import output_direction
    from phase21.component_patch import ComponentSite, block_input_site, component_hook

    reference = case["cells"]["conflict"]
    query = reference["anchors"]["query_end"]
    ids, gold = reference["candidate_ids"], reference["gold_index"]
    head_site = ComponentSite(18, (query,), HEAD)
    layer = model.gpt_neox.layers[19]
    final_norm = model.gpt_neox.final_layer_norm
    def record_input(_module, args, kwargs):
        observed.append((args[0] if args else kwargs["hidden_states"])[0].clone())

    def forward(condition, *, head=None, residual=None):
        cell = case["cells"][condition]
        if (len(cell["tokens"]) != query + 1 or cell["candidate_ids"] != ids or cell["gold_index"] != gold):
            raise ValueError("The compared prompts must share final-token and answer alignment")
        observed.clear()
        context = []

        def capture_head(value):
            context.append(value.clone())
            return head

        with component_hook(model, head_site, capture_head), block_input_site(model, 20, query, lambda _: residual):
            handle = layer.register_forward_pre_hook(record_input, with_kwargs=True)
            try:
                states, native = read_layer_states(model, cell["tokens"])
            finally:
                handle.remove()
        effective, = observed
        query_states = states[:, query].clone()
        query_states[19] = effective[query]
        lens = model.embed_out(final_norm(query_states)).float()[:, ids]
        archive = model.embed_out(final_norm(query_states[[17, 18, 32]])).float()[:, ids]
        if (archive[2] - native[ids]).abs().max().item() > .10 or archive[2].argmax() != native[ids].argmax():
            raise ValueError("S32 projection parity failed")
        lens[18], lens[32] = archive[1], native[ids]
        if not torch.isfinite(lens).all():
            raise ValueError("Nonfinite candidate output")
        return {"logits": lens[list(STATES)].tolist(),
                "s19_sigma": (effective[query].float().var(correction=0) + final_norm.eps).sqrt().item()}, effective, context[0]

    observed = []
    sides = {}
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        direction = output_direction(model, ids)
        direction = direction[gold] - direction[1 - gold]
        direction = direction / direction.norm()
        native = {condition: forward(condition) for condition in CONDITIONS}
        for condition, donor in (CONDITIONS, CONDITIONS[::-1]):
            first, base_inputs, _ = native[condition]
            upstream, upstream_inputs, _ = forward(condition, head=native[donor][2])
            if not torch.equal(base_inputs[:query], upstream_inputs[:query]):
                raise ValueError("The B18 final-query patch changed an earlier position")
            base, changed = base_inputs[query].float(), upstream_inputs[query].float()
            aligned, complement = split(base, changed, direction)
            arms = {"native": first, "upstream": upstream}
            replacements = {"self_sham": base, "full_s19": changed, "answer_axis": base + aligned,
                            "orthogonal_remainder": base + complement, "axis_fixed_scale": fixed_scale(base, aligned, direction)}
            for number, name in enumerate(NOISE):
                seed = int(sha256(f"s19/{case['id']}/{condition}/{number}".encode()).hexdigest()[:8], 16)
                noise = torch.randn(base.numel(), generator=torch.Generator().manual_seed(seed)).to(base.device)
                noise = noise - noise.mean()
                noise = noise - (noise @ direction) * direction
                replacements[name] = base + noise * aligned.norm() / noise.norm()
            for name, replacement in replacements.items():
                result, effective, _ = forward(condition, residual=replacement[None, None, :])
                if not torch.equal(effective[:query], base_inputs[:query]) or not torch.equal(effective[query], replacement.to(effective.dtype)):
                    raise ValueError("The S19 hook did not preserve all untouched token positions")
                realised = effective[query].float() - base
                arms[name] = {**result, "patch_norm": realised.norm().item(), "projection_delta": (realised @ direction).item()}
            if arms["self_sham"]["logits"] != first["logits"] or arms["full_s19"]["logits"][1:] != upstream["logits"][1:]:
                raise ValueError("The sham or full S19 swap failed replay parity")
            sides[condition] = {"arms": arms, "axis_norm": aligned.norm().item(), "complement_norm": complement.norm().item()}
    return {"id": case["id"], "pair": case["pair"], "item_id": case["item_id"], "gold_index": gold, "directions": sides}


def verify_group(path, runtime):
    if read(path.with_suffix(".json")) != {"identity": runtime, "sha256": digest(path)}:
        raise ValueError("The S19 score identity or checksum differs")


def score(args):
    import torch
    import transformers

    manifest, checksum = locked(args.run)
    if not torch.cuda.is_available() or transformers.__version__ != "4.57.1":
        raise ValueError("Use CUDA and Transformers 4.57.1")
    runtime = {"manifest_sha256": checksum, "collector_sha256": digest(Path(__file__)),
               "weights": check_weights(args.snapshot, TOKENIZER_HASH), "gpu": torch.cuda.get_device_name(0),
               "torch": str(torch.__version__), "transformers": transformers.__version__, "dtype": "float16", "attention": "sdpa-math"}
    if runtime["weights"] != manifest["t1_runtime"]["weights"]:
        raise ValueError("The model differs from T1")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.snapshot, weights_only=True, local_files_only=True, use_safetensors=False,
        dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0}).eval().requires_grad_(False)
    for pair, path, cases in score_paths(args.run, manifest):
        index = path.with_suffix(".json")
        if index.exists():
            verify_group(path, runtime)
        else:
            rows = [collect_pair(model, case) for case in cases]
            path.parent.mkdir(exist_ok=True)
            write_lines(path, rows)
            write(index, {"identity": runtime, "sha256": digest(path)})
            append_attempt(args.run, {"pair": pair, "rows": len(rows), "status": "scored"})
        print(f"Verified S19 pair {pair + 1}/8", flush=True)


def report(args):
    from .s19_report import summarize, export

    manifest, checksum = locked(args.run)
    runtime = read(args.run / "scores/pair-01.json")["identity"]
    if runtime["manifest_sha256"] != checksum:
        raise ValueError("S19 results and manifest differ")
    saved = {}
    for _, path, cases in score_paths(args.run, manifest):
        verify_group(path, runtime)
        for row, case in zip(load_lines(path), cases, strict=True):
            if row["id"] != case["id"] or row["pair"] != case["pair"] or row["gold_index"] != case["cells"]["conflict"]["gold_index"]:
                raise ValueError("S19 scores are misaligned")
            saved[row["id"]] = row
    raw = [saved[case["id"]] for case in manifest["cases"]]
    data = summarize(raw, manifest)
    write(args.run / "report.json", {"identity": runtime, **data})
    if args.export:
        export(args.run, raw)
    print(f"Verified S19 component swaps on {len(raw)} paired originals.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    for name, fn in (("prepare", prepare), ("score", score), ("report", report)):
        command = modes.add_parser(name)
        command.add_argument("--run", required=True, type=Path)
        command.set_defaults(callback=fn)
        if name == "prepare":
            command.add_argument("--trajectory", required=True, type=Path)
        if name == "score":
            command.add_argument("--snapshot", required=True, type=Path)
        if name == "report":
            command.add_argument("--export", action="store_true")
    args = parser.parse_args()
    args.callback(args)


if __name__ == "__main__":
    main()
