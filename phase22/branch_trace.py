"""Measure the B19–22 branches after the locked Phase 22 B18H21 swap."""

import argparse
from pathlib import Path

import numpy as np

from phase20.conflict_map.design import MODEL, digest, read, write
from phase20.conflict_map.run import check_weights
from phase21.calibration import append_attempt
from phase21.design import TOKENIZER_HASH

from .trajectory import CORE, CONDITIONS, HEAD, load_lines, load_manifest, score_paths


BLOCKS = (19, 20, 21, 22)
STATES = (18, *BLOCKS, 32)
T1_REPORT_HASH = "95a73aa497e8640f4e4957bebac3b03e9140fbb1e33769304cecfb9dc630bf33"


def prepare(args):
    source = args.trajectory
    frozen, manifest_hash = load_manifest(source)
    checksums = dict(line.split("  ", 1)[::-1] for line in (source / "SHA256SUMS").read_text().splitlines())
    if checksums["report.json"] != T1_REPORT_HASH or any(digest(source / name) != recorded for name, recorded in checksums.items()):
        raise ValueError("The T1 archive failed checksum verification")
    results = read(source / "report.json")
    if results["identity"]["manifest_sha256"] != manifest_hash or results["replay"]["choice_changes"]:
        raise ValueError("Unexpected T1 archive or replay")
    cases = []
    for _, path, group in score_paths(source, frozen):
        for row, case in zip(load_lines(path), group, strict=True):
            if row["id"] != case["id"]:
                raise ValueError("The T1 rows are out of order")
            reference = []
            for direction in CONDITIONS:
                arms = row["directions"][direction]["arms"]
                reference.append([[arms[arm]["logits"][state] for state in STATES] for arm in CORE])
            cases.append({key: case[key] for key in ("id", "item_id", "pair", "cells")} | {"t1_logits": reference})
    if len(cases) != 24 or len({case["item_id"] for case in cases}) != 24:
        raise ValueError("T2 requires the locked 24 T1 originals")
    document = {"model": MODEL, "tokenizer_sha256": TOKENIZER_HASH, "blocks": list(BLOCKS), "states": list(STATES),
                "t1_report_sha256": T1_REPORT_HASH, "t1_manifest_sha256": manifest_hash, "tolerance": frozen["gpu_replay_tolerance_logits"],
                "collector_sha256": digest(Path(__file__)), "t1_runtime": results["identity"], "cases": cases}
    target = args.run / "manifest.json"
    if target.exists() and read(target) != document:
        raise ValueError("Use a new directory for changed T2 inputs")
    if not target.exists():
        write(target, document)
    print(f"Prepared {len(cases)} T2 cases. SHA-256 {digest(target)}.", flush=True)


def load_manifest_t2(run):
    path = run / "manifest.json"
    d = read(path)
    if (d["model"], d["tokenizer_sha256"], tuple(d["blocks"]), tuple(d["states"]), d["collector_sha256"], d["t1_report_sha256"]) != (
            MODEL, TOKENIZER_HASH, BLOCKS, STATES, digest(Path(__file__)), T1_REPORT_HASH):
        raise ValueError("Use the frozen T2 manifest and collector")
    return d, digest(path)


def collect(model, case):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from phase20.multi_signal_conflict.window_path_patch import columns
    from phase20.multi_signal_conflict.window_trace import observe
    from phase21.component_patch import ComponentSite, component_hook

    reference = case["cells"]["conflict"]
    query = reference["anchors"]["query_end"]
    ids = reference["candidate_ids"]
    site = ComponentSite(18, (query,), HEAD)
    attention = model.gpt_neox.layers[17].attention
    region = columns(attention, HEAD)

    def forward(condition, replacement=None):
        cell = case["cells"][condition]
        if any(cell[key] != reference[key] for key in ("candidate_ids", "gold_index", "spans", "settings")) or cell["anchors"]["query_end"] != query:
            raise ValueError("The donor and receiver differ in layout or candidate mapping")
        with component_hook(model, site, lambda _: replacement):
            states, logits_native, captures = observe(model, cell["tokens"], (18, *BLOCKS))
        context = captures[18]["context"][query].clone()
        state = states[:, query]
        logits = model.embed_out(model.gpt_neox.final_layer_norm(state)).float()[:, ids]
        endpoint = model.embed_out(model.gpt_neox.final_layer_norm(state[[17, 18, 32]])).float()[:, ids]
        error = (endpoint[-1] - logits_native[ids]).abs().max().item()
        if error > .10 or endpoint[-1].argmax() != logits_native[ids].argmax():
            raise ValueError("The S32 projection differs from the model output")
        logits[18] = endpoint[1]
        logits[32] = logits_native[ids]
        data = {"logits": logits[list(STATES)].cpu().numpy(), "residual": state[18:23].cpu().numpy(),
                "attention": torch.stack([captures[b]["attention"][query] for b in BLOCKS]).cpu().numpy(),
                "mlp": torch.stack([captures[b]["mlp"][query] for b in BLOCKS]).cpu().numpy(),
                "projection_error": np.asarray(error)}
        return data, context

    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        native = {side: forward(side) for side in CONDITIONS}
        trials = []
        for side, donor in (CONDITIONS, CONDITIONS[::-1]):
            baseline, baseline_context = native[side]
            patches = [baseline]
            for name, source in (("self_sham", baseline_context), ("donor_head_context", native[donor][1])):
                data, observed = forward(side, source[region][None, None])
                expected = baseline_context.clone()
                expected[region] = source[region]
                if not torch.equal(observed, expected):
                    raise ValueError("A patch touched an unselected head")
                if name == "self_sham" and any(not np.array_equal(data[key], baseline[key]) for key in data):
                    raise ValueError("The self-sham differed from the native branch capture")
                patches.append(data)
            trials.append(patches)
        layer_norm = model.gpt_neox.final_layer_norm
        directions = (model.embed_out.weight[ids].float() * layer_norm.weight.float()).cpu().numpy()
        return {key: np.stack([[entry[key] for entry in direction] for direction in trials]) for key in trials[0][0]} | {
            "projection_directions": directions, "epsilon": np.asarray(layer_norm.eps)}


def shards(run, manifest):
    for pair in range(8):
        yield pair, run / "scores" / f"pair-{pair + 1:02}.npz", [case for case in manifest["cases"] if case["pair"] == pair]


def verify_index(path, identity, cases):
    expected = {"identity": identity, "sha256": digest(path), "ids": [case["id"] for case in cases]}
    if read(path.with_suffix(".json")) != expected:
        raise ValueError(f"The T2 artifact changed: {path}")


def score(args):
    import torch
    import transformers

    manifest, hash_value = load_manifest_t2(args.run)
    if not torch.cuda.is_available() or transformers.__version__ != "4.57.1":
        raise ValueError("Use CUDA with Transformers 4.57.1")
    identity = {"manifest_sha256": hash_value, "collector_sha256": digest(Path(__file__)),
                "weights": check_weights(args.snapshot, TOKENIZER_HASH), "gpu": torch.cuda.get_device_name(0),
                "torch": str(torch.__version__), "transformers": transformers.__version__, "dtype": "float16", "attention": "sdpa-math"}
    if identity["weights"] != manifest["t1_runtime"]["weights"]:
        raise ValueError("The weights differ from T1")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.snapshot, weights_only=True, local_files_only=True, use_safetensors=False,
        dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0}).eval().requires_grad_(False)
    for pair, path, cases in shards(args.run, manifest):
        if path.with_suffix(".json").exists():
            verify_index(path, identity, cases)
        else:
            values = [collect(model, case) for case in cases]
            path.parent.mkdir(exist_ok=True)
            pending = path.with_suffix(".pending")
            with pending.open("wb") as handle:
                np.savez_compressed(handle, **{key: np.stack([row[key] for row in values]) for key in values[0]})
            pending.replace(path)
            write(path.with_suffix(".json"), {"identity": identity, "sha256": digest(path), "ids": [case["id"] for case in cases]})
            append_attempt(args.run, {"pair": pair, "rows": len(cases), "status": "scored"})
        print(f"Verified T2 pair {pair + 1}/8", flush=True)


def report(args):
    from .branch_report import summarize, export

    manifest, checksum = load_manifest_t2(args.run)
    identity = read(args.run / "scores/pair-01.json")["identity"]
    if identity["manifest_sha256"] != checksum or identity["weights"] != manifest["t1_runtime"]["weights"]:
        raise ValueError("The results came from a different T2 run")
    data, cases_all = [], []
    for _, path, cases in shards(args.run, manifest):
        verify_index(path, identity, cases)
        with np.load(path, allow_pickle=False) as archive:
            data.append({key: archive[key] for key in archive.files})
        cases_all.extend(cases)
    raw = {key: np.concatenate([group[key] for group in data]) for key in data[0]}
    output, cells = summarize(raw, cases_all, manifest["tolerance"])
    write(args.run / "report.json", {"identity": identity, **output})
    if args.export:
        export(args.run, cells, output)
    print(f"Verified {len(cases_all)} T2 originals, max reconstruction error {output['reconstruction']['max_error']:.3g}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    for name, fn in (("prepare", prepare), ("score", score), ("report", report)):
        cmd = modes.add_parser(name)
        cmd.add_argument("--run", required=True, type=Path)
        cmd.set_defaults(fn=fn)
        if name == "prepare":
            cmd.add_argument("--trajectory", required=True, type=Path)
        if name == "score":
            cmd.add_argument("--snapshot", required=True, type=Path)
        if name == "report":
            cmd.add_argument("--export", action="store_true")
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
