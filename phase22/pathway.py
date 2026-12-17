"""Frozen 22I and 22F interventions. All replacements are at the last query token."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

import numpy as np

from phase20.conflict_map.design import digest, read, write
from phase20.conflict_map.run import check_weights
from phase21.calibration import append_attempt, write_lines
from phase21.design import TOKENIZER_HASH
from .s19_signal import verify_group
from .trajectory import CONDITIONS, HEAD, load_lines, score_paths


SITES = (20, 23, 31)
STATES = (18, 20, 23, 31, 32)


def collect(model, case, confirm):
    import torch
    from phase20.multi_signal_conflict.token_lens import read_layer_states
    from phase21.component_patch import ComponentSite, component_hook

    cells = case["cells"]
    gold = cells["conflict"]["gold_index"]
    ids = cells["conflict"]["candidate_ids"]
    ids = [ids[gold], ids[1 - gold]]
    blocks = (31,) if confirm else SITES
    width = model.config.hidden_size // 32
    projection = model.gpt_neox.layers[17].attention.dense.weight[:, HEAD * width:(HEAD + 1) * width].float()

    def forward(side, head=None, edits=None):
        tokens = cells[side]["tokens"]
        q = len(tokens) - 1
        saved = {}

        def capture(name, replacement):
            def operate(value):
                selected = value if replacement is None else replacement.to(value.dtype)
                saved[name] = selected.clone()
                return selected if replacement is not None else None
            return operate

        with ExitStack() as hooks:
            hooks.enter_context(component_hook(model, ComponentSite(18, (q,), HEAD), capture("head", head)))
            for block in blocks:
                hooks.enter_context(component_hook(model, ComponentSite(block, (q,)), capture(block, (edits or {}).get(block))))
            states, output = read_layer_states(model, tokens)
        lens = model.embed_out(model.gpt_neox.final_layer_norm(states[list(STATES), q])).float()[:, ids]
        if (lens[-1] - output[ids]).abs().max() > .1:
            raise ValueError("Lens endpoint mismatch")
        lens[-1] = output[ids]
        scores = dict(logits=lens.tolist(), mass=output.softmax(0)[ids].sum().item())
        return scores, saved

    native = {side: forward(side) for side in cells}
    results = {}
    for side in cells:
        donor = "conflict" if side == "agreement" else "agreement"
        base, clean = native[side]
        head = native[donor][1]["head"]
        swapped, changed = forward(side, head)
        arms = {"native": base, "swap": swapped}
        head_delta = head.float() - clean["head"].float()
        swapped["norm"] = (projection @ head_delta.flatten()).norm().item()

        def noise(name, source, delta, matrix=None):
            seed = int(sha256(f"{case['id']}/{side}/{name}".encode()).hexdigest()[:8], 16)
            random = torch.randn(source.shape, generator=torch.Generator().manual_seed(seed)).to(source.device)

            def size(vector):
                return vector.norm() if matrix is None else (matrix @ vector.flatten()).norm()

            value = (source.float() + random * size(delta) / size(random)).to(source.dtype)
            return value, seed, size(value.float() - source.float()).item()

        if side in CONDITIONS:
            sham, _ = forward(side, clean["head"])
            if sham != base:
                raise ValueError("Head self-sham mismatch")
            arms["sham"] = sham
            if confirm:
                value, seed, norm = noise("head_noise", clean["head"], head_delta, projection)
                arms["head_noise"] = dict(forward(side, value)[0], seed=seed, norm=norm)
        for block in blocks:
            key = f"B{block}"
            delta = changed[block].float() - clean[block].float()
            clamp, _ = forward(side, head, {block: clean[block]})
            arms[key] = dict(clamp, norm=delta.norm().item())
            if side not in CONDITIONS:
                continue
            self_clamp = forward(side, edits={block: clean[block]})[0]
            if self_clamp != base:
                raise ValueError("MLP self-sham mismatch")
            arms[key + "_self"] = self_clamp
            if not confirm:
                arms[key + "_transfer"] = dict(forward(side, edits={block: changed[block]})[0], norm=delta.norm().item())
            for rep in range(3 if not confirm else 1):
                name = f"{key}_noise{rep}"
                value, seed, norm = noise(name, changed[block], delta)
                arms[name] = dict(forward(side, head, {block: value})[0], seed=seed, norm=norm)
        if not confirm:
            for first in (20, 23):
                edits = {first: clean[first], 31: clean[31]}
                arms[f"B{first}_B31"] = forward(side, head, edits)[0]
        results[side] = dict(donor=donor, arms=arms)
    return dict(id=case["id"], item_id=case["item_id"], pair=case["pair"], gold_index=gold, sides=results)


def score(root, plan, snapshot):
    import torch
    import transformers
    from torch.nn.attention import SDPBackend, sdpa_kernel

    weights = check_weights(snapshot, TOKENIZER_HASH)
    if weights != plan["weights"] or transformers.__version__ != "4.57.1":
        raise ValueError("Unexpected checkpoint or runtime")
    runtime = dict(manifest_sha256=digest(root / "manifest.json"), weights=weights, torch=str(torch.__version__),
                   transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0), dtype="float16", attention="sdpa-math")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, weights_only=True, use_safetensors=False, dtype=torch.float16,
        attn_implementation="sdpa", device_map={"": 0}).eval().requires_grad_(False)
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for pair, path, cases in score_paths(root, plan):
            if path.with_suffix(".json").exists():
                verify_group(path, runtime)
                continue
            path.parent.mkdir(exist_ok=True)
            rows = [collect(model, case, plan["confirmation"]) for case in cases]
            write_lines(path, rows)
            write(path.with_suffix(".json"), dict(identity=runtime, sha256=digest(path)))
            append_attempt(root, dict(pair=pair, rows=len(rows), status="scored"))
            print("Verified", pair + 1, "/ 8", flush=True)


def verified_rows(root, plan):
    runtime = read(root / "scores/pair-01.json")["identity"]
    if runtime["manifest_sha256"] != digest(root / "manifest.json") or runtime["weights"] != plan["weights"]:
        raise ValueError("Manifest mismatch")
    rows, drift = [], []
    for _, path, group in score_paths(root, plan):
        verify_group(path, runtime)
        for case, row in zip(group, load_lines(path), strict=True):
            if row["id"] != case["id"] or row["sides"].keys() != case["cells"].keys():
                raise ValueError("Unmatched variant")
            for side, result in row["sides"].items():
                arms = result["arms"]
                if not np.isfinite([v["logits"] for v in arms.values()]).all():
                    raise ValueError("Invalid scores")
                if not plan["confirmation"]:
                    for key, arm in (("full", "swap"), ("sham", "native")):
                        drift.append(float(np.abs(np.subtract(arms[arm]["logits"][-1], case["reference"][side][key])).max()))
            rows.append(row)
    return rows, dict(identity=runtime, variants=len(rows), max_drift=max(drift, default=None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("score", "report"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args()
    plan = read(args.run / "manifest.json")
    if plan["collector_sha256"] != digest(Path(__file__)):
        raise ValueError("Collector changed")
    if args.mode == "score":
        score(args.run, plan, args.snapshot)
    else:
        _, report = verified_rows(args.run, plan)
        write(args.run / "report.json", report)
        print("Verified", report["variants"], "variants")
