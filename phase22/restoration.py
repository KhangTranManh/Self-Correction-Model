"""22B downstream B20 clamps and exploratory 22E removal and restoration."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

from phase20.conflict_map.design import digest, read, write
from phase20.conflict_map.run import check_weights
from phase21.calibration import append_attempt, write_lines
from phase21.design import TOKENIZER_HASH
from .s19_signal import split, verify_group
from .trajectory import CONDITIONS, HEAD, load_lines, score_paths


def prepare(root):
    source = root.parent / "r22-3-cd"
    if digest(source / "manifest.json") != "a2b40c6aff1fc8b4d59573dcce77d9c96f6357a05e8109f7cda28d64bf1e3f3a":
        raise ValueError("Unexpected discovery grid")
    plan = read(source / "manifest.json")
    for _, path, cases in score_paths(source, plan):
        verify_group(path, read(source / "report.json")["identity"])
        for case, row in zip(cases, load_lines(path), strict=True):
            if case["id"] != row["id"]:
                raise ValueError("Discovery join failed")
            case["reference"] = {s: {a: row["sides"][s]["arms"][a]["final"] for a in ("sham", "full", "remainder")}
                                 for s in CONDITIONS}
    plan.update(collector_sha256=digest(Path(__file__)), targets={"23": 24, "32": 31},
                discovery_sha256=digest(source / "manifest.json"))
    path = root / "manifest.json"
    if path.exists() and read(path) != plan:
        raise ValueError("Frozen run differs")
    write(path, plan)
    print(digest(path))


def collect(model, case, counterpart):
    import torch
    from phase20.multi_signal_conflict.window_trace import observe, output_direction
    from phase21.component_patch import ComponentSite, block_input_site, component_hook

    cells = case["cells"]
    ref = cells["conflict"]
    q = ref["anchors"]["query_end"]
    g = ref["gold_index"]
    ids = [ref["candidate_ids"][g], ref["candidate_ids"][1 - g]]
    vectors = output_direction(model, ids)
    axis = vectors[0] - vectors[1]
    axis /= axis.norm()

    def forward(cell, residual=None, head=None, edits=(), attention=None):
        if len(cell["tokens"]) != q + 1:
            raise ValueError("Unaligned query")
        with ExitStack() as stack:
            if head is not None:
                stack.enter_context(component_hook(model, ComponentSite(18, (q,), HEAD), lambda _: head))
            if residual is not None:
                stack.enter_context(block_input_site(model, 20, q, lambda _: residual[None, None]))
            for block, value in edits:
                stack.enter_context(component_hook(model, ComponentSite(block, (q,)), lambda _, v=value: v[None, None]))
            if attention is not None:
                def replace(_module, _inputs, output):
                    patched = output.clone()
                    patched[0, q] = attention
                    return patched
                hook = model.gpt_neox.layers[19].attention.dense.register_forward_hook(replace)
                stack.callback(hook.remove)
            states, logits, captures = observe(model, cell["tokens"], (18, 20, 23, 24, 31, 32))
        writes = {b: record["mlp"][q].clone() for b, record in captures.items()}
        for block, value in dict(edits).items():
            if not torch.equal(writes[block], value.to(writes[block].dtype)):
                raise ValueError("MLP replacement failed")
        attn = captures[20]["attention"][q].clone()
        if attention is not None and not torch.equal(attn, attention):
            raise ValueError("Attention replacement failed")
        return dict(final=logits[ids].tolist(), writes=writes, attention=attn, s19=states[19, q].clone(),
                    head=captures[18]["context"][q].reshape(32, -1)[HEAD].clone()[None, None])

    native = {s: forward(cells[s]) for s in CONDITIONS}
    sides = {}
    for side, donor in (CONDITIONS, CONDITIONS[::-1]):
        cell = cells[side]
        base = native[side]
        upstream = forward(cell, head=native[donor]["head"])
        full = upstream["s19"]
        _, rest = split(base["s19"], full, axis)
        remainder = (base["s19"].float() + rest).to(full.dtype)
        reverse = counterpart["cells"][side]
        if reverse["gold_index"] == g or reverse["candidate_ids"] != ref["candidate_ids"]:
            raise ValueError("Native control must reverse the mapping")
        opposite = forward(reverse)
        results = {}
        for arm, state in (("sham", base["s19"]), ("full", full), ("remainder", remainder)):
            current = forward(cell, state)
            results[arm] = current["final"]
            if arm == "full" and current["final"] != upstream["final"]:
                raise ValueError("Full swap failed")
            if arm == "sham" and current["final"] != base["final"]:
                raise ValueError("Native sham failed")
            if arm == "full":
                mlp = [(20, base["writes"][20])]
                results["B20_attention"] = forward(cell, state, attention=base["attention"])["final"]
                results["B20_mlp"] = forward(cell, state, edits=mlp)["final"]
                results["B20_both"] = forward(cell, state, edits=mlp, attention=base["attention"])["final"]
            control = opposite if arm == "sham" else base
            for block, adjacent in ((23, 24), (32, 31)):
                if (arm, block) in (("full", 23), ("remainder", 32)):
                    continue
                key = f"{arm}_B{block}"
                source = current["writes"][block]
                replacement = control["writes"][block]
                edit = [(block, replacement)]
                results[key] = forward(cell, state, edits=edit)["final"]
                restored = forward(cell, state, edits=edit + [(block, source)])["final"]
                if restored != current["final"]:
                    raise ValueError("Restoration failed")
                results[key + "_restore"] = restored
                norm = (replacement.float() - source.float()).norm()
                for name, site in (("adjacent", adjacent), ("noise0", block), ("noise1", block), ("noise2", block)):
                    original = current["writes"][site].float()
                    if name == "adjacent":
                        delta = control["writes"][site].float() - original
                    else:
                        seed = int(sha256(f"{case['id']}/{side}/{key}/{name}".encode()).hexdigest()[:8], 16)
                        delta = torch.randn(original.numel(), generator=torch.Generator().manual_seed(seed)).to(original.device)
                    value = original + delta * norm / delta.norm().clamp_min(1e-12)
                    results[key + "_" + name] = forward(cell, state, edits=[(site, value)])["final"]
        sides[side] = results
    return dict(id=case["id"], sides=sides)


def score(root, plan, snapshot):
    import torch
    import transformers
    from torch.nn.attention import SDPBackend, sdpa_kernel

    weights = check_weights(snapshot, TOKENIZER_HASH)
    if weights != plan["weights"] or transformers.__version__ != "4.57.1":
        raise ValueError("Unexpected checkpoint or runtime")
    runtime = dict(manifest_sha256=digest(root / "manifest.json"), weights=weights,
                   torch=str(torch.__version__), transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0))
    model = transformers.AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, weights_only=True, use_safetensors=False, dtype=torch.float16,
        attn_implementation="sdpa", device_map={"": 0}).eval().requires_grad_(False)
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for pair, path, cases in score_paths(root, plan):
            path.parent.mkdir(exist_ok=True)
            if path.with_suffix(".json").exists():
                verify_group(path, runtime)
                continue
            rows = []
            for i, case in enumerate(cases):
                other = cases[i ^ 2]
                if other["item_id"] != case["item_id"] or other["validity"] != case["validity"]:
                    raise ValueError("Unmatched native control")
                rows.append(collect(model, case, other))
            write_lines(path, rows)
            write(path.with_suffix(".json"), dict(identity=runtime, sha256=digest(path)))
            append_attempt(root, dict(pair=pair, rows=len(rows)))
            print("Verified", pair + 1, "/ 8", flush=True)


def report(root, plan):
    import numpy as np
    runtime = read(root / "scores/pair-01.json")["identity"]
    if runtime["manifest_sha256"] != digest(root / "manifest.json"):
        raise ValueError("Run identity mismatch")
    results = {s: [] for s in CONDITIONS}
    drift = []
    for _, path, cases in score_paths(root, plan):
        verify_group(path, runtime)
        for case, row in zip(cases, load_lines(path), strict=True):
            if row["id"] != case["id"]:
                raise ValueError("Unexpected case")
            for side in CONDITIONS:
                scores = row["sides"][side]
                results[side].append(scores)
                for arm, ref in case["reference"][side].items():
                    drift.append(float(np.abs(np.subtract(scores[arm], ref)).max()))
    if len(drift) != 576 or not np.isfinite(drift).all():
        raise ValueError("Incomplete replay")
    means = {s: {k: sum(row[k][0] - row[k][1] for row in rows) / len(rows) for k in rows[0]}
             for s, rows in results.items()}
    write(root / "report.json", dict(identity=runtime, variants=96, max_drift=max(drift), mean_margin=means))
    print("Verified 96 variants, maximum discovery drift", max(drift))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "score", "report"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.run)
    else:
        plan = read(args.run / "manifest.json")
        if plan["collector_sha256"] != digest(Path(__file__)):
            raise ValueError("Collector changed")
        if args.mode == "score":
            score(args.run, plan, args.snapshot)
        else:
            report(args.run, plan)
