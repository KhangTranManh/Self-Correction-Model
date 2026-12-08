"""Run Phase 20 Round 1 on one GPU: behavior, selection queries, logit lens and residual patching.

Cell selection on discovery follows protocol.md and happens in this process before any held-out patch.
"""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import time

import torch

try:
    from . import mech
except ImportError:  # run as a plain script on the GPU host
    import mech


MIN_GAP = 1.0
TOP_CELLS = 3
SEED = 20


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load_model(manifest, cache_dir, offline, smoke_snapshot=None):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers

    spec = manifest["model"]
    if smoke_snapshot:
        snapshot, spec = Path(smoke_snapshot), {"smoke_snapshot": str(smoke_snapshot)}
    else:
        snapshot = Path(snapshot_download(spec["repo"], revision=spec["commit"], cache_dir=cache_dir,
                                          allow_patterns=["*.json", "pytorch_model*.bin"], local_files_only=offline))
    hashes = {}
    for file in sorted(snapshot.glob("pytorch_model*.bin")) + sorted(snapshot.glob("*.safetensors")):
        digest = sha256()
        with file.open("rb") as weight:
            for chunk in iter(lambda: weight.read(16 << 20), b""):
                digest.update(chunk)
        hashes[file.name] = digest.hexdigest()
    combined = sha256(json.dumps(hashes, sort_keys=True).encode("utf-8")).hexdigest()
    if spec.get("weights_sha256") and combined != spec["weights_sha256"]:
        raise RuntimeError(f"Weight hash {combined} differs from Phase 19 {spec['weights_sha256']}")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, dtype=torch.float16,
                                                 attn_implementation="sdpa").to("cuda").eval()
    meta = {"checkpoint": {**spec, "weight_files_sha256": hashes, "observed_weights_sha256": combined},
            "torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0), "dtype": "float16", "attention": "sdpa"}
    return model, tokenizer, meta


def score_rows(model, tokenizer, rows, device, batch_size):
    encoded = [mech.encode(tokenizer, row["prompt"], row["candidates"]) for row in rows]
    order = sorted(range(len(rows)), key=lambda index: len(encoded[index][0]))
    finals, margins = [None] * len(rows), [None] * len(rows)
    for start in range(0, len(order), batch_size):
        chunk = order[start:start + batch_size]
        final, lens = mech.lens_batch(model, [encoded[i][0] for i in chunk], [encoded[i][1] for i in chunk], device)
        for row, index in enumerate(chunk):
            finals[index] = final[row].tolist()
            margins[index] = lens[row].tolist()
    # Final logits come from the model's FP16 unembedding; allow for FP16 rounding at their magnitude.
    gaps = [abs((f[0] - f[1]) - m[-1]) / max(0.1, 4 * 2.0 ** (math.floor(math.log2(max(map(abs, f)) + 1e-9)) - 10))
            for f, m in zip(finals, margins)]
    return [{**row, "logits": final, "lens": [round(value, 4) for value in lens]}
            for row, final, lens in zip(rows, finals, margins)], max(gaps)


class Runner:
    def __init__(self, model, tokenizer, batch_size):
        self.model, self.tokenizer, self.batch_size = model, tokenizer, batch_size
        self.device = torch.device("cuda")
        self.cache = {}

    def states(self, prompt, candidates):
        key = (prompt, tuple(candidates))
        if key not in self.cache:
            if len(self.cache) >= 8:
                self.cache.clear()
            ids, cand = mech.encode(self.tokenizer, prompt, candidates)
            states, margin = mech.all_states(self.model, ids, self.device, cand)
            self.cache[key] = (ids, cand, states, margin)
        return self.cache[key]

    def patch(self, target, cells, sources):
        ids, cand, _, _ = target
        if not cells:
            return []
        return mech.patched_margins(self.model, ids, cells, sources, cand, self.device, self.batch_size).tolist()


def discovery(runner, pair, states_count):
    clean = runner.states(pair["clean"]["prompt"], pair["candidates"])
    corrupted = runner.states(pair["corrupted"]["prompt"], pair["candidates"])
    record = {"pair_id": pair["pair_id"], "d_clean": clean[3], "d_corrupted": corrupted[3]}
    if pair["contrast"] == "S":
        positions = list(range(pair["grid_start"], len(corrupted[0])))
        cells = [(state, position) for state in range(states_count) for position in positions]
        sources = torch.stack([clean[2][state, position] for state, position in cells])
        values = runner.patch(corrupted, cells, sources)
        record["grid_positions"] = positions
        record["grid"] = [[round(values[s * len(positions) + p], 4) for p in range(len(positions))]
                          for s in range(states_count)]
        index = {position: column for column, position in enumerate(positions)}
        record["named"] = {name: [record["grid"][s][index[position]] for s in range(states_count)]
                           for name, position in pair["corrupted"]["names"].items()}
    else:
        names = list(pair["corrupted"]["names"])
        cells = [(state, pair["corrupted"]["names"][name]) for state in range(states_count) for name in names]
        sources = torch.stack([clean[2][state, pair["clean"]["names"][name]]
                               for state in range(states_count) for name in names])
        values = runner.patch(corrupted, cells, sources)
        record["named"] = {name: [round(values[s * len(names) + k], 4) for s in range(states_count)]
                           for k, name in enumerate(names)}
    return record


def recovery(records, state, name):
    kept = [r for r in records if r["d_clean"] - r["d_corrupted"] >= MIN_GAP]
    denominator = sum(r["d_clean"] - r["d_corrupted"] for r in kept)
    if not kept or denominator <= 0:
        return None
    return sum(r["named"][name][state] - r["d_corrupted"] for r in kept) / denominator


def select_cells(records, names, states_count):
    candidates = []
    for name_rank, name in enumerate(names):
        if name == "final":
            continue
        for state in range(1, states_count):
            value = recovery(records, state, name)
            if value is not None:
                candidates.append((-value, state, name_rank, name))
    candidates.sort()
    return [{"state": state, "name": name, "discovery_recovery": -negative}
            for negative, state, _, name in candidates[:TOP_CELLS]]


def heldout(runner, pair, own_cells, cross_cells, states_count, generator):
    clean = runner.states(pair["clean"]["prompt"], pair["candidates"])
    corrupted = runner.states(pair["corrupted"]["prompt"], pair["candidates"])
    sham = runner.states(pair["sham"]["prompt"], pair["candidates"])
    flip = runner.states(pair["flip"]["prompt"], pair["candidates"])
    names = {side: pair[side]["names"] for side in ("clean", "corrupted", "sham", "flip")}
    record = {"pair_id": pair["pair_id"], "d_clean": clean[3], "d_corrupted": corrupted[3], "cells": {}}
    plan = []  # (label, target, cell, source vector)
    for kind, cells in (("own", own_cells), ("cross", cross_cells)):
        for cell in cells:
            state, name = cell["state"], cell["name"]
            label = f"{kind}|{state}|{name}"
            target_pos = names["corrupted"][name]
            source = clean[2][state, names["clean"][name]]
            noise = torch.randn(source.shape, generator=generator).to(source.device, torch.float32)
            noise = (noise / noise.norm() * source.float().norm()).to(source.dtype)
            plan += [(label, "patch", corrupted, (state, target_pos), source),
                     (label, "sham", corrupted, (state, target_pos), sham[2][state, names["sham"][name]]),
                     (label, "noise", corrupted, (state, target_pos), noise),
                     (label, "flip", corrupted, (state, target_pos), flip[2][state, names["flip"][name]]),
                     (label, "reverse", clean, (state, names["clean"][name]), corrupted[2][state, target_pos])]
    for state in range(states_count):
        plan.append((f"final|{state}|final", "patch", corrupted, (state, names["corrupted"]["final"]),
                     clean[2][state, names["clean"]["final"]]))
    for target in (corrupted, clean):
        chunk = [entry for entry in plan if entry[2] is target]
        values = runner.patch(target, [entry[3] for entry in chunk], torch.stack([entry[4] for entry in chunk]))
        for entry, value in zip(chunk, values):
            record["cells"].setdefault(entry[0], {})[entry[1]] = round(value, 4)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lens-batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0, help="Smoke test: limit pairs per contrast and split")
    parser.add_argument("--smoke-snapshot", type=Path, help="Smoke test: load this local model instead of the pinned one")
    args = parser.parse_args()
    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    if sha256(args.protocol.read_bytes()).hexdigest() != manifest["sources"]["protocol"]:
        raise RuntimeError("protocol.md changed after the manifest was frozen")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    log("Loading model")
    model, tokenizer, meta = load_model(manifest, args.cache_dir, args.offline, args.smoke_snapshot)
    meta.update({"manifest_sha256": sha256(manifest_bytes).hexdigest(), "protocol_sha256": manifest["sources"]["protocol"],
                 "min_gap": MIN_GAP, "top_cells": TOP_CELLS, "seed": SEED, "limit": args.limit})
    states_count = mech.state_count(model)
    runner = Runner(model, tokenizer, args.batch_size)

    behavior_path = args.output_dir / "behavior.json"
    if not behavior_path.exists():
        log(f"Lens and behavior on {len(manifest['lens'])} prompts")
        lens, lens_gap = score_rows(model, tokenizer, manifest["lens"], runner.device, args.lens_batch_size)
        log(f"Selection queries on {len(manifest['selection'])} prompts")
        selection, selection_gap = score_rows(model, tokenizer, manifest["selection"], runner.device, args.lens_batch_size)
        if max(lens_gap, selection_gap) > 1:
            raise RuntimeError(f"Lens at the last state differs from the model logits beyond FP16 rounding "
                               f"({max(lens_gap, selection_gap):.2f} of the allowed gap)")
        behavior_path.write_text(json.dumps({"meta": meta, "lens_check_max_gap": max(lens_gap, selection_gap),
                                             "lens": lens, "selection": selection}), encoding="utf-8")

    pairs = manifest["pairs"]
    if args.limit:
        kept = {}
        pairs = [p for p in pairs if kept.setdefault((p["contrast"], p["split"]), []).append(p) or
                 len(kept[p["contrast"], p["split"]]) <= args.limit]
    discovery_path = args.output_dir / "discovery.json"
    if discovery_path.exists():
        found = json.loads(discovery_path.read_text(encoding="utf-8"))
    else:
        partial_path = args.output_dir / "discovery-partial.json"
        found = {"meta": meta, "records": {"S": [], "P": []}}
        if partial_path.exists():
            found = json.loads(partial_path.read_text(encoding="utf-8"))
            if found["meta"]["manifest_sha256"] != meta["manifest_sha256"]:
                raise RuntimeError("Partial discovery belongs to another manifest")
        done = {record["pair_id"] for records in found["records"].values() for record in records}
        chosen = [p for p in pairs if p["split"] == "discovery"]
        started = time.time()
        for index, pair in enumerate(chosen, 1):
            if pair["pair_id"] in done:
                continue
            found["records"][pair["contrast"]].append(discovery(runner, pair, states_count))
            if index % 8 == 0 or index == len(chosen):
                partial_path.write_text(json.dumps(found), encoding="utf-8")
                log(f"discovery {index}/{len(chosen)} ({time.time() - started:.0f}s)")
        # Records are re-sorted into manifest order so a resumed run selects exactly as an uninterrupted one.
        order = {pair["pair_id"]: index for index, pair in enumerate(chosen)}
        for records in found["records"].values():
            records.sort(key=lambda record: order[record["pair_id"]])
        found["selected"] = {
            "S": select_cells(found["records"]["S"], manifest["s_names"], states_count),
            "P": select_cells(found["records"]["P"], manifest["p_names"], states_count),
        }
        discovery_path.write_text(json.dumps(found), encoding="utf-8")
    selected = found["selected"]
    log(f"Selected cells: {json.dumps(selected)}")

    s_to_p = manifest["s_to_p"]
    p_to_s = {value: key for key, value in s_to_p.items()}
    cross = {
        "S": [{"state": c["state"], "name": p_to_s[c["name"]]} for c in selected["P"] if c["name"] in p_to_s],
        "P": [{"state": c["state"], "name": s_to_p[c["name"]]} for c in selected["S"] if c["name"] in s_to_p],
    }
    generator = torch.Generator().manual_seed(SEED)
    results = {"meta": meta, "selected": selected, "cross": cross, "records": {"S": [], "P": []}}
    chosen = [p for p in pairs if p["split"] == "heldout"]
    started = time.time()
    for index, pair in enumerate(chosen, 1):
        contrast = pair["contrast"]
        results["records"][contrast].append(heldout(runner, pair, selected[contrast], cross[contrast], states_count, generator))
        if index % 16 == 0 or index == len(chosen):
            log(f"held-out {index}/{len(chosen)} ({time.time() - started:.0f}s)")
    (args.output_dir / "heldout.json").write_text(json.dumps(results), encoding="utf-8")
    log("Done")


if __name__ == "__main__":
    main()
