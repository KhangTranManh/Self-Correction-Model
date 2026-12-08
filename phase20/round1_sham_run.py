"""Part 2 of the leak-free control addendum: patch held-out targets with clean, cross-item, mean and noise sources."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import torch

try:
    from . import mech
    from .round1_run import SEED, load_model, log
except ImportError:
    import mech
    from round1_run import SEED, load_model, log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round1-manifest", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--smoke-snapshot", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    controls_bytes = args.controls.read_bytes()
    controls = json.loads(controls_bytes)
    if sha256(args.protocol.read_bytes()).hexdigest() != controls["sources"]["addendum_protocol"]:
        raise RuntimeError("Addendum protocol changed after the control manifest was frozen")
    round1 = json.loads(args.round1_manifest.read_text(encoding="utf-8"))
    if sha256(args.round1_manifest.read_bytes()).hexdigest() != controls["sources"]["round1_manifest"]:
        raise RuntimeError("Round 1 manifest does not match the control manifest")
    model, tokenizer, meta = load_model(round1, args.cache_dir, False, args.smoke_snapshot)
    meta.update({"controls_sha256": sha256(controls_bytes).hexdigest(), "seed": SEED})
    device = torch.device("cuda")
    targets = controls["targets"]
    patch_ids = {t["pair_id"] for t in targets}
    if args.limit:
        keep = {c: [t for t in targets if t["contrast"] == c][:args.limit] for c in ("S", "P")}
        needed = {t["pair_id"] for group in keep.values() for t in group}
        needed |= {t["cross_donor"] for group in keep.values() for t in group}
        patch_ids = {t["pair_id"] for group in keep.values() for t in group}
        targets = [t for t in targets if t["pair_id"] in needed]
        for t in targets:
            t["mean_donors"] = [d for d in t["mean_donors"] if d in needed] or [t["cross_donor"]]
    cells = {c: [(cell["state"], cell["name"]) for cell in found] for c, found in controls["selected"].items()}

    # Pass 1: corrupted and clean states at the selected cells for every target.
    log(f"Pass 1: states for {len(targets)} held-out targets")
    store = {}
    for index, target in enumerate(targets, 1):
        cand = target["candidates"]
        c_ids, c_cand = mech.encode(tokenizer, target["corrupted"]["prompt"], cand)
        k_ids, _ = mech.encode(tokenizer, target["clean"]["prompt"], cand)
        corrupted, d_corrupted = mech.all_states(model, c_ids, device, c_cand)
        clean, d_clean = mech.all_states(model, k_ids, device, c_cand)
        store[target["pair_id"]] = {
            "d_clean": d_clean, "d_corrupted": d_corrupted, "ids": c_ids, "cand": c_cand,
            "corrupted": {cell: corrupted[cell[0], target["corrupted"]["names"][cell[1]]].float().cpu() for cell in cells[target["contrast"]]},
            "clean": {cell: clean[cell[0], target["clean"]["names"][cell[1]]].float().cpu() for cell in cells[target["contrast"]]},
        }
        if index % 64 == 0:
            log(f"pass 1 {index}/{len(targets)}")

    # Pass 2: patch each control into the corrupted run.
    generator = torch.Generator().manual_seed(SEED)
    records = []
    started = time.time()
    patched = [t for t in targets if t["pair_id"] in patch_ids]
    for index, target in enumerate(patched, 1):
        own = store[target["pair_id"]]
        plan = []
        for cell in cells[target["contrast"]]:
            clean = own["clean"][cell]
            noise = torch.randn(clean.shape, generator=generator)
            mean = torch.stack([store[d]["corrupted"][cell] for d in target["mean_donors"]]).mean(0)
            sources = {"patch": clean, "cross": store[target["cross_donor"]]["corrupted"][cell],
                       "mean": mean, "noise": noise / noise.norm() * clean.norm()}
            for kind, vector in sources.items():
                plan.append((f"{cell[0]}|{cell[1]}", kind, (cell[0], target["corrupted"]["names"][cell[1]]), vector))
        values = mech.patched_margins(model, own["ids"], [p[2] for p in plan],
                                      torch.stack([p[3] for p in plan]).to(torch.float16), own["cand"], device, len(plan)).tolist()
        cellmap = {}
        for (label, kind, _, _), value in zip(plan, values):
            cellmap.setdefault(label, {})[kind] = round(value, 4)
        records.append({"pair_id": target["pair_id"], "contrast": target["contrast"], "cluster": target["cluster"],
                        "d_clean": own["d_clean"], "d_corrupted": own["d_corrupted"], "cells": cellmap})
        if index % 64 == 0 or index == len(patched):
            log(f"pass 2 {index}/{len(patched)} ({time.time() - started:.0f}s)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"meta": meta, "records": records}), encoding="utf-8")
    log("Done")


if __name__ == "__main__":
    main()
