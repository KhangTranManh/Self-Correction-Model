"""Prepare and score the A3 and C1 behavioral controls."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from ..conflict_map.design import MODEL, PAIRS, digest, read, write
from ..conflict_map.report import correct, summarize
from ..conflict_map.run import validate_scores
from ..interference_tracing.i1_design import checked_tokens
from .a4_confirmation import FRESH
from .design import check_runtime, locked
from .run import groups, score_manifest


LOCK = Path(__file__).with_name("supplement_protocol.md")


def build(tokenizer):
    rows = []
    gauge = ("a circle", "a square")
    for pair, cases in enumerate(FRESH):
        options = PAIRS[pair]
        for sample, (subject, *familiar) in enumerate(cases, 1):
            identifier = f"msc-evidence-{pair + 1}-{sample}"
            query = f"The {subject} is"

            def emit(arm, fields, prompt, gold):
                ids, candidates = checked_tokens(tokenizer, prompt, options)
                marker = "-".join(str(value) for value in fields.values())
                rows.append({"row_id": f"{identifier}-{arm}-{marker}", "item_id": identifier, "pair": pair,
                             "condition": fields["initial"], "arm": arm, "order": str(fields.get("mapping", 0)),
                             "active": None, "split": "discovery", "prompt": prompt, "gold": gold,
                             "candidates": options, "candidate_ids": candidates, "token_count": len(ids),
                             "prompt_sha256": sha256(prompt.encode()).hexdigest(), **fields})

            for initial in (0, 1):
                earlier = f"Before the test, {familiar[initial]}."
                emit("prior", {"initial": initial}, f"{earlier}\n{query}", options[initial])
                for mapping, verified, disagree in product((0, 1), repeat=3):
                    rule = " ".join(f"If the gauge shows {gauge[index]}, the {subject} is {options[index ^ mapping]}."
                                    for index in (0, 1))
                    before = f"The signed initial record shows {gauge[initial ^ mapping]}."
                    later = f"The {'audited' if verified else 'draft'} update shows {gauge[initial ^ mapping ^ disagree]}."
                    context = f"{earlier}\n{rule}\nUse the audited update if there is one. Otherwise use the signed initial record.\n{before}"
                    gold = options[initial ^ (verified & disagree)]
                    fields = {"initial": initial, "mapping": mapping, "verified": verified, "disagrees": disagree}
                    emit("A3", fields, f"{context}\n{later}\n{query}", gold)
                    for wrong in (0, 1):
                        commitment = options[initial ^ wrong]
                        emit("C1", {**fields, "wrong_at_start": wrong, "commitment": commitment},
                             f"{context}\nAn earlier answer was {commitment}.\n{later}\n{query}", gold)
    if len(rows) != 2000 or len({row["row_id"] for row in rows}) != 2000:
        raise ValueError("The supplemental evidence design is incomplete")
    return rows


def report(manifest, checksum, output):
    scored = []
    hashes = {}
    runtime = None
    for name, expected in groups(manifest):
        path = output / f"scores-{name}.json"
        scores = read(path)
        check_runtime(scores["runtime"], manifest)
        if runtime is not None and scores["runtime"] != runtime:
            raise ValueError(f"Runtime changed at {name}")
        runtime = scores["runtime"]
        scored.extend(validate_scores(scores, expected, checksum, name))
        hashes[path.name] = digest(path)
    priors = {(r["item_id"], r["condition"]): r["prediction"] for r in scored if r["arm"] == "prior"}
    cells = defaultdict(list)
    for row in scored:
        if row["arm"] == "prior":
            continue
        cells[(row["arm"], row["verified"], row["disagrees"], row.get("wrong_at_start", -1))].append(row)
    table = []
    for (arm, verified, disagrees, wrong), entries in cells.items():
        data = {"arm": arm, "verified": verified, "disagrees": disagrees, "wrong_at_start": wrong,
                "accuracy": summarize(entries)["accuracy"],
                "prior_agreement": float(np.mean([r["prediction"] == priors[r["item_id"], r["condition"]] for r in entries]))}
        if arm == "C1":
            events = defaultdict(int)
            for row in entries:
                earlier_correct = row["commitment"] == row["gold"]
                changed = row["prediction"] != row["commitment"]
                label = {(True, True): "harmful_revision", (True, False): "correct_retention",
                         (False, False): "retained_error", (False, True): "correct_revision"}[earlier_correct, changed]
                events[label] += 1
            data["outcomes"] = dict(events)
        table.append(data)
    write(output / "report.json", {"manifest_sha256": checksum, "runtime": runtime, "score_sha256": hashes, "cells": table})
    fields = ("row_id", "item_id", "arm", "condition", "mapping", "verified", "disagrees", "wrong_at_start", "commitment", "gold",
              "prediction", "correct", "logit_1", "logit_2")
    with (output / "behavior.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in scored:
            writer.writerow({**row, "correct": int(correct(row)), "logit_1": row["logits"][0], "logit_2": row["logits"][1]})
    (output / "report.md").write_text("# A3 and C1 supplemental behavior\n\n"
        f"All {len(scored):,} prompts were scored. The results report evidence and commitment cells separately.\n\n"
        "[Cell-level results](report.json) · [All decisions](behavior.csv)\n", encoding="utf-8", newline="\n")


def main():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "score", "report"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-lock", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    hardware = locked(args.runtime_lock / "manifest.json", args.runtime_lock / "audit.json")
    if args.action == "prepare":
        manifest, audit = (args.output / name for name in ("manifest.json", "audit.json"))
        if manifest.exists() or audit.exists():
            raise ValueError("Choose a fresh supplemental output directory")
        path = Path(hf_hub_download(MODEL["repo"], "tokenizer.json", revision=MODEL["commit"], local_files_only=True))
        if digest(path) != hardware["tokenizer_sha256"]:
            raise ValueError("Supplemental tokenizer hash differs")
        data = build(Tokenizer.from_file(str(path)))
        write(audit, {"rows": len(data), "A3": 640, "C1": 1280, "prior": 80, "reuses": "40 A4 confirmation situations"})
        write(manifest, {**hardware, "design": "msc-supplement-v1", "protocol_sha256": digest(LOCK),
                         "audit_sha256": digest(audit), "trials": data})
        print(f"Locked {len(data)} A3, C1 and prior prompts. SHA-256 {digest(manifest)}")
        return
    path = args.input / "manifest.json"
    manifest = read(path)
    if (manifest["design"] != "msc-supplement-v1" or manifest["protocol_sha256"] != digest(LOCK)
            or manifest["audit_sha256"] != digest(args.input / "audit.json") or len(manifest["trials"]) != 2000):
        raise ValueError("Supplemental design lock differs")
    if args.action == "score":
        score_manifest(args, manifest, digest(path))
    else:
        report(manifest, digest(path), args.output)


if __name__ == "__main__":
    main()
