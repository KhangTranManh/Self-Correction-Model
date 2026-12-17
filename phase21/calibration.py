"""Score the audited R21-0 calibration manifest and summarize its controls."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from phase20.conflict_map.design import MODEL, digest, read, write
from phase20.conflict_map.run import check_weights, checked_logits

from .design import EXPECTED, TOKENIZER_HASH


def rate(results):
    return {"n": len(results), "accuracy": float(np.mean(results))}


def summarize(rows):
    item_margins = defaultdict(list)
    dose_margins = defaultdict(list)
    for row in rows:
        if row["arm"] == "single_a":
            index = row["candidates"].index(row["gold"])
            margin = row["logits"][index] - row["logits"][1 - index]
            if row["dose"] == 1:
                item_margins[row["item_id"]].append(margin)
            dose_margins[row["item_id"], row["dose"]].append(margin)
    low_dose = {item: float(np.mean(values)) for item, values in item_margins.items()}
    if len(low_dose) != 24 or any((item, 2) not in dose_margins for item in low_dose):
        raise ValueError("Incomplete single-source calibration")
    cutpoints = np.quantile(list(low_dose.values()), [1 / 3, 2 / 3]).tolist()
    tiers = {item: ("weak", "middle", "strong")[int(np.searchsorted(cutpoints, margin))]
             for item, margin in low_dose.items()}
    evaluated, strata, competence, status_pairs, priors = (
        defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(dict), []
    )
    for row in rows:
        if row["gold"] is None:
            priors.append({"row_id": row["row_id"], "item_id": row["item_id"], "pair": row["pair"],
                           "candidate_0_margin": row["logits"][0] - row["logits"][1]})
            continue
        correct = row["chosen"] == row["gold"]
        evaluated[row["arm"]].append(correct)
        if row["arm"] in ("single_a", "oracle_a"):
            key = (row["arm"], tiers[row["item_id"]], row["order"], row["dose"])
            strata[key].append(correct)
            if row["arm"] == "oracle_a" or row["dose"] == 1:
                competence[key[:3]].append(correct)
        if row["arm"] == "status":
            key = (row["item_id"], row["order"], row["observation"], row["a_mapping"], row["wording"], row["dose"])
            if row["active"] not in ("A", "B") or row["active"] in status_pairs[key]:
                raise ValueError(f"Invalid status-pair entry at {row['row_id']}")
            status_pairs[key][row["active"]] = correct
    if len(status_pairs) != 768 or any(pair.keys() != {"A", "B"} for pair in status_pairs.values()):
        raise ValueError("Status report requires both assignments")
    both = rate([all(pair.values()) for pair in status_pairs.values()])
    results = {arm: rate(values) for arm, values in evaluated.items()}
    by_cell = [{"arm": arm, "tier": tier, "order": order, "dose": dose, **rate(values)}
               for (arm, tier, order, dose), values in sorted(strata.items())]
    gate_cells = [{"arm": arm, "tier": tier, "order": order, **rate(values)}
                  for (arm, tier, order), values in sorted(competence.items())]
    slopes = {item: float(np.mean(dose_margins[item, 2])) - baseline for item, baseline in low_dose.items()}
    return {
        "rows": len(rows), "originals": len(low_dose), "accuracy": results, "both_status_assignments": both,
        "matched_single_rule_by_tier_order_dose": by_cell,
        "competence_by_tier_order": gate_cells,
        "proposed_strength_cutpoints": cutpoints,
        "single_source_margin_and_slope": [{"item_id": item, "low_dose_margin": baseline,
                                             "slope": slopes[item], "tier": tiers[item]}
                                            for item, baseline in sorted(low_dose.items())],
        "single_source_slope_sd": float(np.std(list(slopes.values()), ddof=1)),
        "no_rule": priors,
        "proposed_competence_checks": {
            "complete_tier_order_coverage": len(gate_cells) == 12,
            "matched_single_rule": all(row["accuracy"] >= .8 for row in gate_cells if row["arm"] == "single_a"),
            "oracle": all(row["accuracy"] >= .9 for row in gate_cells if row["arm"] == "oracle_a"),
            "status": results["status"]["accuracy"] >= .8,
            "both_assignments": both["accuracy"] >= .7,
        },
        "power_review": "open",
    }


def write_lines(path, rows):
    temporary = path.with_suffix(".pending")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    temporary.replace(path)


def write_report(root, rows, identity):
    summary = {**summarize(rows), "identity": identity}
    calibration = root / "calibration.json"
    write(calibration, summary)
    report = root / "report.json"
    write(report, {"calibration_sha256": digest(calibration), "accuracy": summary["accuracy"],
                   "both_status_assignments": summary["both_status_assignments"],
                   "proposed_competence_checks": summary["proposed_competence_checks"], "power_review": "open"})
    columns = ("row_id", "item_id", "pair", "variant_id", "split", "arm", "relation", "active", "dose", "order",
               "wording", "observation", "gold", "candidates", "logits", "chosen", "valid", "response_mode")
    temporary = root / "behavior.pending"
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows([row[column] for column in columns] for row in rows)
    behavior = root / "behavior.csv"
    temporary.replace(behavior)
    markdown = root / "report.md"
    message = ["# R21-0 — Calibration results", "", "All prompts used fixed-candidate scoring.", "",
               "| Measure | Accuracy | Count |", "| --- | ---: | ---: |"]
    for key, value in (*summary["accuracy"].items(), ("both_status_assignments", summary["both_status_assignments"])):
        message.append(f"| {key} | {value['accuracy']:.2%} | {value['n']} |")
    message += ["", "The proposed strength cutpoints and original-level margins are in the calibration file. "
                "The power review and R21-1 lock remain open.", "",
                "[Calibration values](calibration.json) · [Per-prompt scores](behavior.csv)"]
    temporary = markdown.with_suffix(".pending")
    temporary.write_text("\n".join(message) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(markdown)
    return calibration, report, behavior, markdown


def score(args):
    import torch
    import transformers

    root = args.prepared
    source = root / "manifest.json"
    metadata, audit, archive = (read(path) for path in
                                (source, root / "design-audit.json", root / "archive-audit.json"))
    if (metadata["phase"] != "R21-0" or metadata["status"] != "prepared_unscored"
            or metadata["model"] != MODEL or metadata["tokenizer_sha256"] != TOKENIZER_HASH
            or audit["manifest_sha256"] != digest(source) or audit["by_arm"] != EXPECTED["calibration"]
            or archive["exact_subject_overlap"] or archive["tokenizer_sha256"] != TOKENIZER_HASH
            or archive["new_originals_by_split"] != {"calibration": 24, "discovery": 40}):
        raise ValueError("Use the audited R21-0 calibration directory")
    if args.batch_size < 1 or not torch.cuda.is_available():
        raise ValueError("Use positive batch size and a CUDA device for FP16 calibration")
    weights = check_weights(args.snapshot, TOKENIZER_HASH)
    if transformers.__version__ != "4.57.1":
        raise ValueError("Calibration uses Transformers 4.57.1")
    tokenizer = Tokenizer.from_file(str(args.snapshot / "tokenizer.json"))
    runtime = {"model": MODEL, "weights": weights, "gpu": torch.cuda.get_device_name(0), "dtype": "float16",
               "attention": "sdpa-math", "torch": str(torch.__version__), "transformers": transformers.__version__}
    identity = {"manifest_sha256": digest(source), "archive_audit_sha256": digest(root / "archive-audit.json"),
                "scorer_sha256": digest(Path(__file__)), "batch_size_requested": args.batch_size, "runtime": runtime}
    buckets = root / "scores"
    buckets.mkdir(exist_ok=True)
    model = None
    pooled = []
    for pair in range(8):
        rows = [row for row in metadata["trials"] if row["pair"] == pair]
        target = buckets / f"pair-{pair + 1:02}.jsonl"
        index = target.with_suffix(".json")
        if index.exists():
            previous = read(index)
            if previous["identity"] != identity or previous["sha256"] != digest(target):
                raise ValueError(f"Saved score chunk differs at pair {pair + 1}")
            saved = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
        else:
            try:
                if model is None:
                    model = transformers.AutoModelForCausalLM.from_pretrained(
                        args.snapshot, local_files_only=True, weights_only=True, use_safetensors=False,
                        dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0}).eval()
                    model.requires_grad_(False)
                logits, parity = checked_logits(model, model.device, [{**row, "family": row["split"]} for row in rows],
                                                tokenizer, args.batch_size)
                saved = [{**row, "logits": result["logits"], "chosen": result["prediction"], "valid": True,
                          "response_mode": "fixed_candidates", "runtime": runtime}
                         for row, result in zip(rows, logits, strict=True)]
                write_lines(target, saved)
                write(index, {"identity": identity, "sha256": digest(target), "batch_parity": parity})
                result = {"pair": pair, "status": "scored", "rows": len(saved)}
            except Exception as error:
                append_attempt(root, {"pair": pair, "status": "failed", "error": type(error).__name__})
                raise
            append_attempt(root, result)
        if [row["row_id"] for row in saved] != [row["row_id"] for row in rows]:
            raise ValueError(f"Saved score order differs at pair {pair + 1}")
        pooled.extend(saved)
        print(f"Pair {pair + 1}/8 verified", flush=True)
    reports = write_report(root, pooled, identity)
    inputs = (source, root / "design-audit.json", root / "archive-audit.json")
    files = sorted([*reports, *inputs, *buckets.glob("*.json"), *buckets.glob("*.jsonl")])
    pending = root / "SHA256SUMS.pending"
    pending.write_text("".join(f"{digest(file)}  {file.relative_to(root).as_posix()}\n" for file in files),
                       encoding="utf-8", newline="\n")
    pending.replace(root / "SHA256SUMS")


def append_attempt(root, result):
    event = {"utc": datetime.now(timezone.utc).isoformat(), **result}
    with (root / "attempts.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    score(parser.parse_args())


if __name__ == "__main__":
    main()
