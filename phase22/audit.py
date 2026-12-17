"""Audit Phase 21 archives and prepare the Phase 22 endpoint replay."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

from phase20.conflict_map.design import MODEL, digest, read, write
from phase21.b18_key_pilot import ARMS, CELLS, locked, score_paths, verify_index
from phase21.design import TOKENIZER_HASH


SPEC_HASH = "1d364ce0fd1b48d472599451079edb1d365dd6fbac0b007bcd2c620a4bf7567a"
ARCHIVE_HASH = "99c4749e2d9b5b8d2383be5bb9a98f253a9137dd6995c540537eba7614addced"
ARCHIVE_STATES = (17, 18, 32)
BASE = Path("outputs/phase21/iir")


def read_archive(root):
    manifest, manifest_hash = locked(root)
    if manifest_hash != ARCHIVE_HASH:
        raise ValueError("Expected the completed Phase 21 B18 pilot")
    expected = {"manifest.json", "report.json"} | {
        f"scores/pair-{number:02}.{suffix}" for number in range(1, 9) for suffix in ("json", "jsonl")}
    checksums = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    hashes = dict(line.split("  ", 1)[::-1] for line in checksums)
    if len(checksums) != len(expected) or hashes.keys() != expected or any(
            digest(root / name) != checksum for name, checksum in hashes.items()):
        raise ValueError("The Phase 21 output inventory failed verification")
    report = read(root / "report.json")
    identity = report["identity"]
    if identity["manifest_sha256"] != manifest_hash or identity["collector_sha256"] != manifest["collector_sha256"]:
        raise ValueError("The report references another collector or manifest")
    rows = {}
    for _, path, cases in score_paths(root, manifest):
        verify_index(path, identity)
        if not read(path.with_suffix(".json"))["parity"]["passed"]:
            raise ValueError(f"The original parity check failed at {path}")
        with path.open(encoding="utf-8") as handle:
            for row, case in zip(map(json.loads, handle), cases, strict=True):
                if any(row[key] != case[key] for key in ("id", "item_id", "cohort")) or (
                        row["gold_index"] != case["cells"]["conflict"]["gold_index"] or row["id"] in rows):
                    raise ValueError("Invalid original score join")
                for direction in CELLS:
                    arms = row["directions"][direction]
                    if set(arms) != set(ARMS) or arms["native"]["logits"] != arms["self_sham"]["logits"]:
                        raise ValueError("Missing arm or sham mismatch")
                    logits = np.array([arm["logits"] for arm in arms.values()])
                    if logits.shape != (len(ARMS), len(ARCHIVE_STATES), 2) or not np.isfinite(logits).all():
                        raise ValueError("Unexpected archived logits")
                rows[row["id"]] = row
    if len(rows) != report["rows"] or len(rows) != 36:
        raise ValueError("Incomplete score archive")
    return manifest, rows, report, hashes


def audit_set(cells, tokenizer):
    reference = cells["conflict"]
    for role, cell in cells.items():
        if any(cell[key] != reference[key] for key in ("item_id", "pair", "settings", "candidate_ids", "gold_index", "spans")):
            raise ValueError(f"Lost alignment in {role} of {reference['row_id']}")
        tokens = tokenizer.encode(cell["prompt"], add_special_tokens=False).ids
        if tokens != cell["tokens"] or cell["gold_index"] not in (0, 1) or cell["anchors"]["query_end"] != len(tokens) - 1:
            raise ValueError(f"Token layout or gold mismatch at {cell['row_id']}")
        if sha256(cell["prompt"].encode()).hexdigest() != cell["prompt_sha256"]:
            raise ValueError(f"Prompt hash differs at {cell['row_id']}")
        selected = cell["anchors"]["selected_match"]
        if len(selected) != 1 or tokens[selected[0]] != cell["candidate_ids"][cell["gold_index"]]:
            raise ValueError(f"The selected clause and the gold token disagree at {cell['row_id']}")
        if any(tokenizer.encode(f"{cell['prompt']} {word}", add_special_tokens=False).ids != [*tokens, candidate]
               for word, candidate in zip(cell["candidates"], cell["candidate_ids"], strict=True)):
            raise ValueError("The continuation changed token boundaries")


def summarize(case_rows, direction):
    corrected, strata = [], defaultdict(list)
    for case, row in case_rows:
        arms = row["directions"][direction]
        patch, base, sham = (np.array(arms[arm]["logits"]) for arm in ("donor_head_context", "native", "self_sham"))
        gold = row["gold_index"]
        difference = (patch - base) - (sham - base)
        margins = difference[:, gold] - difference[:, 1 - gold]
        strata[case["pair"]].append(margins)
        corrected.append(margins)
    values = np.array(corrected)
    samples = []
    rng = np.random.default_rng(22)
    for pair in sorted(strata):
        group = np.array(strata[pair])
        choices = rng.integers(len(group), size=(10000, len(group)))
        samples.append(group[choices].sum(axis=1))
    draws = np.sum(samples, axis=0) / len(values)

    def interval(observed, bootstrap):
        return {"mean": float(observed), "ci95": np.quantile(bootstrap, [.025, .975]).tolist()}

    mean = values.mean(axis=0)
    change = values[:, 2] - values[:, 1]
    return {"c18": interval(mean[1], draws[:, 1]), "c32": interval(mean[2], draws[:, 2]),
            "d_c32_minus_c18": interval(change.mean(), draws[:, 2] - draws[:, 1]),
            "ratio_of_means": float(mean[2] / mean[1]),
            "ratio_ci95": np.quantile(draws[:, 2] / draws[:, 1], [.025, .975]).tolist()
            if (draws[:, 1] > .10).all() or (draws[:, 1] < -.10).all() else None,
            "endpoint_sign_reversals": int((values[:, 1] * values[:, 2] < 0).sum()),
            "smaller_absolute_effect_at_s32": int((abs(values[:, 2]) < abs(values[:, 1])).sum()),
            "larger_absolute_effect_at_s32": int((abs(values[:, 2]) > abs(values[:, 1])).sum())}


def prepare(args):
    if digest(args.spec) != SPEC_HASH:
        raise ValueError("Expected Phase 22 spec v1.0")
    tokenizer_file = BASE / "source-bias-followup/tokenizer.json"
    if digest(tokenizer_file) != TOKENIZER_HASH:
        raise ValueError("Expected the original Pythia tokenizer")
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    manifest, rows, report, hashes = read_archive(BASE / "b18-key-pilot")
    exploratory_path = BASE / "causal-preflight/exploratory-design.json"
    reserve_path = BASE / "causal-preflight/confirmation-reserve.json"
    replication_path = BASE / "signal-followups/full-depth-v1/independent-replication.json"
    exploratory, reserve, replication = (read(path) for path in (exploratory_path, reserve_path, replication_path))
    if manifest["sources"] != [digest(exploratory_path), digest(replication_path)] or any(
            (doc["model"], doc["tokenizer_sha256"]) != (MODEL, TOKENIZER_HASH) for doc in (exploratory, reserve, replication)):
        raise ValueError("Unexpected source manifest identities")
    replay = [case for case in manifest["cases"] if case["cohort"] == "replication_originals"]
    used = {case["item_id"] for case in replay}
    if len(replay) != len(used) or Counter(case["pair"] for case in replay) != dict.fromkeys(range(8), 3):
        raise ValueError("Expected 24 replay originals across eight answer pairs")
    for case in manifest["cases"]:
        audit_set(case["cells"], tokenizer)
    for group in exploratory["calibration_sets"].values():
        for trial in group:
            audit_set(trial["cells"], tokenizer)
    for cells in reserve["matched_sets"]:
        audit_set(cells, tokenizer)
    # Inspect subject names and prompt text in the available prior Phase 21 inputs.
    prior = [BASE / f"{run}/manifest.json" for run in ("r21-0", "r21-1-draft", "source-bias-followup", "clause-access",
                                                        "status-cue-pilot", "rule-steps-v1")]
    prior.append(replication_path)
    reserve_ids = {item["item_id"] for item in reserve["originals"]}
    subjects = {item["subject"].casefold() for item in reserve["originals"]}
    if len(reserve_ids) != 32 or len(subjects) != 32 or len(reserve["matched_sets"]) != 512:
        raise ValueError("Unexpected reserve inventory")
    subject_pattern = re.compile(r"\b(?:" + "|".join(re.escape(s) for s in sorted(subjects)) + r")\b", re.I)
    prior_rows = 0
    for path in prior:
        for trial in read(path)["trials"]:
            if trial["item_id"] in reserve_ids or subject_pattern.search(trial["prompt"]):
                raise ValueError(f"Reserve overlap in {path}")
            prior_rows += 1
    remaining = [item for item in replication["originals"] if item["item_id"] not in used]
    if Counter(item["pair"] for item in remaining) != dict.fromkeys(range(8), 3):
        raise ValueError("Unexpected size of the outcome-agnostic discovery pool")
    output = args.output
    target = output / "manifest.json"
    replay_manifest = {"model": MODEL, "tokenizer_sha256": TOKENIZER_HASH, "source_manifest_sha256": ARCHIVE_HASH,
                       "source_report_sha256": hashes["report.json"], "reference_runtime": report["identity"],
                       "readout_states": list(ARCHIVE_STATES), "gpu_replay_tolerance_logits": .02,
                       "cases": [{**case, "reference_scores": rows[case["id"]]["directions"]} for case in replay]}
    if target.exists() and read(target) != replay_manifest:
        raise ValueError("Use a fresh output directory for a changed replay manifest")
    if not target.exists():
        write(target, replay_manifest)
    write(output / "audit.json", {"spec_sha256": SPEC_HASH, "archive_files_verified": len(hashes), "archived_pairs": len(rows),
                                  "exact_sham_directions": len(rows) * len(CELLS), "reference_checks": report["checks"],
                                  "replay_pairs": len(replay), "archive_states": list(ARCHIVE_STATES),
                                  "exploratory_loss_selected_sets": {key: len(value) for key, value in exploratory["calibration_sets"].items()},
                                  "outcome_agnostic_discovery_candidate_ids": [item["item_id"] for item in remaining],
                                  "reserve": {"originals": len(reserve_ids), "sets": len(reserve["matched_sets"]),
                                              "declared_status": reserve["status"], "prior_rows_checked": prior_rows,
                                              "manifest_sha256": digest(reserve_path)},
                                  "endpoint_effects": {direction: summarize([(case, rows[case["id"]]) for case in replay], direction)
                                                       for direction in CELLS}})
    print(f"Verified {len(rows)} pairs and {len(hashes)} files. Prepared {len(replay)} paired replay cases.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/phase22/iip/r22-0"))
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
