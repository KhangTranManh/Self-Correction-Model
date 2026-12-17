"""Replay the Phase 20 inputs and cross-check the archived I2 logits on CPU."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

from phase20.conflict_map.design import MODEL, PAIRS, digest, read, write
from phase20.conflict_map.run import LOGIT_TOLERANCE, validate_scores
from phase20.interference_tracing.i1_design import checked_tokens

from .design import TOKENIZER_HASH
from .items import originals


def manifest(path):
    data = read(path)
    if data["model"] != MODEL or data["tokenizer_sha256"] != TOKENIZER_HASH:
        raise ValueError(f"Unexpected archive identity at {path}")
    return data


def audit_trials(path, tokenizer):
    rows = manifest(path)["trials"]
    ids = {row["row_id"] for row in rows}
    if len(ids) != len(rows):
        raise ValueError(f"Duplicate archived row at {path}")
    for row in rows:
        text = row["prompt"]
        if sha256(text.encode("utf-8")).hexdigest() != row["prompt_sha256"]:
            raise ValueError(f"Archived prompt hash differs at {row['row_id']}")
        tokens, ids = checked_tokens(tokenizer, text, row["candidates"])
        if len(tokens) != row["token_count"] or list(ids) != row["candidate_ids"]:
            raise ValueError(f"Archived tokenizer replay failed at {row['row_id']}")
        if tuple(row["candidates"]) != PAIRS[row["pair"]] or (
            row["gold"] is not None and row["gold"] not in row["candidates"]
        ):
            raise ValueError(f"Archived gold or answer pair differs at {row['row_id']}")
        if "current_mapping" in row:
            expected = row["candidates"][row["observation"] ^ row["current_mapping"]]
            if row["gold"] != expected:
                raise ValueError(f"I2 mapping replay failed at {row['row_id']}")
            positions = row["spans"]
            if any(not 0 <= start < end <= len(tokens) for start, end in positions.values()):
                raise ValueError(f"An I2 span is outside its prompt at {row['row_id']}")
    return rows


def scores(path, trials):
    expected = {row["row_id"]: row for row in trials}
    seen = set()
    folder = path.parent / "verified-results"
    report = read(folder / "report.json")
    if report["manifest_sha256"] != digest(path):
        raise ValueError(f"Archived report identity differs at {path}")
    hashes = report.get("score_sha256", report.get("scores_sha256"))
    for source in sorted(folder.glob("scores-msc-pair-*.json")):
        group = read(source)
        if group["runtime"]["model"] != MODEL:
            raise ValueError(f"Unexpected checkpoint in {source}")
        rows = group["rows"]
        identifiers = [row["row_id"] for row in rows]
        if seen.intersection(identifiers) or len(set(identifiers)) != len(identifiers):
            raise ValueError(f"Duplicate score at {source}")
        validate_scores(group, [expected[name] for name in identifiers], digest(path), group["group"])
        if digest(source) not in (hashes.values() if isinstance(hashes, dict) else hashes):
            raise ValueError(f"Archived score hash is missing at {source}")
        seen.update(identifiers)
    if seen != set(expected):
        raise ValueError(f"Archived scores are incomplete at {path}")
    return len(seen)


def i2_parity(base, source_path, rows, tokenizer):
    lens_path = base / "token-lens-v1/manifest.json"
    lens = manifest(lens_path)
    if lens["source_sha256"] != digest(source_path):
        raise ValueError("I2 and token-lens manifests do not match")
    by_id = {row["row_id"]: row for row in rows}
    reference = {}
    for path in sorted((base / "r2-vast-v1/verified-results/i2/held_out").glob("*.json")):
        meta = read(path)
        archive = path.with_suffix(".npz")
        if digest(archive) != meta["npz_sha256"] or meta["identity"]["manifest_sha256"] != digest(source_path):
            raise ValueError(f"Unverified held-out I2 file {path}")
        with np.load(archive) as data:
            for name, value in zip(meta["rows"], data["logits"], strict=True):
                if name in reference or by_id[name]["split"] != "held_out" or value.shape != (33, 2):
                    raise ValueError(f"Unexpected I2 record {name}")
                reference[name] = value
    worst = 0.
    choices = 0
    seen = set()
    for group in lens["groups"]:
        path = base / "token-lens-v1/raw" / f"{group['name']}.npz"
        meta = read(path.with_suffix(".json"))
        if digest(path) != meta["sha256"] or meta["identity"]["manifest_sha256"] != digest(lens_path):
            raise ValueError(f"Unverified token lens group {group['name']}")
        with np.load(path) as data:
            values = data["logits"]
        for index, arm in enumerate(lens["arms"]):
            row = group["rows"][arm]
            name = row["row_id"]
            ref = by_id[name]
            if (name in seen or ref["prompt"] != row["prompt"] or ref["spans"] != row["spans"]
                    or group["candidate_ids"] != ref["candidate_ids"]
                    or group["candidates"][group["gold_index"]] != ref["gold"]
                    or tokenizer.encode(row["prompt"], add_special_tokens=False).ids != row["tokens"]):
                raise ValueError(f"Token-lens alignment failed at {name}")
            query = values[index, :, row["anchors"]["answer"]]
            raw = reference[name]
            worst = max(worst, float(np.abs(query - raw).max()))
            choices += int(query[-1].argmax() != raw[-1].argmax())
            seen.add(name)
    if len(seen) != 768 or len(reference) != 4096 or choices or worst > LOGIT_TOLERANCE:
        raise ValueError(f"I2 archive parity failed, delta {worst}, choices {choices}")
    return {"r2_held_out_rows": len(reference), "matched_lens_prompts": len(seen),
            "max_logit_delta": worst, "changed_choices": choices}


def audit(args):
    if digest(args.tokenizer) != TOKENIZER_HASH:
        raise ValueError("The Pythia tokenizer differs from Phase 20")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    root = args.phase20_outputs
    base = root / "multi-signal-conflict"
    inputs = [base / name / "manifest.json" for name in (
        "a4-discovery-vast-64809577", "a4-confirmation-vast-v1", "i1-replication-v1")]
    i2 = root / "interference-tracing/i2-probe-v1/manifest.json"
    discovery, confirmation, replication, i2_rows = (audit_trials(path, tokenizer) for path in (*inputs, i2))
    original_ids = [{row["item_id"] for row in rows} for rows in (discovery, confirmation, replication, i2_rows)]
    for near, earlier in enumerate(original_ids):
        if any(earlier & later for later in original_ids[near + 1:]):
            raise ValueError("Phase 20 evidence groups share original IDs")
    if list(map(len, original_ids)) != [40, 40, 80, 64]:
        raise ValueError("Unexpected Phase 20 original coverage")
    selected = list(originals())
    subjects = {item["subject"].lower() for item in selected}
    old = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(subjects))) + r")\b", re.I)
    historical = [row["prompt"] for rows in (discovery, confirmation, replication, i2_rows) for row in rows]
    mechanism = manifest(base / "mechanism-followup-v1/manifest.json")
    historical.extend(row["prompt"] for row in mechanism["routing"])
    historical.extend(row["prompt"] for group in mechanism["diverse"] for row in group["rows"].values())
    overlaps = sorted({match.group().lower() for text in historical for match in old.finditer(text)})
    if overlaps or len(subjects) != len(selected) or len({item["item_id"] for item in selected}) != len(selected):
        raise ValueError(f"Phase 21 originals are not disjoint from the audited subjects: {overlaps}")
    report = {"kind": "archive_cpu_audit", "tokenizer_sha256": TOKENIZER_HASH,
              "archive_manifest_sha256": {path.parent.name: digest(path) for path in (*inputs, i2)},
              "archived_scores_verified": {path.parent.name: scores(path, rows)
                                           for path, rows in zip(inputs, (discovery, confirmation, replication), strict=True)},
              "i2_rows_replayed": len(i2_rows), "i2_parity": i2_parity(base, i2, i2_rows, tokenizer),
              "new_originals_by_split": Counter(item["split"] for item in selected),
              "overlap_checked_prompts": len(historical), "exact_subject_overlap": overlaps}
    write(args.output, report)
    print(f"Verified archived scores and I2 parity. Replayed {len(historical)} prompt texts for the overlap audit.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "phase20-outputs", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
