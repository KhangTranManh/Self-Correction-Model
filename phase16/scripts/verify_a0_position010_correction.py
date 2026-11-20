"""Verify one finite-lookup correction on CPU without granting study admission."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re
import string

from audit_a0_cpu_review_batch1 import (
    EXPECTED_BANK_SHA256, EXPECTED_INVENTORY_SHA256, _near_duplicate_evidence,
)
from colab_a0_discovery import (
    canonical_sha256, extract_code, sandbox_execute, sandbox_preflight,
    sha256_file, write_new_json,
)
from rescore_a0_discovery import load_lock, verified_completions, verify_manifest


ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "candidates/position_010_v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(value, message):
    if not value:
        raise RuntimeError(message)


def checked(document, key, expected=None):
    body = dict(document)
    claimed = body.pop(key)
    require(canonical_sha256(body) == claimed, f"{key} content mismatch")
    if expected is not None:
        require(claimed == expected, f"{key} frozen identity mismatch")


def validation_inputs(names):
    values = set(names)
    for name in names:
        values.update("".join(chars) for chars in itertools.product(
            *((letter.lower(), letter.upper()) for letter in name)))
        for index in range(len(name)):
            values.add(name[:index] + name[index + 1:])
            for letter in string.ascii_letters + " _-":
                values.add(name[:index] + letter + name[index + 1:])
        for edge in (" ", "\t", "\n", "-", "_", "\u200b", "\u00a0"):
            values.add(edge + name)
            values.add(name + edge)
    for size in range(4):
        values.update("".join(chars) for chars in itertools.product("aL- ", repeat=size))
    values.update(("Not a character", "NobodyHere", "x" * 10000))
    return sorted(values)


def safe_history_keyword_scan():
    # Phases 5..14 and Phase 15 are deliberately excluded from this fresh scan.
    # Keyword absence is only a partial history screen, never semantic clearance.
    pattern = re.compile(r"chima|identify_weapon|shado\s+valious|vengdualize", re.I)
    sources, hits, errors = {}, [], []
    for phase in range(1, 5):
        directory = ROOT.parent / f"phase{phase}"
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or path.suffix not in (".json", ".jsonl"):
                continue
            label = path.relative_to(ROOT.parent).as_posix()
            sources[label] = sha256_file(path)
            try:
                with path.open(encoding="utf-8-sig") as stream:
                    if path.suffix == ".json":
                        rows = [json.load(stream)]
                    else:
                        rows = [json.loads(line) for line in stream if line.strip()]
                if any(pattern.search(json.dumps(row, ensure_ascii=False)) for row in rows):
                    hits.append(label)
            except (ValueError, UnicodeError) as error:
                errors.append({"path": label, "error_type": type(error).__name__})
    return {"phase_scope": [1, 2, 3, 4], "file_count": len(sources),
            "source_manifest_sha256": canonical_sha256(sources),
            "keyword_hits": hits, "parse_errors": errors,
            "method": "source-specific keyword search only; not full semantic history review"}


def build():
    inventory = read(ROOT / "results/a0_admission_inventory_v1.json")
    checked(inventory, "inventory_sha256", EXPECTED_INVENTORY_SHA256)
    frozen = next(r for r in inventory["records"] if r["position"] == 10)
    checked(frozen, "record_sha256")
    bank = read(ROOT / "data/a0_discovery_v1/candidate_bank.json")
    checked(bank, "bank_sha256", EXPECTED_BANK_SHA256)
    task = next(t for t in bank["tasks"] if t["item_id"] == frozen["item_id"])
    require(hashlib.sha256(task["prompt"].encode()).hexdigest() == frozen["prompt_sha256"],
            "prompt content mismatch")
    draft = read(DRAFT / "candidate.json")
    for key in ("position", "item_id", "family_id", "prompt_sha256"):
        require(draft[key] == frozen[key], f"candidate {key} mismatch")
    require(draft["corrected_code_file"] == "correction.py"
            and draft["approval_status"] == "pending" and draft["correction_admitted"] is False,
            "invalid draft state")
    corrected = (DRAFT / "correction.py").read_text(encoding="utf-8")
    # Answers come from the published task contract, never dataset solutions/tests.
    pairs = re.findall(r"^\* (\w+)-([^,\n]+)", task["prompt"], flags=re.M)
    pairs = [(name, weapon.rstrip(". ")) for name, weapon in pairs]
    require(len(pairs) == 6 and len(dict(pairs)) == 6, "contract mapping changed")
    mapping = dict(pairs)

    def oracle(value):
        if not isinstance(value, str) or value not in mapping:
            return "Not a character"
        return value + "-" + mapping[value]

    def reference(value):
        for name, weapon in pairs:
            if value == name:
                return f"{name}-{weapon}"
        return "Not a character"

    cases = validation_inputs(mapping)
    extra_invalid = [None, False, True, 0, 1, -1, 1.5, [], ["Laval"], {}, {"name": "Laval"}]
    require(all(oracle(value) == reference(value) for value in cases + extra_invalid),
            "dictionary and linear-reference oracles disagree")
    expected = [oracle(value) for value in cases]
    mutant_failures = {
        "prefixes_fallback": sum(f"{v}-{mapping.get(v, 'Not a character')}" != e
                                 for v, e in zip(cases, expected)),
        "casefolds_names": sum(next((oracle(n) for n in mapping if n.lower() == v.lower()),
                                    "Not a character") != e for v, e in zip(cases, expected)),
        "strips_whitespace": sum(oracle(v.strip()) != e for v, e in zip(cases, expected)),
        "always_rejects": sum(e != "Not a character" for e in expected),
    }
    require(all(mutant_failures.values()), "validation missed a known defect")

    run = ROOT / "results/a0_discovery_run_v2"
    manifest = verify_manifest(run, ROOT / "results/a0_discovery_run_v2_manifest.json")
    lock = load_lock(run)
    require(manifest["lock_sha256"] == lock["lock_sha256"], "manifest/lock mismatch")
    completions, _ = verified_completions(run, lock)
    completion = next(r for r in completions if r["position"] == 10)
    for key in ("item_id", "family_id", "prompt_sha256", "recovered_output_sha256"):
        require(completion[key] == frozen[key], f"completion {key} mismatch")
    recovered, recovery_status = extract_code(completion["raw_output"])
    require(recovered == completion["recovered_output"]
            and recovery_status == completion["recovery_status"]
            and recovery_status in ("accepted", "unchanged")
            and extract_code(recovered) == (recovered, "unchanged"), "recovery mismatch")
    payload = {"function_name": "identify_weapon", "test_inputs": [[v] for v in cases],
               "test_outputs": expected}
    sandbox_preflight()
    old = sandbox_execute(recovered, payload, exact_expected=True)
    new = sandbox_execute(corrected, payload, exact_expected=True)
    require(old.get("status") == "completed" and old.get("all_correct") is False,
            "original substantive residual not reproduced")
    require(new.get("status") == "completed" and new.get("all_correct") is True
            and new.get("match_count") == len(cases)
            and new.get("actual_sha256") == canonical_sha256(expected), "correction failed")
    invalid_payload = {"function_name": "identify_weapon",
                       "test_inputs": [[v] for v in extra_invalid],
                       "test_outputs": [oracle(v) for v in extra_invalid]}
    invalid = sandbox_execute(corrected, invalid_payload, exact_expected=True)
    require(invalid.get("status") == "completed" and invalid.get("all_correct") is True,
            "invalid JSON-type check failed")
    for code, test, observation in ((recovered, payload, old), (corrected, payload, new),
                                    (corrected, invalid_payload, invalid)):
        require(sandbox_execute(code, test, exact_expected=True) == observation,
                "deterministic sandbox rerun differs")
    history = read(ROOT / "results/a0_existing_history_evidence_v1.json")
    checked(history, "audit_sha256")
    require(history["source"]["bank_sha256"] == bank["bank_sha256"], "history bank mismatch")
    history_row = next(r for r in history["records"] if r["position"] == 10)
    require(history_row["item_id"] == frozen["item_id"]
            and history_row["historical_exact_hit"] is False, "exact historical overlap")
    partial_history = safe_history_keyword_scan()
    require(not partial_history["keyword_hits"] and not partial_history["parse_errors"],
            "fresh partial history screen requires adjudication")
    near = _near_duplicate_evidence(bank, task)
    paths = [DRAFT / "candidate.json", DRAFT / "correction.py", Path(__file__),
             ROOT / "scripts/audit_a0_cpu_review_batch1.py",
             ROOT / "scripts/colab_a0_discovery.py",
             ROOT / "results/a0_existing_history_evidence_v1.json"]
    report = {
        "schema_version": "p16_a0_correction_technical_review_v1",
        "position": 10, "item_id": frozen["item_id"], "family_id": frozen["family_id"],
        "source": {"inventory_sha256": inventory["inventory_sha256"],
                   "bank_sha256": bank["bank_sha256"],
                   "recovered_output_sha256": frozen["recovered_output_sha256"],
                   "source_file_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in paths}},
        "contract": {"valid_keys": 6, "case_sensitive": True,
                     "invalid_input_response": "Not a character",
                     "mapping_derived_from": "six explicit pairs in frozen prompt",
                     "extra_robustness": "invalid JSON types rejected; primary residual is on strings"},
        "independent_verification": {"oracles": ["dictionary_lookup", "linear_pair_search"],
            "string_case_count": len(cases), "valid_name_count": len(mapping),
            "invalid_string_count": len(cases) - len(mapping),
            "extra_invalid_json_type_count": len(extra_invalid),
            "input_sha256": canonical_sha256(cases), "expected_sha256": canonical_sha256(expected),
            "mutant_fail_counts": mutant_failures,
            "published_test_values_used": False, "dataset_solutions_used": False,
            "validation_inputs_saved_in_candidate": False},
        "sandbox": {"original": old, "corrected": new,
                    "corrected_extra_invalid_types": invalid, "deterministic_reruns": True},
        "recovery": {"status": recovery_status, "matches_frozen_recovered_code": True,
                     "idempotent": True},
        "history": {"prior_exact_scan_hit": False, "fresh_unprotected_screen": partial_history,
                    "full_semantic_history_review": "pending",
                    "protected_and_reserved_overlap_clearance": "pending"},
        "bank_local_near_duplicate": near,
        "status": "technically_verified_draft_pending_history_and_human_review",
        "human_approval": "pending", "correction_admitted": False,
        "claims": {"gpu_used": False, "protected_data_opened": False,
                   "pool_certified": False, "training_authorized": False},
    }
    report["review_sha256"] = canonical_sha256(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--output", type=Path)
    modes.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.output:
        require(not args.output.exists(), "refusing to overwrite output")
    report = build()
    if args.check:
        require(read(args.check) == report, "live verification differs from stored evidence")
    if args.output:
        write_new_json(args.output, report)
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
