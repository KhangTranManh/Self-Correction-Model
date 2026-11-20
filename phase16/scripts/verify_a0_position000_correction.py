"""Build reproducible CPU evidence for one correction; never grant admission.

Run inside the existing Docker/bubblewrap sandbox image. Only the new report
is writable. Independent validation inputs and outputs stay out of the report
and candidate record; the report retains their hashes and counts.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
from pathlib import Path

from audit_a0_cpu_review_batch1 import (
    EXPECTED_BANK_SHA256, EXPECTED_INVENTORY_SHA256, REMOVE_PARENTHESES_CASES,
    _near_duplicate_evidence, boolean_parentheses_mutant, remove_parentheses_oracle,
    remove_parentheses_reference,
)
from colab_a0_discovery import (
    canonical_sha256, extract_code, sandbox_execute, sandbox_preflight,
    sha256_file, write_new_json,
)
from rescore_a0_discovery import load_lock, verified_completions, verify_manifest


ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "candidates/position_000_v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def checked(document, key, expected=None):
    body = dict(document)
    claimed = body.pop(key)
    require(canonical_sha256(body) == claimed, f"{key} content mismatch")
    if expected is not None:
        require(claimed == expected, f"{key} frozen identity mismatch")
    return claimed


def independent_cases():
    # Exhaustive only over this finite alphabet/length/domain, not all strings.
    values = []
    for size in range(9):
        for symbols in itertools.product("a ()", repeat=size):
            value = "".join(symbols)
            balance = 0
            for symbol in symbols:
                balance += (symbol == "(") - (symbol == ")")
                if balance < 0:
                    break
            else:
                if balance == 0:
                    values.append(value)
    values += [value for _, value in REMOVE_PARENTHESES_CASES]
    values += ["Left " + "(" * 1500 + "secret" + ")" * 1500 + " Right",
               "A(x)B(y)C" * 1000, "Letters And Spaces " * 1000,
               "Keep(Outer(Inner)Trailing)End", "()" * 3000]
    return list(dict.fromkeys(values))


def build():
    inventory = read(ROOT / "results/a0_admission_inventory_v1.json")
    checked(inventory, "inventory_sha256", EXPECTED_INVENTORY_SHA256)
    frozen = next(r for r in inventory["records"] if r["position"] == 0)
    checked(frozen, "record_sha256")
    bank = read(ROOT / "data/a0_discovery_v1/candidate_bank.json")
    checked(bank, "bank_sha256", EXPECTED_BANK_SHA256)
    task = next(t for t in bank["tasks"] if t["item_id"] == frozen["item_id"])
    # Only prompt/identity fields are used. No dataset test or solution values.
    require(hashlib.sha256(task["prompt"].encode()).hexdigest()
            == frozen["prompt_sha256"], "prompt content mismatch")
    draft = read(DRAFT / "candidate.json")
    for key in ("position", "item_id", "family_id", "prompt_sha256"):
        require(draft[key] == frozen[key], f"candidate {key} mismatch")
    require(draft["approval_status"] == "pending" and draft["correction_admitted"] is False,
            "draft must not grant its own approval")
    require(draft["corrected_code_file"] == "correction.py", "unexpected code path")
    corrected = (DRAFT / "correction.py").read_text(encoding="utf-8")

    run = ROOT / "results/a0_discovery_run_v2"
    manifest = verify_manifest(run, ROOT / "results/a0_discovery_run_v2_manifest.json")
    lock = load_lock(run)
    require(manifest["lock_sha256"] == lock["lock_sha256"], "lock mismatch")
    completions, _ = verified_completions(run, lock)
    completion = next(r for r in completions if r["position"] == 0)
    for key in ("item_id", "family_id", "prompt_sha256", "recovered_output_sha256"):
        require(completion[key] == frozen[key], f"completion {key} mismatch")
    recovered, status = extract_code(completion["raw_output"])
    require(status == "accepted" and recovered == completion["recovered_output"],
            "frozen recovery differs")
    again, status_again = extract_code(recovered)
    require(status_again == "unchanged" and again == recovered, "recovery is not idempotent")

    cases = independent_cases()
    expected = [remove_parentheses_reference(value) for value in cases]
    require(expected == [remove_parentheses_oracle(value) for value in cases],
            "depth and iterative-regex oracles disagree")
    mutants = {
        "boolean_loses_nesting": boolean_parentheses_mutant,
        "greedy_deletes_between_groups": lambda s: re.sub(r"\(.*\)", "", s),
        "retains_inner_contents": lambda s: s.replace("(", "").replace(")", ""),
    }
    caught = {name: sum(function(value) != answer for value, answer in zip(cases, expected))
              for name, function in mutants.items()}
    require(all(count > 0 for count in caught.values()), "surviving defect mutant")
    noninterference = sum("(" not in value for value in cases)
    require(all(value == answer for value, answer in zip(cases, expected) if "(" not in value),
            "oracle changes a string without parentheses")
    payload = {"function_name": "remove_parentheses", "test_inputs": [[v] for v in cases],
               "test_outputs": expected}
    sandbox_preflight()
    old = sandbox_execute(recovered, payload, exact_expected=True)
    new = sandbox_execute(corrected, payload, exact_expected=True)
    require(old["status"] == "completed" and old["all_correct"] is False,
            "original residual not reproduced")
    require(new["status"] == "completed" and new["all_correct"] is True
            and new["match_count"] == len(cases)
            and new["actual_sha256"] == canonical_sha256(expected), "correction failed")
    require(sandbox_execute(recovered, payload, exact_expected=True) == old,
            "original rerun differs")
    require(sandbox_execute(corrected, payload, exact_expected=True) == new,
            "corrected rerun differs")
    history = read(ROOT / "results/a0_existing_history_evidence_v1.json")
    checked(history, "audit_sha256")
    require(history["source"]["bank_sha256"] == bank["bank_sha256"],
            "historical evidence uses a different bank")
    history_row = next(r for r in history["records"] if r["position"] == 0)
    require(history_row["item_id"] == frozen["item_id"]
            and history_row["historical_exact_hit"] is False, "historical exact overlap")
    near = _near_duplicate_evidence(bank, task)
    historical_path = ROOT.parent / "phase1/data/problems/code.jsonl"
    historical = next(json.loads(line) for line in historical_path.read_text(encoding="utf-8-sig").splitlines()
                      if json.loads(line).get("id") == "mbpp_train_640")
    require("remove the parenthesis area" in historical["question"].lower(),
            "semantic-history exclusion evidence differs")
    source_paths = [DRAFT / "candidate.json", DRAFT / "correction.py", Path(__file__),
                    ROOT / "scripts/audit_a0_cpu_review_batch1.py",
                    ROOT / "scripts/colab_a0_discovery.py",
                    ROOT / "results/a0_existing_history_evidence_v1.json"]
    report = {
        "schema_version": "p16_a0_correction_technical_review_v1",
        "position": 0, "item_id": frozen["item_id"], "family_id": frozen["family_id"],
        "source": {"inventory_sha256": inventory["inventory_sha256"],
                   "bank_sha256": bank["bank_sha256"],
                   "raw_output_sha256": completion["raw_output_sha256"],
                   "recovered_output_sha256": frozen["recovered_output_sha256"],
                   "source_file_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p)
                                          for p in source_paths}},
        "domain": "letters/spaces and balanced parentheses; nesting allowed",
        "domain_limits": "unbalanced strings, escaped delimiters and quoted parsers not certified",
        "contract_review": "nested parentheses retain enclosing-group membership",
        "recovery": {"matches_frozen_recovered_code": True, "idempotent": True},
        "independent_verification": {
            "oracles": ["depth_counting", "iterative_innermost_regex_removal"],
            "test_count": len(cases), "input_sha256": canonical_sha256(cases),
            "expected_sha256": canonical_sha256(expected),
            "finite_enumeration": "all balanced strings over a, space, (, ) of length 0..8",
            "noninterference_case_count": noninterference, "mutant_fail_counts": caught,
            "published_test_values_used": False, "dataset_solutions_used": False,
            "independent_case_values_in_candidate": False,
        },
        "sandbox": {"original": old, "corrected": new, "both_deterministic_reruns": True},
        "history": {"prior_exact_scan_hit": False,
                    "semantic_history_review": "excluded_for_same_task_family",
                    "overlap_item_id": "mbpp_train_640",
                    "overlap_file": "phase1/data/problems/code.jsonl",
                    "overlap_record_sha256": canonical_sha256(historical),
                    "protected_and_reserved_overlap_clearance": "pending"},
        "bank_local_near_duplicate": near,
        "status": "excluded_for_semantic_history_overlap",
        "human_approval": "pending", "correction_admitted": False,
        "claims": {"gpu_used": False, "protected_data_opened": False,
                   "pool_certified": False, "training_authorized": False},
    }
    report["review_sha256"] = canonical_sha256(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    require(not (args.output and args.check), "choose output or check")
    if args.output:
        require(not args.output.exists(), "refusing to overwrite output")
    report = build()
    if args.check:
        require(read(args.check) == report, "recorded review differs from live verification")
    if args.output:
        write_new_json(args.output, report)
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
