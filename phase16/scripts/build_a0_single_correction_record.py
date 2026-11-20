"""Package position 10 and its evidence into a reviewable correction record.

This does not execute candidate code, reopen historical text, or run training.
An optional final review records a human attestation; it does not authenticate
the reviewer or replace the attached technical evidence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from colab_a0_discovery import canonical_sha256, sha256_file, write_new_json


ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "candidates/position_010_v1"


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified_document(path, hash_key, expected):
    require(sha256_file(path) == expected["file_sha256"], "evidence file hash mismatch")
    document = read(path)
    body = dict(document)
    claimed = body.pop(hash_key)
    require(claimed == expected[hash_key] == canonical_sha256(body), "evidence content hash mismatch")
    return document


def examples():
    # New synthetic examples, not source tasks or held-out probe/control data.
    mapping = {"amber": "A7", "cobalt": "B9"}
    rows = [
        {"id": "invalid_key", "contract": "distinct_invalid_response", "input": "mauve",
         "expected": "UNKNOWN_KEY", "rule_applies": True},
        {"id": "valid_key", "contract": "distinct_invalid_response", "input": "cobalt",
         "expected": "cobalt:B9", "rule_applies": False},
        {"id": "case_is_significant", "contract": "distinct_invalid_response", "input": "Amber",
         "expected": "UNKNOWN_KEY", "rule_applies": True},
        {"id": "whitespace_is_significant", "contract": "distinct_invalid_response", "input": "amber ",
         "expected": "UNKNOWN_KEY", "rule_applies": True},
        {"id": "different_missing_value_contract", "contract": "always_format_with_default", "input": "mauve",
         "expected": "mauve:NONE", "rule_applies": False},
    ]
    for row in rows:
        key = row["input"]
        if row["contract"] == "always_format_with_default":
            oracle = key + ":" + mapping.get(key, "NONE")
            reference = key + ":" + next((v for k, v in mapping.items() if k == key), "NONE")
        else:
            oracle = key + ":" + mapping[key] if key in mapping else "UNKNOWN_KEY"
            reference = next((k + ":" + v for k, v in mapping.items() if k == key), "UNKNOWN_KEY")
        require(oracle == reference == row["expected"], "synthetic example oracle disagreement")
        applies = row["contract"] == "distinct_invalid_response" and key not in mapping
        require(applies is row["rule_applies"], "synthetic applicability mismatch")
    mutant_failures = {
        "prefixes_invalid_response": sum(
            row["contract"] == "distinct_invalid_response" and row["input"] not in mapping
            and row["input"] + ":UNKNOWN_KEY" != row["expected"] for row in rows),
        "rejects_valid_key": sum(row["input"] in mapping and row["expected"] != "UNKNOWN_KEY" for row in rows),
        "applies_to_different_contract": sum(
            row["contract"] == "always_format_with_default" and row["expected"] != "UNKNOWN_KEY" for row in rows),
    }
    require(all(mutant_failures.values()), "illustrations fail to distinguish a known defect")
    return {"mapping": mapping, "rows": rows,
            "provenance": "new synthetic rule illustrations; zero additional independent source tasks",
            "verification": "dictionary and linear-search oracles agree on all five examples",
            "mutant_fail_counts": mutant_failures}


def proposal(directory=DIRECTORY):
    packet = read(directory / "review_status.json")
    draft = read(directory / "candidate.json")
    require(packet["item_id"] == draft["item_id"] == "taco_train_16524"
            and packet["position"] == draft["position"] == 10, "candidate identity mismatch")
    technical = verified_document(directory / packet["technical_evidence"]["file"],
                                  "review_sha256", packet["technical_evidence"])
    history = verified_document(directory / packet["history_evidence"]["file"],
                                "audit_sha256", packet["history_evidence"])
    root = directory.parents[1]
    for relative, expected in technical["source"]["source_file_sha256"].items():
        require(sha256_file(root / relative) == expected, "technical evidence source changed")
    require(technical["item_id"] == draft["item_id"], "technical identity mismatch")
    require(technical["source"]["bank_sha256"] == history["source"]["bank_sha256"], "history bank mismatch")
    require(sha256_file(root / "scripts/audit_a0_blind_history.py") == history["source"]["script_sha256"],
            "history scanner changed since audit")
    target = next(t for t in history["targets"] if t["position"] == 10)
    require(target["item_id"] == draft["item_id"] and target["match_count"] == 0
            and not target["matches"] and target["automated_screen"] == "no_overlap_detected_in_examined_local_corpus"
            and not history["errors"] and history["positive_control_position0_detected"] is True,
            "automated historical screen is incomplete or flagged")
    require(technical["sandbox"]["original"]["status"] == "completed"
            and technical["sandbox"]["original"]["all_correct"] is False,
            "original residual not established")
    for key in ("corrected", "corrected_extra_invalid_types"):
        observation = technical["sandbox"][key]
        require(observation["status"] == "completed" and observation["all_correct"] is True
                and observation["test_count"] == observation["match_count"] > 0, "correction evidence failed")
    require(technical["sandbox"]["deterministic_reruns"] is True, "deterministic evidence missing")
    return {
        "schema_version": "p16_single_correction_proposal_v1",
        "item_id": draft["item_id"], "position": 10, "family_id": draft["family_id"],
        "prompt_sha256": draft["prompt_sha256"],
        "error_family": draft["error_family"], "explanation": draft["explanation"],
        "rule": "Check membership; return the exact distinct invalid-input response before formatting a successful lookup.",
        "applicability": draft["applicability"], "boundary": draft["boundary"],
        "corrected_code": (directory / "correction.py").read_text(encoding="utf-8"),
        "examples": examples(),
        "evidence": {"technical_review_sha256": technical["review_sha256"],
                     "blind_history_audit_sha256": history["audit_sha256"],
                     "review_packet_file_sha256": sha256_file(directory / "review_status.json")},
        "scope_limits": packet["limitations"],
        "independent_source_task_count": 1,
    }


def review_template(proposal_hash):
    return {"schema_version": "p16_single_correction_final_review_v1",
            "proposal_sha256": proposal_hash, "decision": "pending",
            "reviewer": "", "human_attestation": False,
            "manual_semantic_and_cross_history": "pending", "reason": ""}


def record(value, review=None):
    proposal_hash = canonical_sha256(value)
    review = review_template(proposal_hash) if review is None else review
    require(set(review) == set(review_template(proposal_hash)), "unexpected final review fields")
    require(review["schema_version"] == "p16_single_correction_final_review_v1"
            and review["proposal_sha256"] == proposal_hash, "review refers to a different proposal")
    require(review["decision"] in ("pending", "approved", "rejected"), "invalid review decision")
    require(review["manual_semantic_and_cross_history"] in ("pending", "passed", "failed"),
            "invalid semantic review status")
    require(type(review["human_attestation"]) is bool, "human attestation must be boolean")
    require(isinstance(review["reviewer"], str) and isinstance(review["reason"], str), "invalid reviewer fields")
    if review["decision"] != "pending":
        require(review["human_attestation"] is True and review["reviewer"].strip()
                and review["reason"].strip(), "final decision requires recorded human attestation and reason")
    admitted = review["decision"] == "approved"
    if admitted:
        require(review["manual_semantic_and_cross_history"] == "passed", "semantic review is not passed")
    result = {"schema_version": "p16_single_correction_record_v1", "proposal": value,
              "proposal_sha256": proposal_hash, "final_review": review,
              "status": "accepted_single_correction" if admitted else
                        "rejected" if review["decision"] == "rejected" else "ready_for_final_review",
              "correction_admitted": admitted, "study_pool_certified": False,
              "training_authorized": False,
              "approval_limit": "Recorded reviewer attestation only; no identity authentication or pool/training authorization."}
    result["record_sha256"] = canonical_sha256(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--review-template", type=Path)
    args = parser.parse_args()
    if args.review_template:
        require(args.output.resolve() != args.review_template.resolve(), "output paths must differ")
    for path in (args.output, args.review_template):
        if path is not None:
            require(not path.exists(), "refusing to overwrite an existing artifact")
    value = proposal()
    result = record(value, read(args.review) if args.review else None)
    if args.review_template:
        write_new_json(args.review_template, review_template(result["proposal_sha256"]))
    write_new_json(args.output, result)
    print(json.dumps({"status": result["status"], "proposal_sha256": result["proposal_sha256"],
                      "correction_admitted": result["correction_admitted"], "training_authorized": False}))


if __name__ == "__main__":
    main()
