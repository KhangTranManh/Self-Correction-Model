"""One-rule CPU wiring smoke test, not model inference or a certified study pool."""

import argparse
import json

import build_a0_single_correction_record as builder
from colab_a0_discovery import canonical_sha256, write_new_json
from validate_recovery_first_cpu import render_prompt_patch


RULE_ID = "distinct_invalid_lookup_v1"
TOKEN_BUDGET = 160


def load_accepted(path):
    saved = builder.read(path)
    expected = builder.record(builder.proposal(), saved["final_review"])
    builder.require(saved == expected, "saved record or current evidence changed")
    builder.require(saved["correction_admitted"] is True, "correction is not admitted")
    value = saved["proposal"]
    return saved["record_sha256"], {
        RULE_ID: {
            "version": 1,
            "applicability_trigger": value["applicability"],
            "non_applicability_boundary": value["boundary"],
            "rule": value["rule"],
            "permitted_action": "output_contract_reminder",
        }
    }


def retrieve(memory, contract, token_budget=TOKEN_BUDGET):
    # Explicit caller-supplied contract metadata, never inferred from a verdict.
    eligible = (
        contract.get("task_kind") == "finite_lookup"
        and contract.get("missing_response") == "distinct_exact_response"
        and contract.get("key_normalization") == "exact"
    )
    ids = [RULE_ID] if eligible else []
    patch = render_prompt_patch(memory, ids)
    tokens = len(patch.split())  # CPU whitespace accounting, not model tokens.
    if tokens > token_budget:
        return {"retrieved_rule_ids": [], "prompt_patch": "",
                "prompt_patch_sha256": canonical_sha256(""),
                "whitespace_token_count": 0, "reason": "budget_rejection"}
    return {"retrieved_rule_ids": ids, "prompt_patch": patch,
            "prompt_patch_sha256": canonical_sha256(patch),
            "whitespace_token_count": tokens,
            "reason": "explicit_contract_match" if ids else "outside_or_unknown_contract"}


def run():
    source_hash, memory = load_accepted(builder.DIRECTORY / "correction_record_final_v1.json")
    fixtures = [
        ("synthetic_lookup_contract", "finite_lookup", "distinct_exact_response", "exact", True),
        ("synthetic_other_domain_lookup", "finite_lookup", "distinct_exact_response", "exact", True),
        ("missing_value_intentionally_formatted", "finite_lookup", "formatted_default", "exact", False),
        ("casefold_contract_not_supported", "finite_lookup", "distinct_exact_response", "casefold", False),
        ("unknown_normalization", "finite_lookup", "distinct_exact_response", None, False),
        ("unrelated_sorting", "sorting", None, None, False),
    ]
    rows = []
    for name, kind, missing, normalization, expected in fixtures:
        contract = {"task_kind": kind, "missing_response": missing,
                    "key_normalization": normalization}
        observation = retrieve(memory, contract)
        builder.require(bool(observation["retrieved_rule_ids"]) is expected,
                        "retrieval boundary failed")
        builder.require(observation == retrieve(memory, contract), "nondeterministic retrieval")
        builder.require(not observation["prompt_patch"] or
                        "def identify_weapon" not in observation["prompt_patch"],
                        "candidate code must not be placed in the rule patch")
        rows.append({"fixture": name, "contract": contract,
                     "expected_retrieval": expected, **observation})
    result = {
        "schema_version": "p16_single_rule_cpu_smoke_v1",
        "accepted_record_sha256": source_hash,
        "memory": memory, "top_k": 1, "whitespace_token_budget": TOKEN_BUDGET,
        "fixture_provenance": "new synthetic wiring fixtures, not independent study tasks",
        "rows": rows, "checks_passed": len(rows),
        "deterministic_reruns": True,
        "claims": {"model_inference_executed": False, "model_improvement_measured": False,
                   "weights_changed": False, "study_pool_certified": False,
                   "gpu_execution_authorized": False},
        "limitation": "Caller supplies explicit contract metadata; this does not validate natural-language task classification or model compliance with the patch.",
    }
    result["report_sha256"] = canonical_sha256(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=builder.Path, required=True)
    args = parser.parse_args()
    builder.require(not args.output.exists(), "refusing to overwrite an existing artifact")
    result = run()
    write_new_json(args.output, result)
    print(json.dumps({"checks_passed": result["checks_passed"],
                      "model_inference_executed": False, "report_sha256": result["report_sha256"]}))


if __name__ == "__main__":
    main()
