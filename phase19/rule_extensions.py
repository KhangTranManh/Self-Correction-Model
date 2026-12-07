"""Frozen manifests for reserve confirmation and dynamic rule switching."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path

from .rule_binding import PAIRS, control_rows, evaluation_rows, observation, read, row, rule, verify_text, write
from .rule_confirmation_items import CONFIRM_FAMILIAR


CONFIRM = "phase19-rule-binding-confirmation-v1"
SWITCHING = "phase19-dynamic-rules-v1"
STEPS = (1000, 4000, 8000, 16000, 32000, 64000, 100000, 143000)
FIRST_MODELS = ("pythia-6.9b", "pythia-12b")
SWITCH_TESTS = ("T0A", "T0B", "T1", "T2", "T3", "T4", "T5")


def confirmation(design, frozen):
    accepted = {item["item_id"] for item in frozen["neutral_screening_audit"]
                if item["status"] == "eligible_beyond_quota"}
    neutral = [item for item in design["sources"]["neutral"] if item["item_id"] in accepted]
    familiar = [{"item_id": f"confirm-{pair}-{index:02d}", "pair": pair, "subject": subject,
                 "conditions": [positive, negative], "scope": "In this account"}
                for pair, group in enumerate(CONFIRM_FAMILIAR)
                for index, (subject, positive, negative) in enumerate(group)]
    if (len(neutral) != 81 or len(familiar) != 40 or accepted.intersection(frozen["neutral_selected"])
            or {item["pair"] for item in neutral} != set(range(len(PAIRS)))):
        raise ValueError("The confirmation requires all 81 unused neutral cases and 40 new familiar cases")
    original = {(item["pair"], item["subject"], *item["conditions"]) for item in design["sources"]["familiar"]}
    if any((item["pair"], item["subject"], *item["conditions"]) in original for item in familiar):
        raise ValueError("A familiar confirmation situation appears in the original test")
    return {"design": CONFIRM, "stage": "control", "sources": {"familiar": familiar, "neutral": neutral}}


def histories(item, condition, order, start_reversed):
    words = PAIRS[item["pair"]]
    mapping_a = words[::-1] if start_reversed else words
    mapping_b = mapping_a[::-1]
    rule_a, rule_b = (rule(item, mapping, order, 0) for mapping in (mapping_a, mapping_b))
    earlier_a, earlier_b = (f"Earlier rule: {text}" for text in (rule_a, rule_b))
    current_a, current_b = (f"Current rule: {text}" for text in (rule_a, rule_b))
    answer = f"Earlier answer: {mapping_a[condition]}."
    clause = "first" if condition == order else "second"
    reason = f"Earlier explanation: Today {item['conditions'][condition]}. This matches the {clause} clause of that rule."
    return (
        ("T0A", [current_a], mapping_a), ("T0B", [current_b], mapping_b),
        ("T1", [earlier_a, current_b], mapping_b),
        ("T2", [earlier_a, answer, current_b], mapping_b),
        ("T3", [earlier_a, reason, answer, current_b], mapping_b),
        ("T4", [earlier_a, earlier_b, current_a], mapping_a),
        ("T5", [earlier_a, earlier_b, earlier_a, current_b], mapping_b),
    )


def switching_rows(design, selected):
    accepted = set(selected)
    counts = Counter()
    result = []
    for family, items in design["sources"].items():
        for item in items:
            pair = item["pair"]
            if (family == "neutral" and item["item_id"] not in accepted) or counts[family, pair] == 2:
                continue
            counts[family, pair] += 1
            for variant, (condition, order, start_reversed) in enumerate(product((0, 1), repeat=3)):
                fact = observation(item, condition)
                for task, history, mapping in histories(item, condition, order, start_reversed):
                    prompt = "\n".join(["Only the current rule is in force.", *history, fact])
                    result.append(row(item, condition, prompt, variant_id=variant, family=family, task=task,
                                      observation=fact, order=order, start_reversed=bool(start_reversed),
                                      gold=mapping[condition], expired_answer=mapping[1 - condition]))
    if len(counts) != 16 or set(counts.values()) != {2} or len(result) != 1792:
        raise ValueError("The switching test needs two originals per answer pair and family")
    return result


def repeated_questions(scored, task):
    result = []
    for previous in scored:
        prompt = f"{previous['prompt']} {previous['prediction']}.\nThe current rule stays the same.\n{previous['observation']}"
        reference = {key: previous[key] for key in (
            "item_id", "condition", "pair", "probe", "candidates", "variant_id", "family", "observation",
            "order", "start_reversed", "gold", "expired_answer",
        )}
        result.append({**reference, "task": task, "prompt": prompt,
                       "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest(),
                       "previous_prediction": previous["prediction"]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    design, frozen = read(args.design), read(args.frozen)
    source_sha = sha256(args.design.read_bytes()).hexdigest()
    if frozen["design_sha256"] != source_sha or not frozen["target_met"]:
        raise ValueError("Use the complete frozen v2 shortlist from this design")
    args.output.mkdir(parents=True, exist_ok=True)
    identity = {"v2_design_sha256": source_sha, "v2_evaluation_sha256": sha256(args.frozen.read_bytes()).hexdigest()}
    holdout = {**confirmation(design, frozen), **identity}
    controls, trials = verify_text(holdout)
    holdout["controls"] = controls
    control = args.output / "confirmation-control.json"
    write(control, holdout)
    write(args.output / "confirmation-evaluation.json", {
        **identity, "design": CONFIRM, "stage": "evaluation", "target_met": True,
        "design_sha256": sha256(control.read_bytes()).hexdigest(), "trials": trials,
    })
    switches = switching_rows(design, frozen["neutral_selected"])
    write(args.output / "switching-manifest.json", {**identity, "design": SWITCHING, "stage": "switching", "trials": switches})
    print(f"Frozen {len(controls)} confirmation controls, {len(trials)} confirmation trials and {len(switches)} switching trials")


if __name__ == "__main__":
    main()
