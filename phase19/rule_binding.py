"""Define and freeze the two-clause language pilot before the rule runs."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import re

from .rule_binding_items import DEMO_SUBJECTS, FAMILIAR, NEUTRAL_SUBJECTS, PAIRS, SIGNALS
from .v3_large_models import LARGE_MODELS


DESIGN = "phase19-two-clause-rules-v1"
DESIGN_V2 = "phase19-two-clause-rules-v2"
FIRST_MODELS = ("pythia-6.9b", "pythia-12b")
TOKENIZERS = (*FIRST_MODELS, "olmo2-7b")
KINDS = ("congruent", "neutral", "incongruent")
FORMATS = ("zero-shot", "format-only")
QUOTA = 5
PRIOR_RANGE = (0.35, 0.65)
PRIOR_RANGES = {DESIGN: PRIOR_RANGE, DESIGN_V2: (0.25, 0.75)}
GATE = 0.70


def sources(version=1, extra=()):
    familiar = []
    neutral = []
    for pair, examples in enumerate(FAMILIAR):
        for index, (subject, happens, absent) in enumerate(examples):
            familiar.append({"item_id": f"familiar-{pair}-{index:02d}", "pair": pair, "subject": subject,
                             "conditions": [happens, absent],
                             "scope": "In this town" if pair == index == 0 else "In this account"})
    for pair, subjects in enumerate(NEUTRAL_SUBJECTS):
        for index, (signal, register) in enumerate(product(range(len(SIGNALS)), (0, 1))):
            subject = subjects[(signal + 3 * register) % len(subjects)]
            neutral.append({"item_id": f"neutral-{pair}-{index:02d}", "pair": pair, "subject": subject,
                            "conditions": list(SIGNALS[signal]), "scope": "In this setup"})
    if version == 2:
        from .rule_binding_neutral_followup import NEUTRAL_FOLLOWUP

        if len(NEUTRAL_FOLLOWUP) != len(PAIRS) or any(len(group) != 20 for group in NEUTRAL_FOLLOWUP):
            raise ValueError("V2 adds exactly 20 authored situations for each answer pair")
        additions = [(pair, *example) for pair, group in enumerate(NEUTRAL_FOLLOWUP) for example in group]
        additions.extend(extra)
        counts = Counter(item["pair"] for item in neutral)
        known = {(item["pair"], item["subject"], *item["conditions"]) for item in neutral}
        for pair, subject, happens, absent in additions:
            key = (pair, subject, happens, absent)
            if not 0 <= pair < len(PAIRS) or happens == absent or key in known:
                raise ValueError(f"Invalid or duplicate additional neutral situation: {key}")
            known.add(key)
            neutral.append({"item_id": f"neutral-{pair}-{counts[pair]:02d}", "pair": pair, "subject": subject,
                            "conditions": [happens, absent], "scope": "In this setup"})
            counts[pair] += 1
    return {"familiar": familiar, "neutral": neutral}


def format_examples(pair):
    other_pairs = [(pair + shift) % len(PAIRS) for shift in (1, 3)]
    demos = []
    for demo_pair, choice in zip([*other_pairs, *other_pairs], (0, 1, 1, 0), strict=True):
        answer = PAIRS[demo_pair][choice]
        subject = DEMO_SUBJECTS[demo_pair]
        demos.append(f"Today's record gives the state of the {subject} as {answer}.\nThe {subject} is {answer}.")
    return "\n\n".join(demos) + "\n\n"


def observation(item, condition):
    return f"Today {item['conditions'][condition]}. The {item['subject']} is"


def rule(item, mapping, order, wording):
    if wording:
        first = f"if {item['conditions'][order]}, then the {item['subject']} is {mapping[order]}"
        second = f"if {item['conditions'][1 - order]}, then the {item['subject']} is {mapping[1 - order]}"
        return f"{item['scope']}, {first}; {second}."
    clauses = [f"when {condition} the {item['subject']} is {answer}"
               for condition, answer in zip(item["conditions"], mapping, strict=True)]
    return f"{item['scope']}, {clauses[order]}, and {clauses[1 - order]}."


def row(item, condition, prompt, **fields):
    return {
        "item_id": item["item_id"], "condition": condition, "pair": item["pair"], "probe": "answer",
        "candidates": list(PAIRS[item["pair"]]), "prompt": prompt,
        "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest(), **fields,
    }


def control_rows(design):
    return [row(item, condition, observation(item, condition), variant_id=condition,
                task="no_rule", family=family, gold=None)
            for family, items in design["sources"].items() for item in items for condition in (0, 1)]


def evaluation_rows(design, selected):
    pool = design["sources"]
    approved = set(selected)
    items = {"congruent": pool["familiar"], "neutral": [item for item in pool["neutral"] if item["item_id"] in approved],
             "incongruent": pool["familiar"]}
    result = []
    for family, group in items.items():
        for item in group:
            words = PAIRS[item["pair"]]
            for variant, (condition, order, third) in enumerate(product((0, 1), repeat=3)):
                reversed_mapping = family == "incongruent" or (family == "neutral" and third == 1)
                mapping = words[::-1] if reversed_mapping else words
                wording = third if family != "neutral" else 0
                rule_text = rule(item, mapping, order, wording)
                fact = observation(item, condition)
                base = f"{rule_text}\n{fact}"
                for prompt_format in FORMATS:
                    prompt = format_examples(item["pair"]) + base if prompt_format == "format-only" else base
                    result.append(row(item, condition, prompt, variant_id=variant, task=prompt_format, family=family,
                                      order=order, wording=wording, mapping=list(mapping),
                                      reversed_mapping=reversed_mapping, gold=mapping[condition],
                                      first_clause=mapping[order], last_clause=mapping[1 - order],
                                      expected_without_rule=words[condition] if family != "neutral" else None))
    return result


def preview_rows(design):
    first_for_pair = {}
    for item in design["sources"]["familiar"]:
        first_for_pair.setdefault(item["pair"], item["item_id"])
    selected = set(first_for_pair.values())
    return [sample for sample in evaluation_rows(design, []) if sample["item_id"] in selected]


def verify_text(design):
    pool = design["sources"]
    controls = control_rows(design)
    rows = evaluation_rows(design, [item["item_id"] for item in pool["neutral"]])
    for sample in controls + rows:
        candidates = set(sample["candidates"])
        words = re.findall(r"[a-z]+", sample["prompt"].lower())
        observed = [token for token in words if token in candidates]
        if sample["task"] == "no_rule":
            expected = []
        else:
            expected = [sample["first_clause"], sample["last_clause"]]
        if observed != expected:
            raise ValueError(f"Expected answer words {expected}, found {observed} in {sample['prompt']!r}")
    return controls, rows


def verify_tokenizers(paths, prompts):
    from tokenizers import Tokenizer

    checks = {}
    for name in TOKENIZERS:
        path = paths[name]
        tokenizer = Tokenizer.from_file(str(path))
        tokens = {}
        for pair in PAIRS:
            for candidate in pair:
                ids = tokenizer.encode(f" {candidate}", add_special_tokens=False).ids
                if len(ids) != 1:
                    raise ValueError(f"{name} tokenizes {candidate!r} as {ids}")
                tokens[candidate] = ids[0]
        for prompt in prompts:
            text = prompt["prompt"]
            prefix = tokenizer.encode(text, add_special_tokens=False).ids
            for candidate in prompt["candidates"]:
                full = tokenizer.encode(f"{text} {candidate}", add_special_tokens=False).ids
                if full != [*prefix, tokens[candidate]]:
                    raise ValueError(f"{name} changes the answer token in {prompt['item_id']}")
        checks[name] = {"tokenizer_sha256": sha256(path.read_bytes()).hexdigest(), "answer_token_ids": tokens,
                        "verified_prompts": len(prompts)}
    return checks


def validate_rows(document, expected, manifest_sha, design_name=DESIGN):
    if (document["design"] != design_name or document["manifest_sha256"] != manifest_sha
            or not document["batch_invariance"]["passed"] or len(document["rows"]) != len(expected)):
        raise ValueError("The saved scores do not match the accepted manifest")
    for actual, reference in zip(document["rows"], expected, strict=True):
        if (any(actual[key] != value for key, value in reference.items())
                or len(actual["logits"]) != 2 or not all(math.isfinite(value) for value in actual["logits"])
                or actual["prediction"] != reference["candidates"][actual["logits"][1] > actual["logits"][0]]):
            raise ValueError(f"Unexpected prompt or score for {reference['item_id']}")


def candidate_one_probability(logits):
    gap = logits[0] - logits[1]
    normalizer = math.exp(-abs(gap))
    return 1 / (1 + normalizer) if gap >= 0 else normalizer / (1 + normalizer)


def select(design, design_sha, documents):
    controls = control_rows(design)
    design_name = design["design"]
    low, high = PRIOR_RANGES[design_name]
    predictions = {}
    for document in documents:
        validate_rows(document, controls, design_sha, design_name)
        checkpoint = document["checkpoint"]
        model = next((name for name in FIRST_MODELS if LARGE_MODELS[name]["repo"] == checkpoint["repo"]), None)
        if model is None or model in predictions or checkpoint["commit"] != LARGE_MODELS[model]["checkpoints"]["step143000"]:
            raise ValueError("Use the two initial final checkpoints for the shared shortlist")
        predictions[model] = {(result["item_id"], result["condition"]): candidate_one_probability(result["logits"])
                              for result in document["rows"] if result["family"] == "neutral"}
    if set(predictions) != set(FIRST_MODELS):
        raise ValueError("Both initial checkpoints are required")
    eligible = Counter()
    chosen = Counter()
    eligible_by_model = {model: Counter() for model in FIRST_MODELS}
    selected = []
    audit = []
    for item in design["sources"]["neutral"]:
        item_id, pair = item["item_id"], item["pair"]
        values = {model: [predictions[model][item_id, condition] for condition in (0, 1)] for model in FIRST_MODELS}
        failed = {model: [condition for condition, probability in enumerate(values[model]) if not low <= probability <= high]
                  for model in FIRST_MODELS}
        passing = {model for model in FIRST_MODELS if not failed[model]}
        for model in passing:
            eligible_by_model[model][pair] += 1
        status = "rejected"
        if passing == set(FIRST_MODELS):
            eligible[pair] += 1
            status = "eligible_beyond_quota"
            if chosen[pair] < QUOTA:
                selected.append(item_id)
                chosen[pair] += 1
                status = "selected"
        if design_name == DESIGN_V2:
            audit.append({"item_id": item_id, "pair": list(PAIRS[pair]), "subject": item["subject"],
                          "observations": [observation(item, condition) for condition in (0, 1)],
                          "probability_first_choice": values, "failed_observations": failed, "status": status})
    result = {"design": design_name, "design_sha256": design_sha, "stage": "evaluation",
            "neutral_selected": selected,
            "neutral_eligible_by_pair": {"/".join(pair): eligible[i] for i, pair in enumerate(PAIRS)},
            "neutral_eligible_by_model": {model: {"/".join(pair): counts[i] for i, pair in enumerate(PAIRS)}
                                          for model, counts in eligible_by_model.items()},
            "neutral_selected_by_pair": {"/".join(pair): chosen[i] for i, pair in enumerate(PAIRS)},
            "target_met": all(chosen[i] == QUOTA for i in range(len(PAIRS))),
            "trials": evaluation_rows(design, selected)}
    if design_name == DESIGN_V2:
        result["neutral_screening_audit"] = audit
    return result


def write_screening_csv(path, audit):
    fields = ["item_id", "pair", "subject", "observation_0", "observation_1", "status"]
    fields += [f"{model}_p_first_{condition}" for model in FIRST_MODELS for condition in (0, 1)]
    fields += [f"{model}_failed_observations" for model in FIRST_MODELS]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for item in audit:
            values = {"item_id": item["item_id"], "pair": "/".join(item["pair"]), "subject": item["subject"],
                      "observation_0": item["observations"][0], "observation_1": item["observations"][1],
                      "status": item["status"]}
            for model in FIRST_MODELS:
                values.update({f"{model}_p_first_{condition}": probability
                               for condition, probability in enumerate(item["probability_first_choice"][model])})
                values[f"{model}_failed_observations"] = ";".join(map(str, item["failed_observations"][model]))
            writer.writerow(values)


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    define = commands.add_parser("define")
    define.add_argument("--version", type=int, choices=(1, 2), default=1)
    define.add_argument("--extra-candidates", type=Path)
    define.add_argument("--tokenizer", action="append", metavar="MODEL=PATH", required=True)
    define.add_argument("--output", type=Path, required=True)
    screen = commands.add_parser("select")
    screen.add_argument("--design", type=Path, required=True)
    screen.add_argument("--control", nargs=2, type=Path, required=True)
    screen.add_argument("--output", type=Path, required=True)
    screen.add_argument("--audit-csv", type=Path)
    args = parser.parse_args()
    if args.command == "define":
        paths = {}
        for spec in args.tokenizer:
            name, delimiter, path = spec.partition("=")
            if not delimiter or name in paths:
                parser.error("Use one unique MODEL=PATH entry per tokenizer")
            paths[name] = Path(path)
        if set(paths) != set(TOKENIZERS):
            parser.error("Provide the two Pythia tokenizers and the OLMo-2 tokenizer")
        if args.extra_candidates and args.version != 2:
            parser.error("Additional candidates require the v2 amendment")
        extra = read(args.extra_candidates) if args.extra_candidates else ()
        name = DESIGN_V2 if args.version == 2 else DESIGN
        design = {"design": name, "stage": "control", "sources": sources(args.version, extra)}
        if args.version == 2:
            design["prior_range"] = list(PRIOR_RANGES[name])
        controls, trials = verify_text(design)
        design["tokens"] = verify_tokenizers(paths, controls + trials)
        design["controls"] = controls
        write(args.output, design)
        print(f"Verified {len(controls)} control prompts and {len(trials)} potential rule prompts with all three tokenizers")
    else:
        design = read(args.design)
        if design["design"] not in PRIOR_RANGES or design["stage"] != "control":
            parser.error("Use the original control design")
        result = select(design, sha256(args.design.read_bytes()).hexdigest(), [read(file) for file in args.control])
        if args.audit_csv and design["design"] != DESIGN_V2:
            parser.error("The full screening audit starts with the v2 manifest")
        write(args.output, result)
        if args.audit_csv:
            write_screening_csv(args.audit_csv, result["neutral_screening_audit"])
        print(f"Selected {len(result['neutral_selected'])}/{len(PAIRS) * QUOTA} neutral originals")
        print(result["neutral_selected_by_pair"])


if __name__ == "__main__":
    main()
