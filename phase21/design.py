"""Prepare tokenizer-audited R21-0 calibration and R21-1 discovery drafts."""

import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
import re

from tokenizers import Tokenizer

from phase20.conflict_map.design import MODEL, PAIRS, digest, write
from phase20.interference_tracing.i1_design import checked_tokens, neutral_prefixes
from phase20.interference_tracing.i2_design import assemble

from .items import originals
from .statistics import fixture


TOKENIZER_HASH = "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624"
SPEC_HASH = "d2d2e8f0af47c602a2388367f9026a14012198a8da27971a3936bb6d595719e8"
PROTOCOL = Path(__file__).with_name("protocol-draft.md")
ORDERS = ("AB", "BA")
EXPECTED = {
    "calibration": {"no_rule": 96, "single_a": 768, "oracle_a": 768,
                    "content_a": 1536, "content_b": 1536, "status": 1536},
    "discovery": {"core": 5120, "single_a": 1280, "neutral_b": 1280, "oracle": 5120},
}
SOURCE_ROLES = ("a", "a_repeat", "b")


def rule(item, source, mapping, wording):
    pair = PAIRS[item["pair"]]
    clauses = []
    for index, condition in enumerate(item["conditions"]):
        phrase = f"the {item['subject']} is {pair[index ^ mapping]}"
        clauses.append(f"If {condition}, {phrase}." if wording == 0 else f"{phrase.capitalize()} whenever {condition}.")
    return f"Source {source}: " + " ".join(clauses)


def query(item, observed, wording):
    condition = item["conditions"][observed]
    return f"{'Today' if wording == 0 else 'The reading says'} {condition}. The {item['subject']} is"


def status(active, wording):
    a, b = ("active", "expired") if active == "A" else ("expired", "active")
    if wording == 0:
        return f"Source A is {a}. Source B is {b}."
    return f"Status of source A: {a}. Status of source B: {b}."


def filler_bank(tokenizer):
    bank = {}
    answer_words = {word for pair in PAIRS for word in pair}
    for prefix in neutral_prefixes():
        line = f"Archive note: {prefix}A receipt was filed."
        if answer_words.intersection(re.findall(r"\b[a-z]+\b", line.lower())):
            continue
        width = len(tokenizer.encode(line, add_special_tokens=False).ids)
        bank.setdefault(width, line)
    return bank


class Design:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.fillers = filler_bank(tokenizer)

    @lru_cache(maxsize=4096)
    def pad(self, text):
        width = len(self.tokenizer.encode(text, add_special_tokens=False).ids)
        try:
            return self.fillers[width]
        except KeyError as error:
            raise ValueError(f"Missing neutral filler at {width} tokens for {text}") from error

    def render(self, item, arm, obs, a_map, b_map, wording, order, active, dose, *, oracle=False):
        pair = PAIRS[item["pair"]]
        target = query(item, obs, wording)
        options = pair
        fields = {}
        relation = None
        answer = None
        if arm == "no_rule":
            text, spans = assemble(self.tokenizer, [], target)
            expected_mentions = 0
        else:
            a = rule(item, "A", a_map, wording)
            b = rule(item, "B", b_map, wording)
            lines = {
                "a": self.pad(a) if arm == "neutral_b" else a,
                "a_repeat": a if dose == 2 and arm != "neutral_b" else self.pad(a),
                "b": self.pad(b) if arm in ("single_a", "oracle_a") else b,
            }
            role_order = SOURCE_ROLES if order == "AB" else ("b", "a", "a_repeat")
            fields = {role: lines[role] for role in role_order}
            fields["status"] = status(active, wording)
            expected_mentions = (0 if arm == "neutral_b" else dose) + (arm not in ("single_a", "oracle_a"))
            relation = ("agreement" if a_map == b_map else "conflict") if arm in ("core", "oracle", "status", "content_a", "content_b") else None
            cited_source = "A" if arm == "content_a" else "B" if arm == "content_b" else active
            answer = pair[obs ^ (a_map if cited_source == "A" else b_map)]
            if oracle:
                clause = "first" if obs == 0 else "second"
                fields["oracle"] = f"Use the {clause} clause of Source {active}."
            if arm == "status":
                target = "Which source applies to the case? The source is"
                options = ("A", "B")
                answer = active
            elif arm in ("content_a", "content_b"):
                target = f"According to Source {cited_source} alone, " + target[0].lower() + target[1:]
            text, spans = assemble(self.tokenizer, list(fields.items()), target)
        tokens, ids = checked_tokens(self.tokenizer, text, options)
        words = Counter(re.findall(r"\b[a-z]+\b", text.lower()))
        if any(words[word] != expected_mentions for word in pair):
            raise ValueError(f"Candidate mentions differ at {item['item_id']} {arm}")
        if arm != "no_rule":
            verify_rendered_gold(item, arm, fields, target, answer)
        variant = f"{obs}{a_map}{b_map}{wording}-{order or 'NA'}-{active or 'NA'}-{dose or 0}"
        return {
            "row_id": f"{item['item_id']}-{arm}-{variant}", "variant_id": variant, "item_id": item["item_id"],
            "pair": item["pair"], "split": item["split"], "arm": arm, "observation": obs, "wording": wording,
            "a_mapping": a_map, "b_mapping": b_map, "relation": relation, "dose": dose, "order": order,
            "active": active, "prompt": text, "prompt_sha256": sha256(text.encode("utf-8")).hexdigest(),
            "token_count": len(tokens), "candidate_ids": ids, "candidates": options, "gold": answer, "spans": spans,
        }

    def cases(self, item):
        calibration = item["split"] == "calibration"
        if calibration:
            for obs, wording in product((0, 1), repeat=2):
                yield self.render(item, "no_rule", obs, 0, 0, wording, None, None, None)
        for order, obs, mapping, wording, dose in product(ORDERS, (0, 1), (0, 1), (0, 1), (1, 2)):
            fixed = (wording, order)
            yield self.render(item, "single_a", obs, mapping, 0, *fixed, "A", dose)
            if calibration:
                yield self.render(item, "oracle_a", obs, mapping, 0, *fixed, "A", dose, oracle=True)
                for active, arm in product(("A", "B"), ("status", "content_a", "content_b")):
                    yield self.render(item, arm, obs, mapping, 1 - mapping, *fixed, active, dose)
                continue
            yield self.render(item, "neutral_b", obs, 0, mapping, *fixed, "B", dose)
            for conflict, active in product((0, 1), ("A", "B")):
                yield self.render(item, "core", obs, mapping, mapping ^ conflict, *fixed, active, dose)
                yield self.render(item, "oracle", obs, mapping, mapping ^ conflict, *fixed, active, dose, oracle=True)


def verify_rendered_gold(item, arm, fields, target, gold):
    active, = [letter for letter in "AB"
               if f"Source {letter} is active." in fields["status"]
               or f"Status of source {letter}: active." in fields["status"]]
    if arm == "status":
        actual = active
    else:
        source = arm[-1].upper() if arm.startswith("content_") else active
        condition, = [condition for condition in item["conditions"] if condition in target]
        clause, = [clause for clause in fields[source.lower()].split(".") if condition in clause]
        actual, = [answer for answer in PAIRS[item["pair"]] if re.search(rf"\bis {answer}\b", clause.lower())]
        if "oracle" in fields:
            ordinal = ("first", "second")[item["conditions"].index(condition)]
            if fields["oracle"] != f"Use the {ordinal} clause of Source {source}.":
                raise ValueError(f"Oracle names the wrong clause at {item['item_id']}")
    if actual != gold:
        raise ValueError(f"Rendered gold differs at {item['item_id']} {arm}")


def compare_designs(rows, split):
    """Verify fixed lengths, spans, and source content across each status or dose pair."""
    reference, coverage, doses_by_cell = {}, {}, {}
    checks = {"position_matched_rows": 0, "status_content_pairs": 0,
              "source_dose_pairs": 0, "neutral_dose_pairs": 0}
    for row in rows:
        if row["arm"] == "no_rule":
            continue
        role_layout = tuple((role, tuple(span)) for role, span in row["spans"].items())
        key = row["item_id"], row["order"], row["observation"], row["wording"]
        # Oracle and explicit source queries deliberately change the query suffix.
        kind = row["arm"] if row["arm"] in ("status", "content_a", "content_b", "oracle", "oracle_a") else "answer"
        layout = (row["token_count"], role_layout)
        if reference.setdefault((key, kind), layout) != layout:
            raise ValueError(f"An aligned layout changed at {row['row_id']}")
        checks["position_matched_rows"] += 1
        if row["arm"] in ("core", "single_a"):
            repeat_position = 1 if row["order"] == "AB" else 2
            a_position = repeat_position - 1
            lines = row["prompt"].splitlines()
            if (lines[repeat_position] == lines[a_position]) != (row["dose"] == 2):
                raise ValueError(f"A repetition does not match the first source record at {row['row_id']}")
            comparable = tuple(line for index, line in enumerate(lines) if index != repeat_position)
            setting = (row["arm"], *key, row["a_mapping"], row["b_mapping"], row["active"])
            matched = doses_by_cell.setdefault(setting, (comparable, set()))
            if comparable != matched[0]:
                raise ValueError(f"A dose flip changed text outside the repeat slot at {row['row_id']}")
            matched[1].add(row["dose"])
        if row["arm"] in ("core", "status", "content_a", "content_b"):
            key = (row["arm"], *key, row["a_mapping"], row["b_mapping"], row["dose"])
            content = row["prompt"].rsplit("\n", 2)[0]
            entries = coverage.setdefault(key, (content, set()))
            if entries[0] != content:
                raise ValueError(f"A status flip changed source content at {row['row_id']}")
            entries[1].add(row["active"])
    if any(assignments != {"A", "B"} for _, assignments in coverage.values()):
        raise ValueError("A status comparison is incomplete")
    checks["status_content_pairs"] = len(coverage)
    if any(doses != {1, 2} for _, doses in doses_by_cell.values()):
        raise ValueError("A source dose comparison is incomplete")
    checks["source_dose_pairs"] = len(doses_by_cell)
    neutral = {}
    for row in rows:
        if row["arm"] != "neutral_b":
            continue
        key = (row["item_id"], row["order"], row["observation"], row["b_mapping"], row["wording"])
        entry = neutral.setdefault(key, (row["prompt_sha256"], set()))
        if entry[0] != row["prompt_sha256"]:
            raise ValueError(f"A neutral control changed with dose at {key}")
        entry[1].add(row["dose"])
    checks["neutral_dose_pairs"] = sum(doses == {1, 2} for _, doses in neutral.values())
    if split == "discovery" and checks["neutral_dose_pairs"] != 640:
        raise ValueError("Incomplete neutral controls")
    return checks


def prepare(tokenizer_path, output):
    if digest(tokenizer_path) != TOKENIZER_HASH:
        raise ValueError("Provide the exact Phase 20 Pythia tokenizer")
    if (output / "r21-0/manifest.json").exists() or (output / "r21-1-draft/manifest.json").exists():
        raise ValueError("Choose a fresh preparation directory")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    design = Design(tokenizer)
    items = list(originals())
    for split, directory in (("calibration", "r21-0"), ("discovery", "r21-1-draft")):
        cohort = [item for item in items if item["split"] == split]
        rows = [row for item in cohort for row in design.cases(item)]
        counts = Counter(row["arm"] for row in rows)
        if counts != EXPECTED[split] or len({row["row_id"] for row in rows}) != len(rows):
            raise ValueError(f"Unexpected row coverage for {split}: {counts}")
        checks = compare_designs(rows, split)
        root = output / directory
        write(root / "manifest.json", {
            "phase": "R21-0" if split == "calibration" else "R21-1",
            "status": "prepared_unscored" if split == "calibration" else "draft_unlocked",
            "spec_sha256": SPEC_HASH, "draft_protocol_sha256": digest(PROTOCOL),
            "design_sha256": digest(Path(__file__)), "items_sha256": digest(Path(__file__).with_name("items.py")),
            "tokenizer_sha256": TOKENIZER_HASH, "model": MODEL, "originals": cohort, "trials": rows,
        })
        write(root / "design-audit.json", {
            "manifest_sha256": digest(root / "manifest.json"), "rows": len(rows), "by_arm": counts,
            "originals_by_pair": Counter(item["pair"] for item in cohort), "checks": checks,
            "distinct_prompts": len({row["prompt_sha256"] for row in rows}),
        })
        print(f"{directory}: {len(cohort)} originals, {len(rows)} audited prompts", flush=True)
    write(output / "r21-0/interaction-fixture.json", {"kind": "synthetic_known_effect", **fixture()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.tokenizer, args.output)


if __name__ == "__main__":
    main()
