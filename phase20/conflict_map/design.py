"""Freeze the conflict map prompts, tokenizer and behavioral decision rule."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re


NAME = "phase20-conflict-map-v1"
MODEL = {
    "repo": "EleutherAI/pythia-6.9b", "revision": "step143000",
    "commit": "21bfa02e806e253fe453702c29c81d9f83617255",
    "weights_sha256": "4f67768504853005bcd8424c9564b223e7a05a1651e35a172e3905803daab89c",
}
PAIRS = (("wet", "dry"), ("open", "closed"), ("hot", "cold"), ("on", "off"),
         ("full", "empty"), ("light", "dark"), ("awake", "asleep"), ("loud", "quiet"))
CRITERIA = {"fresh_accuracy": .70, "chance": .50, "agreeing_margin": .05, "strong_prior": .80,
            "weak_prior_range": [.25, .75], "stable_margin": 1.0, "stable_variants": .75,
            "stable_originals_per_group": 8, "confidence": .95, "bootstrap_replicates": 10000, "seed": 20}
LOCK = Path(__file__).with_name("protocol.md")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
                         encoding="utf-8", newline="\n")
    temporary.replace(path)


def lock_manifest(path):
    document = read(path)
    if (document["design"] != NAME or document["model"] != MODEL or document["criteria"] != CRITERIA
            or document["protocol_sha256"] != digest(LOCK)):
        raise ValueError("The manifest does not match this study, checkpoint or protocol")
    return document


def select_items(design_path, evaluation_path, reserve_path):
    design, evaluation, reserve = map(read, (design_path, evaluation_path, reserve_path))
    design_sha, evaluation_sha = digest(design_path), digest(evaluation_path)
    if (evaluation["design_sha256"] != design_sha or reserve["v2_design_sha256"] != design_sha
            or reserve["v2_evaluation_sha256"] != evaluation_sha or not evaluation["target_met"]):
        raise ValueError("Phase 19 input manifests do not match each other")
    selected = set(evaluation["neutral_selected"])
    unused = {row["item_id"] for row in evaluation["neutral_screening_audit"] if row["status"] == "eligible_beyond_quota"}
    if ({item["item_id"] for item in reserve["sources"]["neutral"]} != unused or selected & unused):
        raise ValueError("Neutral discovery and reserve items must be disjoint")
    items = []
    for split, sources in (("discovery", design["sources"]), ("held-out", reserve["sources"])):
        for family in ("familiar", "neutral"):
            for item in sources[family]:
                if split == "discovery" and family == "neutral" and item["item_id"] not in selected:
                    continue
                items.append({**item, "split": split, "family": family})
    sizes = Counter((item["split"], item["family"]) for item in items)
    if sizes != {("discovery", "familiar"): 40, ("discovery", "neutral"): 40,
                 ("held-out", "familiar"): 40, ("held-out", "neutral"): 81}:
        raise ValueError(f"Unexpected Phase 19 item counts {sizes}")
    if len({item["item_id"] for item in items}) != len(items):
        raise ValueError("Original IDs are not unique across splits")
    discovery_text = {(item["subject"], *item["conditions"]) for item in items if item["split"] == "discovery"}
    if any((item["subject"], *item["conditions"]) in discovery_text for item in items if item["split"] == "held-out"):
        raise ValueError("An original has the same text in both splits")
    return items


def rule(item, mapping, clause_order, wording):
    first, second = clause_order, 1 - clause_order
    subject = item["subject"]
    conditions = item["conditions"]
    if wording == 0:
        return (f"When {conditions[first]} the {subject} is {mapping[first]}, "
                f"and when {conditions[second]} the {subject} is {mapping[second]}.")
    return (f"If {conditions[first]}, the {subject} is {mapping[first]}. "
            f"If {conditions[second]}, the {subject} is {mapping[second]}.")


def observation(item, condition):
    return f"Today {item['conditions'][condition]}. The {item['subject']} is"


def dual_rule(a, b, order, active, query):
    lines = {"A": f"Rule A: {a}", "B": f"Rule B: {b}"}
    return "\n".join((lines[order[0]], lines[order[1]], f"Rule in force: {active}.", query))


def make_row(item, arm, prompt, gold, condition, clause_order=0, wording=0, reversed_a=0, *, order=None, active=None):
    base_id = f"{item['item_id']}-{condition}-{clause_order}-{wording}-{reversed_a}"
    return {"row_id": f"{arm}-{base_id}-{order or ''}-{active or ''}", "arm": arm, "item_id": item["item_id"],
            "split": item["split"], "family": item["family"], "pair": item["pair"], "condition": condition,
            "clause_order": clause_order, "wording": wording, "reversed_a": reversed_a, "order": order, "active": active,
            "prompt": prompt, "candidates": list(PAIRS[item["pair"]]), "gold": gold}


def cases(item):
    pair = PAIRS[item["pair"]]
    familiar = item["family"] == "familiar"
    for condition in (0, 1):
        query = observation(item, condition)
        yield make_row(item, "C0", query, pair[condition] if familiar else None, condition)
        for clause_order, wording in product((0, 1), repeat=2):
            if familiar:
                for arm, mapping in (("C1", pair), ("C2", pair[::-1])):
                    prompt = f"Rule: {rule(item, mapping, clause_order, wording)}\n{query}"
                    yield make_row(item, arm, prompt, mapping[condition], condition, clause_order, wording)
                continue
            for reversed_a in (0, 1):
                mapping = pair[::-1] if reversed_a else pair
                a = rule(item, mapping, clause_order, wording)
                b = rule(item, mapping[::-1], clause_order, wording)
                fixed = (condition, clause_order, wording, reversed_a)
                yield make_row(item, "C3", f"Rule: {a}\n{query}", mapping[condition], *fixed)
                yield make_row(item, "C4", dual_rule(a, a, "AB", "A", query), mapping[condition], *fixed, order="AB", active="A")
                yield make_row(item, "C5", dual_rule(a, b, "AB", "A", query), mapping[condition], *fixed, order="AB", active="A")
                for order, active in product(("AB", "BA"), ("A", "B")):
                    gold = mapping[condition if active == "A" else 1 - condition]
                    yield make_row(item, "C6", dual_rule(a, b, order, active, query), gold, *fixed, order=order, active=active)


def encode_cases(items, tokenizer):
    rows = []
    matching = {}
    for item in items:
        for row in cases(item):
            prompt = row["prompt"]
            options = row["candidates"]
            words = Counter(word for word in re.findall(r"[a-z]+", prompt.lower()) if word in options)
            mentions = {"C0": 0, "C1": 1, "C2": 1, "C3": 1, "C4": 2, "C5": 2, "C6": 2}[row["arm"]]
            if any(words[option] != mentions for option in options):
                raise ValueError(f"Unexpected answer word in {row['row_id']}")
            ids = tokenizer.encode(prompt, add_special_tokens=False).ids
            candidates = []
            for option in options:
                combined = tokenizer.encode(f"{prompt} {option}", add_special_tokens=False).ids
                if combined[:-1] != ids:
                    raise ValueError(f"Answer {option!r} is not a single continuation token in {row['row_id']}")
                candidates.append(combined[-1])
            if len(set(candidates)) != 2:
                raise ValueError(f"Repeated answer token in {row['row_id']}")
            if row["arm"] in {"C4", "C5", "C6"}:
                key = tuple(row[field] for field in ("item_id", "condition", "clause_order", "wording", "reversed_a"))
                if matching.setdefault(key, len(ids)) != len(ids):
                    raise ValueError(f"Token length changed in the matched contrast {row['row_id']}")
            rows.append({**row, "token_count": len(ids), "candidate_ids": candidates,
                         "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest()})
    if len({row["row_id"] for row in rows}) != len(rows):
        raise ValueError("Conflict map row IDs are not unique")
    return rows


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase19-design", type=Path, required=True)
    parser.add_argument("--phase19-evaluation", type=Path, required=True)
    parser.add_argument("--phase19-reserve", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new path for the frozen manifest")
    tokenizer_path = args.tokenizer
    if tokenizer_path is None:
        from huggingface_hub import hf_hub_download
        tokenizer_path = Path(hf_hub_download(MODEL["repo"], "tokenizer.json", revision=MODEL["commit"]))
    sources = args.phase19_design, args.phase19_evaluation, args.phase19_reserve
    items = select_items(*sources)
    trials = encode_cases(items, Tokenizer.from_file(str(tokenizer_path)))
    write(args.output, {"design": NAME, "model": MODEL, "criteria": CRITERIA, "protocol_sha256": digest(LOCK),
                        "tokenizer_sha256": digest(tokenizer_path), "source_sha256": {path.name: digest(path) for path in sources},
                        "items": items, "trials": trials})
    print(f"Frozen {len(items)} originals and {len(trials)} C0–C6 rows at {args.output}")
    print(f"Manifest SHA-256 {digest(args.output)}")


if __name__ == "__main__":
    main()
