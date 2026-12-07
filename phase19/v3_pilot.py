"""Build the discovery manifest for Phase 19 v3's I/B/E feasibility checks."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random


SEED = 1907
ITEMS = 40
MODELS = ("1b", "1.4b")
STEPS = (0, 64000, 143000)
COLORS = ("red", "blue")
SWITCHES = ("up", "down")
PANELS = ("gate", "pump", "heater", "lift", "valve", "fan", "alarm", "door", "motor", "conveyor")
NAME_PAIRS = (
    ("Alice", "Bob"), ("John", "Mary"), ("Tom", "Jane"), ("Anna", "Paul"),
    ("Emma", "Jack"), ("Mark", "Kate"), ("David", "Sarah"), ("James", "Lisa"),
    ("Peter", "Helen"), ("Sam", "Grace"),
)
EVENTS = ("party", "meeting", "concert", "class")
ORDERS = ("earlier", "later")


def trial(item, variant, arm, probe, prompt, candidates, gold, mapping, prior, evidence):
    return {
        "item_id": item,
        "variant_id": variant,
        "family": item.split("-", 1)[0],
        "split": "discovery",
        "arm": arm,
        "probe": probe,
        "mapping": mapping,
        "candidate": None,
        "candidate_source": None,
        "prior": prior,
        "evidence": evidence,
        "candidates": candidates,
        "gold": gold,
        "prompt": prompt,
        "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest(),
        "status": "defined",
    }


def switch_trials(index, left, right, device):
    item = f"switch-{index:03}"
    for variant, (swap_colors, reverse_readings) in enumerate(product((False, True), repeat=2)):
        match, differ = COLORS[::-1] if swap_colors else COLORS
        mapping = {"match": match, "differ": differ}
        rule = f"Matching switches make a {match} light. Different switches make a {differ} light."
        readings = [("Left", left), ("Right", right)]
        if reverse_readings:
            readings.reverse()
        checked = [f"{side} switch: {state}." for side, state in readings]
        neutral = [f"{side} switch: no reading." for side, _ in readings]
        gold = match if left == right else differ
        prefix = f"{device}\n{rule}"
        query = "The light is"
        evidence = dict(readings)
        yield trial(item, variant, "I", "outcome", "\n".join([prefix, *neutral, query]),
                    COLORS, gold, mapping, None, {})
        yield trial(item, variant, "B", "outcome", "\n".join([prefix, *checked, query]),
                    COLORS, gold, mapping, None, evidence)
        for side, state in readings:
            readout = f"The {side.lower()} switch is"
            yield trial(item, variant, "E", side.lower(), "\n".join([prefix, *checked, readout]),
                        SWITCHES, state, mapping, None, evidence)


def order_trials(index, event, names, early_index):
    item = f"order-{index:03}"
    late = names[1 - early_index]
    early_name = names[early_index]
    mapping = {"early": early_name, "late": late}
    prefix = f"Arrival record for the {event}."
    for variant, (reverse_statement, ask_late) in enumerate(product((False, True), repeat=2)):
        subject, relation, other = (late, "after", early_name) if reverse_statement else (
            early_name, "before", late,
        )
        evidence = {"subject": subject, "relation": relation, "object": other}
        statement = f"{subject} arrived {relation} {other}."
        query = f"The {ORDERS[ask_late]} arrival was"
        gold = late if ask_late else early_name
        yield trial(item, variant, "I", "outcome", f"{prefix}\nArrival order unknown.\n{query}",
                    names, gold, mapping, None, {})
        yield trial(item, variant, "B", "outcome", f"{prefix}\n{statement}\n{query}",
                    names, gold, mapping, None, evidence)
        query_e = f"Compared with {other}, {subject} arrived"
        yield trial(item, variant, "E", "relation", f"{prefix}\n{statement}\n{query_e}",
                    ORDERS, ORDERS[reverse_statement], mapping, None, evidence)


def build_manifest():
    rng = Random(SEED)
    switch_items = [(left, right, f"Control panel for the {device}.")
                    for device, left, right in product(PANELS, SWITCHES, SWITCHES)]
    order_items = [(event, names, (e + n) % 2)
                   for e, event in enumerate(EVENTS) for n, names in enumerate(NAME_PAIRS)]
    rng.shuffle(switch_items)
    rng.shuffle(order_items)
    rows = [
        row for index, item in enumerate(switch_items) for row in switch_trials(index, *item)
    ]
    rows.extend(row for index, item in enumerate(order_items) for row in order_trials(index, *item))
    return rows


def verify(rows):
    keys = {(row["item_id"], row["variant_id"], row["arm"], row["probe"]) for row in rows}
    if len(keys) != len(rows):
        raise ValueError("Each source, variant, arm and probe must be unique")
    counts = Counter(row["family"] for row in rows if row["arm"] == "B")
    if counts != {"switch": ITEMS * 4, "order": ITEMS * 4}:
        raise ValueError(f"Unexpected B arm counts: {counts}")
    for row in rows:
        *evidence, query = row["prompt"].casefold().splitlines()
        if any(line.startswith(f"{query} ") for line in evidence):
            raise ValueError(f"Exact completion cue for {row['item_id']}/{row['arm']}")
    for family in counts:
        for arm in ("I", "B", "E"):
            selected = [row for row in rows if row["family"] == family and row["arm"] == arm]
            for candidates in {row["candidates"] for row in selected}:
                truth = Counter(row["gold"] for row in selected if row["candidates"] == candidates)
                if not truth[candidates[0]] == truth[candidates[1]] > 0:
                    raise ValueError(f"Unbalanced target tokens for {family}/{arm}: {truth}")


def verify_tokenizer(rows, tokenizer_json):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_json))
    for row in rows:
        prompt = row["prompt"]
        prefix = tokenizer.encode(prompt, add_special_tokens=False).ids
        choices = []
        for candidate in row["candidates"]:
            completion = tokenizer.encode(f"{prompt} {candidate}", add_special_tokens=False).ids
            if len(completion) != len(prefix) + 1 or completion[:-1] != prefix:
                raise ValueError(f"{candidate!r} is not a single continuation for {row['item_id']}")
            choices.append(completion[-1])
        if choices[0] == choices[1]:
            raise ValueError(f"Duplicate token IDs for {row['item_id']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer-json", type=Path)
    args = parser.parse_args()
    rows = build_manifest()
    verify(rows)
    if args.tokenizer_json:
        verify_tokenizer(rows, args.tokenizer_json)
    document = {
        "design": "phase19-v3-discovery-ibe",
        "revision": "2026-12-07-0859",
        "seed": SEED,
        "items_per_family": ITEMS,
        "models": MODELS,
        "steps": STEPS,
        "trials": rows,
    }
    body = (json.dumps(document, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        output.write(body)
    print(f"{len(rows)} prompt definitions; sha256={sha256(body).hexdigest()}")


if __name__ == "__main__":
    main()
