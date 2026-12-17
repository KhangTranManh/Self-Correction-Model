"""Prepare and audit the Phase 21 causal inputs without running the model."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import re

from tokenizers import Tokenizer

from phase20.conflict_map.design import MODEL, digest, read, write

from .clause_access import LEVELS, RELATIONS, render
from .component_trace import ROLES, roles_for
from .design import Design, TOKENIZER_HASH
from .report_clause_access import load_run
from .signal_failures import THRESHOLDS, characterize


SUBJECTS = (
    ("canvas gasket", "willow lattice", "coconut braid", "jute tassel"),
    ("ferry locker", "pantry hatch", "supply wicket", "cloakroom shutter"),
    ("brass shim", "obsidian chip", "steel thimble", "slate cylinder"),
    ("kiln cutoff relay", "drum encoder", "turbine interlock", "valve timer"),
    ("glaze dish", "seed canister", "ink basin", "wax reservoir"),
    ("toll booth alcove", "choir stairwell", "linen passage", "instrument vestibule"),
    ("Menzies' tree kangaroo", "yellow-footed rock wallaby", "greater glider", "short-beaked echidna"),
    ("turnstile chime", "ferry alert horn", "inspection sounder", "dockyard klaxon"),
)
SIGNALS = (
    ("the label bears a shell", "the label bears a pebble"),
    ("the banner shows a dolphin", "the banner shows a horse"),
    ("the gauge reads three", "the gauge reads eight"),
    ("the stencil shows a maple leaf", "the stencil shows an oak leaf"),
    ("the tag lists April", "the tag lists August"),
    ("the receiver shows a hexagon", "the receiver shows an oval"),
    ("the dial shows east", "the dial shows north"),
    ("the placard bears a reed", "the placard bears a pine"),
)
CELLS = {"conflict": ("conflict", "pointer"), "agreement": ("agreement", "pointer"),
         "neutral": ("neutral", "pointer"), "both_quotes": ("conflict", "balanced_quotes")}
PLANS = {
    "formation": {"comparison": "both_quotes vs conflict", "sites": [{"block": 9, "head": 11}, {"block": 9, "head": 24},
                  {"block": 11, "head": 1}, {"block": 15, "head": 18}],
                  "positions": ["query_end"], "measure": "new stable correct-answer readout and final margin"},
    "mid_preservation": {"comparison": "agreement vs conflict", "sites": [{"block": 18, "head": 21}],
                        "positions": ["query_end"], "comparator_head": 3,
                        "path": {"sender": "B17 MLP", "receiver": "B18H21", "channel": "K", "role": "competing_match"},
                        "measure": "change in the B17-to-B18 margin and final margin"},
    "late_preservation": {"comparison": "both_quotes vs conflict", "block": 32, "positions": ["query_end"],
                         "factors": ["incoming residual after block 31", "block-32 MLP write"],
                         "measure": "main effects and interaction on native answer logits"},
}


def indexed(rows):
    lookup = {(row["item_id"], tuple(row["settings"]), row["relation"], row["cue"]): row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError("Prompt cell IDs are duplicated")
    return lookup


def pack_cell(row, tokenizer):
    tokens = tokenizer.encode(row["prompt"], add_special_tokens=False).ids
    if len(tokens) != row["token_count"]:
        raise ValueError(f"Token count changed at {row['row_id']}")
    roles = roles_for(row, tokens)
    anchors = {name: [i for i, value in enumerate(roles) if value == ROLES.index(name)]
               for name in ("selected_match", "competing_match", "selected_quote_answer")}
    fields = ("row_id", "item_id", "pair", "settings", "prompt", "prompt_sha256", "candidate_ids", "candidates", "gold_index", "spans")
    return {**{key: row[key] for key in fields}, "tokens": tokens, "anchors": {"query_end": len(tokens) - 1, **anchors}}


def pack_set(cells, tokenizer):
    reference = cells["conflict"]
    checks = ("token_count", "candidate_ids", "gold_index", "spans")
    for row in cells.values():
        if any(row[key] != reference[key] for key in checks):
            raise ValueError(f"Unaligned intervention at {reference['row_id']}")
    packed = {key: pack_cell(row, tokenizer) for key, row in cells.items()}
    role = packed["conflict"]["anchors"]["competing_match"]
    if len(role) != 1 or role != packed["agreement"]["anchors"]["competing_match"]:
        raise ValueError("The candidate key intervention requires identical token positions")
    return packed


def replay(rows, tuned_states, tokenizer):
    lookup = indexed(rows)
    groups = defaultdict(list)
    for row in rows:
        if (row["relation"], row["cue"]) != CELLS["conflict"]:
            continue
        result = characterize(row, tuned_states, THRESHOLDS[0])
        state = result["persistent_loss_state"]
        category = ("formation" if result["category"] == "no_strong_readout" else
                    {18: "mid_preservation", 32: "late_preservation"}.get(state))
        if category is not None:
            setting = tuple(row["settings"])
            cells = {name: lookup[(row["item_id"], setting, *pair)] for name, pair in CELLS.items()}
            groups[category].append({"anchor_id": row["row_id"], "loss_state": state, "cells": pack_set(cells, tokenizer)})
    if set(groups) != set(PLANS):
        raise ValueError("One or more exploratory cohorts are missing")
    return dict(groups)


def reserve(tokenizer, prior):
    design = Design(tokenizer)
    items = [{"item_id": f"r21-causal-{pair + 1}-{i + 1}", "pair": pair, "subject": name, "x_mapping": i % 2,
              "conditions": list(SIGNALS[(pair + i) % len(SIGNALS)])}
             for pair, names in enumerate(SUBJECTS) for i, name in enumerate(names)]
    names = {item["subject"].lower() for item in items}
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(names))) + r")\b", re.I)
    hashes, overlaps = {}, set()
    for path in prior:
        original = read(path)
        prompts = [row["prompt"] for row in original["trials"]]
        hashes[digest(path)] = len(prompts)
        overlaps.update(match.group().lower() for prompt in prompts for match in pattern.finditer(prompt))
    if overlaps or len(names) != 32 or len(hashes) < 5:
        raise ValueError(f"Confirmation reserve overlaps prior prompts: {sorted(overlaps)}")
    trials = [pack_set({name: render(design, item, settings, relation, cue)
                        for name, (relation, cue) in CELLS.items()}, tokenizer)
              for item, settings in product(items, LEVELS)]
    if len(trials) != 512 or Counter(item["pair"] for item in items) != dict.fromkeys(range(8), 4):
        raise ValueError("Unexpected confirmation reserve coverage")
    return {"model": MODEL, "tokenizer_sha256": TOKENIZER_HASH, "status": "unscored_confirmation_reserve",
            "originals": items, "prior_manifest_counts": hashes, "matched_sets": trials}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("tokenizer", "clause-run", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--prior", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    if digest(args.tokenizer) != TOKENIZER_HASH:
        raise ValueError("Use the pinned tokenizer")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    rows, identity, _ = load_run(args.clause_run)
    trials = replay(rows, identity["tuned_lens"]["states"], tokenizer)
    confirmation = reserve(tokenizer, args.prior)
    prepared = {"status": "design_only_pending_g21_0_through_g21_2", "model": MODEL, "tokenizer_sha256": TOKENIZER_HASH,
                "source_manifest_sha256": identity["manifest_sha256"], "plans": PLANS, "calibration_sets": trials,
                "controls": ["self_sham", "same_condition_sham", "norm_matched_noise", "fixed_random_head",
                             "unrelated_donor", "half_dose"]}
    for name, document in (("exploratory-design", prepared), ("confirmation-reserve", confirmation)):
        path = args.output / f"{name}.json"
        if path.exists() and read(path) != document:
            raise ValueError(f"Use a fresh directory for changed inputs at {path}")
        if not path.exists():
            write(path, document)
        print(f"{name}: {digest(path)}")
    print(f"Replay sets { {key: len(value) for key, value in trials.items()} }; confirmation sets {len(confirmation['matched_sets'])}.")


if __name__ == "__main__":
    main()
