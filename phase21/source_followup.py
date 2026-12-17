"""Prepare and score the Phase 21 source-choice follow-up."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import re

from tokenizers import Tokenizer

from phase20.conflict_map.design import MODEL, PAIRS, digest, read, write
from phase20.conflict_map.run import checked_logits, check_weights, choice
from phase20.interference_tracing.i1_design import checked_tokens
from phase20.interference_tracing.i2_design import assemble

from .calibration import append_attempt, write_lines
from .design import Design, TOKENIZER_HASH, query, rule


NAME = "R21-0-source-followup-v1"
SUBJECTS = (
    ("coir mat", "ramie rope", "burlap strip", "hemp braid"),
    ("ticket hatch", "toolbox lid", "stairwell grille", "filing drawer"),
    ("nickel wafer", "porcelain rod", "glass slug", "aluminum disk"),
    ("ventilation timer", "flow controller", "pressure meter", "counter motor"),
    ("sampling tube", "supply canister", "ration tin", "syrup jug"),
    ("ferry cabin", "observation nook", "tram shelter", "theater aisle"),
    ("alpaca", "ocelot", "puffin", "duiker"),
    ("station horn", "oven beeper", "crossing bell", "pager speaker"),
)
SIGNALS = (
    ("the tag shows a pinecone", "the tag shows a clover"),
    ("the register says delta", "the register says gamma"),
    ("the dial points to east", "the dial points to west"),
    ("the ticket bears a fox", "the ticket bears a bear"),
    ("the slip reads April", "the slip reads June"),
    ("the card shows a kite", "the card shows an anchor"),
    ("the gauge reads seven", "the gauge reads nine"),
    ("the badge shows a leaf", "the badge shows a crown"),
)
FACTORS = ("label", "order", "registry", "active", "wording", "dose", "observation", "readout")
EXPECTED = {"core": 8192, "no_rule": 128, "no_status": 2048, "oracle": 512, "single": 512}
STATUS = ("Source {label} is {state}.", "Status of source {label}: {state}.")


def items():
    for pair, subjects in enumerate(SUBJECTS):
        for index, subject in enumerate(subjects):
            yield {"item_id": f"r21-sf-{pair + 1}-{index + 1}", "subject": subject, "pair": pair,
                   "x_mapping": index % 2, "conditions": list(SIGNALS[(pair + index) % len(SIGNALS)])}


def settings():
    levels = (0, 1)
    for values in product(levels, repeat=len(FACTORS)):
        setting = dict(zip(FACTORS, values, strict=True))
        yield "core", setting
        label, order, registry, active, wording, dose, obs, readout = values
        if not any((label, order, registry, active, wording, dose)):
            yield "no_rule", setting
        if not (registry or active):
            yield "no_status", setting
        if not (registry or wording or dose or readout):
            yield "oracle", setting
            yield "single", setting


def render(design, item, arm, setting):
    label, order, registry, active, wording, dose, obs, readout = (setting[key] for key in FACTORS)
    pair = PAIRS[item["pair"]]
    labels = ("A", "B")[::1 if label == 0 else -1]
    rules = [rule(item, labels[source], item["x_mapping"] ^ source, 0) for source in (0, 1)]
    registry_lines = [STATUS[wording].format(label=labels[source], state="active" if source == active else "expired")
                      for source in (0, 1)]
    fields = []
    if arm != "no_rule":
        fields.extend((f"rule_{source}", design.pad(rules[source]) if arm == "single" and source != active
                       else rules[source]) for source in (order, 1 - order))
        fields.append(("repeat", rules[0] if dose else design.pad(rules[0])))
        fields.extend((f"status_{source}", design.pad(registry_lines[source]) if arm == "no_status"
                       else registry_lines[source]) for source in (registry, 1 - registry))
        if arm == "oracle":
            clause = ("first", "second")[obs]
            fields.append(("oracle", f"Use the {clause} clause of Source {labels[active]}."))
    question = query(item, obs, 0)
    if readout:
        condition = item["conditions"][obs]
        question = f"Today {condition}. Which source applies to the case? The source is"
    prompt, spans = assemble(design.tokenizer, fields, question)
    options = ["A", "B"] if readout else list(pair)
    tokens, ids = checked_tokens(design.tokenizer, prompt, options)
    x_candidate = labels[0] if readout else pair[obs ^ item["x_mapping"]]
    x_index = options.index(x_candidate)
    gold = options[x_index ^ active] if arm in ("core", "single", "oracle") else None
    if arm != "no_rule":
        if tokens.count(design.tokenizer.token_to_id(f"Ġ{pair[0]}")) != tokens.count(
            design.tokenizer.token_to_id(f"Ġ{pair[1]}")
        ):
            raise ValueError(f"Unbalanced candidate mentions for {item['item_id']}")
    pattern = "".join(str(setting[key]) for key in FACTORS)
    return {**setting, "row_id": f"{item['item_id']}-{arm}-{pattern}", "item_id": item["item_id"],
            "pair": item["pair"], "split": "source_followup", "arm": arm, "prompt": prompt,
            "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest(), "token_count": len(tokens),
            "spans": spans, "candidate_ids": ids, "candidates": options, "x_index": x_index, "gold": gold}


def audit_pairs(rows):
    core = {(row["item_id"], tuple(row[key] for key in FACTORS)): row for row in rows if row["arm"] == "core"}
    for (item, values), row in core.items():
        lines = row["prompt"].splitlines()
        for key, changed_lines in (("label", set(range(5))), ("active", {3, 4}), ("wording", {3, 4}),
                                   ("order", {0, 1}), ("registry", {3, 4}), ("dose", {2})):
            position = FACTORS.index(key)
            swap = (*values[:position], 1 - values[position], *values[position + 1:])
            other = core[item, swap]
            other_lines = other["prompt"].splitlines()
            changed = {i for i, (a, b) in enumerate(zip(lines, other_lines, strict=True)) if a != b}
            if not changed or not changed <= changed_lines:
                raise ValueError(f"Unmatched {key} swap at {row['row_id']}: {changed}")
            if key in ("active", "dose", "label", "order", "registry") and row["token_count"] != other["token_count"]:
                raise ValueError(f"Token count changed for {key} at {row['row_id']}")
            gold_flip = key == "active" or (key == "label" and row["readout"] == 1)
            if (row["gold"] != other["gold"]) != gold_flip:
                raise ValueError(f"Gold mismatch for {key} at {row['row_id']}")
    return len(core)


def prepare(args):
    if digest(args.tokenizer) != TOKENIZER_HASH:
        raise ValueError("Use the pinned Pythia tokenizer")
    design = Design(Tokenizer.from_file(str(args.tokenizer)))
    for filler in ("A receipt was filed.", "A copy of the receipt exists."):
        width = len(design.tokenizer.encode(filler, add_special_tokens=False).ids)
        design.fillers.setdefault(width, filler)
    originals = list(items())
    subjects = {item["subject"] for item in originals}
    search = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(subjects))) + r")\b", re.I)
    overlap = set()
    old_counts = {}
    for path in args.compare:
        document = read(path)
        trials = document.get("trials", document.get("rows", []))
        prompts = [row["prompt"] for row in trials if "prompt" in row]
        if not prompts:
            raise ValueError(f"Could not read prompts in {path}")
        old_counts[digest(path)] = len(prompts)
        overlap.update(match.group().lower() for prompt in prompts for match in search.finditer(prompt))
    if overlap or len(subjects) != 32 or len(old_counts) < 2:
        raise ValueError(f"Fresh-original audit failed: {sorted(overlap)}")
    rows = [render(design, item, arm, setting) for item in originals for arm, setting in settings()]
    counts = Counter(row["arm"] for row in rows)
    if counts != EXPECTED or len({row["row_id"] for row in rows}) != len(rows) or audit_pairs(rows) != EXPECTED["core"]:
        raise ValueError("Follow-up grid differs from the design")
    document = {"design": NAME, "model": MODEL, "tokenizer_sha256": TOKENIZER_HASH, "originals": originals,
                "source_sha256": digest(Path(__file__)), "rows_by_arm": counts, "prior_manifests": old_counts,
                "distinct_prompts_and_candidates": len({(row["prompt_sha256"], tuple(row["candidate_ids"])) for row in rows}),
                "trials": rows}
    target = args.output / "manifest.json"
    if target.exists():
        if read(target) != document:
            raise ValueError(f"Use a fresh directory to change the design: {target}")
    else:
        write(target, document)
    print(f"Verified {len(rows)} rows across {len(originals)} originals, {digest(target)}", flush=True)


def score(args):
    import torch
    import transformers

    root = args.run
    path = root / "manifest.json"
    manifest = read(path)
    if (manifest["design"] != NAME or manifest["model"] != MODEL or manifest["source_sha256"] != digest(Path(__file__))
            or manifest["rows_by_arm"] != EXPECTED or manifest["tokenizer_sha256"] != TOKENIZER_HASH):
        raise ValueError("Use the locked source follow-up manifest and code")
    if args.batch_size < 1 or not torch.cuda.is_available() or transformers.__version__ != "4.57.1":
        raise ValueError("Use a CUDA host with Transformers 4.57.1 and a positive batch size")
    identity = {"manifest_sha256": digest(path), "scorer_sha256": digest(Path(__file__)),
                "weights": check_weights(args.snapshot, TOKENIZER_HASH), "gpu": torch.cuda.get_device_name(0),
                "torch": str(torch.__version__), "transformers": transformers.__version__,
                "precision": "float16", "attention": "sdpa-math", "requested_batch_size": args.batch_size}
    tokenizer = Tokenizer.from_file(str(args.snapshot / "tokenizer.json"))
    model = None
    for pair in range(8):
        rows = [row for row in manifest["trials"] if row["pair"] == pair]
        target = root / "scores" / f"pair-{pair + 1:02}.jsonl"
        index = target.with_suffix(".json")
        if index.exists():
            load_chunk(rows, target, identity)
        else:
            try:
                if model is None:
                    model = transformers.AutoModelForCausalLM.from_pretrained(
                        args.snapshot, local_files_only=True, weights_only=True, use_safetensors=False,
                        dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0}).eval()
                    model.requires_grad_(False)
                logits, parity = checked_logits(model, model.device, rows, tokenizer, args.batch_size)
                saved = [{"row_id": row["row_id"], "logits": row["logits"], "chosen": row["prediction"]} for row in logits]
                target.parent.mkdir(exist_ok=True)
                write_lines(target, saved)
                write(index, {"identity": identity, "sha256": digest(target), "batch_parity": parity})
                load_chunk(rows, target, identity)
            except Exception as error:
                append_attempt(root, {"pair": pair, "status": "failed", "error": type(error).__name__})
                raise
            append_attempt(root, {"pair": pair, "status": "scored", "rows": len(rows)})
        print(f"Pair {pair + 1}/8 verified", flush=True)


def load_chunk(rows, path, identity):
    index = read(path.with_suffix(".json"))
    if index["identity"] != identity or index["sha256"] != digest(path) or not index["batch_parity"]["passed"]:
        raise ValueError(f"Unverified scores in {path}")
    with path.open(encoding="utf-8") as stream:
        records = []
        for trial, score in zip(rows, map(json.loads, stream), strict=True):
            logits = score["logits"]
            if (score["row_id"] != trial["row_id"] or len(logits) != 2 or not all(map(math.isfinite, logits))
                    or score["chosen"] != trial["candidates"][choice(logits)]):
                raise ValueError(f"Invalid score for {trial['row_id']}")
            records.append({**trial, **score})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    design = commands.add_parser("prepare")
    design.add_argument("--tokenizer", type=Path, required=True)
    design.add_argument("--compare", type=Path, nargs="+", required=True)
    design.add_argument("--output", type=Path, required=True)
    design.set_defaults(run_command=prepare)
    scoring = commands.add_parser("score")
    scoring.add_argument("--run", type=Path, required=True)
    scoring.add_argument("--snapshot", type=Path, required=True)
    scoring.add_argument("--batch-size", type=int, default=1)
    scoring.set_defaults(run_command=score)
    args = parser.parse_args()
    args.run_command(args)


if __name__ == "__main__":
    main()
