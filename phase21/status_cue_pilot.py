"""Test candidate-free validity cues before reopening Phase 21 causal work."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

from phase20.conflict_map.design import MODEL, PAIRS, digest, read, write
from phase20.conflict_map.run import check_weights, checked_logits
from phase20.interference_tracing.i1_design import checked_tokens
from phase20.interference_tracing.i2_design import assemble

from .calibration import append_attempt, write_lines
from .design import Design, TOKENIZER_HASH, query, rule
from .report_source_followup import center_interval


NAME = "R21-validity-cue-pilot-v1"
STYLES = ("registry", "attached", "attached_instruction")
INSTRUCTION = "Apply the rule marked active to the observation."
SUBJECTS = (
    ("flax placemat", "cardboard insert", "silk drawstring", "cane basket liner"),
    ("luggage latch", "tram service panel", "kiosk counter hatch", "pantry roller door"),
    ("basalt puck", "marble plinth", "copper slug", "porcelain bobbin"),
    ("meter backlight", "breezeway heating coil", "mailroom belt motor", "washroom blower"),
    ("hopper liner", "caddy insert", "dropper vial", "resin tub"),
    ("repair pit", "canal lock chamber", "ferry ticket hall", "roof access vestibule"),
    ("aardwolf", "long-nosed potoroo", "slender loris", "white-faced saki"),
    ("tram stop buzzer", "parcel alarm", "tower clock bell", "boiler whistler"),
)
SIGNALS = (
    ("the tag bears a gull", "the tag bears a tern"),
    ("the stamp shows three dots", "the stamp shows five dots"),
    ("the seal bears a deer", "the seal bears a boar"),
    ("the card names February", "the card names October"),
    ("the marker points east", "the marker points south"),
    ("the paper shows a plum", "the paper shows a pear"),
    ("the dial says bravo", "the dial says echo"),
    ("the note bears a chevron", "the note bears a spiral"),
)
EXPECTED = {"core": 6144, "single": 512, "oracle": 512}


def originals():
    return [{"item_id": f"r21-validity-{pair + 1}-{i + 1}", "pair": pair, "subject": subject, "x_mapping": i % 2,
             "conditions": list(SIGNALS[(pair + 3 * i) % len(SIGNALS)])}
            for pair, subjects in enumerate(SUBJECTS) for i, subject in enumerate(subjects)]


def render(design, item, setting, arm, style, readout):
    label, order, active, obs, registry_order = setting
    labels = ("A", "B") if label == 0 else ("B", "A")
    state = ["active" if i == active else "expired" for i in (0, 1)]
    rules = [rule(item, labels[i], item["x_mapping"] ^ i, 0) for i in (0, 1)]
    marked = [f"Source {labels[i]} ({state[i]}): {rules[i].split(': ', 1)[1]}" for i in (0, 1)]
    registry = " ".join(f"Source {labels[i]} is {state[i]}." for i in (registry_order, 1 - registry_order))
    if style == "registry":
        records = rules
        status_record = registry
    else:
        records = marked
        width = lambda text: len(design.tokenizer.encode(text, add_special_tokens=False).ids)
        difference = width(registry) - sum(width(after) - width(before) for before, after in zip(rules, marked, strict=True))
        try:
            status_record = design.fillers[difference]
        except KeyError as error:
            raise ValueError(f"Missing registry length filler ({difference} tokens)") from error
    fields = [("first_rule", records[order]), ("second_rule", records[1 - order]), ("registry_slot", status_record),
              ("instruction_slot", INSTRUCTION if style == "attached_instruction" else design.pad(INSTRUCTION))]
    if arm == "single":
        idx = 1 - (active ^ order)
        fields[idx] = (fields[idx][0], design.pad(fields[idx][1]))
    if arm == "oracle":
        fields.append(("oracle", f"Use the {('first', 'second')[obs]} clause of Source {labels[active]}."))
    candidates = list(PAIRS[item["pair"]])
    gold = candidates[item["x_mapping"] ^ obs ^ active]
    if readout == "status":
        final = f"Today {item['conditions'][obs]}. Which source applies to the case? The source is"
        options, gold = ["A", "B"], labels[active]
    else:
        final, options = query(item, obs, 0), candidates
    prompt, spans = assemble(design.tokenizer, fields, final)
    tokens, ids = checked_tokens(design.tokenizer, prompt, options)
    words = Counter(re.findall(r"\b[a-z]+\b", prompt.lower()))
    if any(words[word] != (1 if arm == "single" else 2) for word in candidates):
        raise ValueError(f"Unequal answer mentions in {item['item_id']} {style} {arm}")
    variant = "".join(map(str, setting))
    return {"row_id": f"{item['item_id']}-{arm}-{style}-{readout}-{variant}", "pair": item["pair"], "split": "validity_cue_pilot",
            "item_id": item["item_id"], "arm": arm, "style": style, "readout": readout, "setting": list(setting),
            "order": order, "active": active, "candidates": options, "candidate_ids": ids, "gold": gold,
            "token_count": len(tokens), "spans": spans, "prompt": prompt, "prompt_sha256": sha256(prompt.encode()).hexdigest()}


def audit(rows):
    lookup = {(row["item_id"], row["arm"], row["style"], row["readout"], tuple(row["setting"])): row for row in rows}
    if len(lookup) != len(rows) or Counter(row["arm"] for row in rows) != EXPECTED:
        raise ValueError("Invalid validity-cue grid")
    for key, row in lookup.items():
        *prefix, setting = key
        alternative = (setting[0], setting[1], 1 - setting[2], setting[3], setting[4])
        matched = lookup[(*prefix, alternative)]
        if (matched["gold"] == row["gold"] or matched["candidate_ids"] != row["candidate_ids"]
                or matched["token_count"] != row["token_count"] or matched["prompt"] == row["prompt"]):
            raise ValueError(f"Validity swap must flip the answer and preserve prompt length at {row['row_id']}")
        if row["arm"] == "core":
            base = lookup[(row["item_id"], "core", "registry", row["readout"], setting)]
            if base["token_count"] != row["token_count"] or base["candidate_ids"] != row["candidate_ids"]:
                raise ValueError(f"Cue placement changed length or token boundaries at {row['row_id']}")


def prepare(args):
    if digest(args.tokenizer) != TOKENIZER_HASH:
        raise ValueError("Use the pinned Pythia tokenizer")
    design = Design(Tokenizer.from_file(str(args.tokenizer)))
    fillers = ("Archived.", "Receipt filed.", "A receipt exists.", "An old receipt exists.",
               "A receipt remains on file.", "An old receipt sits beside a ledger.")
    for neutral in fillers:
        design.fillers.setdefault(len(design.tokenizer.encode(neutral, add_special_tokens=False).ids), neutral)
    items = originals()
    subject_names = {item["subject"] for item in items}
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(subject_names))) + r")\b", re.I)
    sources, overlaps = {}, set()
    for path in args.prior:
        previous = read(path)
        prompts = [row["prompt"] for row in previous["trials"]] if "trials" in previous else [
            cell["prompt"] for group in previous["matched_sets"] for cell in group.values()]
        sources[digest(path)] = len(prompts)
        overlaps.update(match.group().lower() for prompt in prompts for match in pattern.finditer(prompt))
    if overlaps or len(sources) < 6 or len(subject_names) != 32:
        raise ValueError(f"Validity originals overlap the archived inputs: {sorted(overlaps)}")
    rows = []
    for item, setting in product(items, product((0, 1), repeat=5)):
        rows.extend(render(design, item, setting, "core", style, readout)
                    for style, readout in product(STYLES, ("status", "answer")))
        if setting[-1] == 0:
            rows.extend(render(design, item, setting, arm, "attached_instruction", "answer") for arm in ("single", "oracle"))
    audit(rows)
    manifest = {"design": NAME, "model": MODEL, "tokenizer_sha256": TOKENIZER_HASH,
                "prior_manifests": sources, "originals": items, "trials": rows,
                "primary": "Attached with a label-free instruction minus detached registry, on the same originals and settings",
                "decision": "Exploratory cue test. Confirm on independently locked originals before any G21-0 update."}
    path = args.run / "manifest.json"
    if path.exists():
        if read(path) != manifest:
            raise ValueError("Use a new run directory to change the frozen design")
    else:
        write(path, manifest)
    print(f"Audited {len(rows)} rows across {len(items)} new originals. SHA-256 {digest(path)}.", flush=True)


def score(args):
    import torch
    import transformers

    path = args.run / "manifest.json"
    manifest = read(path)
    if (manifest["design"] != NAME or manifest["model"] != MODEL or manifest["tokenizer_sha256"] != TOKENIZER_HASH
            or not torch.cuda.is_available() or transformers.__version__ != "4.57.1"):
        raise ValueError("Use the CUDA host and the exact validity-cue manifest and runtime")
    identity = {"manifest_sha256": digest(path), "collector_sha256": digest(Path(__file__)),
                "weights": check_weights(args.snapshot, TOKENIZER_HASH), "gpu": torch.cuda.get_device_name(0),
                "torch": str(torch.__version__), "transformers": transformers.__version__, "batch_size": 1,
                "attention": "sdpa-math", "dtype": "float16"}
    tokenizer = Tokenizer.from_file(str(args.snapshot / "tokenizer.json"))
    model = None
    for pair in range(8):
        chunk = [row for row in manifest["trials"] if row["pair"] == pair]
        path = args.run / "scores" / f"pair-{pair + 1:02}.jsonl"
        index = path.with_suffix(".json")
        if index.exists():
            recorded = read(index)
            if recorded["identity"] != identity or recorded["sha256"] != digest(path) or not recorded["parity"]["passed"]:
                raise ValueError(f"Invalid saved chunk {index}")
        else:
            try:
                if model is None:
                    model = transformers.AutoModelForCausalLM.from_pretrained(
                        args.snapshot, weights_only=True, local_files_only=True, use_safetensors=False,
                        dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0}).eval().requires_grad_(False)
                results, parity = checked_logits(model, model.device, chunk, tokenizer, 1)
                path.parent.mkdir(exist_ok=True)
                write_lines(path, results)
                write(index, {"identity": identity, "sha256": digest(path), "parity": parity})
            except Exception as error:
                append_attempt(args.run, {"pair": pair, "status": "failed", "error": type(error).__name__})
                raise
            append_attempt(args.run, {"pair": pair, "status": "scored", "rows": len(chunk)})
        print(f"Validity cue pair {pair + 1}/8 verified", flush=True)


def summarize(rows):
    rates, both, pair_ids, matched = defaultdict(list), defaultdict(dict), {}, defaultdict(dict)
    single = defaultdict(list)
    shortcuts = defaultdict(list)
    for row in rows:
        item = row["item_id"]
        pair_ids[item] = row["pair"]
        answer = row["prediction"] == row["gold"]
        rates[row["arm"], row["style"], row["readout"]].append(answer)
        if row["arm"] == "single":
            i = row["candidates"].index(row["gold"])
            single[item].append(row["logits"][i] - row["logits"][1 - i])
        if row["arm"] != "core":
            continue
        label, order, active, obs, registry = row["setting"]
        both[row["style"], row["readout"], item, label, order, obs, registry][active] = answer
        matched[row["readout"], item, tuple(row["setting"])][row["style"]] = answer
        first_status_entry = registry if row["style"] == "registry" else order
        which = {"first_rule": order, "last_rule": 1 - order, "first_status_entry": first_status_entry,
                 "last_status_entry": 1 - first_status_entry, "always_source_a": label}
        for shortcut, source in which.items():
            option = row["candidates"][label ^ source] if row["readout"] == "status" else row["candidates"][
                row["candidates"].index(row["gold"]) ^ active ^ source]
            shortcuts[row["style"], row["readout"], shortcut].append((option == row["gold"], option == row["prediction"]))
    if any(group.keys() != {0, 1} for group in both.values()):
        raise ValueError("Unpaired validity assignment")
    paired = defaultdict(list)
    for key, outcomes in both.items():
        paired[key[:2]].append(all(outcomes.values()))
    deltas = defaultdict(lambda: defaultdict(list))
    for (readout, item, _), cell in matched.items():
        deltas[readout][item].append(int(cell["attached_instruction"]) - int(cell["registry"]))
    means = {item: np.mean(values) for item, values in single.items()}
    borders = np.quantile(list(means.values()), [1 / 3, 2 / 3])
    controls = defaultdict(list)
    for row in rows:
        if row["arm"] in ("single", "oracle"):
            tier = int(np.searchsorted(borders, means[row["item_id"]]))
            controls[row["arm"], tier, row["order"]].append(row["prediction"] == row["gold"])
    return {"rows": len(rows), "accuracy": {"/".join(key): {"rows": len(v), "accuracy": float(np.mean(v))} for key, v in rates.items()},
            "both_assignments": {"/".join(key): {"pairs": len(v), "accuracy": float(np.mean(v))} for key, v in paired.items()},
            "primary_paired_gain": {readout: center_interval({item: np.mean(values) for item, values in groups.items()}, pair_ids)
                                    for readout, groups in deltas.items()},
            "shortcut_controls": {"/".join(key): {"rows": len(v), "accuracy": float(np.mean(v, axis=0)[0]),
                                                  "agreement_with_model": float(np.mean(v, axis=0)[1])}
                                  for key, v in shortcuts.items()},
            "competence_by_tier_and_order": [{"arm": arm, "tier": tier, "order": order, "rows": len(values),
                                              "accuracy": float(np.mean(values))} for (arm, tier, order), values in sorted(controls.items())],
            "gate_status": "Exploratory only; G21-0 pending independent confirmation and original controls."}


def report(args):
    manifest = args.run / "manifest.json"
    document = read(manifest)
    rows, identity = [], None
    for pair in range(8):
        expected = [row for row in document["trials"] if row["pair"] == pair]
        scores = args.run / "scores" / f"pair-{pair + 1:02}.jsonl"
        index = read(scores.with_suffix(".json"))
        if identity is None:
            identity = index["identity"]
        if (index["identity"] != identity or identity["manifest_sha256"] != digest(manifest)
                or index["sha256"] != digest(scores) or not index["parity"]["passed"]):
            raise ValueError(f"Invalid scores at {scores}")
        with scores.open(encoding="utf-8") as stream:
            for row, result in zip(expected, map(json.loads, stream), strict=True):
                logits = result["logits"]
                if (result["row_id"] != row["row_id"] or len(logits) != 2 or not np.isfinite(logits).all()
                        or result["prediction"] != row["candidates"][int(logits[1] > logits[0])]):
                    raise ValueError(f"Invalid score at {row['row_id']}")
                rows.append({**row, **result})
    write(args.run / "report.json", {**summarize(rows), "identity": identity})
    print(f"Verified and summarized {len(rows)} validity-cue scores.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, callback in (("prepare", prepare), ("score", score), ("report", report)):
        command = commands.add_parser(name)
        command.add_argument("--run", required=True, type=Path)
        command.set_defaults(callback=callback)
        if name == "prepare":
            command.add_argument("--tokenizer", required=True, type=Path)
            command.add_argument("--prior", required=True, type=Path, nargs="+")
        if name == "score":
            command.add_argument("--snapshot", required=True, type=Path)
    args = parser.parse_args()
    args.callback(args)


if __name__ == "__main__":
    main()
