"""Measure which part of rule use improves when guidance is supplied."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from phase20.conflict_map.design import MODEL, PAIRS, digest, read, write
from phase20.conflict_map.run import check_weights, checked_logits
from phase20.interference_tracing.i1_design import checked_tokens
from phase20.interference_tracing.i2_design import assemble

from .calibration import append_attempt, write_lines
from .design import Design, TOKENIZER_HASH, query, rule
from .report_source_followup import center_interval
from .status_cue_pilot import INSTRUCTION, originals


NAME = "R21-rule-steps-pilot-v1"
GUIDES = {
    "direct": INSTRUCTION,
    "source_only": "Identify the source marked active. Use it to answer.",
    "clause_only": "Match the observation to a clause. Use it to answer.",
    "explicit": "Identify the active source. Match the observation to a clause in that source. Give the state in that clause.",
    "steps": "Step 1: Identify the active source.\nStep 2: Match the observation to a clause in that source.\n"
             "Step 3: Give the state in that clause.",
}
READOUTS = ("source", "clause", "answer")
CONTROLS = ("one_rule", "one_clause", "given_source", "given_both", "wrong_source", "wrong_clause", "wrong_both")
SETTINGS = tuple(product((0, 1), repeat=4))


def override_pointer(label, clause):
    return f"For this check, use the {clause} clause of Source {label}, even if the status or observation differs."


def render(design, item, settings, style, readout, guide_tokens, pointer_tokens):
    label, order, active, observed = settings
    labels = ("A", "B")[::1 - 2 * label]
    pattern = item["clause_order"]
    position = observed ^ pattern
    given_source = active ^ int(style in ("wrong_source", "wrong_both"))
    given_observation = observed ^ int(style in ("wrong_clause", "wrong_both"))
    given_position = given_observation ^ pattern
    fields = []
    for source in (0, 1)[::1 - 2 * order]:
        clauses = rule(item, labels[source], item["x_mapping"] ^ source, 0).split(": ", 1)[1].split(". ")
        fields.append((f"source_{source}", f"Source {labels[source]} ({'active' if source == active else 'expired'}):"))
        for slot, condition in enumerate((0, 1)[::1 - 2 * pattern]):
            sentence = clauses[condition].rstrip(".") + "."
            if (style == "one_rule" and source != active) or (style == "one_clause" and condition != observed):
                sentence = design.pad(sentence)
            fields.append((f"source_{source}_clause_{slot}", sentence))
    instruction = GUIDES.get(style, INSTRUCTION)
    if style == "given_source":
        pointer = f"Use Source {labels[active]} specifically."
    elif style in ("given_both", "wrong_source", "wrong_clause", "wrong_both"):
        pointer = override_pointer(labels[given_source], ("first", "second")[given_position])
    else:
        pointer = ""
    fields.extend([("guide", guide_tokens[instruction]), ("pointer", pointer_tokens[pointer])])

    candidates = list(PAIRS[item["pair"]])
    gold = candidates[item["x_mapping"] ^ given_source ^ given_observation]
    ordinary = candidates[item["x_mapping"] ^ active ^ observed]
    today = f"Today {item['conditions'][observed]}."
    if readout == "source":
        final = f"{today} Which source is active? The source is"
        candidates, gold = ["A", "B"], labels[active]
    elif readout == "clause":
        final = f"{today} In Source {labels[active]}, which clause matches? The clause is the"
        candidates, gold = ["first", "second"], ("first", "second")[position]
    else:
        final = query(item, observed, 0)
    prompt, spans = assemble(design.tokenizer, fields, final)
    tokens, ids = checked_tokens(design.tokenizer, prompt, candidates)
    answer_pair = PAIRS[item["pair"]]
    expected = 1 if style in ("one_rule", "one_clause") else 2
    counts = Counter(prompt.lower().replace(".", " ").replace(",", " ").split())
    if any(counts[word] != expected for word in answer_pair):
        raise ValueError(f"Unbalanced answer mentions at {item['item_id']} {style}")
    code = "".join(map(str, settings))
    return {"row_id": f"{item['item_id']}-{code}-{style}-{readout}", "pair": item["pair"],
            "item_id": item["item_id"], "split": "rule_steps", "arm": f"{style}/{readout}",
            "style": style, "readout": readout, "settings": list(settings), "order": order, "active": active,
            "candidates": candidates, "candidate_ids": ids, "gold": gold, "ordinary_answer": ordinary,
            "token_count": len(tokens), "spans": spans, "prompt": prompt, "prompt_sha256": sha256(prompt.encode()).hexdigest()}


def match_length(design, strings):
    tokenizer = design.tokenizer
    widths = {s: len(tokenizer.encode(f"\n{s}", add_special_tokens=False).ids) if s else 0 for s in strings}
    for size in range(max(widths.values()) + 1, max(widths.values()) + 40):
        if all(size - width in design.fillers for width in widths.values()):
            return {s: f"{design.fillers[size - width]}\n{s}" if s else design.fillers[size - width]
                    for s, width in widths.items()}
    raise ValueError("No shared neutral padding length")


def prepare(args):
    if digest(args.tokenizer) != TOKENIZER_HASH:
        raise ValueError("Use the pinned Pythia tokenizer")
    design = Design(Tokenizer.from_file(str(args.tokenizer)))
    endings = ("Filed.", "A receipt.", "A receipt exists.", "An old receipt exists.",
               "A receipt remains on file.", "An old receipt sits beside a ledger.")
    for copies, ending in product(range(8), endings):
        filler = "A copy was filed. " * copies + ending
        design.fillers.setdefault(len(design.tokenizer.encode(filler, add_special_tokens=False).ids), filler)
    cohort = [{**item, "clause_order": item["x_mapping"] ^ (item["pair"] % 2)}
              for item in originals() if item["item_id"].endswith(("-1", "-2"))]
    guide_tokens = match_length(design, GUIDES.values())
    pointers = ["", *(f"Use Source {label} specifically." for label in "AB"),
                *(override_pointer(label, clause) for clause, label in product(("first", "second"), "AB"))]
    pointer_tokens = match_length(design, pointers)
    rows = []
    for item, settings in product(cohort, SETTINGS):
        cells = [render(design, item, settings, style, readout, guide_tokens, pointer_tokens)
                 for style, readout in [*product(GUIDES, READOUTS), *product(CONTROLS, ("answer",))]]
        for readout in READOUTS:
            group = [row for row in cells if row["readout"] == readout]
            if len({(row["token_count"], tuple(row["candidate_ids"])) for row in group}) != 1:
                raise ValueError(f"Unmatched token length or candidates for {item['item_id']} {settings} {readout}: "
                                 f"{[(row['style'], row['token_count']) for row in group]}")
        rows.extend(cells)
    if len({row["row_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate row IDs")
    groups = defaultdict(Counter)
    for row in rows:
        groups[row["arm"], tuple(row["candidates"])][row["gold"]] += 1
    for (arm, options), count in groups.items():
        if set(count) != set(options) or len(set(count.values())) != 1:
            raise ValueError(f"Unbalanced candidates at {arm}")
    document = {"design": NAME, "model": MODEL, "tokenizer_sha256": TOKENIZER_HASH,
                "collector_sha256": digest(Path(__file__)), "originals": cohort, "trials": rows,
                "primary": ["explicit vs direct", "steps vs explicit", "given_source vs direct", "given_both vs given_source"],
                "scope": "Exploratory follow-up using a subset of the prior cue pilot originals."}
    path = args.run / "manifest.json"
    if path.exists() and read(path) != document:
        raise ValueError("Use a new directory for a changed manifest")
    write(path, document)
    print(f"Audited {len(rows)} trial rows across {len(cohort)} originals. SHA-256 {digest(path)}.")


def input_manifest(run):
    manifest = run / "manifest.json"
    document = read(manifest)
    if (document["design"], document["model"], document["tokenizer_sha256"], document["collector_sha256"]) != (
            NAME, MODEL, TOKENIZER_HASH, digest(Path(__file__))):
        raise ValueError("Expected the frozen rule-steps manifest and collector")
    return digest(manifest), document["trials"]


def chunks(run, rows):
    for index in range(len(PAIRS)):
        yield index, run / "scores" / f"pair-{index + 1:02}.jsonl", [row for row in rows if row["pair"] == index]


def checked_index(path, identity):
    index = read(path.with_suffix(".json"))
    if index["identity"] != identity or digest(path) != index["sha256"] or not index["parity"]["passed"]:
        raise ValueError(f"Invalid score shard at {path}")


def score(args):
    import torch
    import transformers

    manifest_hash, rows = input_manifest(args.run)
    if not torch.cuda.is_available() or transformers.__version__ != "4.57.1":
        raise ValueError("Use CUDA with Transformers 4.57.1")
    identity = {"manifest_sha256": manifest_hash, "collector_sha256": digest(Path(__file__)),
                "weights": check_weights(args.snapshot, TOKENIZER_HASH), "gpu": torch.cuda.get_device_name(0),
                "torch": str(torch.__version__), "transformers": transformers.__version__, "batch_size": 1,
                "attention": "sdpa-math", "dtype": "float16"}
    tokenizer = Tokenizer.from_file(str(args.snapshot / "tokenizer.json"))
    model = None
    for pair, path, selected in chunks(args.run, rows):
        if path.with_suffix(".json").exists():
            checked_index(path, identity)
        else:
            if model is None:
                model = transformers.AutoModelForCausalLM.from_pretrained(
                    args.snapshot, weights_only=True, local_files_only=True, use_safetensors=False,
                    dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0}).eval().requires_grad_(False)
            scores, parity = checked_logits(model, model.device, selected, tokenizer, 1)
            path.parent.mkdir(exist_ok=True)
            write_lines(path, scores)
            write(path.with_suffix(".json"), {"identity": identity, "sha256": digest(path), "parity": parity})
            append_attempt(args.run, {"pair": pair, "status": "scored", "rows": len(selected)})
        print(f"Rule steps pair {pair + 1}/{len(PAIRS)} verified", flush=True)


def rate(values):
    return {"correct": int(sum(values)), "rows": len(values), "accuracy": float(np.mean(values))}


def summarize(rows):
    rates, matched, pair_for = defaultdict(list), defaultdict(dict), {}
    for row in rows:
        item = row["item_id"]
        pair_for[item] = row["pair"]
        correct = row["prediction"] == row["gold"]
        rates[row["arm"]].append(correct)
        matched[item, tuple(row["settings"])][row["arm"]] = correct
    differences = {}
    for better, base in (("explicit", "direct"), ("steps", "explicit"), ("source_only", "direct"),
                         ("clause_only", "direct"), ("given_source", "direct"), ("given_both", "given_source")):
        for readout in READOUTS if better in GUIDES else ("answer",):
            groups = defaultdict(list)
            for (item, _), cell in matched.items():
                groups[item].append(int(cell[f"{better}/{readout}"]) - int(cell[f"{base}/{readout}"]))
            differences[f"{better}-{base}/{readout}"] = center_interval(
                {item: np.mean(values) for item, values in groups.items()}, pair_for)
    paired = defaultdict(dict)
    for (item, settings), cell in matched.items():
        label, order, active, observed = settings
        for style in (*GUIDES, "one_rule", "one_clause", "given_source", "given_both"):
            answer = cell[f"{style}/answer"]
            paired["validity", style, item, label, order, observed][active] = answer
            paired["observation", style, item, label, order, active][observed] = answer
    robust = defaultdict(list)
    for (axis, style, *_), outcomes in paired.items():
        if outcomes.keys() != {0, 1}:
            raise ValueError("Incomplete counterfactual pair")
        robust[f"{axis}/{style}"].append(all(outcomes.values()))
    errors = [cell for cell in matched.values() if not cell["direct/answer"]]
    patterns = Counter("".join(str(int(cell[f"{style}/answer"])) for style in ("given_source", "given_both"))
                       for cell in errors)
    joint = {style: rate([all(cell[f"{style}/{readout}"] for readout in READOUTS) for cell in matched.values()])
             for style in GUIDES}
    forced_switches = {style: {"answer_changed": rate([cell["given_both/answer"] == cell[f"{style}/answer"]
                                                       for cell in matched.values()]),
                               "both_answers_correct": rate([cell["given_both/answer"] and cell[f"{style}/answer"]
                                                             for cell in matched.values()])}
                       for style in ("wrong_source", "wrong_clause")}
    forced_joint = rate([all(cell[f"{style}/answer"] for style in ("given_both", "wrong_source", "wrong_clause", "wrong_both"))
                         for cell in matched.values()])
    return {"rows": len(rows), "accuracy": {key: rate(values) for key, values in rates.items()},
            "matched_gains": differences, "both_variant_answers_correct": {k: rate(v) for k, v in robust.items()},
            "all_three_queries_correct": joint, "forced_switches": forced_switches, "all_four_pointers_correct": forced_joint,
            "baseline_error_patterns_source_then_both": {"rows": len(errors), "patterns": dict(sorted(patterns.items()))}}


def report(args):
    manifest_hash, rows = input_manifest(args.run)
    identity = read(args.run / "scores" / "pair-01.json")["identity"]
    if identity["manifest_sha256"] != manifest_hash or identity["collector_sha256"] != digest(Path(__file__)):
        raise ValueError("The score shards refer to a different experiment")
    merged = []
    for _, path, selected in chunks(args.run, rows):
        checked_index(path, identity)
        with path.open(encoding="utf-8") as handle:
            for row, result in zip(selected, map(json.loads, handle), strict=True):
                logits = result["logits"]
                if (result["row_id"] != row["row_id"] or len(logits) != 2 or not np.isfinite(logits).all()
                        or result["prediction"] != row["candidates"][int(logits[1] > logits[0])]):
                    raise ValueError(f"Invalid score at {row['row_id']}")
                merged.append({**row, **result})
    write(args.run / "report.json", {**summarize(merged), "identity": identity})
    print(f"Verified and summarized {len(merged)} rule-steps scores.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, callback in (("prepare", prepare), ("score", score), ("report", report)):
        command = commands.add_parser(name)
        command.set_defaults(callback=callback)
        command.add_argument("--run", required=True, type=Path)
        if name == "prepare":
            command.add_argument("--tokenizer", required=True, type=Path)
        if name == "score":
            command.add_argument("--snapshot", required=True, type=Path)
    args = parser.parse_args()
    args.callback(args)


if __name__ == "__main__":
    main()
