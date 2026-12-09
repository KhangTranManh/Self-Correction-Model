"""Freeze matched status cues, new surface forms, and developmental subsets."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

from ...conflict_map.design import MODEL, PAIRS, digest, read, write
from ...interference_tracing.i1_design import checked_tokens, neutral_prefixes
from ...interference_tracing.i2_design import SIGNALS, assemble, cases


PROTOCOL = Path(__file__).with_name("protocol.md")
FORMS = ("inline", "registry")
CHECKPOINTS = ("step8000", "step16000", "step32000", "step64000")
STATES = (18, 32)
NEW_SUBJECTS = {
    1: ("grocery entrance", "airlock hatch", "specimen drawer", "freight gate", "camera shutter", "record case"),
    2: ("tea kettle", "aluminum plate", "beeswax mold", "ceramic mug", "stone tile", "iron ladle"),
    5: ("side chamber", "display hall", "railway tunnel", "courtyard alcove", "ticket room", "bicycle shed"),
    7: ("steam valve", "stage speaker", "wooden rattle", "kitchen timer", "factory whistle", "practice drum"),
}
FAMILIES = {
    "instruction": ("Old instruction: ", "Current instruction: ", "If {condition}, the {subject} is {answer}.",
                    "Given that {condition}, what is the status of the {subject}? It is"),
    "guide": ("Prior guide: ", "Effective guide: ", "The {subject} is {answer} whenever {condition}.",
              "We have confirmed that {condition}. The {subject} is therefore"),
}


def status_row(tokenizer, item, pair, subject, conditions, form, observed, map_a, map_b, current):
    candidates = PAIRS[pair]
    lines, answer_ranges = [], []
    offset = 0
    for slot, mapping in enumerate((map_a, map_b)):
        if form == "inline":
            prefix = "Active rule: " if slot == current else "Former rule: "
        else:
            prefix = f"Rule {'AB'[slot]}: "
        line = prefix
        for key in (0, 1):
            if key:
                line += " "
            line += f"The {subject} is "
            answer = candidates[key ^ mapping]
            if key == observed:
                answer_ranges.append((offset + len(line), offset + len(line) + len(answer)))
            line += f"{answer} whenever {conditions[key]}."
        lines.append(line)
        offset += len(line) + 1
    if form == "registry":
        lines.append(f"Status: Rule {'AB'[current]} is active. Rule {'AB'[1-current]} is expired.")
    lines.append(f"The reading says {conditions[observed]}. The {subject} is")
    prompt = "\n".join(lines)
    checked, ids = checked_tokens(tokenizer, prompt, candidates)
    tokens = tokenizer.encode(prompt, add_special_tokens=False)
    if checked != tokens.ids:
        raise ValueError("Tokenization differs from the candidate check")
    positions = []
    for start, end in answer_ranges:
        matches = [i for i, (left, right) in enumerate(tokens.offsets) if left < end and right > start]
        if len(matches) != 1 or tokens.ids[matches[0]] not in ids:
            raise ValueError(f"Expected one answer token in each source at {item}")
        positions.append(matches[0])
    return {"id": f"{item}-{form}-{observed}{map_a}{map_b}{current}", "item_id": item, "pair": pair, "form": form,
            "observation": observed, "mappings": [map_a, map_b], "current": current,
            "gold": observed ^ (map_a, map_b)[current], "answers": [observed ^ map_a, observed ^ map_b],
            "positions": positions, "ids": ids, "tokens": tokens.ids, "prompt": prompt}


def diversified(tokenizer):
    fillers = {}
    for part in neutral_prefixes():
        line = f"Archive note: {part}A ledger was reviewed."
        fillers.setdefault(len(tokenizer.encode(line, add_special_tokens=False).ids), line)
    groups = []
    for pair, subjects in NEW_SUBJECTS.items():
        candidates = PAIRS[pair]
        for index, subject in enumerate(subjects):
            conditions = SIGNALS[(index+pair) % len(SIGNALS)]
            item = f"fresh-{pair+1}-{index+1}"
            for family, (old_label, current_label, template, question) in FAMILIES.items():
                for observed, mapping, current_first in product((0,1), repeat=3):
                    query=question.format(condition=conditions[observed],subject=subject)
                    def rule(flag):
                        return " ".join(template.format(condition=conditions[k],subject=subject,answer=candidates[k ^ flag])
                                        for k in (0,1))
                    current_line=current_label + rule(mapping)
                    agree=old_label + rule(mapping)
                    conflict=old_label + rule(1-mapping)
                    length=len(tokenizer.encode(conflict,add_special_tokens=False).ids)
                    rows={}
                    for arm, line in (("neutral",fillers[length]),("agreement",agree),("conflict",conflict)):
                        display=[("old_slot",line),("current_rule",current_line)]
                        if current_first:
                            display.reverse()
                        prompt,spans=assemble(tokenizer,display,query)
                        tokens,ids=checked_tokens(tokenizer,prompt,candidates)
                        rows[arm]={"prompt":prompt,"tokens":tokens,"spans":spans}
                    if len({len(row["tokens"]) for row in rows.values()})!=1 or any(
                            row["spans"]!=rows["neutral"]["spans"] for row in rows.values()):
                        raise ValueError(f"New wording changes the matched positions at {item}")
                    groups.append({"name":f"{item}-{family}-{observed}{mapping}{current_first}","item_id":item,
                                   "pair":pair,"family":family,"current_first":bool(current_first),
                                   "gold_index":observed ^ mapping,"candidate_ids":ids,"candidates":candidates,"rows":rows})
    if len(groups)!=384:
        raise ValueError("Unexpected diversity sample")
    return groups


def prepare(args):
    from tokenizers import Tokenizer

    lens, source, development = (read(path) for path in (args.lens,args.i2,args.development))
    if lens["source_sha256"] != digest(args.i2) or source["tokenizer_sha256"] != digest(args.tokenizer):
        raise ValueError("The I2 dataset or tokenizer changed")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    per_pair = defaultdict(list)
    rows = []
    existing_subjects={subject for _,_,_,subject,_ in cases()}
    if existing_subjects.intersection(subject for names in NEW_SUBJECTS.values() for subject in names):
        raise ValueError("The new situations overlap the existing I2 originals")
    for item, split, pair, subject, signals in cases():
        if split != "held_out":
            continue
        per_pair[pair].append(item)
        for form in FORMS:
            for obs, ma, mb in product((0, 1), repeat=3):
                first, second = (status_row(tokenizer,item,pair,subject,signals,form,obs,ma,mb,current) for current in (0,1))
                if first["positions"] != second["positions"] or len(first["tokens"]) != len(second["tokens"]):
                    raise ValueError(f"Status change moves answer positions or sequence length at {first['id']}")
                if form == "registry":
                    prefix = first["positions"][-1]+1
                    if first["tokens"][:prefix] != second["tokens"][:prefix]:
                        raise ValueError("A registry swap changed a source prefix")
                rows.extend((first, second))
    subset = sorted(item for items in per_pair.values() for item in items[:4])
    checkpoints = {model["name"]: model for model in development["models"] if model["name"] in CHECKPOINTS}
    if len(rows) != 1024 or len(subset) != 16 or set(checkpoints) != set(CHECKPOINTS):
        raise ValueError("Unexpected follow-up trial or checkpoint inventory")
    if args.output.exists():
        raise ValueError("The mechanism manifest is already frozen")
    fresh=diversified(tokenizer)
    write(args.output, {"protocol_sha256": digest(PROTOCOL), "i2_sha256": digest(args.i2),
                        "lens_sha256": digest(args.lens), "development_sha256": digest(args.development),
                        "tokenizer_sha256": digest(args.tokenizer), "model": MODEL, "checkpoints": checkpoints,
                        "development_originals": subset, "routing": rows, "diverse":fresh})
    print(f"Locked {len(rows)} status trials, {len(fresh)} new wording triplets and {len(subset)} developmental originals. "
          f"SHA-256 {digest(args.output)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("i2","lens","tokenizer","development","output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
