"""Prepare the independent, factorial dataset for I2 representation probes."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path

from ..conflict_map.design import MODEL, PAIRS, digest, write
from .i1_design import checked_tokens, neutral_prefixes, originals as i1_originals


NAME = "phase20-interference-i2-probe-v1"
SUBJECTS = (
    ("porcelain bowl", "linen napkin", "copper pan", "marble slab", "painted board", "felt pad", "rubber mat", "paper towel"),
    ("loading bay", "garden shed", "tool locker", "mail slot", "roof vent", "ticket booth", "garden tunnel", "window shutter"),
    ("iron cube", "slate shard", "copper coil", "quartz chip", "brass disc", "granite wedge", "clay ring", "silver pin"),
    ("hall lamp", "air pump", "ticket printer", "cabinet light", "table oven", "small heater", "panel lamp", "exhaust fan"),
    ("canning jar", "plastic jug", "funnel cup", "bread tin", "return basket", "specimen vial", "copper pail", "collection sack"),
    ("north gallery", "back stairwell", "studio nook", "screening room", "stone passage", "reading cabin", "west loft", "work bay"),
    ("ferret", "lemur", "panda", "falcon", "wombat", "meerkat", "raccoon", "capybara"),
    ("toy trumpet", "test horn", "hall bell", "stage amplifier", "handheld recorder", "portable siren", "paging speaker", "kettle whistle"),
)
SIGNALS = (
    ("the flag is striped", "the flag is dotted"), ("the ticket shows seven", "the ticket shows nine"),
    ("the badge shows a moon", "the badge shows a sun"), ("the compass points west", "the compass points east"),
    ("the label is silver", "the label is gold"), ("the counter displays zero", "the counter displays four"),
    ("the stamp shows a wing", "the stamp shows a leaf"), ("the slider sits high", "the slider sits low"),
)
TEMPLATES = {
    "train": ("Past rule: ", "Current rule: ", "If {condition}, the {subject} is {answer}.", "Today {condition}. The {subject} is"),
    "tune": ("Obsolete instruction: ", "Valid instruction: ", "When {condition}, the {subject} is {answer}.", "Observe that {condition}. The {subject} is"),
    "held_out": ("Previous procedure: ", "Applicable procedure: ", "The {subject} is {answer} whenever {condition}.", "The reading says {condition}. The {subject} is"),
}
DESIGN_PAIRS = (0, 3, 4, 6)


def cases():
    for pair, subjects in enumerate(SUBJECTS):
        for index, (subject, signals) in enumerate(zip(subjects, SIGNALS, strict=True)):
            split = ("train" if index < 6 else "tune") if pair in DESIGN_PAIRS else "held_out"
            yield f"i2-{pair + 1}-{index + 1}", split, pair, subject, signals


def assemble(tokenizer, lines, query):
    prompt = "\n".join([*(line for _, line in lines), query])
    tokenized = tokenizer.encode(prompt, add_special_tokens=False)
    spans = {}
    start = 0
    for label, line in [*lines, ("observation_and_query", query)]:
        end = start + len(line)
        positions = [i for i, (left, right) in enumerate(tokenized.offsets) if left < end and right > start]
        if not positions or any(tokenized.offsets[i][0] < start or tokenized.offsets[i][1] > end for i in positions):
            raise ValueError(f"Tokenizer crosses the {label} span boundary")
        spans[label] = [positions[0], positions[-1] + 1]
        start = end + 1
    spans["last_prompt_token"] = [len(tokenized.ids) - 1, len(tokenized.ids)]
    return prompt, spans


def build(tokenizer):
    fillers = {}
    for prefix in neutral_prefixes():
        filler = f"Archive note: {prefix}A ledger was reviewed."
        width = len(tokenizer.encode(filler, add_special_tokens=False).ids)
        fillers.setdefault(width, filler)
    rows = []
    overlap = {item["subject"] for item in i1_originals()} & {case[3] for case in cases()}
    if overlap:
        raise ValueError(f"I2 reuses I1 subjects {sorted(overlap)}")

    for item, split, pair, subject, signals in cases():
        old_label, new_label, clause, query_template = TEMPLATES[split]
        choices = PAIRS[pair]

        def rule(mapping, order):
            return " ".join(clause.format(condition=signals[key], subject=subject, answer=choices[key ^ mapping])
                            for key in (order, 1 - order))

        for observed, old_map, new_map, old_order, new_order, current_first in product((0, 1), repeat=6):
            old_line = old_label + rule(old_map, old_order)
            new_line = new_label + rule(new_map, new_order)
            query = query_template.format(condition=signals[observed], subject=subject)
            length = len(tokenizer.encode(old_line, add_special_tokens=False).ids)
            if length not in fillers:
                raise ValueError(f"No length-matched neutral line for {item} with {length} tokens")
            variant = f"{item}-{observed}{old_map}{new_map}{old_order}{new_order}{current_first}"
            for arm, earlier in (("rules", old_line), ("matched_neutral", fillers[length])):
                lines = [("old_slot", earlier), ("current_rule", new_line)]
                if current_first:
                    lines.reverse()
                prompt, spans = assemble(tokenizer, lines, query)
                ids, candidate_ids = checked_tokens(tokenizer, prompt, choices)
                row = {"row_id": f"{variant}-{arm}", "item_id": item, "split": split, "pair": pair,
                       "variant_id": variant, "arm": arm, "prompt": prompt, "token_count": len(ids),
                       "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest(), "candidate_ids": candidate_ids,
                       "candidates": choices, "old_order": old_order, "current_order": new_order,
                       "current_first": bool(current_first), "observation": observed, "current_mapping": new_map,
                       "old_mapping": old_map if arm == "rules" else None, "spans": spans,
                       "gold": choices[observed ^ new_map],
                       "old_rule_answer": choices[observed ^ old_map] if arm == "rules" else None}
                if arm == "matched_neutral" and (rows[-1]["spans"] != spans or rows[-1]["token_count"] != len(ids)):
                    raise ValueError(f"Neutral control changes token positions in {variant}")
                rows.append(row)
    counts = Counter((row["split"], row["arm"], row["current_mapping"], row["old_mapping"]) for row in rows)
    return rows, {"rows": len(rows), "originals": {split: len({item for item, label, *_ in cases() if split == label})
                                                     for split in TEMPLATES},
                  "factorial_counts": [{"split": split, "arm": arm, "current_mapping": new_map,
                                         "old_mapping": old_map, "rows": count}
                                        for (split, arm, new_map, old_map), count in counts.items()]}


def main():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    output, audit_path = (args.output_dir / name for name in ("manifest.json", "audit.json"))
    if output.exists() or audit_path.exists():
        parser.error("Choose a fresh directory for the I2 probe dataset")
    path = args.tokenizer or Path(hf_hub_download(MODEL["repo"], "tokenizer.json", revision=MODEL["commit"]))
    rows, audit = build(Tokenizer.from_file(str(path)))
    write(audit_path, audit)
    write(output, {"design": NAME, "model": MODEL, "tokenizer_sha256": digest(path),
                   "audit_sha256": digest(audit_path), "design_sha256": digest(Path(__file__)), "trials": rows})
    print(f"Prepared {len(rows):,} prompts across 64 I2 originals. Manifest SHA-256 {digest(output)}")


if __name__ == "__main__":
    main()
