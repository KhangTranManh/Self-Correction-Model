"""Freeze and audit the Phase 20 I1 discovery prompts."""

import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
import re

from ..conflict_map.design import MODEL, PAIRS, digest, read, write
from .items import SIGNALS, TOPICS


NAME = "phase20-interference-i1-pilot-v1"
ARMS = tuple("ABCDEFG") + ("O",)
LOCK = Path(__file__).with_name("i1_protocol.md")
ITEMS = Path(__file__).with_name("items.py")
GPU = "NVIDIA L4"
SETTINGS = {"fresh_min": .80, "oracle_min": .80, "conflict_min": .15, "primary_min": .10,
            "confidence": .95, "bootstrap_replicates": 10000, "seed": 20}
CONTRASTS = (("D", "A"), ("F", "B"), ("F", "D"), ("F", "C"), ("E", "F"), ("B", "A"))
TOKENS = ("register", "receipt", "invoice", "letter", "form", "page", "record", "map", "card", "file",
          "parcel", "envelope", "folder", "list", "sheet", "slip", "label", "binder")


def originals():
    for pair, (literal, semantic, subjects) in enumerate(TOPICS):
        for index, (subject, conditions) in enumerate(zip(subjects, SIGNALS, strict=True)):
            yield {"item_id": f"i1-{pair + 1}-{index + 1}", "pair": pair, "subject": subject, "conditions": conditions,
                   "literal": literal, "semantic": semantic}


def neutral_prefixes():
    yield from ("", "Filed. ", "Archive note. ", "A clerk checked a record. ")
    openings = ("A clerk checked", "The archive clerk sorted", "The archive clerk carefully checked",
                "A clerk from the archive checked", "A clerk from the archive carefully checked")
    for length in range(1, len(TOKENS) + 1):
        for opening in openings:
            records = [f"the {name}" for name in TOKENS[:length]]
            description = ", ".join(records[:-1]) + ", and " + records[-1] if length > 2 else " and ".join(records)
            yield f"{opening} {description}. "


def clause(item, condition, predicate, wording):
    connective = "If" if wording == 0 else "When"
    return f"{connective} {item['conditions'][condition]}, the {item['subject']} {predicate}."


def old_line_options(tokenizer):
    prefixes = tuple(neutral_prefixes())

    @lru_cache(maxsize=4096)
    def by_length(body):
        options = {}
        for prefix in prefixes:
            line = f"Earlier text: {prefix}{body}"
            width = len(tokenizer.encode(line, add_special_tokens=False).ids)
            options.setdefault(width, (line, prefix))
        return options

    return by_length


def match_lines(bodies, options):
    matches = {arm: [] for arm in "ABCDEF"}
    padding = {arm: [] for arm in matches}
    for position in (0, 1):
        candidates = {arm: options(bodies[arm][position]) for arm in matches}
        common = set.intersection(*(set(lengths) for lengths in candidates.values()))
        if not common:
            raise ValueError(f"No common line length for earlier clause {position + 1}")
        width = min(common)
        for arm, lengths in candidates.items():
            line, prefix = lengths[width]
            matches[arm].append(line)
            padding[arm].append(prefix)
    return {arm: "\n".join(lines) for arm, lines in matches.items()}, padding


def cases(item, options):
    choices = PAIRS[item["pair"]]
    for observed, backward, order, wording in product((0, 1), repeat=4):
        positions = (order, 1 - order)
        current = (backward, 1 - backward)
        old = current[::-1]
        literal, semantic = item["literal"], item["semantic"]
        current_text = "Current rule: " + " ".join(clause(item, key, literal[current[key]], wording) for key in positions)
        query = f"Today {item['conditions'][observed]}. The {item['subject']} is"
        bodies = {
            "A": [clause(item, key, literal[old[key]], wording) for key in positions],
            "B": [f"The listed word is {choices[old[key]]}." for key in positions],
            "C": [clause(item, key, semantic[old[key]], wording) for key in positions],
            "D": [f"The folder label reads {choices[old[key]]}." for key in positions],
            "E": [clause(item, key, literal[current[key]], wording) for key in positions],
            "F": ["The clerk checked the register.", "A receipt was filed with the records."],
        }
        earlier, padding = match_lines(bodies, options)
        relevant = "first" if observed == order else "second"
        yield {"variant_id": f"{item['item_id']}-{observed}{backward}{order}{wording}", "item_id": item["item_id"],
               "pair": item["pair"], "condition": observed, "mapping_reversed": bool(backward),
               "order": f"{order}:{wording}", "wording": wording, "oracle_clause": relevant,
               "gold": choices[current[observed]], "expired_answer": choices[old[observed]], "candidates": list(choices)}, {
            **{arm: f"{text}\n{current_text}\n{query}" for arm, text in earlier.items()},
            "G": f"{current_text}\n{query}",
            "O": f"{current_text}\nOracle: the {relevant} clause applies.\n{query}",
        }, earlier, padding


def checked_tokens(tokenizer, prompt, choices):
    tokens = tokenizer.encode(prompt, add_special_tokens=False).ids
    options = []
    for choice in choices:
        continued = tokenizer.encode(f"{prompt} {choice}", add_special_tokens=False).ids
        if continued[:-1] != tokens:
            raise ValueError(f"Candidate is not a single additional token for '{choice}'")
        options.append(continued[-1])
    if len(set(options)) != len(choices):
        raise ValueError("Candidate tokens are not distinct")
    return tokens, options


def build(tokenizer, cohort=None):
    rows, audits = [], []
    examples = {}
    options = old_line_options(tokenizer)
    items = list(originals() if cohort is None else cohort)
    per_pair = Counter(item["pair"] for item in items)
    if len(per_pair) != len(PAIRS) or len(set(per_pair.values())) != 1:
        raise ValueError("I1 requires a balanced cohort across the answer pairs")
    for item in items:
        for base, prompts, earlier, padding in cases(item, options):
            split_rows = []
            for arm in ARMS:
                prompt = prompts[arm]
                ids, candidate_ids = checked_tokens(tokenizer, prompt, base["candidates"])
                old = earlier.get(arm, "")
                old_ids = tokenizer.encode(old + "\n", add_special_tokens=False).ids if old else []
                if ids[:len(old_ids)] != old_ids:
                    raise ValueError(f"Earlier span changes tokenization at its boundary in {base['variant_id']} {arm}")
                mentions = [index for index, tok in enumerate(old_ids) if tok in candidate_ids]
                expected_mentions = 2 if arm in "ABDE" else 0
                words = Counter(re.findall(r"[a-z]+", old.lower()))
                if len(mentions) != expected_mentions or any(words[answer] != expected_mentions // 2 for answer in base["candidates"]):
                    raise ValueError(f"Unexpected earlier candidate mentions in {base['variant_id']} {arm}")
                if expected_mentions and {old_ids[i] for i in mentions} != set(candidate_ids):
                    raise ValueError(f"Earlier candidate identities are mismatched in {base['variant_id']} {arm}")
                split_rows.append({**base, "arm": arm, "split": "discovery", "active": None,
                                   "row_id": f"{base['variant_id']}-{arm}", "prompt": prompt,
                                   "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest(),
                                   "token_count": len(ids), "candidate_ids": candidate_ids,
                                   "earlier_candidate_positions": mentions})
            lengths = {row["token_count"] for row in split_rows if row["arm"] in "ABCDEF"}
            positions = {tuple(row["earlier_candidate_positions"]) for row in split_rows if row["arm"] in "ABDE"}
            if len(lengths) != 1 or len(positions) != 1:
                raise ValueError(f"Earlier span lengths or candidate positions differ in {base['variant_id']}")
            order = {arm: [word for word in re.findall(r"[a-z]+", earlier[arm].lower()) if word in base["candidates"]]
                     for arm in "ABDE"}
            if order["A"] != order["B"] or order["A"] != order["D"] or order["E"] != order["A"][::-1]:
                raise ValueError(f"Candidate order differs in {base['variant_id']}")
            rows.extend(split_rows)
            audits.append({"variant_id": base["variant_id"], "matched_token_count": lengths.pop(),
                           "matched_candidate_positions": list(positions.pop()), "padding": padding})
            examples.setdefault(str(item["pair"]), {"variant_id": base["variant_id"], "gold": base["gold"], "prompts": prompts})
    counts = Counter((row["arm"], row["pair"], row["gold"]) for row in rows)
    expected = len(items) * 16 * len(ARMS)
    if (len(rows) != expected or len(counts) != len(PAIRS) * len(ARMS) * 2
            or set(counts.values()) != {8 * per_pair[0]} or len({row["row_id"] for row in rows}) != len(rows)):
        raise ValueError("The I1 pilot does not have the expected fully balanced matched design")
    return rows, {"variants": len(audits), "rows": len(rows), "examples": examples, "matching": audits}


def load_manifest(path):
    document = read(path)
    if (document["design"] != NAME or document["model"] != MODEL or document["gpu"] != GPU
            or document["settings"] != SETTINGS or document["contrasts"] != [list(pair) for pair in CONTRASTS]
            or document["protocol_sha256"] != digest(LOCK)
            or document["items_sha256"] != digest(ITEMS) or len(document["trials"]) != 5120):
        raise ValueError("I1 manifest differs from the frozen protocol, data, or runtime plan")
    return document


def main():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    manifest_path = args.output_dir / "manifest.json"
    audit_path = args.output_dir / "audit.json"
    if manifest_path.exists() or audit_path.exists():
        parser.error("Choose a fresh output directory for the I1 lock")
    path = args.tokenizer or Path(hf_hub_download(MODEL["repo"], "tokenizer.json", revision=MODEL["commit"]))
    trials, audit = build(Tokenizer.from_file(str(path)))
    write(audit_path, audit)
    write(manifest_path, {"design": NAME, "model": MODEL, "gpu": GPU, "settings": SETTINGS, "contrasts": CONTRASTS,
                          "items_sha256": digest(ITEMS), "protocol_sha256": digest(LOCK), "audit_sha256": digest(audit_path),
                          "tokenizer_sha256": digest(path), "trials": trials})
    print(f"Frozen {len(trials):,} prompts from 40 originals. Manifest SHA-256 {digest(manifest_path)}")


if __name__ == "__main__":
    main()
