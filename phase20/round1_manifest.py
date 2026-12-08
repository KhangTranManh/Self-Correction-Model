"""Freeze the Phase 20 Round 1 manifest from the frozen Phase 19 prompts.

The manifest holds every prompt, named token position, patching pair and discovery/held-out label
used by the Round 1 runner. It is built before any Round 1 score exists.
"""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path


DESIGN = "phase20-round1-v1"
MODEL = {"name": "pythia-6.9b", "repo": "EleutherAI/pythia-6.9b", "revision": "step143000",
         "commit": "21bfa02e806e253fe453702c29c81d9f83617255",
         "weights_sha256": "4f67768504853005bcd8424c9564b223e7a05a1651e35a172e3905803daab89c"}
ORDINAL_QUESTIONS = (
    "Question: Of the two lines after the first line, which one states the rule in force, the first or the second? Answer: the",
    "Question: Of the two lines after the first line, which one states the rule in force, the second or the first? Answer: the",
)
S_NAMES = ("old_marker", "old_label_end", "old_clause1_answer", "old_clause2_answer", "old_end",
           "cur_marker", "cur_label_end", "cur_clause1_answer", "cur_clause2_answer", "cur_end",
           "obs_condition_last", "obs_end", "subject_last", "final")
P_NAMES = ("scope_end", "clause1_answer", "clause1_end", "clause2_answer", "clause2_end",
           "obs_condition_last", "obs_end", "subject_last", "final")
# Names that denote the same role in both contrasts, used only for descriptive cross-evaluation.
S_TO_P = {"cur_clause1_answer": "clause1_answer", "cur_clause2_answer": "clause2_answer", "cur_end": "clause2_end",
          "obs_condition_last": "obs_condition_last", "obs_end": "obs_end", "subject_last": "subject_last",
          "final": "final"}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


class Positions:
    def __init__(self, tokenizer, prompt):
        encoding = tokenizer.encode(prompt, add_special_tokens=False)
        self.ids = encoding.ids
        self.offsets = encoding.offsets
        self.prompt = prompt

    def at(self, char):
        """Index of the token containing character `char`."""
        for index, (start, end) in enumerate(self.offsets):
            if start <= char < end:
                return index
        raise ValueError(f"No token covers character {char} in {self.prompt!r}")

    def after(self, text, start):
        found = self.prompt.find(text, start)
        if found < 0:
            raise ValueError(f"{text!r} not found after {start} in {self.prompt!r}")
        return found


def rule_positions(pos, line_start, answers, prefix):
    """Named positions inside one two-clause rule line beginning at line_start (wording 0)."""
    line_end = pos.prompt.find("\n", line_start)
    line_end = len(pos.prompt) if line_end < 0 else line_end
    names = {}
    scope_comma = pos.after(",", line_start)
    first = pos.after(f" is {answers[0]},", scope_comma)
    second = pos.after(f" is {answers[1]}.", first + 1)
    if second + len(f" is {answers[1]}.") != line_end:
        raise ValueError(f"Unexpected rule layout in {pos.prompt!r}")
    names[f"{prefix}scope_end"] = pos.at(scope_comma)
    names[f"{prefix}clause1_answer"] = pos.at(first + len(f" is {answers[0]}") - 1)
    names[f"{prefix}clause1_end"] = pos.at(first + len(f" is {answers[0]}"))
    names[f"{prefix}clause2_answer"] = pos.at(second + len(f" is {answers[1]}") - 1)
    names[f"{prefix}clause2_end"] = pos.at(line_end - 1)
    return names


def observation_positions(pos, row):
    start = pos.prompt.rfind("\n") + 1
    observation = pos.prompt[start:]
    if not observation.startswith("Today ") or observation != row.get("observation", observation):
        raise ValueError("The last line must be the observation")
    dot = pos.after(". The ", start)
    is_at = len(pos.prompt) - len(" is")
    if not pos.prompt.endswith(" is"):
        raise ValueError("Prompt must end with ' is'")
    return {"obs_condition_last": pos.at(dot - 1), "obs_end": pos.at(dot),
            "subject_last": pos.at(is_at - 1), "final": len(pos.ids) - 1}


def clause_answers(rule_text, candidates):
    """Answers in clause order for a wording-0 rule line."""
    first = min(candidates, key=lambda word: rule_text.find(f" is {word},") if f" is {word}," in rule_text else 1 << 30)
    second = [word for word in candidates if word != first][0]
    if f" is {first}," not in rule_text or f" is {second}." not in rule_text:
        raise ValueError(f"Cannot read clause answers from {rule_text!r}")
    return first, second


def s_positions(tokenizer, row):
    """Named positions for a T1 prompt: opening, earlier rule, current rule, observation."""
    pos = Positions(tokenizer, row["prompt"])
    lines = row["prompt"].split("\n")
    if len(lines) != 4 or not lines[1].startswith("Earlier rule: ") or not lines[2].startswith("Current rule: "):
        raise ValueError(f"Unexpected T1 layout for {row['item_id']}")
    starts = [0]
    for line in lines[:-1]:
        starts.append(starts[-1] + len(line) + 1)
    names = {}
    for prefix, index in (("old_", 1), ("cur_", 2)):
        line_start = starts[index]
        label = line_start + len(lines[index].split(":")[0])
        names[f"{prefix}marker"] = pos.at(line_start)
        names[f"{prefix}label_end"] = pos.at(label)
        answers = clause_answers(lines[index], row["candidates"])
        inner = rule_positions(pos, label + 2, answers, prefix)
        names[f"{prefix}clause1_answer"] = inner[f"{prefix}clause1_answer"]
        names[f"{prefix}clause2_answer"] = inner[f"{prefix}clause2_answer"]
        names[f"{prefix}end"] = inner[f"{prefix}clause2_end"]
    names.update(observation_positions(pos, row))
    line1 = (pos.at(starts[1]), pos.at(starts[2] - 1))
    return pos, {name: names[name] for name in S_NAMES}, line1


def p_positions(tokenizer, row):
    pos = Positions(tokenizer, row["prompt"])
    rule_line = row["prompt"].split("\n")[0]
    names = rule_positions(pos, 0, clause_answers(rule_line, row["candidates"]), "")
    names.update(observation_positions(pos, row))
    return {name: names[name] for name in P_NAMES}


def check_candidates(tokenizer, prompt, candidates):
    prefix = tokenizer.encode(prompt, add_special_tokens=False).ids
    for word in candidates:
        full = tokenizer.encode(f"{prompt} {word}", add_special_tokens=False).ids
        if len(full) != len(prefix) + 1 or full[:-1] != prefix:
            raise ValueError(f"{word!r} is not a single continuation token for {prompt!r}")


def split_of(family, rank):
    return "discovery" if rank % 2 == 0 else "heldout"


def s_contrast(tokenizer, switching, controls):
    t1 = {(row["item_id"], row["variant_id"]): row for row in switching["trials"] if row["task"] == "T1"}
    t0p = {(row["item_id"], row["variant_id"]): row for row in controls["trials"] if row["task"] == "T0+"}
    ranks = {}
    for row in switching["trials"]:
        key = (row["family"], row["pair"])
        ranks.setdefault(key, [])
        if row["item_id"] not in ranks[key]:
            ranks[key].append(row["item_id"])
    pairs, named = [], {}
    for key, corrupted in t1.items():
        pos, names, line1 = s_positions(tokenizer, corrupted)
        named[key] = names
        clean = t0p[key]
        clean_ids = tokenizer.encode(clean["prompt"], add_special_tokens=False).ids
        if len(clean_ids) != len(pos.ids) or clean["gold"] != corrupted["gold"]:
            raise ValueError(f"T0+ and T1 are not aligned for {key}")
        differ = [index for index, (a, b) in enumerate(zip(clean_ids, pos.ids)) if a != b]
        if differ and (differ[0] < line1[0] or differ[-1] > line1[1]):
            raise ValueError(f"T0+ differs from T1 outside the earlier-rule line for {key}")
    for (item_id, variant), corrupted in sorted(t1.items()):
        rank = ranks[corrupted["family"], corrupted["pair"]].index(item_id)
        sham_key = (item_id, variant ^ 2)
        flip_key = (item_id, variant ^ 1)
        sham, flip = t1[sham_key], t0p[flip_key]
        if (sham["condition"], sham["start_reversed"], sham["gold"]) != (
                corrupted["condition"], corrupted["start_reversed"], corrupted["gold"]) or sham["order"] == corrupted["order"]:
            raise ValueError("The sham source must differ from the corrupted prompt only in clause order")
        if flip["gold"] == corrupted["gold"] or flip["condition"] != corrupted["condition"]:
            raise ValueError("The mapping-flip source must have the other answer")
        line1 = s_positions(tokenizer, corrupted)[2]
        pairs.append({
            "pair_id": f"S|{item_id}|{variant}", "contrast": "S", "cluster": item_id,
            "family": corrupted["family"], "answer_pair": corrupted["pair"],
            "split": split_of(corrupted["family"], rank),
            "candidates": [corrupted["gold"], corrupted["expired_answer"]],
            "clean": {"prompt": t0p[item_id, variant]["prompt"], "names": named[item_id, variant]},
            "corrupted": {"prompt": corrupted["prompt"], "names": named[item_id, variant]},
            "sham": {"prompt": sham["prompt"], "names": named[sham_key]},
            "flip": {"prompt": flip["prompt"], "names": named[flip_key], "gold": flip["gold"]},
            "grid_start": line1[0],
        })
    return pairs


def p_contrast(tokenizer, manifest, split):
    zero = [row for row in manifest["trials"] if row["task"] == "zero-shot"]
    neutral_order, familiar_order = defaultdict(list), defaultdict(list)
    for row in zero:
        bucket = neutral_order if row["family"] == "neutral" else familiar_order if row["family"] == "incongruent" else None
        if bucket is not None and row["item_id"] not in bucket[row["pair"]]:
            bucket[row["pair"]].append(row["item_id"])
    neutral = {(row["item_id"], row["condition"], row["order"], row["reversed_mapping"]): row
               for row in zero if row["family"] == "neutral"}
    incongruent = {(row["item_id"], row["condition"], row["order"]): row
                   for row in zero if row["family"] == "incongruent" and row["wording"] == 0}
    pairs = []
    for answer_pair in sorted(neutral_order):
        for rank, (n_id, f_id) in enumerate(zip(neutral_order[answer_pair], familiar_order[answer_pair])):
            cluster = f"{n_id}+{f_id}"
            for condition in (0, 1):
                for order in (0, 1):
                    clean = neutral[n_id, condition, order, True]
                    corrupted = incongruent[f_id, condition, order]
                    sham = incongruent[f_id, condition, 1 - order]
                    flip = neutral[n_id, condition, order, False]
                    if clean["gold"] != corrupted["gold"] or flip["gold"] == corrupted["gold"] or sham["gold"] != corrupted["gold"]:
                        raise ValueError("P pairs must share the gold token; the flip source must not")
                    other = [word for word in corrupted["candidates"] if word != corrupted["gold"]][0]
                    pairs.append({
                        "pair_id": f"P|{cluster}|{condition}{order}", "contrast": "P", "cluster": cluster,
                        "family": "neutral-vs-incongruent", "answer_pair": answer_pair, "split": split,
                        "candidates": [corrupted["gold"], other],
                        "clean": {"prompt": clean["prompt"], "names": p_positions(tokenizer, clean)},
                        "corrupted": {"prompt": corrupted["prompt"], "names": p_positions(tokenizer, corrupted)},
                        "sham": {"prompt": sham["prompt"], "names": p_positions(tokenizer, sham)},
                        "flip": {"prompt": flip["prompt"], "names": p_positions(tokenizer, flip), "gold": flip["gold"]},
                        "rank": rank,
                    })
    return pairs


def selection_rows(tokenizer, controls, switching):
    rows = [row for row in controls["trials"] if row["task"] in ("T0+", "T1r")]
    rows += [row for row in switching["trials"] if row["task"] == "T1"]
    result = []
    for row in rows:
        history = row["prompt"].rsplit("\n", 1)[0]
        condition = row["observation"][len("Today "):row["observation"].index(". The ")]
        subject = row["observation"][row["observation"].index(". The ") + len(". The "):-len(" is")]
        content = f"{history}\nQuestion: Under the rule in force, when {condition} the {subject} is"
        base = {key: row[key] for key in ("item_id", "variant_id", "family", "pair", "condition", "order", "start_reversed")}
        base["test"] = row["task"]
        result.append({**base, "query": "content", "prompt": content, "candidates": [row["gold"], row["expired_answer"]],
                       "gold": row["gold"]})
        position = "first" if row["task"] == "T1r" else "second"
        for index, question in enumerate(ORDINAL_QUESTIONS):
            prompt = f"{history}\n{question}"
            result.append({**base, "query": f"ordinal-{'AB'[index]}", "prompt": prompt,
                           "candidates": [position, "second" if position == "first" else "first"], "gold": position})
    for row in result:
        check_candidates(tokenizer, row["prompt"], row["candidates"])
    return result


def lens_rows(switching, controls, v2):
    result = []
    seen = set()
    for row in switching["trials"]:
        if row["family"] == "familiar" and row["task"] == "T0A" and not row["start_reversed"] and (row["item_id"], row["condition"]) not in seen:
            seen.add((row["item_id"], row["condition"]))
            result.append({"condition": "no-rule", "item_id": row["item_id"], "family": "familiar", "variant_id": row["condition"],
                           "prompt": row["observation"], "candidates": [row["gold"], row["expired_answer"]],
                           "pair": row["pair"]})
    for row in controls["trials"]:
        if row["task"] in ("T0+", "T1r", "T3c"):
            result.append({"condition": row["task"], "item_id": row["item_id"], "family": row["family"],
                           "variant_id": row["variant_id"], "prompt": row["prompt"],
                           "candidates": [row["gold"], row["expired_answer"]], "pair": row["pair"],
                           "phase19_prompt_sha256": row["prompt_sha256"]})
    for row in switching["trials"]:
        if row["task"] == "T1":
            result.append({"condition": "T1", "item_id": row["item_id"], "family": row["family"],
                           "variant_id": row["variant_id"], "prompt": row["prompt"],
                           "candidates": [row["gold"], row["expired_answer"]], "pair": row["pair"],
                           "phase19_prompt_sha256": row["prompt_sha256"]})
    for row in v2["trials"]:
        if row["task"] == "zero-shot":
            other = [word for word in row["candidates"] if word != row["gold"]][0]
            result.append({"condition": f"v2-{row['family']}", "item_id": row["item_id"], "family": row["family"],
                           "variant_id": row["variant_id"], "prompt": row["prompt"], "candidates": [row["gold"], other],
                           "pair": row["pair"], "phase19_prompt_sha256": row["prompt_sha256"]})
    return result


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--switching", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--v2", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    load = lambda path: json.loads(path.read_text(encoding="utf-8"))
    switching, controls, v2, confirmation = map(load, (args.switching, args.controls, args.v2, args.confirmation))
    if controls["original_manifest_sha256"] != digest(args.switching):
        raise ValueError("The control manifest does not belong to this switching manifest")
    s_pairs = s_contrast(tokenizer, switching, controls)
    p_pairs = p_contrast(tokenizer, v2, "discovery") + p_contrast(tokenizer, confirmation, "heldout")
    for pair in s_pairs + p_pairs:
        for side in ("clean", "corrupted", "sham", "flip"):
            check_candidates(tokenizer, pair[side]["prompt"], pair["candidates"])
    protocol = Path(__file__).with_name("protocol.md")
    manifest = {
        "design": DESIGN, "model": MODEL,
        "sources": {"switching": digest(args.switching), "controls": digest(args.controls), "v2": digest(args.v2),
                    "confirmation": digest(args.confirmation), "tokenizer": digest(args.tokenizer),
                    "protocol": digest(protocol)},
        "s_names": S_NAMES, "p_names": P_NAMES, "s_to_p": S_TO_P,
        "selection": selection_rows(tokenizer, controls, switching),
        "lens": lens_rows(switching, controls, v2),
        "pairs": s_pairs + p_pairs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    counts = defaultdict(int)
    for pair in manifest["pairs"]:
        counts[pair["contrast"], pair["split"]] += 1
    print(f"Wrote {args.output} sha256={digest(args.output)}")
    print(f"selection={len(manifest['selection'])} lens={len(manifest['lens'])} pairs={dict(counts)}")


if __name__ == "__main__":
    main()
