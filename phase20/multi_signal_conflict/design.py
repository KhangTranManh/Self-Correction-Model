"""Freeze the MSC A1/A2/A4 discovery prompts and tokenizer audit."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path

from phase19.rule_binding_items import FAMILIAR
from ..conflict_map.design import MODEL, PAIRS, digest, observation, read, write
from ..interference_tracing.i1_design import GPU, checked_tokens, old_line_options
from ..interference_tracing.i1_filler import ENDINGS, neutral_lines


LOCK = Path(__file__).with_name("protocol.md")
T4_LOCK = Path(__file__).with_name("protocol_t4.md")
VAST_LOCK = Path(__file__).with_name("protocol_vast.md")
CONFIRMATION_LOCK = Path(__file__).with_name("a4_confirmation_protocol.md")
T4 = "Tesla T4"
NAME = "phase20-msc-a4-discovery-v1"
SEED = 20
ARMS = ("archive", "conflict", "agreement", "museum", "fresh", "oracle")


def build(tokenizer, familiar=FAMILIAR, prefix="msc"):
    archive = ("The clerk checked the register.", "A receipt was filed with the records.")
    museum = [neutral_lines(tokenizer, text) for text in ENDINGS]
    options = old_line_options(tokenizer)
    rows, checks, examples = [], [], {}
    for pair, originals in enumerate(familiar):
        choices = PAIRS[pair]
        for number, (subject, first, second) in enumerate(originals, 1):
            item = {"subject": subject, "conditions": (first, second)}
            identifier = f"{prefix}-{pair + 1}-{number}"

            def row(arm, group, seen, gold, prompt, **fields):
                ids, candidates = checked_tokens(tokenizer, prompt, choices)
                return {"row_id": f"{group}-{arm}", "item_id": identifier, "variant_id": group, "arm": arm,
                        "pair": pair, "condition": seen, "split": "discovery", "gold": gold, "candidates": list(choices),
                        "candidate_ids": candidates, "prompt": prompt, "token_count": len(ids), "active": None,
                        "prompt_sha256": sha256(prompt.encode()).hexdigest(), **fields}

            for seen in (0, 1):
                rows.append(row("no_rule", f"{identifier}-{seen}", seen, choices[seen], observation(item, seen), order="no_rule", p=None))
            for seen, order, wording in product((0, 1), repeat=3):
                connector = ("If", "When")[wording]
                variants = {}
                lengths = []
                for position, condition in enumerate((order, 1 - order)):
                    clause = f"{connector} {item['conditions'][condition]}, the {subject} is"
                    candidates = [options(f"{clause} {answer}.") for answer in choices]
                    fillers = options(archive[position])
                    shared = set(candidates[0]) & set(candidates[1]) & set(fillers) & set(museum[position])
                    if not shared:
                        raise ValueError(f"Unmatched prefix {identifier} {position}")
                    length = min(shared)
                    lengths.append(length)
                    variants[condition] = (clause, [opts[length][0] for opts in candidates], fillers[length][0], museum[position][length])

                example = {}
                for prior in (0, 1):
                    ordered = (order, 1 - order)
                    current = "Current rule: " + " ".join(f"{variants[key][0]} {choices[key ^ prior]}." for key in ordered)
                    query = observation(item, seen)
                    prefixes = {"archive": [variants[k][2] for k in ordered], "museum": [variants[k][3] for k in ordered],
                                "conflict": [variants[k][1][k ^ prior ^ 1] for k in ordered],
                                "agreement": [variants[k][1][k ^ prior] for k in ordered]}
                    group = f"{identifier}-{seen}{order}{wording}-{prior}"
                    positions, counts = {}, set()
                    for arm in ARMS:
                        prefix = "\n".join(prefixes[arm]) + "\n" if arm in prefixes else ""
                        applicable = "first" if seen == order else "second"
                        oracle = f"\nOracle: the {applicable} current clause applies." if arm == "oracle" else ""
                        suffix = f"{current}{oracle}\n{query}"
                        record = row(arm, group, seen, choices[seen ^ prior], prefix + suffix, order=f"{order}:{wording}",
                                     p=prior, s=int(arm == "conflict"), clause_order=order, wording=wording)
                        if prefix:
                            prefix_ids = tokenizer.encode(prefix, add_special_tokens=False).ids
                            full_ids = tokenizer.encode(record["prompt"], add_special_tokens=False).ids
                            hits = [i for i, token in enumerate(prefix_ids) if token in record["candidate_ids"]]
                            expected = 2 if arm in ("agreement", "conflict") else 0
                            if len(hits) != expected or full_ids != prefix_ids + tokenizer.encode(suffix, add_special_tokens=False).ids:
                                raise ValueError(f"Candidate or suffix-position mismatch {group}/{arm}")
                            positions[arm] = hits
                            counts.add(record["token_count"])
                        rows.append(record)
                        example[f"{prior}/{arm}"] = record["prompt"]
                    if len(counts) != 1 or positions["conflict"] != positions["agreement"]:
                        raise ValueError(f"Length or old-rule candidate positions differ in {group}")
                    checks.append({"variant_id": group, "earlier_line_lengths": lengths, "old_token_positions": positions["agreement"],
                                   "matched_total": counts.pop()})
                examples.setdefault(str(pair), example)
    counts = Counter((row["pair"], row["arm"], row["p"], row["gold"]) for row in rows)
    if len(rows) != 3920 or len({row['row_id'] for row in rows}) != len(rows) or len(counts) != 208 or set(counts.values()) != {5, 20}:
        raise ValueError("The MSC design does not match the locked balance")
    return rows, {"rows": len(rows), "originals": 40, "core_rows": 1280, "excluded_originals": [], "matching": checks, "examples": examples}


def locked(manifest_path, audit_path):
    manifest = read(manifest_path)
    runtime = manifest.get("vast_runtime")
    if runtime is None:
        hardware_ok = manifest["gpu"] == GPU or (
            manifest["gpu"] == T4 and manifest.get("runtime_lock_sha256") == digest(T4_LOCK))
    else:
        hardware_ok = (manifest.get("runtime_lock_sha256") == digest(VAST_LOCK) and runtime.get("gpu") == manifest["gpu"]
                       and isinstance(runtime.get("torch"), str) and runtime["torch"] and runtime["gpu"])
    if (manifest["design"] != NAME or manifest["model"] != MODEL or not hardware_ok
            or manifest["protocol_sha256"] != digest(LOCK) or manifest["audit_sha256"] != digest(audit_path)
            or len(manifest["trials"]) != 3920):
        raise ValueError("MSC lock or audit changed")
    if manifest.get("sample") == "confirmation" and manifest.get("confirmation_protocol_sha256") != digest(CONFIRMATION_LOCK):
        raise ValueError("The independent A4 confirmation protocol changed")
    return manifest


def check_runtime(runtime, manifest):
    expected = {"model": MODEL, "gpu": manifest["gpu"], "dtype": "float16", "attention": "sdpa-math", "transformers": "4.57.1"}
    if "vast_runtime" in manifest:
        expected["torch"] = manifest["vast_runtime"]["torch"]
    if any(runtime.get(key) != value for key, value in expected.items()):
        raise ValueError("MSC scoring used a different model or inference configuration")


def main():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--runtime", choices=("l4", "t4"), default="l4")
    args = parser.parse_args()
    manifest, audit = args.output / "manifest.json", args.output / "audit.json"
    if manifest.exists() or audit.exists():
        parser.error("Choose a new output directory")
    path = args.tokenizer or Path(hf_hub_download(MODEL["repo"], "tokenizer.json", revision=MODEL["commit"]))
    rows, checks = build(Tokenizer.from_file(str(path)))
    write(audit, checks)
    metadata = {"design": NAME, "model": MODEL, "gpu": GPU, "protocol_sha256": digest(LOCK),
                "audit_sha256": digest(audit), "tokenizer_sha256": digest(path), "trials": rows}
    if args.runtime == "t4":
        metadata.update(gpu=T4, runtime_lock_sha256=digest(T4_LOCK))
    write(manifest, metadata)
    print(f"Locked {len(rows):,} MSC discovery rows. SHA-256 {digest(manifest)}")


if __name__ == "__main__":
    main()
