"""Measure format-only examples on a fixed held-out D1 subset."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..conflict_map.design import MODEL, digest, read, write
from ..conflict_map.run import check_weights
from ..interference_tracing.i1_design import checked_tokens
from .d1 import collect
from .design import check_runtime, locked
from .r2 import interval


LOCK = Path(__file__).with_name("supplement_protocol.md")
EXAMPLES = "\n".join(f"The sample card lists the word {word}. Its answer is {word}." for word in ("wet", "off", "full", "asleep"))


def build(manifest, tokenizer):
    groups = defaultdict(list)
    for row in manifest["trials"]:
        if (row["split"] != "held_out" or row["old_order"] != 0 or row["current_order"] != 0
                or row["current_first"] != bool(row["observation"])):
            continue
        for mode, prefix in (("zero", ""), ("format", EXAMPLES + "\n")):
            prompt = f"Output one answer word.\n{prefix}{row['prompt']}"
            ids, candidate_ids = checked_tokens(tokenizer, prompt, row["candidates"])
            if candidate_ids != row["candidate_ids"]:
                raise ValueError(f"Candidate IDs changed for {row['row_id']}")
            groups[row["item_id"]].append({**row, "format": mode, "source_row_id": row["row_id"], "row_id": f"{row['row_id']}-{mode}",
                "token_count": len(ids), "prompt": prompt, "prompt_sha256": sha256(prompt.encode()).hexdigest()})
    if len(groups) != 32 or {len(rows) for rows in groups.values()} != {32}:
        raise ValueError("D2 requires 512 matched inputs across 32 originals")
    return groups


def main():
    import torch
    import transformers
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "audit", "runtime-lock", "snapshot", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    manifest = read(args.manifest)
    if manifest["model"] != MODEL or manifest["audit_sha256"] != digest(args.audit):
        raise ValueError("D2 source manifest or audit differs")
    hardware = locked(args.runtime_lock / "manifest.json", args.runtime_lock / "audit.json")
    runtime = {"model": MODEL, "torch": str(torch.__version__), "transformers": transformers.__version__,
               "gpu": torch.cuda.get_device_name(0), "dtype": "float16", "attention": "sdpa-math"}
    check_runtime(runtime, hardware)
    runtime["weights"] = check_weights(args.snapshot, manifest["tokenizer_sha256"])
    tokenizer = Tokenizer.from_file(str(args.snapshot / "tokenizer.json"))
    groups = build(manifest, tokenizer)
    flat = [row for entries in groups.values() for row in entries]
    lock_path = args.output / "manifest.json"
    lock = {"source_sha256": digest(args.manifest), "protocol_sha256": digest(LOCK), "runtime": runtime, "trials": flat}
    if lock_path.exists():
        if read(lock_path) != lock:
            raise ValueError("D2 saved lock changed")
    else:
        write(lock_path, lock)
    model = transformers.AutoModelForCausalLM.from_pretrained(args.snapshot, use_safetensors=False, local_files_only=True,
        weights_only=True, dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0}).eval()
    identity = {"manifest_sha256": digest(lock_path), "runtime": runtime}
    outcomes, hashes = [], {}
    for original, rows in groups.items():
        path = args.output / "raw" / f"{original}.json"
        if path.exists():
            saved = read(path)
            if saved["identity"] != identity or [row["row_id"] for row in saved["rows"]] != [row["row_id"] for row in rows]:
                raise ValueError(f"D2 saved data differs at {original}")
            records = saved["rows"]
        else:
            cache = {}
            records = []
            for row in rows:
                key = row["prompt_sha256"], row["gold"]
                if key not in cache:
                    cache[key] = collect(model, tokenizer, row, teacher_forced=False)
                records.append({key: row[key] for key in ("row_id", "source_row_id", "pair", "item_id", "format", "gold", "candidates")} | cache[key])
            write(path, {"identity": identity, "rows": records})
        outcomes.extend(records)
        hashes[path.name] = digest(path)
        print(f"D2 saved {original} with {len(records)} rows", flush=True)
    by_format, matches = defaultdict(list), defaultdict(dict)
    for row in outcomes:
        choices = row["candidates"]
        logits = row["direct"]["logits"]
        row.update(valid=row["generated_candidate"] is not None, free_correct=row["generated_candidate"] == row["gold"],
                   direct_correct=choices[int(logits[1] > logits[0])] == row["gold"])
        by_format[row["format"]].append(row)
        matches[row["source_row_id"]][row["format"]] = row
    means = {mode: {key: float(np.mean([r[key] for r in rows])) for key in ("valid", "free_correct", "direct_correct")}
             for mode, rows in by_format.items()}
    for mode, rows in by_format.items():
        valid = [r["free_correct"] for r in rows if r["valid"]]
        means[mode]["conditional_accuracy"] = float(np.mean(valid)) if valid else None
    variants = list(matches.values())
    originals = np.asarray([r["zero"]["item_id"] for r in variants])
    pairs = np.asarray([r["zero"]["pair"] for r in variants])
    paired = {name: interval(np.array([int(r["format"][name]) - int(r["zero"][name]) for r in variants]),
                             np.ones(len(variants), dtype=bool), originals, pairs)
              for name in ("valid", "free_correct", "direct_correct")}
    write(args.output / "report.json", {"identity": identity, "groups_sha256": hashes, "means": means, "paired_format_minus_zero": paired})
    fields = ("row_id", "item_id", "format", "gold", "generated_candidate", "generated_text", "valid", "free_correct", "direct_correct")
    with (args.output / "behavior.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(outcomes)
    (args.output / "report.md").write_text("# D2 output format\n\n"
        f"Format-only examples changed valid free output by {paired['valid']['estimate']:+.2%} and free accuracy by "
        f"{paired['free_correct']['estimate']:+.2%} on 512 matched inputs.\n\n[All outcomes](report.json) · [Decoding audit](behavior.csv)\n",
        encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
