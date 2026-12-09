"""Collect the paired direct, free, and teacher-forced D1 records."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from pathlib import Path
import re

from ..conflict_map.design import MODEL, digest, read, write
from ..conflict_map.run import check_weights
from .design import check_runtime, locked


LOCK = Path(__file__).with_name("r2_protocol.md")


def first_word(text, choices):
    match = re.match(r"\s*([A-Za-z]+)\b", text)
    word = match.group(1).lower() if match else None
    return word if word in choices else None


def collect(model, tokenizer, row, teacher_forced=True):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    prompt = row["prompt"]
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if len(ids) != row["token_count"] or sha256(prompt.encode()).hexdigest() != row["prompt_sha256"]:
        raise ValueError(f"Tokenization or prompt hash changed for {row['row_id']}")
    device = torch.device("cuda:0")
    choices = row["candidates"]
    candidate_ids = row["candidate_ids"]
    index = choices.index(row["gold"])

    def distribution(logits):
        vector = logits.float()
        options = vector[candidate_ids]
        values = (options - vector.logsumexp(dim=-1)).exp()
        if not torch.isfinite(options).all():
            raise ValueError("Non-finite D1 candidate logits")
        return {"logits": options.tolist(), "gold_margin": float(options[index] - options[1 - index]),
                "probabilities": values.tolist(), "argmax": int(vector.argmax())}

    def forward(sequence):
        tokens = torch.tensor([sequence], device=device)
        return distribution(model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits[0, -1])

    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        direct = forward(ids)
        tokens = torch.tensor([ids], device=device)
        decoding = model.generate(input_ids=tokens, attention_mask=torch.ones_like(tokens), do_sample=False,
                                  max_new_tokens=8, use_cache=True, pad_token_id=model.config.eos_token_id,
                                  eos_token_id=model.config.eos_token_id, return_dict_in_generate=True, output_scores=True)
        generated = decoding.sequences[0, len(ids):].tolist()
        forced = {}
        for side, choice in ((("gold", index), ("alternative", 1 - index)) if teacher_forced else ()):
            phrase = f"{prompt} {choices[choice]}."
            forced_ids = tokenizer.encode(phrase, add_special_tokens=False).ids
            if forced_ids[:len(ids) + 1] != ids + [candidate_ids[choice]] or len(forced_ids) != len(ids) + 2:
                raise ValueError(f"D1 teacher prefix is not two matched tokens for {row['row_id']}")
            forced[side] = [direct, forward(forced_ids[:-1]), forward(forced_ids)]
        steps = [distribution(scores[0]) for scores in decoding.scores]
    text = tokenizer.decode(generated, skip_special_tokens=True)
    word = first_word(text, choices)
    first = generated[0] if generated else None
    return {"direct": direct, "generation_steps": steps, "generated_ids": generated, "generated_text": text, "generated_candidate": word,
            "first_token_compliant": first in candidate_ids, "first_token_matches_direct_argmax": first == direct["argmax"],
            "teacher_forced": forced}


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
        raise ValueError("The D1 source manifest or audit changed")
    hardware = locked(args.runtime_lock / "manifest.json", args.runtime_lock / "audit.json")
    runtime = {"model": MODEL, "torch": str(torch.__version__), "transformers": transformers.__version__,
               "gpu": torch.cuda.get_device_name(0), "dtype": "float16", "attention": "sdpa-math"}
    check_runtime(runtime, hardware)
    runtime["weights"] = check_weights(args.snapshot, manifest["tokenizer_sha256"])
    tokenizer = Tokenizer.from_file(str(args.snapshot / "tokenizer.json"))
    model = transformers.AutoModelForCausalLM.from_pretrained(args.snapshot, use_safetensors=False, local_files_only=True,
        weights_only=True, dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0}).eval()
    sets = defaultdict(list)
    for row in manifest["trials"]:
        if row["split"] == "held_out" and row["old_order"] == row["current_order"] == 0:
            sets[row["item_id"]].append(row)
    identity = {"manifest_sha256": digest(args.manifest), "protocol_sha256": digest(LOCK), "runtime": runtime}
    if len(sets) != 32 or {len(rows) for rows in sets.values()} != {32}:
        raise ValueError("The locked D1 subset must cover 1,024 rows across 32 originals")
    records, checksums = [], {}
    for item, rows in sets.items():
        path = args.output / "raw" / f"{item}.json"
        if path.is_file():
            saved = read(path)
            if saved["identity"] != identity or [row["row_id"] for row in saved["rows"]] != [row["row_id"] for row in rows]:
                raise ValueError(f"D1 saved group differs for {item}")
            scored = saved["rows"]
        else:
            cache = {}
            scored = []
            for row in rows:
                key = (row["prompt_sha256"], row["gold"])
                if key not in cache:
                    cache[key] = collect(model, tokenizer, row)
                scored.append({"row_id": row["row_id"], "item_id": item, "arm": row["arm"], "gold": row["gold"],
                    "conflict": row["arm"] == "rules" and row["gold"] != row["old_rule_answer"],
                    "candidates": row["candidates"], **cache[key]})
            write(path, {"identity": identity, "rows": scored})
        records.extend(scored)
        checksums[path.name] = digest(path)
        print(f"D1 {item} saved with {len(scored)} rows", flush=True)
    by_arm = defaultdict(list)
    for row in records:
        group = "conflict" if row["conflict"] else ("agreement" if row["arm"] == "rules" else "neutral")
        by_arm[group].append(row)
    stats = {}
    for arm, rows in by_arm.items():
        valid = sum(row["generated_candidate"] is not None for row in rows)
        right = sum(row["generated_candidate"] == row["gold"] for row in rows)
        stats[arm] = {"rows": len(rows), "direct_accuracy": sum(row["direct"]["gold_margin"] > 0 or (
            row["direct"]["gold_margin"] == 0 and row["gold"] == row["candidates"][0]) for row in rows) / len(rows),
            "valid_output": valid / len(rows), "free_accuracy": right / len(rows), "conditional_accuracy": right / valid if valid else None,
            "first_token_compliance": sum(row["first_token_compliant"] for row in rows) / len(rows),
            "first_token_matches_direct_argmax": sum(row["first_token_matches_direct_argmax"] for row in rows) / len(rows)}
    write(args.output / "report.json", {"identity": identity, "groups_sha256": checksums, "conditions": stats})
    with (args.output / "behavior.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ("row_id", "item_id", "arm", "conflict", "gold", "generated_candidate", "generated_text", "first_token_compliant")
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    lines = ["# D1 output trajectories", "", "| Condition | Rows | Direct % | Valid free output % | Free accuracy % |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for arm, row in stats.items():
        lines.append(f"| {arm} | {row['rows']} | {row['direct_accuracy']:.2%} | {row['valid_output']:.2%} | {row['free_accuracy']:.2%} |")
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
