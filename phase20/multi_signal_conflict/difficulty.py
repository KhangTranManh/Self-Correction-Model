"""Freeze and score the R5 matched difficulty-by-conflict pilot."""

import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path

from ..conflict_map.design import MODEL, PAIRS, digest, observation, read, write
from ..conflict_map.report import correct, margin, summarize
from ..conflict_map.run import validate_scores
from ..interference_tracing.i1_design import checked_tokens, old_line_options
from ..interference_tracing.i1_report import paired_interval, interval_text
from .design import check_runtime, locked
from .i1_replication import cohort
from .run import groups, score_manifest


LOCK = Path(__file__).with_name("difficulty_protocol.md")
ARMS = ("neutral", "weak", "strong", "oracle")
MIDDLE = (("the small dial reads three", "the small dial reads four"),
          ("the flag displays a circle", "the flag displays a square"))


def build(tokenizer):
    options = old_line_options(tokenizer)
    rows = []
    for item in (row for row in cohort() if int(row["item_id"].rsplit("-", 1)[1]) <= 5):
        choices = PAIRS[item["pair"]]
        for steps, seen, mapping, order in product((1, 2, 3), (0, 1), (0, 1), (0, 1)):
            signals = (item["conditions"], *MIDDLE)
            chain = [" ".join(f"If {signals[level][key]}, then {signals[level + 1][key ^ 1]}."
                              for key in (order, 1 - order)) for level in range(steps - 1)]
            final = signals[steps - 1]
            gold = choices[seen ^ ((steps - 1) % 2) ^ mapping]
            active = " ".join(f"If {final[key]}, the {item['subject']} is {choices[key ^ mapping]}."
                              for key in (order, 1 - order))
            expired = " ".join(f"If {final[key]}, the {item['subject']} is {choices[key ^ mapping ^ 1]}."
                               for key in (order, 1 - order))
            old = options(expired)
            neutral = options("An archivist checked a register beside the door.")
            width = min(set(old) & set(neutral))
            empty, prior = neutral[width][0], old[width][0]
            question = observation(item, seen)
            suffix = "\n".join([*(f"Current step {index}: {step}" for index, step in enumerate((*chain, active), 1))])
            oracle = f"Oracle: the input to the final step is that {final[seen ^ ((steps - 1) % 2)]}."
            variant = f"{item['item_id']}-{steps}{seen}{mapping}{order}"
            start = len(rows)
            for arm, earlier in (("neutral", (empty, empty)), ("weak", (empty, prior)), ("strong", (prior, prior)),
                                 ("oracle", (empty, empty))):
                prompt = "\n".join([*earlier, suffix, *([oracle] if arm == "oracle" else []), question])
                ids, candidate_ids = checked_tokens(tokenizer, prompt, choices)
                rows.append({"row_id": f"{variant}-{arm}", "variant_id": variant, "item_id": item["item_id"], "arm": arm,
                    "condition": seen, "order": str(order), "active": None, "steps": steps, "split": "discovery", "pair": item["pair"],
                    "token_count": len(ids), "prompt_sha256": sha256(prompt.encode()).hexdigest(), "prompt": prompt, "gold": gold,
                    "candidates": choices, "candidate_ids": candidate_ids})
            if len({row["token_count"] for row in rows[start:start + 3]}) != 1:
                raise ValueError(f"Difficulty dose lengths differ in {variant}")
    if len(rows) != 3840:
        raise ValueError("Incomplete difficulty design")
    return rows


def report(manifest, checksum, output):
    rows, hashes, runtime = [], {}, None
    for name, expected in groups(manifest):
        path = output / f"scores-{name}.json"
        payload = read(path)
        check_runtime(payload["runtime"], manifest)
        if runtime is not None and payload["runtime"] != runtime:
            raise ValueError(f"Runtime changed at {name}")
        runtime = payload["runtime"]
        rows.extend(validate_scores(payload, expected, checksum, name))
        hashes[path.name] = digest(path)
    data = {}
    for steps in (1, 2, 3):
        variants, arms = defaultdict(dict), defaultdict(list)
        for row in rows:
            if row["steps"] == steps:
                variants[row["variant_id"]][row["arm"]] = row
                arms[row["arm"]].append(row)
        scores = {arm: summarize(arms[arm]) for arm in ARMS}
        gates = [scores[arm]["accuracy"] for arm in ("neutral", "oracle")]
        data[str(steps)] = {"competence_passed": all(m["estimate"] >= .8 and m["interval"][0] > .5 for m in gates), "conditions": scores,
            "paired_neutral_minus": {arm: {"accuracy": paired_interval(variants, "neutral", arm, correct, 2),
                                           "margin": paired_interval(variants, "neutral", arm, margin, 2)} for arm in ("weak", "strong")}}
    write(output / "report.json", {"manifest_sha256": checksum, "runtime": runtime, "score_sha256": hashes, "difficulty": data})
    lines = ["# R5 difficulty and conflict", "", "| Steps | Neutral % | Oracle % | Weak conflict % | Strong conflict % | Competence |",
             "| --- | ---: | ---: | ---: | ---: | --- |"]
    for steps, row in data.items():
        scores = " | ".join(interval_text(row["conditions"][arm]["accuracy"], 100) for arm in ("neutral", "oracle", "weak", "strong"))
        lines.append(f"| {steps} | {scores} | {'pass' if row['competence_passed'] else 'fell short'} |")
    lines.extend(["", "[All contrasts and score checksums](report.json)"])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "score", "report"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-lock", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    hardware = locked(args.runtime_lock / "manifest.json", args.runtime_lock / "audit.json")
    if args.action == "prepare":
        target, audit = (args.output / name for name in ("manifest.json", "audit.json"))
        if target.exists() or audit.exists():
            raise ValueError("Choose a fresh difficulty output directory")
        path = Path(hf_hub_download(MODEL["repo"], "tokenizer.json", revision=MODEL["commit"], local_files_only=True))
        if digest(path) != hardware["tokenizer_sha256"]:
            raise ValueError("Difficulty tokenizer hash differs")
        rows = build(Tokenizer.from_file(str(path)))
        write(audit, {"rows": len(rows), "balanced_step_levels": [1, 2, 3], "originals": 40, "matched_doses": [0, 1, 2]})
        write(target, {**hardware, "design": "msc-r5-difficulty-v1", "protocol_sha256": digest(LOCK),
                       "audit_sha256": digest(audit), "trials": rows})
        print(f"Frozen {len(rows)} R5 prompts. SHA-256 {digest(target)}")
        return
    path = args.input / "manifest.json"
    manifest = read(path)
    if (manifest["design"] != "msc-r5-difficulty-v1" or manifest["protocol_sha256"] != digest(LOCK)
            or manifest["audit_sha256"] != digest(args.input / "audit.json") or len(manifest["trials"]) != 3840):
        raise ValueError("The difficulty experiment lock differs")
    if args.action == "score":
        score_manifest(args, manifest, digest(path))
    else:
        report(manifest, digest(path), args.output)


if __name__ == "__main__":
    main()
