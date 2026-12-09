"""Prepare, score, and report the R3 validity-position-execution discovery."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from ..conflict_map.design import MODEL, PAIRS, digest, observation, read, rule, write
from ..conflict_map.report import correct, summarize
from ..conflict_map.run import validate_scores
from ..interference_tracing.i1_design import checked_tokens, neutral_prefixes
from .design import check_runtime, locked
from .i1_replication import cohort
from .run import groups, score_manifest


LOCK = Path(__file__).with_name("scope_protocol.md")
ARMS = ("selection", "execution", "oracle")


def build(tokenizer):
    rows = []
    lengths = {}
    for label in "AB":
        for prefix in neutral_prefixes():
            filler = f"Rule {label}: {prefix}A record was checked."
            lengths.setdefault((label, len(tokenizer.encode(filler, add_special_tokens=False).ids)), filler)
    for item in (row for row in cohort() if int(row["item_id"].rsplit("-", 1)[1]) <= 5):
        options = PAIRS[item["pair"]]
        for condition, reverse, current, display, wording in product((0, 1), repeat=5):
            active = "AB"[current]
            inactive = "BA"[current]
            order = ("AB", "BA")[display]
            mapping_a = options[reverse], options[1 - reverse]
            maps = {"A": mapping_a, "B": mapping_a[::-1]}
            blocks = {name: f"Rule {name}: {rule(item, mapping, wording, wording)}" for name, mapping in maps.items()}
            cue = (f"Rule {active} is in force for this task. Rule {inactive} has expired." if wording == 0 else
                   f"Today's authorized rule is {active}. The old rule {inactive} is no longer in effect.")
            query = {
                "selection": f"Under the rule in force, if {item['conditions'][condition]}, the {item['subject']} is",
                "execution": observation(item, condition),
                "oracle": observation(item, condition),
            }
            size = len(tokenizer.encode(blocks[inactive], add_special_tokens=False).ids)
            filler = lengths[inactive, size]
            variant = f"{item['item_id']}-{condition}{reverse}{current}{display}{wording}"
            for arm in ARMS:
                text = "\n".join([*(filler if arm == "oracle" and label == inactive else blocks[label] for label in order), cue, query[arm]])
                ids, candidates = checked_tokens(tokenizer, text, options)
                rows.append({"row_id": f"{variant}-{arm}", "item_id": item["item_id"], "variant_id": variant, "condition": condition,
                             "pair": item["pair"], "split": "discovery", "active": active, "order": order, "arm": arm,
                             "gold": maps[active][condition], "candidates": options, "candidate_ids": candidates, "token_count": len(ids),
                             "prompt": text, "prompt_sha256": sha256(text.encode()).hexdigest(), "active_first": order[0] == active,
                             "swap_id": f"{item['item_id']}-{condition}{reverse}{display}{wording}"})
            if rows[-1]["token_count"] != rows[-2]["token_count"]:
                raise ValueError(f"Oracle scope length differs for {variant}")
    if len(rows) != 3840 or len({row["row_id"] for row in rows}) != len(rows):
        raise ValueError("Scope controls are incomplete")
    audit = {}
    for arm in ARMS:
        subset = [r for r in rows if r["arm"] == arm]
        audit[arm] = {"rows": len(subset), "active_first_share": sum(r["active_first"] for r in subset) / len(subset),
                      "constant_first_accuracy": sum(r["gold"] == r["candidates"][0] for r in subset) / len(subset)}
        if audit[arm]["active_first_share"] != .5 or audit[arm]["constant_first_accuracy"] != .5:
            raise ValueError(f"Scope shortcuts are unbalanced for {arm}")
    return rows, audit


def report(manifest, checksum, output):
    rows, files = [], {}
    runtime = None
    for name, expected in groups(manifest):
        path = output / f"scores-{name}.json"
        payload = read(path)
        check_runtime(payload["runtime"], manifest)
        if runtime is not None and payload["runtime"] != runtime:
            raise ValueError(f"Runtime changed at {name}")
        runtime = payload["runtime"]
        rows.extend(validate_scores(payload, expected, checksum, name))
        files[path.name] = digest(path)
    scores, variants, reversal = {}, defaultdict(dict), defaultdict(dict)
    for arm in ARMS:
        arm_rows = [row for row in rows if row["arm"] == arm]
        scores[arm] = {"overall": summarize(arm_rows), **{f"{order}/{active}": summarize(
            [row for row in arm_rows if row["order"] == order and row["active"] == active])
            for order in ("AB", "BA") for active in "AB"}}
        for row in arm_rows:
            variants[row["variant_id"]][arm] = correct(row)
            if arm == "selection":
                reversal[row["swap_id"]][row["active"]] = correct(row)
    positions = [summarize([row for row in rows if row["arm"] == "selection" and row["active_first"] == first])
                 for first in (True, False)]
    gates = [value["accuracy"] for value in (*positions, scores["oracle"]["overall"])]
    passed = all(entry["estimate"] >= .80 and entry["interval"][0] > .50 for entry in gates)
    joint = defaultdict(int)
    for outcome in variants.values():
        joint["/".join(f"{arm}={int(outcome[arm])}" for arm in ARMS)] += 1
    both = float(np.mean([flags["A"] and flags["B"] for flags in reversal.values()]))
    write(output / "report.json", {"manifest_sha256": checksum, "runtime": runtime, "score_sha256": files, "arms": scores,
          "selection_by_active_position": positions, "paired_selection_both_correct": both, "scope_behavior_passed": passed,
          "selection_execution_oracle_joint": dict(joint)})
    fields = ("row_id", "item_id", "arm", "order", "active", "condition", "gold", "prediction", "correct", "logit_1", "logit_2")
    with (output / "behavior.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "correct": int(correct(row)), "logit_1": row["logits"][0], "logit_2": row["logits"][1]})
    (output / "report.md").write_text("# R3 scope discovery\n\n"
        f"Selection was correct in both opposite scope assignments for {both:.2%} of pairs. "
        f"The preregistered scope behavior criterion {'passed' if passed else 'fell short'}.\n\n[All results](report.json)\n",
        encoding="utf-8", newline="\n")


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
            raise ValueError("Choose a fresh scope output directory")
        path = Path(hf_hub_download(MODEL["repo"], "tokenizer.json", revision=MODEL["commit"], local_files_only=True))
        if digest(path) != hardware["tokenizer_sha256"]:
            raise ValueError("The scope tokenizer differs")
        rows, checks = build(Tokenizer.from_file(str(path)))
        write(audit, checks)
        write(target, {**hardware, "design": "msc-r3-scope-v1", "protocol_sha256": digest(LOCK),
                       "audit_sha256": digest(audit), "trials": rows})
        print(f"Locked {len(rows)} scope prompts. SHA-256 {digest(target)}")
        return
    path = args.input / "manifest.json"
    manifest = read(path)
    if (manifest["design"] != "msc-r3-scope-v1" or manifest["protocol_sha256"] != digest(LOCK)
            or manifest["audit_sha256"] != digest(args.input / "audit.json") or len(manifest["trials"]) != 3840):
        raise ValueError("Scope experiment lock differs")
    if args.action == "score":
        score_manifest(args, manifest, digest(path))
    else:
        report(manifest, digest(path), args.output)


if __name__ == "__main__":
    main()
