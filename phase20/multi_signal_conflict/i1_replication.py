"""Freeze 80 independent I1 originals and their museum-text controls."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from phase19.rule_binding_items import FAMILIAR, NEUTRAL_SUBJECTS
from phase19.rule_confirmation_items import CONFIRM_FAMILIAR
from ..conflict_map.design import MODEL, digest, read, write
from ..conflict_map.report import correct, margin, summarize
from ..conflict_map.run import validate_scores
from ..interference_tracing.i1_design import build, checked_tokens, originals
from ..interference_tracing.i1_filler import ENDINGS, neutral_lines
from ..interference_tracing.i1_report import behavior_csv, interval_text, paired_interval
from ..interference_tracing.i2_design import SUBJECTS as I2_SUBJECTS
from ..interference_tracing.items import TOPICS
from .design import check_runtime, locked
from .run import groups, score_manifest


LOCK = Path(__file__).with_name("i1_replication_protocol.md")
NAME = "msc-i1-replication-v1"
SUBJECTS = (
    ("wool swatch", "lobby rug", "clay pot", "field notebook", "sailcloth sample", "paper coaster", "stone tablet", "brass cup", "lace ribbon", "leather patch"),
    ("terrace portal", "west turnstile", "scenic overlook entrance", "paint cabinet", "delivery chute", "ramp barrier", "north kiosk shutter", "storage vault", "greenhouse vent", "booth partition"),
    ("basalt pebble", "bronze rod", "zinc washer", "granite cube", "copper disk", "ceramic pellet", "porcelain weight", "iron ring", "steel pin", "brick fragment"),
    ("desk clock", "model train", "cooling unit", "tape recorder", "battery charger", "greenhouse timer", "air filter", "measuring console", "workbench lamp", "conveyor motor"),
    ("cutlery tray", "seed tin", "return carton", "brass canister", "packing pouch", "paper bin", "sample bottle", "recycling sack", "lunch container", "paint can"),
    ("map alcove", "exhibit hall", "side landing", "basement passage", "rehearsal booth", "east annex", "projection room", "archive nook", "stargazing cabin", "upper gallery"),
    ("rabbit", "marmot", "gazelle", "pelican", "wallaby", "beaver", "armadillo", "toucan", "chinchilla", "magpie"),
    ("village gong", "practice chime", "desktop alarm", "small tambourine", "festival megaphone", "talking toy", "hallway annunciator", "studio monitor", "desk speaker", "brass horn"),
)
SIGNALS = (
    ("a silver pin is visible", "a bronze pin is visible"), ("the roll shows a hexagon", "the roll shows a pentagon"),
    ("the bead is violet", "the bead is amber"), ("the board displays nine", "the board displays eleven"),
    ("the small arrow points left", "the small arrow points right"), ("the ticket has a dot", "the ticket has a dash"),
    ("the marker sits beside the hook", "the marker sits beside the peg"), ("the tag reads delta", "the tag reads gamma"),
    ("the flag shows a leaf", "the flag shows a shell"), ("the panel bears a triangle", "the panel bears a crescent"),
)


def cohort():
    historical = {item["subject"] for item in originals()}
    historical.update(subject for group in (*NEUTRAL_SUBJECTS, *I2_SUBJECTS) for subject in group)
    historical.update(subject for group in (*FAMILIAR, *CONFIRM_FAMILIAR) for subject, *_ in group)
    for pair, subjects in enumerate(SUBJECTS):
        literal, semantic, _ = TOPICS[pair]
        for index, (subject, conditions) in enumerate(zip(subjects, SIGNALS, strict=True), 1):
            if subject in historical:
                raise ValueError(f"The confirmation subject was previously used {subject}")
            yield {"item_id": f"msc-i1-{pair + 1}-{index}", "pair": pair, "subject": subject,
                   "conditions": conditions, "literal": literal, "semantic": semantic}


def prepare(tokenizer):
    rows, audit = build(tokenizer, cohort())
    museum = [neutral_lines(tokenizer, ending) for ending in ENDINGS]
    fresh = {row["variant_id"]: row["prompt"] for row in rows if row["arm"] == "G"}
    additions = []
    for row in (candidate for candidate in rows if candidate["arm"] == "F"):
        prefix = row["prompt"].split("\n", 2)[:2]
        widths = [len(tokenizer.encode(line, add_special_tokens=False).ids) for line in prefix]
        earlier = "\n".join(options[width] for options, width in zip(museum, widths, strict=True)) + "\n"
        query = fresh[row["variant_id"]]
        prompt = earlier + query
        ids, candidates = checked_tokens(tokenizer, prompt, row["candidates"])
        earlier_ids = tokenizer.encode(earlier, add_special_tokens=False).ids
        if (len(ids) != row["token_count"] or candidates != row["candidate_ids"] or set(candidates) & set(earlier_ids)
                or ids != earlier_ids + tokenizer.encode(query, add_special_tokens=False).ids):
            raise ValueError(f"Museum length, candidates or query differ for {row['variant_id']}")
        additions.append({**row, "row_id": f"{row['variant_id']}-F2", "arm": "F2", "prompt": prompt,
                          "prompt_sha256": sha256(prompt.encode()).hexdigest()})
    rows.extend(additions)
    if len(rows) != 11520 or len({row["row_id"] for row in rows}) != len(rows) or len({item["subject"] for item in cohort()}) != 80:
        raise ValueError("The independent I1 cohort is incomplete")
    for row in rows:
        row["split"] = "confirmation"
    return rows, {**audit, "rows": len(rows), "museum_rows": len(additions), "originals": 80}


def freeze(output):
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    target, audit_path = (output / name for name in ("manifest.json", "audit.json"))
    if target.exists() or audit_path.exists():
        raise ValueError("Choose a fresh confirmation output directory")
    tokenizer = Path(hf_hub_download(MODEL["repo"], "tokenizer.json", revision=MODEL["commit"], local_files_only=True))
    rows, audit = prepare(Tokenizer.from_file(str(tokenizer)))
    write(audit_path, audit)
    write(target, {"design": NAME, "model": MODEL, "tokenizer_sha256": digest(tokenizer),
                   "protocol_sha256": digest(LOCK), "audit_sha256": digest(audit_path), "trials": rows})
    print(f"Locked {len(rows):,} independent I1 prompts. SHA-256 {digest(target)}")


def results(manifest, checksum, output):
    rows, variants, arms, raw_hashes = [], defaultdict(dict), defaultdict(list), {}
    runtime = None
    for group, expected in groups(manifest):
        path = output / f"scores-{group}.json"
        payload = read(path)
        check_runtime(payload["runtime"], manifest)
        if runtime is not None and payload["runtime"] != runtime:
            raise ValueError(f"The runtime changed for {group}")
        runtime = payload["runtime"]
        raw_hashes[path.name] = digest(path)
        for row in validate_scores(payload, expected, checksum, group):
            rows.append(row)
            variants[row["variant_id"]][row["arm"]] = row
            arms[row["arm"]].append(row)
    primary = paired_interval(variants, "F2", "G", margin)
    primary_accuracy = paired_interval(variants, "F2", "G", correct)
    secondary = (("F", "G"), ("F2", "F"), ("F", "A"), ("F2", "A"), ("D", "A"))
    contrasts = {f"{a}-{b}": {name: paired_interval(variants, a, b, score, len(secondary))
                                for name, score in (("margin", margin), ("accuracy", correct))} for a, b in secondary}
    summary = {arm: summarize(values) for arm, values in arms.items()}
    cost = paired_interval(variants, "F", "A", correct)
    valid = (cost["estimate"] >= .15 and cost["interval"][0] > 0
             and all(summary[arm]["accuracy"]["estimate"] >= .80 for arm in "GO"))
    signal = primary["estimate"] >= .5 and primary["interval"][0] > 0
    write(output / "report.json", {"manifest_sha256": checksum, "runtime": runtime, "scores_sha256": raw_hashes,
          "conditions": summary, "primary_F2_minus_G_margin": primary, "F2_minus_G_accuracy": primary_accuracy,
          "facilitation_replicated": signal, "independent_G0": valid, "G0_F_minus_A_accuracy": cost, "secondary": contrasts})
    behavior_csv(rows, output / "behavior.csv")
    (output / "report.md").write_text(
        "# Independent I1 replication\n\n"
        f"The F2–G result was {interval_text(primary)} logit and {interval_text(primary_accuracy, 100)} accuracy points. "
        f"The registered facilitation criterion {'passed' if signal else 'fell short'}. "
        f"F–A was {interval_text(cost, 100)} points and the independent G0 check {'passed' if valid else 'fell short'}.\n\n"
        "[All conditions and contrasts](report.json) · [Per-prompt scores](behavior.csv)\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("prepare", "score", "report"), default="prepare")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--runtime-lock", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        freeze(args.output)
        return
    if args.input is None or args.runtime_lock is None:
        parser.error("Scoring and reporting require the input and runtime-lock directories")
    path = args.input / "manifest.json"
    manifest = read(path)
    if (manifest["design"] != NAME or manifest["model"] != MODEL or len(manifest["trials"]) != 11520
            or manifest["protocol_sha256"] != digest(LOCK) or manifest["audit_sha256"] != digest(args.input / "audit.json")):
        raise ValueError("The independent replication lock differs")
    hardware = locked(args.runtime_lock / "manifest.json", args.runtime_lock / "audit.json")
    if manifest["tokenizer_sha256"] != hardware["tokenizer_sha256"]:
        raise ValueError("The replication and runtime lock contain different tokenizer hashes")
    manifest["gpu"] = hardware["gpu"]
    if "vast_runtime" in hardware:
        manifest["vast_runtime"] = hardware["vast_runtime"]
    if args.action == "score":
        score_manifest(args, manifest, digest(path))
    else:
        results(manifest, digest(path), args.output)


if __name__ == "__main__":
    main()
