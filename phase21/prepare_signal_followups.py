"""Freeze inputs for the late scan, separate probes, and independent B18 replication."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import re

from tokenizers import Tokenizer

from phase20.conflict_map.design import MODEL, digest, read, write

from .clause_access import LEVELS, RELATIONS, render
from .design import Design, TOKENIZER_HASH
from .report_clause_access import load_run
from .report_loss_windows import match_controls


SUBJECTS = (
    ("jute coaster", "suede tab", "paper rosette", "birch dowel", "cork liner", "raffia fringe"),
    ("coatroom cubby", "ticket shutter", "lift grate", "cabinet vent", "patio wicket", "service flap"),
    ("silicon slab", "solder wick", "opal stick", "granite chip", "bronze bushing", "tin buckle"),
    ("spindle brake", "cabin wiper", "auditorium dimmer", "ink agitator", "air sampler", "arcade relay"),
    ("stencil rack", "grease cup", "pen tray", "vial caddy", "laundry pod", "spool bin"),
    ("canal tunnel", "choir loft", "boiler gallery", "print bay", "side chapel", "map corridor"),
    ("ringtail cat", "rock hyrax", "collared peccary", "tree pangolin", "southern tamandua", "red-billed leiothrix"),
    ("foghorn relay", "queue gong", "recess clapper", "atrium speaker", "siding siren", "dockside beeper"),
)
SIGNALS = (
    ("the plate bears a ram", "the plate bears a hare"),
    ("the tag says silver", "the tag says violet"),
    ("the register points to north", "the register points to south"),
    ("the stamp shows an acorn", "the stamp shows a walnut"),
    ("the counter displays six", "the counter displays ten"),
    ("the map marks a raft", "the map marks a pier"),
    ("the card names Tuesday", "the card names Sunday"),
    ("the seal bears a feather", "the seal bears a ribbon"),
)
CUES = ("pointer", "balanced_quotes")
PROBE_STATES = list(range(33))


def fresh_originals():
    return [{"item_id": f"r21-rep-{pair + 1}-{index + 1}", "subject": subject, "pair": pair,
             "x_mapping": index % 2, "conditions": list(SIGNALS[(pair + 3 * index) % len(SIGNALS)])}
            for pair, names in enumerate(SUBJECTS) for index, subject in enumerate(names)]


def prepare_replication(tokenizer, prior):
    design = Design(tokenizer)
    originals = fresh_originals()
    subject_pattern = re.compile(r"\b(?:" + "|".join(re.escape(item["subject"]) for item in originals) + r")\b", re.I)
    subjects = {item["subject"] for item in originals}
    overlap = set()
    checked = {}
    for source in prior:
        previous = read(source)
        prompts = [row["prompt"] for row in previous["trials"]]
        checked[digest(source)] = len(prompts)
        overlap.update(match.group().lower() for prompt in prompts for match in subject_pattern.finditer(prompt))
    if overlap or len(checked) < 4 or len(subjects) != 48:
        raise ValueError(f"Independent subject audit failed: {sorted(overlap)}")
    rows = [render(design, item, settings, relation, cue)
            for item, settings, relation, cue in product(originals, LEVELS, RELATIONS, CUES)]
    groups = defaultdict(list)
    for row in rows:
        groups[row["item_id"], tuple(row["settings"])].append(row)
    for group in groups.values():
        if {(row["relation"], row["cue"]) for row in group} != set(product(RELATIONS, CUES)):
            raise ValueError("Incomplete replication cell coverage")
        reference = group[0]
        if any(any(row[field] != reference[field] for field in ("spans", "gold_index", "candidate_ids", "token_count"))
               for row in group):
            raise ValueError(f"A replication comparator changed layout or candidates at {reference['row_id']}")
    if len(rows) != 4608 or len({row["row_id"] for row in rows}) != 4608:
        raise ValueError("Unexpected replication size")
    return {"model": MODEL, "tokenizer_sha256": TOKENIZER_HASH, "originals": originals,
            "checked_prior_manifests": checked, "by_pair": dict(Counter(str(item["pair"]) for item in originals)),
            "design": "r21-b18-independent-replication-v1", "trials": rows,
            "primary": "Paired conflict-minus-agreement change in the state 17-to-18 answer margin with a named clause",
            "secondary": ["Persistent loss at state 18 by original and answer pair", "Both-quotes rescue under matched conflict"]}


def prepare_probes(tokenizer, path):
    followup = read(path)
    if followup["model"] != MODEL or followup["tokenizer_sha256"] != TOKENIZER_HASH:
        raise ValueError("Unexpected source-choice checkpoint or tokenizer")
    probe_rows = []
    for row in followup["trials"]:
        if row["arm"] != "core" or row["readout"] or row["wording"] or row["dose"]:
            continue
        spans = row["spans"]
        encoding = tokenizer.encode(row["prompt"], add_special_tokens=False)
        if len(encoding.ids) != row["token_count"] or spans["last_prompt_token"] != [len(encoding.ids) - 1, len(encoding.ids)]:
            raise ValueError(f"Probe layout changed at {row['row_id']}")
        query_offset = row["prompt"].rfind("\n") + 1
        period = row["prompt"].index(".", query_offset)
        observation = [i for i, (start, end) in enumerate(encoding.offsets) if start <= period < end]
        if len(observation) != 1:
            raise ValueError(f"Observation token is ambiguous at {row['row_id']}")
        probe_rows.append({**row, "probe_fold": int(row["item_id"].rsplit("-", 1)[1]) - 1,
                           "probe_targets": {"active_label": row["label"] ^ row["active"],
                                             "active_record_position": row["order"] ^ row["active"],
                                             "matching_clause": row["observation"],
                                             "answer": row["candidates"].index(row["gold"])},
                           "probe_positions": {"first_record_end": spans[f"rule_{row['order']}"][1] - 1,
                                               "second_record_end": spans[f"rule_{1 - row['order']}"][1] - 1,
                                               "registry_end": max(spans[name][1] for name in ("status_0", "status_1")) - 1,
                                               "observation_end": observation[0], "query_end": len(encoding.ids) - 1}})
    if len(probe_rows) != 1024 or Counter(row["probe_fold"] for row in probe_rows) != {i: 256 for i in range(4)}:
        raise ValueError("Unexpected probe rows or original-level split")
    for name in probe_rows[0]["probe_targets"]:
        for fold in range(4):
            if Counter(row["probe_targets"][name] for row in probe_rows if row["probe_fold"] == fold) != {0: 128, 1: 128}:
                raise ValueError(f"Probe target {name} is imbalanced in fold {fold}")
    return {"design": "r21-source-clause-answer-probes-v1", "model": MODEL, "tokenizer_sha256": TOKENIZER_HASH,
            "source_manifest_sha256": digest(path), "states": PROBE_STATES, "trials": probe_rows}


def prepare_scan(path):
    rows, identity, _ = load_run(path)
    cases = match_controls(rows, identity["tuned_lens"]["states"])
    scan_rows = [{**row, "comparison": name, "anchor": entry["row_id"], "loss_state": entry["persistent_loss_state"]}
                 for entry, controls in cases for name, row in controls.items()]
    if len(scan_rows) != 256 or len({row["row_id"] for row in scan_rows}) != len(scan_rows):
        raise ValueError("Unexpected number of distinct scan row IDs")
    return {"design": "r21-loss-window-component-scan-v1", "model": MODEL, "tokenizer_sha256": TOKENIZER_HASH,
            "source_manifest_sha256": identity["manifest_sha256"], "primary_blocks": list(range(1, 33)),
            "trials": scan_rows, "anchor_counts": dict(sorted(Counter(str(entry["persistent_loss_state"]) for entry, _ in cases).items()))}


def prepare_probe_complement(path, scan):
    manifest = read(path / "manifest.json")
    lookup = {(row["item_id"], tuple(row["settings"]), row["cue"], row["relation"]): row for row in manifest["trials"]}
    trials = []
    for row in scan["trials"]:
        if row["comparison"] not in ("named_conflict", "quoted_conflict"):
            continue
        label, order, observation, quote_order = row["settings"]
        matched = lookup[row["item_id"], (label, order, 1 - observation, quote_order), row["cue"], row["relation"]]
        if matched["gold_index"] != 1 - row["gold_index"]:
            raise ValueError(f"The opposite observation did not reverse the answer at {row['row_id']}")
        trials.append({**matched, "comparison": row["comparison"], "anchor": row["anchor"], "loss_state": row["loss_state"]})
    if len(trials) != 128 or len({row["row_id"] for row in trials}) != 128:
        raise ValueError("Incomplete opposite-observation control cohort")
    return {"design": "r21-probe-opposite-observation-v1", "model": MODEL, "tokenizer_sha256": TOKENIZER_HASH,
            "source_manifest_sha256": digest(path / "manifest.json"), "state": PROBE_STATES, "trials": trials}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "clause-run", "source-followup", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--prior", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    if digest(args.tokenizer) != TOKENIZER_HASH:
        raise ValueError("Use the pinned Phase 21 tokenizer")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    documents = {"late-scan": prepare_scan(args.clause_run), "probes": prepare_probes(tokenizer, args.source_followup),
                 "independent-replication": prepare_replication(tokenizer, args.prior)}
    for name, document in documents.items():
        path = args.output / f"{name}.json"
        if path.exists() and read(path) != document:
            raise ValueError(f"Use a new output directory to change frozen inputs at {path}")
        if not path.exists():
            write(path, document)
        print(f"{name}: {len(document['trials'])} rows, {digest(path)}")
    complement = prepare_probe_complement(args.clause_run, documents["late-scan"])
    path = args.output / "probe-complement/probes.json"
    if path.exists() and read(path) != complement:
        raise ValueError(f"Use a new output directory to change frozen inputs at {path}")
    if not path.exists():
        write(path, complement)
    print(f"probe complement: {len(complement['trials'])} rows, {digest(path)}")


if __name__ == "__main__":
    main()
