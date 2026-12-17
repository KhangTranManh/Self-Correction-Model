"""Summarize source choices from the saved R21-0 calibration scores."""

import argparse
from collections import Counter, defaultdict
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean

from phase20.conflict_map.design import digest, write


SOURCES = ("A", "B")
SETTINGS = ("order", "dose", "wording")
PAIR_KEYS = ("item_id", "observation", "a_mapping", *SETTINGS)
CELLS = tuple(product(("AB", "BA"), (1, 2), (0, 1)))


def summarize_status(pairs):
    choices = Counter((pair["A"]["chosen"], pair["B"]["chosen"]) for pair in pairs)
    rows = [pair[source] for pair in pairs for source in SOURCES]
    accuracy = {source: sum(pair[source]["chosen"] == source for pair in pairs) / len(pairs)
                for source in SOURCES}
    margins = {source: mean(pair[source]["logits"][0] - pair[source]["logits"][1] for pair in pairs)
               for source in SOURCES}
    return {
        "pairs": len(pairs), "rows": len(rows),
        "distinct_prompts": len({row["prompt_sha256"] for row in rows}),
        "choice_a": sum(row["chosen"] == "A" for row in rows) / len(rows),
        "accuracy": mean(accuracy.values()), "accuracy_by_active": accuracy,
        "pair_choice_counts": {a + b: choices[a, b] for a, b in product(SOURCES, repeat=2)},
        "mean_a_margin_by_active": margins,
        "mean_a_margin_shift_when_a_active": margins["A"] - margins["B"],
    }


def analyze(root):
    checksums = dict(line.split("  ", 1)[::-1] for line in
                     (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines())
    pair_rows, content = defaultdict(dict), defaultdict(list)
    files = {}
    for index in range(1, 9):
        name = f"scores/pair-{index:02}.jsonl"
        path = root / name
        if digest(path) != checksums[name]:
            raise ValueError(f"Score checksum mismatch for {name}")
        files[name] = checksums[name]
        with path.open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                if row["arm"] in ("content_a", "content_b"):
                    content[row["arm"], row["active"]].append(row["chosen"] == row["gold"])
                if row["arm"] != "status":
                    continue
                key = tuple(row[field] for field in PAIR_KEYS)
                active = row["active"]
                logits = row["logits"]
                if (active not in SOURCES or row["gold"] != active or row["candidates"] != list(SOURCES)
                        or active in pair_rows[key] or len(logits) != 2 or not all(map(math.isfinite, logits))
                        or row["chosen"] != SOURCES[int(logits[1] > logits[0])]):
                    raise ValueError(f"Invalid status score at {row['row_id']}")
                pair_rows[key][active] = row
    cells = defaultdict(list)
    for key, pair in pair_rows.items():
        if pair.keys() != set(SOURCES):
            raise ValueError(f"Missing active source assignment at {key}")
        cells[key[3:]].append(pair)
    if cells.keys() != set(CELLS) or any(len(pairs) != 96 for pairs in cells.values()):
        raise ValueError("Incomplete R21-0 status grid")
    if content.keys() != set(product(("content_a", "content_b"), SOURCES)) or any(
        len(values) != 768 for values in content.values()
    ):
        raise ValueError("Incomplete R21-0 source-content arms")
    return {
        "score_checksums": files,
        "originals": len({key[0] for key in pair_rows}),
        "all_status": summarize_status(list(pair_rows.values())),
        "status_by_factor": {
            field: {
                value: summarize_status([pair for cell, pairs in cells.items() if cell[position] == value
                                         for pair in pairs])
                for value in sorted({cell[position] for cell in CELLS})
            }
            for position, field in enumerate(SETTINGS)
        },
        "status_by_cell": [{**dict(zip(SETTINGS, cell)), **summarize_status(cells[cell])} for cell in CELLS],
        "content_by_arm_and_active": [{"arm": arm, "active": active, "rows": len(values), "accuracy": mean(values)}
                                      for (arm, active), values in sorted(content.items())],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, analyze(args.run))


if __name__ == "__main__":
    main()
