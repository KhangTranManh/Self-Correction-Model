"""Extra paired statistics from the conflict-map scores, used in the Phase 20 evidence summary.

Every estimate weights the eight answer pairs equally. Intervals use 10,000 bootstrap resamples of originals
within each answer pair (seed 20), matching the conflict-map protocol.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def load_rows(manifest, run_dir):
    trials = {t["row_id"]: t for t in manifest["trials"]}
    rows = []
    for path in sorted(run_dir.glob("scores-*.json")):
        for row in json.loads(path.read_text(encoding="utf-8"))["rows"]:
            trial = trials[row["row_id"]]
            if trial["gold"] is None:
                continue
            correct = row["prediction"] == trial["gold"]
            gold_index = trial["candidates"].index(trial["gold"])
            margin = row["logits"][gold_index] - row["logits"][1 - gold_index]
            rows.append({**trial, "correct": float(correct), "margin": margin, "prediction": row["prediction"]})
    return rows


def key(row):
    return (row["item_id"], row["condition"], row["clause_order"], row["wording"])


def paired_bootstrap(values_by_item, pair_of, seed=20, resamples=10_000):
    """values_by_item: {item_id: [values]} -> equal-pair-weighted mean and 95% interval."""
    rng = np.random.default_rng(seed)
    pairs = defaultdict(list)
    for item, values in values_by_item.items():
        pairs[pair_of[item]].append(np.mean(values))
    point = np.mean([np.mean(v) for v in pairs.values()])
    boots = np.zeros(resamples)
    for pair_values in pairs.values():
        arr = np.array(pair_values)
        boots += arr[rng.integers(0, len(arr), size=(resamples, len(arr)))].mean(axis=1)
    boots /= len(pairs)
    low, high = np.quantile(boots, [0.025, 0.975])
    return {"estimate": float(point), "low": float(low), "high": float(high), "originals": len(values_by_item),
            "answer_pairs": len(pairs)}


def difference(rows, left, right, field, match):
    a = {match(r): r[field] for r in rows if left(r)}
    b = {match(r): r[field] for r in rows if right(r)}
    out = defaultdict(list)
    pair_of = {}
    for k in a.keys() & b.keys():
        out[k[0]].append(a[k] - b[k])
    for r in rows:
        pair_of[r["item_id"]] = r["pair"]
    return paired_bootstrap(out, pair_of)


def single(rows, select, field):
    out = defaultdict(list)
    pair_of = {}
    for r in rows:
        if select(r):
            out[r["item_id"]].append(r[field])
            pair_of[r["item_id"]] = r["pair"]
    return paired_bootstrap(out, pair_of)


def summarize(rows):
    arm = lambda name: (lambda r: r["arm"] == name)
    neutral_key = lambda r: (r["item_id"], r["condition"], r["clause_order"], r["wording"], r["reversed_a"])
    result = {
        "parametric_cost_C1_minus_C2": difference(rows, arm("C1"), arm("C2"), "correct", key),
        "parametric_margin_C1_minus_C2": difference(rows, arm("C1"), arm("C2"), "margin", key),
        "fresh_minus_conflict_C3_minus_C5": difference(rows, arm("C3"), lambda r: r["arm"] == "C5", "correct", neutral_key),
        "contextual_margin_C4_minus_C5": difference(rows, arm("C4"), arm("C5"), "margin", neutral_key),
        "mean_margin": {name: single(rows, arm(name), "margin") for name in ("C0", "C1", "C2", "C3", "C4", "C5", "C6")},
    }
    c6 = [r for r in rows if r["arm"] == "C6"]
    result["C6_cells"] = {f"{o}-{a}": single(c6, lambda r, o=o, a=a: r["order"] == o and r["active"] == a, "correct")
                          for o in ("AB", "BA") for a in ("A", "B")}
    # Share answering with rule A's mapping regardless of the cue (rule-identity bias).
    for r in c6:
        r["answers_rule_A"] = float((r["prediction"] == r["gold"]) == (r["active"] == "A"))
    result["C6_answers_rule_A"] = single(c6, lambda r: True, "answers_rule_A")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = load_rows(manifest, args.run_dir)
    out = {split: summarize([r for r in rows if r["split"] == split]) for split in ("discovery", "held-out")}
    args.output.write_text(json.dumps(out, indent=1), encoding="utf-8")
    held = out["held-out"]
    for name in ("parametric_cost_C1_minus_C2", "fresh_minus_conflict_C3_minus_C5", "parametric_margin_C1_minus_C2",
                 "contextual_margin_C4_minus_C5", "C6_answers_rule_A"):
        v = held[name]
        print(f"{name}: {v['estimate']:.3f} [{v['low']:.3f}, {v['high']:.3f}] n={v['originals']}")
    for cell, v in held["C6_cells"].items():
        print(f"C6 {cell}: {v['estimate']:.3f} [{v['low']:.3f}, {v['high']:.3f}]")
    for cell, v in held["mean_margin"].items():
        print(f"margin {cell}: {v['estimate']:.2f} [{v['low']:.2f}, {v['high']:.2f}]")


if __name__ == "__main__":
    main()
