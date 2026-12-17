"""Report paired behavioral and layerwise results for the clause-access diagnostic."""

import argparse
from collections import defaultdict
import json
from itertools import product
from pathlib import Path

import numpy as np

from phase20.conflict_map.design import digest, read, write
from phase20.conflict_map.run import LOGIT_TOLERANCE

from .clause_access import CUES, NAME, RELATIONS, ROWS, audit
from .report_source_followup import center_interval


CONTRASTS = (
    ("selected vs pointer in conflict", ("selected_quote", "conflict"), ("pointer", "conflict")),
    ("balanced vs pointer in conflict", ("balanced_quotes", "conflict"), ("pointer", "conflict")),
    *((f"conflict vs agreement with {cue}", (cue, "conflict"), (cue, "agreement")) for cue in CUES),
    *((f"conflict vs neutral with {cue}", (cue, "conflict"), (cue, "neutral")) for cue in CUES),
)


def load_run(root):
    path = root / "manifest.json"
    document = read(path)
    if document["design"] != NAME or len(document["trials"]) != ROWS:
        raise ValueError("The clause-access manifest is incomplete")
    audit(document["trials"])
    manifest_hash = digest(path)
    identity = read(root / "scores/pair-01.json")["identity"]
    if (identity["manifest_sha256"] != manifest_hash or identity["tuned_lens"] != document["tuned_lens"]
            or identity["scorer_sha256"] != document["scorer_sha256"]):
        raise ValueError("Score data do not match the frozen input")
    rows, files = [], []
    states = len(identity["tuned_lens"]["states"])
    for pair in range(8):
        source = root / "scores" / f"pair-{pair + 1:02}.jsonl"
        meta = read(source.with_suffix(".json"))
        expected = [row for row in document["trials"] if row["pair"] == pair]
        if (meta["identity"] != identity or meta["sha256"] != digest(source)
                or meta["rows"] != len(expected) or not 0 <= meta["max_final_drift"] <= LOGIT_TOLERANCE):
            raise ValueError(f"Unverified score file {source}")
        with source.open(encoding="utf-8") as stream:
            for row, scored in zip(expected, map(json.loads, stream), strict=True):
                if scored["row_id"] != row["row_id"] or not 0 <= scored["max_final_drift"] <= meta["max_final_drift"]:
                    raise ValueError(f"Invalid score row {row['row_id']}")
                for key, length in (("raw", 33), ("tuned", states)):
                    logits = np.asarray(scored[key], dtype=float)
                    mass = np.asarray(scored[f"{key}_candidate_mass"], dtype=float)
                    if (logits.shape != (length, 2) or not np.isfinite(logits).all() or mass.shape != (length,)
                            or not ((0 <= mass) & (mass <= 1)).all()):
                        raise ValueError(f"Invalid {key} trace at {row['row_id']}")
                if scored["raw"][-1] != scored["tuned"][-1]:
                    raise ValueError("Final state must use the native logits")
                rows.append({**row, **scored})
        files.append(meta)
    if len(rows) != ROWS or sum(file["distinct_forwards"] for file in files) != document["unique_prompt_and_candidate_pairs"]:
        raise ValueError("Unexpected score or forward-pass count")
    return rows, identity, max(file["max_final_drift"] for file in files)


def response(row):
    return int(row["raw"][-1][1] > row["raw"][-1][0])


def native_margin(row):
    values = row["raw"][-1]
    gold = row["gold_index"]
    return values[gold] - values[1 - gold]


def measure(rows, tuned_states):
    ordered = {key: np.asarray([np.asarray(row[key])[:, [row["gold_index"], 1 - row["gold_index"]]]
                                for row in rows]) for key in ("raw", "tuned")}
    margins = {key: array[:, :, 0] - array[:, :, 1] for key, array in ordered.items()}
    correct = [response(row) == row["gold_index"] for row in rows]
    traces = {}
    for key, states in (("raw", list(range(33))), ("tuned", tuned_states)):
        logits = ordered[key].mean(axis=0)
        traces[key] = {"states": states, "mean_gold_logit": logits[:, 0].tolist(), "mean_other_logit": logits[:, 1].tolist(),
                       "mean_margin": margins[key].mean(axis=0).tolist(),
                       "positive_margin_rate": (margins[key] > 0).mean(axis=0).tolist(),
                       "mean_candidate_mass": np.asarray([row[f"{key}_candidate_mass"] for row in rows]).mean(axis=0).tolist()}
    raw_margin, tuned_margin = margins["raw"], margins["tuned"]
    reverses = {"raw": (raw_margin[:, 31] > .1) & (raw_margin[:, 32] < -.1),
                "tuned": (tuned_margin[:, tuned_states.index(31)] > .1) & (raw_margin[:, 32] < -.1)}
    replicated = reverses["raw"] & reverses["tuned"]
    return {"rows": len(rows), "correct": sum(correct), "accuracy": float(np.mean(correct)),
            "mean_margin": traces["raw"]["mean_margin"][-1], "traces": traces,
            "late_reversals": {key: int(mask.sum()) for key, mask in {**reverses, "both": replicated}.items()},
            "selected_quote_position": {position: float(np.mean([value for row, value in zip(rows, correct, strict=True)
                                                                 if row["settings"][3] == index]))
                                         for index, position in enumerate(("first", "last"))}}


def analyze(rows, tuned_states):
    groups = defaultdict(dict)
    pair_ids = {}
    for row in rows:
        item = row["item_id"]
        pair_ids[item] = row["pair"]
        groups[item, tuple(row["settings"])][row["cue"], row["relation"]] = row
    contrasts = {}
    for label, high, low in CONTRASTS:
        margins, accuracy = defaultdict(list), defaultdict(list)
        for (item, _), cell in groups.items():
            left, right = cell[high], cell[low]
            margins[item].append(native_margin(left) - native_margin(right))
            accuracy[item].append(int(response(left) == left["gold_index"]) - int(response(right) == right["gold_index"]))
        contrasts[label] = {field: center_interval({item: np.mean(values) for item, values in reduced.items()}, pair_ids)
                            for field, reduced in (("margin", margins), ("accuracy", accuracy))}
    cells = {cue: {relation: measure([row for row in rows if row["cue"] == cue and row["relation"] == relation], tuned_states)
                   for relation in RELATIONS} for cue in CUES}
    return {"rows": len(rows), "originals": len(pair_ids), "cells": cells, "contrasts": contrasts}


def markdown(result):
    lines = ["# Phase 21 clause-access diagnostic", "",
             f"Scored {result['rows']:,} rows on {result['originals']} previously studied originals. "
             f"Maximum final-layer parity difference was {result['max_final_drift']:.5f} logit.", "",
             "| Cue | Competing record | Correct / total | Accuracy | Margin |",
             "| --- | --- | ---: | ---: | ---: |"]
    for cue, relation in product(CUES, RELATIONS):
        row = result["cells"][cue][relation]
        lines.append(f"| {cue} | {relation} | {row['correct']} / {row['rows']} | {row['accuracy']:.2%} | {row['mean_margin']:+.3f} |")
    lines.extend(["", "## Both quotes with the correct candidate first or last", "",
                  "| Competing record | Selected quote first | Selected quote last |",
                  "| --- | ---: | ---: |"])
    for relation in RELATIONS:
        positions = result["cells"]["balanced_quotes"][relation]["selected_quote_position"]
        lines.append(f"| {relation} | {positions['first']:.2%} | {positions['last']:.2%} |")
    lines.extend(["", "## Paired contrasts", "", "Intervals resample originals within answer pairs.", "",
                  "| Contrast | Accuracy difference | Margin difference |", "| --- | ---: | ---: |"])
    for label, result_pair in result["contrasts"].items():
        acc, margin = result_pair["accuracy"], result_pair["margin"]
        lines.append(f"| {label} | {acc['mean'] * 100:+.2f} pp [{acc['ci95'][0] * 100:+.2f}, {acc['ci95'][1] * 100:+.2f}] | "
                     f"{margin['mean']:+.3f} [{margin['ci95'][0]:+.3f}, {margin['ci95'][1]:+.3f}] |")
    lines.extend(["", "## Layer 31 to final reversals under conflict", "",
                  "Reversals require a correct-candidate margin greater than +0.1 at layer 31 and below −0.1 at the native output.", "",
                  "| Cue | Logit lens | Tuned lens | Both |", "| --- | ---: | ---: | ---: |"])
    for cue in CUES:
        counts = result["cells"][cue]["conflict"]["late_reversals"]
        lines.append(f"| {cue} | {counts['raw']} | {counts['tuned']} | {counts['both']} |")
    lines.extend(["", "The lens results describe layerwise predictions. The cues supply answer words and are diagnostic controls. "
                  "G21-0 and the internal intervention gates retain their previous status.", "",
                  "[Per-cell trajectories, candidate mass and intervals](report.json) · [Manifest](manifest.json) · [Checksums](SHA256SUMS)"])
    return "\n".join(lines) + "\n"


def plot(result, target):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    figure = Figure(figsize=(12, 4.4), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 3, sharex=True, sharey=True)
    colors = {"neutral": "#687385", "agreement": "#21786f", "conflict": "#b34a3d"}
    for axis, cue, title in zip(axes, CUES, ("Source and clause named", "Selected clause quoted", "Both clauses quoted"), strict=True):
        for relation in RELATIONS:
            traces = result["cells"][cue][relation]["traces"]
            axis.plot(traces["raw"]["states"], traces["raw"]["mean_margin"], color=colors[relation], linewidth=1.5)
            axis.plot(traces["tuned"]["states"], traces["tuned"]["mean_margin"], color=colors[relation],
                      linewidth=0, marker="o", markersize=3.5, markerfacecolor="white", markeredgewidth=1.2)
        axis.axhline(0, color="#9aa4ae", linewidth=.8, linestyle="--", zorder=0)
        axis.set(xlabel="Layer", title=title, xticks=[0, 8, 16, 24, 32])
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean correct − alternative logit")
    legend = [Line2D([], [], color=color, label=relation.capitalize()) for relation, color in colors.items()]
    legend.extend([Line2D([], [], color="#252830", label="Logit lens"),
                   Line2D([], [], color="#252830", marker="o", linestyle="none", markerfacecolor="white", label="Tuned lens")])
    figure.legend(handles=legend, loc="outside lower center", ncol=len(legend), frameon=False)
    figure.savefig(target, dpi=180, facecolor="white")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    rows, identity, drift = load_run(args.run)
    results = {**analyze(rows, identity["tuned_lens"]["states"]), "identity": identity, "max_final_drift": drift}
    write(args.run / "report.json", results)
    pending = args.run / "report.md.pending"
    pending.write_text(markdown(results), encoding="utf-8", newline="\n")
    pending.replace(args.run / "report.md")
    if args.plot:
        plot(results, args.run / "trajectories.png")
    print(f"Verified and analyzed {len(rows)} rows.")


if __name__ == "__main__":
    main()
