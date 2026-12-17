"""Follow the observed mid- and late-layer loss groups through matched prompts."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from phase20.conflict_map.design import write

from .report_clause_access import load_run, response
from .report_component_trace import write_csv
from .signal_failures import THRESHOLDS, characterize


CONDITIONS = {"named_conflict": ("pointer", "conflict"), "named_agreement": ("pointer", "agreement"),
              "named_neutral": ("pointer", "neutral"), "quoted_conflict": ("balanced_quotes", "conflict")}


def case_key(row):
    return row["item_id"], tuple(row["settings"]), row["cue"], row["relation"]


def match_controls(rows, tuned_states):
    by_setting = {case_key(row): row for row in rows}
    if len(by_setting) != len(rows):
        raise ValueError("The clause-access settings contain duplicate trial IDs")
    cases = []
    for row in rows:
        if (row["cue"], row["relation"]) != CONDITIONS["named_conflict"]:
            continue
        result = characterize(row, tuned_states, THRESHOLDS[0])
        if result["category"] != "formed_then_lost":
            continue
        matches = {name: by_setting[(*case_key(row)[:2], *cell)] for name, cell in CONDITIONS.items()}
        if any((row["candidate_ids"], row["gold_index"], row["token_count"], row["spans"]) !=
               (match["candidate_ids"], match["gold_index"], match["token_count"], match["spans"]) for match in matches.values()):
            raise ValueError(f"Comparator changed the answer or token layout at {row['row_id']}")
        cases.append((result, matches))
    return cases


def original_mean(array, items):
    groups = defaultdict(list)
    for item, value in zip(items, array, strict=True):
        groups[item].append(value)
    return np.mean([np.mean(values, axis=0) for values in groups.values()], axis=0)


def trajectory(row, lens):
    index = row["gold_index"]
    logits = np.asarray(row[lens], dtype=float)[:, [index, 1 - index]]
    margin = logits[:, 0] - logits[:, 1]
    mass = np.asarray(row[f"{lens}_candidate_mass"])
    correct_probability = mass / (1 + np.exp(-margin))
    return np.column_stack((logits, margin, correct_probability, mass - correct_probability))


def summarize(cases, tuned_states):
    items = [result["item_id"] for result, _ in cases]
    transitions = np.asarray([result["persistent_loss_state"] for result, _ in cases])
    groups = {}
    for name in CONDITIONS:
        rows = [controls[name] for _, controls in cases]
        raw = np.stack([trajectory(row, "raw") for row in rows])
        tuned = np.stack([trajectory(row, "tuned") for row in rows])
        previous, current = raw[np.arange(len(rows)), transitions - 1], raw[np.arange(len(rows)), transitions]
        groups[name] = {"correct_final": sum(response(row) == row["gold_index"] for row in rows),
                        "raw": original_mean(raw, items).tolist(), "tuned": original_mean(tuned, items).tolist(),
                        "before_transition": original_mean(previous, items).tolist(),
                        "after_transition": original_mean(current, items).tolist(),
                        "transition_change": original_mean(current - previous, items).tolist()}
    pair_changes = defaultdict(list)
    for result, controls in cases:
        state = result["persistent_loss_state"]
        margins = {name: trajectory(row, "raw")[:, 2] for name, row in controls.items()}
        for name in ("named_agreement", "quoted_conflict"):
            base, comparison = margins["named_conflict"], margins[name]
            pair_changes[name].append((base[state] - base[state - 1]) - (comparison[state] - comparison[state - 1]))
    detail = {name: {"conditioned_change_difference": float(original_mean(changes, items)),
                     "absolute_difference_at_most_0_25": sum(bool(abs(value) <= .25) for value in changes),
                     "observed_range": [float(min(changes)), float(max(changes))]} for name, changes in pair_changes.items()}
    return {"rows": len(cases), "originals": len(set(items)), "tuned_states": tuned_states,
            "answer_pairs": len({controls["named_conflict"]["pair"] for _, controls in cases}),
            "distinct_conflict_prompts": len({controls["named_conflict"]["prompt_sha256"] for _, controls in cases}),
            "first_supported_states": dict(sorted(Counter(result["first_supported_state"] for result, _ in cases).items())),
            "persistent_loss_states": dict(sorted(Counter(transitions.tolist()).items())),
            "loss_step_patterns": dict(Counter(result["loss_step_pattern"] for result, _ in cases)),
            "conditions": groups, "transition_contrasts": detail}


def plot(summary, target):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    figure = Figure(figsize=(12, 6.2), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2, sharex=True, sharey="row")
    palette = {"named_conflict": "#a74539", "named_agreement": "#23786c", "quoted_conflict": "#344f91"}
    for column, (group, title) in enumerate((("mid", "Persistent loss at block 18"), ("late", "Persistent loss at states 30–32"))):
        values = summary["groups"][group]
        axes[0, column].set_title(f"{title}\n{values['rows']} rows across {values['originals']} originals")
        for condition, color in palette.items():
            raw = np.asarray(values["conditions"][condition]["raw"])
            axes[0, column].plot(raw[:, 2], color=color, linewidth=1.6)
            axes[1, column].plot(raw[:, 3], color=color, linewidth=1.6)
            axes[1, column].plot(raw[:, 4], color=color, linewidth=1.2, linestyle="--")
        axes[0, column].axhline(0, linewidth=.8, color="#a0a5ab", linestyle="--")
        axes[1, column].set(xlabel="Layer state", ylim=(0, 1))
        for axis in axes[:, column]:
            axis.set_xticks((0, 9, 18, 24, 30, 32))
            axis.spines[["top", "right"]].set_visible(False)
            if group == "mid":
                axis.axvline(18, color="#9198a2", linestyle=":", linewidth=.9)
            else:
                axis.axvspan(30, 32, color="#e9ecf2", zorder=0)
    axes[0, 0].set_ylabel("Correct − alternative logit")
    axes[1, 0].set_ylabel("Full-vocabulary probability")
    labels = ("Conflict, named clause", "Agreement, named clause", "Conflict, both quotes")
    legend = [Line2D([], [], color=color, label=label) for color, label in zip(palette.values(), labels, strict=True)]
    legend.append(Line2D([], [], color="#4b5159", linestyle="--", label="Alternative probability"))
    figure.legend(handles=legend, loc="outside lower center", ncol=4, frameon=False)
    figure.savefig(target, dpi=180, facecolor="white")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clause-run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    rows, identity, _ = load_run(args.clause_run)
    tuned_states = identity["tuned_lens"]["states"]
    cases = match_controls(rows, tuned_states)
    by_state = {state: [case for case in cases if case[0]["persistent_loss_state"] == state] for state in (18, 30, 31, 32)}
    if any(not group for group in by_state.values()) or sum(map(len, by_state.values())) != len(cases):
        raise ValueError("The saved formation analysis has different transition groups")
    selections = {"mid": by_state[18], "late": by_state[30] + by_state[31] + by_state[32],
                  **{f"state_{state}": values for state, values in by_state.items() if state != 18}}
    result = {"manifest_sha256": identity["manifest_sha256"], "margin_threshold": THRESHOLDS[0],
              "averaging": "Mean within original, then average originals with equal weight",
              "trace_columns": ["correct_logit", "alternative_logit", "margin", "correct_probability", "alternative_probability"],
              "groups": {name: summarize(values, tuned_states) for name, values in selections.items()}}
    transition_rows = []
    for (entry, controls), condition in product(cases, CONDITIONS):
        state = entry["persistent_loss_state"]
        measured = controls[condition]
        raw = trajectory(measured, "raw")
        delta = raw[state] - raw[state - 1]
        transition_rows.append({"anchor_row_id": entry["row_id"], "row_id": measured["row_id"], "original": entry["item_id"],
                                "condition": condition, "first_supported_state": entry["first_supported_state"],
                                "transition_state": state, "margin_before": raw[state - 1, 2], "margin_after": raw[state, 2],
                                "delta_gold": delta[0], "delta_alternative": delta[1], "probability_before": raw[state - 1, 3],
                                "probability_after": raw[state, 3], "final_margin": raw[-1, 2],
                                "final_correct": response(measured) == measured["gold_index"]})
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "summary.json", result)
    write_csv(args.output / "matched-transitions.csv", transition_rows)
    if args.plot:
        plot(result, args.output / "trajectories.png")
    print(f"Compared {len(cases)} signal-loss rows with their matched controls across all 33 layer states.")


if __name__ == "__main__":
    main()
