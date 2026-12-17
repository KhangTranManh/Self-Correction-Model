"""Join classified clause-access outcomes to their saved component traces on CPU."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from phase20.conflict_map.design import digest, write

from .component_trace import BLOCKS, BRANCHES, OBSERVED_HEADS, RELATIONS, ROLES
from .report_clause_access import load_run
from .report_component_trace import load, orient, write_csv
from .signal_failures import THRESHOLDS, characterize


CONDITIONS = {
    "named_conflict": ("pointer", "conflict"),
    "named_agreement": ("pointer", "agreement"),
    "named_neutral": ("pointer", "neutral"),
    "quoted_conflict": ("balanced_quotes", "conflict"),
}
TARGETS = ((9, 11), (9, 24), (11, 1), (15, 14), (15, 18), (18, 3), (18, 21), (20, 25))
GROUPS = ("correct", "no_strong_readout", "loss_at_block_18", "other_signal_loss", "uncertain")


def key(row):
    return row["item_id"], tuple(row["settings"]), row["cue"], row["relation"]


def loss_group(entry):
    category = entry["category"]
    if category == "formed_then_lost":
        return "loss_at_block_18" if entry["persistent_loss_state"] == 18 else "other_signal_loss"
    return category


def original_groups(source):
    result = defaultdict(list)
    for index, row in enumerate(source):
        result[row["item_id"]].append(index)
    return result


def mean_by_original(array, groups):
    return np.stack([array[indices].mean(axis=0, dtype=np.float64) for indices in groups.values()]).mean(axis=0)


def count_distinct(rows):
    return len({(row["prompt_sha256"], tuple(row["candidate_ids"])) for row in rows})


def keys_as_table(leading, array, name):
    if name == "head":
        return [{**leading, "block": block, "head": head, "value": float(array[b, head])}
                for b, block in enumerate(BLOCKS) for head in range(OBSERVED_HEADS)]
    return [{**leading, "block": block, "branch": branch, "value": float(array[b, j])}
            for b, block in enumerate(BLOCKS) for j, branch in enumerate(BRANCHES)]


def plot(groups, target):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    figure = Figure(figsize=(12, 4), layout="constrained")
    FigureCanvasAgg(figure)
    colors = {"named_conflict": "#ac423d", "named_agreement": "#247976", "quoted_conflict": "#485b9d"}
    names = ("no_strong_readout", "loss_at_block_18", "other_signal_loss")
    titles = ("No strong readout", "Loss at block 18", "Other signal loss")
    axes = figure.subplots(1, 3, sharey=True)
    for axis, name, title in zip(axes, names, titles, strict=True):
        group = groups[name]
        for condition, color in colors.items():
            axis.plot(group["by_condition"][condition]["mean_margin"], color=color, linewidth=1.7)
        axis.axvspan(20.5, 32, color="#eef0f4", zorder=0)
        axis.axhline(0, color="#858c96", linewidth=.8, linestyle="--", zorder=0)
        axis.axvline(18, color="#858c96", linewidth=.8, linestyle=":", zorder=0)
        axis.set(title=f"{title}\n{group['rows']} rows, {group['originals']} originals", xlabel="State", xticks=(0, 9, 18, 24, 32))
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean correct − alternative logit")
    labels = ("Conflict, named clause", "Agreement, named clause", "Conflict, both quotes")
    legend = [Line2D([], [], color=color, label=label) for color, label in zip(colors.values(), labels, strict=True)]
    legend.append(Patch(facecolor="#eef0f4", label="Layer logits after block 20"))
    figure.legend(handles=legend, loc="outside lower center", ncol=4, frameon=False)
    figure.savefig(target, dpi=180, facecolor="white")


def run(args):
    rows, score_identity, _ = load_run(args.clause_run)
    records, arrays, _, trace_identity = load(args.trace, args.clause_run / "manifest.json")
    if trace_identity["weights"] != score_identity["weights"] or trace_identity["gpu"] != score_identity["gpu"]:
        raise ValueError("Trace and score sources have different checkpoint or GPU identities")
    lookup = {row["row_id"]: row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError("Clause-access score IDs are duplicated")
    source = [lookup[row["row_id"]] for row in records]
    indices = {key(row): i for i, row in enumerate(source)}
    if len(indices) != len(source):
        raise ValueError("Trace settings are duplicated")
    gold = np.asarray([row["gold_index"] for row in source])
    signs = 1 - 2 * gold
    raw = np.stack([np.asarray(row["raw"])[:, [row["gold_index"], 1 - row["gold_index"]]] for row in source])
    margin = raw[:, :, 0] - raw[:, :, 1]
    archived_delta = raw[:, BLOCKS] - raw[:, [b - 1 for b in BLOCKS]]
    raw_order_branches = np.where(gold[:, None, None, None] == 0, arrays["branches"], arrays["branches"][..., ::-1])
    recon = np.max(np.abs(raw_order_branches.sum(axis=2) - archived_delta))
    if recon > .10:
        raise ValueError(f"Component writes differ from the archived layer changes by {recon:.5f}")
    head = orient(arrays["head"], signs)
    branches = orient(arrays["branches"], signs)
    role_write = orient(arrays["role_write"], signs)
    tuned_states = score_identity["tuned_lens"]["states"]
    classified = defaultdict(list)
    for i, row in enumerate(source):
        if (row["cue"], row["relation"]) == CONDITIONS["named_conflict"]:
            entry = characterize(row, tuned_states, THRESHOLDS[0])
            classified[loss_group(entry)].append((i, entry))
    if set(classified) != set(GROUPS):
        raise ValueError("One or more joined groups are missing")

    overview, all_heads, all_branches, per_row = {}, [], [], []
    for group in GROUPS:
        members = classified[group]
        anchor = [source[i] for i, _ in members]
        by_original = original_groups(anchor)
        controls = {condition: [indices[(*key(row)[:2], *cell)] for row in anchor] for condition, cell in CONDITIONS.items()}
        base = controls["named_conflict"]
        if any(source[target]["gold_index"] != row["gold_index"] for selections in controls.values()
               for row, target in zip(anchor, selections, strict=True)):
            raise ValueError(f"A comparator changed the correct token for {group}")
        by_condition = {}
        for condition, selections in controls.items():
            control_rows = [source[i] for i in selections]
            by_condition[condition] = {"distinct_prompts": count_distinct(control_rows),
                                       "mean_margin": mean_by_original(margin[selections], by_original).tolist(),
                                       "mean_final_accuracy": float(mean_by_original(np.asarray(
                                           [int(np.argmax(row["raw"][-1]) == row["gold_index"]) for row in control_rows]), by_original))}
            all_heads.extend(keys_as_table({"group": group, "condition": condition}, mean_by_original(head[selections], by_original), "head"))
            all_branches.extend(keys_as_table({"group": group, "condition": condition}, mean_by_original(branches[selections], by_original), "branch"))
        comparisons = {}
        for condition, selections in controls.items():
            if condition == "named_conflict":
                continue
            head_delta = mean_by_original(head[base] - head[selections], by_original)
            branch_delta = mean_by_original(branches[base] - branches[selections], by_original)
            tag = {"group": group, "condition": f"named_conflict_minus_{condition}"}
            all_heads.extend(keys_as_table(tag, head_delta, "head"))
            all_branches.extend(keys_as_table(tag, branch_delta, "branch"))
            comparisons[condition] = {"margin": mean_by_original(margin[base] - margin[selections], by_original).tolist(),
                                      "landmarks": {f"B{block}H{h}": float(head_delta[BLOCKS.index(block), h]) for block, h in TARGETS}}

        landmarks = {}
        for block, h in TARGETS:
            b = BLOCKS.index(block)
            landmarks[f"B{block}H{h}"] = {condition: {
                "head_margin": float(mean_by_original(head[selections, b, h], by_original)),
                "role_writes": dict(zip(ROLES, mean_by_original(role_write[selections, b, h], by_original).tolist(), strict=True)),
                "role_mass": dict(zip(ROLES, mean_by_original(arrays["role_mass"][selections, b, h], by_original).tolist(), strict=True)),
            } for condition, selections in controls.items()}
        qk_landmarks = {}
        for condition in ("named_conflict", "quoted_conflict"):
            selection = [i // len(RELATIONS) for i in controls[condition]]
            qk = mean_by_original(arrays["qk"][selection], by_original)
            qk_landmarks[condition] = {f"B{block}H{h}": {part: dict(zip(ROLES, qk[j, BLOCKS.index(block), h].tolist(), strict=True))
                                                        for j, part in enumerate(("query", "key"))} for block, h in TARGETS}
        b18 = BLOCKS.index(18)
        overview[group] = {"rows": len(anchor), "originals": len(by_original), "distinct_prompts": count_distinct(anchor),
                           "answer_pairs": len({row["pair"] for row in anchor}), "by_condition": by_condition,
                           "comparisons": comparisons, "landmarks": landmarks, "conflict_minus_agreement_qk": qk_landmarks,
                           "b18_candidates": {condition: {"delta": mean_by_original(archived_delta[selections, b18], by_original).tolist(),
                                                           "branches": dict(zip(BRANCHES, mean_by_original(
                                                               raw_order_branches[selections, b18], by_original).tolist(), strict=True))}
                                              for condition, selections in controls.items()}}
        for j, (i, entry) in enumerate(members):
            per_row.append({"row_id": source[i]["row_id"], "item_id": source[i]["item_id"], "pair": source[i]["pair"], "group": group,
                            "persistent_loss_state": entry["persistent_loss_state"],
                            "named_agreement_id": source[controls["named_agreement"][j]]["row_id"],
                            "named_neutral_id": source[controls["named_neutral"][j]]["row_id"],
                            "quoted_conflict_id": source[controls["quoted_conflict"][j]]["row_id"],
                            "state17_margin": margin[i, 17], "state18_margin": margin[i, 18], "final_margin": margin[i, 32],
                            **{f"b18_{branch}": branches[i, b18, k] for k, branch in enumerate(BRANCHES)}})
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in (("head-profiles.csv", all_heads), ("branch-profiles.csv", all_branches), ("matched-rows.csv", per_row)):
        write_csv(args.output / name, table)
    write(args.output / "summary.json", {"trace_rows": len(records), "named_conflict_rows": len(per_row),
                                         "clause_manifest_sha256": score_identity["manifest_sha256"],
                                         "trace_index_sha256": {p.name: digest(p) for p in sorted(args.trace.glob("pair-*.json"))},
                                         "formation_threshold": THRESHOLDS[0], "max_branch_replay_difference": float(recon),
                                         "average": "Mean within original, then equal weight across originals in each group",
                                         "groups": overview})
    if args.plot:
        plot(overview, args.output / "trajectories.png")
    print(f"Verified {len(records):,} component traces and joined {len(per_row)} conflict rows to exact prompt controls.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("clause-run", "trace", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--plot", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
