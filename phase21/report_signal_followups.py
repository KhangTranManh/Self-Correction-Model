"""Report full-depth scans, held-out probes and the independent B18 replication."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from phase20.conflict_map.design import digest, read, write

from .collect_signal_followups import MODES, POSITIONS, TARGETS
from .component_trace import ROLES
from .failure_routing import TOKENS, conditional_mean, decompose
from .report_component_trace import orient, write_csv
from .report_source_followup import center_interval
from .signal_failures import THRESHOLDS, characterize


BRANCHES = ("attention", "mlp", "normalization", "remainder")
PATHS = ("Q", "K", "V")


def load_mode(args, mode, fields):
    path = args.input / f"{mode}.json"
    manifest = read(path)
    input_hash = digest(path)
    ordered, arrays = [], defaultdict(list)
    identity = None
    for pair in range(8):
        rows = [row for row in manifest["trials"] if row["pair"] == pair]
        if not rows:
            continue
        archive = args.results / mode / f"pair-{pair + 1:02}.npz"
        index = read(archive.with_suffix(".json"))
        if identity is None:
            identity = index["identity"]
        if (index["identity"] != identity or identity["manifest_sha256"] != input_hash
                or index["sha256"] != digest(archive) or index["row_ids"] != [row["row_id"] for row in rows]):
            raise ValueError(f"Score identity differs at {archive}")
        with np.load(archive, allow_pickle=False) as source:
            for field in fields:
                if len(source[field]) != len(rows):
                    raise ValueError(f"Missing {field} rows in {archive}")
                arrays[field].append(source[field])
        ordered.extend(rows)
    return ordered, {field: np.concatenate(values) for field, values in arrays.items()}, identity, manifest


def original_average(rows, data):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["item_id"]].append(i)
    return np.mean([data[indices].mean(axis=0, dtype=float) for indices in groups.values()], axis=0)


def summarize_heads(values, top=5):
    return {name: [{"head": int(i), "margin_write": float(values[i])} for i in np.argsort(sign * values)[:top]]
            for name, sign in (("negative", 1), ("positive", -1))}


def role_overlap(rows, arrays, heads, blocks):
    by_anchor = {(row["anchor"], row["comparison"]): i for i, row in enumerate(rows)}
    conflict = [i for i, row in enumerate(rows) if row["comparison"] == "named_conflict"]
    agreement = [by_anchor[rows[i]["anchor"], "named_agreement"] for i in conflict]
    originals = defaultdict(list)
    for j, i in enumerate(conflict):
        originals[rows[i]["item_id"]].append(j)
    profiles = original_average([rows[i] for i in conflict], arrays["role_mass"][conflict])
    contrasts = heads[conflict] - heads[agreement]
    by_original = np.stack([contrasts[i].mean(axis=0, dtype=float) for i in originals.values()])
    results = {}
    left, right = np.triu_indices(heads.shape[-1], k=1)
    for b, block in enumerate(blocks):
        values = by_original[:, b] - by_original[:, b].mean(axis=0)
        differences = values / np.linalg.norm(values, axis=0).clip(min=1e-10)
        profile = profiles[b] / np.linalg.norm(profiles[b], axis=1, keepdims=True).clip(min=1e-10)
        correlation = (differences.T @ differences)[left, right]
        cosine = (profile @ profile.T)[left, right]
        rank = np.argsort(-np.minimum(correlation, cosine))[:4]
        results[str(block)] = [{"head_a": int(left[i]), "head_b": int(right[i]), "role_cosine": float(cosine[i]),
                                "contrast_correlation": float(correlation[i]), "originals": len(originals)} for i in rank]
    return results


def full_depth_role_deltas(rows, arrays, left, right, loss_state, comparator, blocks):
    take = [ROLES.index(role) for role in TOKENS]
    a = arrays["role_mass"][right][..., take].astype(float)
    b = arrays["role_mass"][left][..., take].astype(float)
    sign = 1 - 2 * np.asarray([rows[i]["gold_index"] for i in left])
    before = orient(arrays["role_write"][right][..., take, :], sign)
    after = orient(arrays["role_write"][left][..., take, :], sign)
    valid, total, route, value, error = decompose(a, b, before, after)
    if error > 1e-8:
        raise ValueError("Full-depth signed value and routing terms fail reconstruction")
    groups = defaultdict(list)
    for j, anchor in enumerate(left):
        groups[rows[anchor]["item_id"]].append(j)
    terms = {"attention_change": b - a, "projected_write_change": total, "routing_term": route,
             "normalized_value_term": value,
             "attention_score_change": (arrays["role_score"][left] - arrays["role_score"][right])[..., take]}
    effects = {name: conditional_mean(values, groups, valid)[0] for name, values in terms.items()}
    counts = valid.sum(axis=0)
    return [{"loss_state": loss_state, "comparison": f"named_conflict_minus_{comparator}",
             "block": block, "head": h, "role": role, "rows": int(counts[b, h, r]),
             **{name: float(values[b, h, r]) if counts[b, h, r] else None for name, values in effects.items()}}
            for b, block in enumerate(blocks) for h in range(counts.shape[1]) for r, role in enumerate(TOKENS)]


def scan_report(args):
    fields = ("candidate_logits", "branches", "head", "adjacent_edges", "role_mass", "role_write", "role_score",
              "native_reference_delta", "reference_choice_changed")
    rows, arrays, identity, manifest = load_mode(args, "late-scan", fields)
    gold = np.asarray([row["gold_index"] for row in rows])
    signs = 1 - 2 * gold
    margins = orient(arrays["candidate_logits"], signs)
    branches = orient(arrays["branches"], signs)
    heads = orient(arrays["head"], signs)
    blocks = manifest["primary_blocks"]
    replay = margins[:, blocks] - margins[:, [block - 1 for block in blocks]]
    closure = float(np.max(np.abs(replay - branches.sum(axis=-1))))
    if closure > 1e-5:
        raise ValueError(f"Archived candidate and branch margins disagree by {closure}")
    groups, handoffs, sensitivity, token_routes = {}, [], {}, []
    native_drift = np.abs(arrays["native_reference_delta"]).max(axis=1)
    failed_anchors = {row["anchor"] for i, row in enumerate(rows)
                      if native_drift[i] > .10 or arrays["reference_choice_changed"][i]}
    for state in (18, 30, 31, 32):
        results = {}
        b = blocks.index(state)
        positions = {}
        for condition in ("named_conflict", "named_agreement", "named_neutral", "quoted_conflict"):
            positions[condition] = [i for i, row in enumerate(rows) if row["loss_state"] == state and row["comparison"] == condition]
            selection = positions[condition]
            matched = [rows[i] for i in selection]
            direction = lambda values: original_average(matched, values[selection])
            results[condition] = {"rows": len(matched), "originals": len({row["item_id"] for row in matched}),
                                  "mean_margin_by_state": direction(margins).tolist(),
                                  "branch_margin_at_crossing": dict(zip(BRANCHES, direction(branches[:, b]).tolist(), strict=True)),
                                  "heads_at_crossing": summarize_heads(direction(heads[:, b])),
                                  "mean_branch_margins_by_block": direction(branches).tolist(),
                                  "mean_head_margins_by_block": direction(heads).tolist()}
        groups[str(state)] = results
        sensitivity[str(state)] = {}
        for condition, choices in positions.items():
            clean = [i for i in choices if rows[i]["anchor"] not in failed_anchors]
            selected = [rows[i] for i in clean]
            sensitivity[str(state)][condition] = {"rows": len(clean), "originals": len({row["item_id"] for row in selected}),
                                                 "branch_margin_at_crossing": dict(zip(BRANCHES, original_average(selected, branches[clean, b]).tolist(), strict=True))
                                                 if clean else {branch: None for branch in BRANCHES}}
        original_indices = positions["named_conflict"]
        by_anchor = {(row["anchor"], row["comparison"]): i for i, row in enumerate(rows)}
        for name in ("named_agreement", "quoted_conflict"):
            controls = [by_anchor[rows[i]["anchor"], name] for i in original_indices]
            token_routes.extend(full_depth_role_deltas(rows, arrays, original_indices, controls, state, name, blocks))
            delta = arrays["adjacent_edges"][original_indices] - arrays["adjacent_edges"][controls]
            values = original_average([rows[i] for i in original_indices], delta)
            for i, receiver_block in enumerate(blocks[1:]):
                table = values[i]
                largest = np.argsort(-np.abs(table).ravel())[:8]
                for receiver, channel, sender in zip(*np.unravel_index(largest, table.shape), strict=True):
                    handoffs.append({"loss_state": state, "comparison": f"named_conflict_minus_{name}",
                                     "sender_block": blocks[i], "sender": "MLP" if sender == 32 else int(sender),
                                     "receiver_block": receiver_block, "receiver_head": int(receiver), "qkv": PATHS[channel],
                                     "difference_in_local_projected_effect": float(table[receiver, channel, sender])})
    return {"runtime": identity, "rows": len(rows), "blocks": blocks, "score_reconciliation_max_error": closure,
            "native_reference_max_delta": float(native_drift.max()),
            "native_reference_choice_changes": int(arrays["reference_choice_changed"].sum()), "loss_groups": groups,
            "reference_sensitivity": {"max_accepted_logit_drift": .10, "flagged_anchors": sorted(failed_anchors), "cells": sensitivity},
            "same_block_similarity_candidates": role_overlap(rows, arrays, heads, blocks)}, handoffs, token_routes


def probe_predictions(train, labels, folds, transfer, transfer_folds):
    """Fit a linear ridge readout on held-out originals using a dual solve."""
    train = np.asarray(train, dtype=np.float32, order="C")
    transfer = np.asarray(transfer, dtype=np.float32, order="C")
    train_gram = train @ train.T / train.shape[1]
    transfer_gram = transfer @ train.T / train.shape[1]
    predictor = np.empty(labels.shape, dtype=bool)
    transferred = np.empty((len(transfer), labels.shape[1]), dtype=bool)
    for fold in range(4):
        fit = np.flatnonzero(folds != fold)
        test = np.flatnonzero(folds == fold)
        other = np.flatnonzero(transfer_folds == fold)
        kernel = train_gram[np.ix_(fit, fit)].astype(float)
        column = kernel.mean(axis=0, keepdims=True)
        grand = column.mean()
        kernel = kernel - column - column.T + grand
        regularization = max(float(kernel.diagonal().mean()) * .10, 1e-4)
        kernel.flat[::len(fit) + 1] += regularization
        targets = 2 * labels[fit].astype(float) - 1
        center = targets.mean(axis=0)
        coef = np.linalg.solve(kernel, targets - center)
        for cross, indices, output in ((train_gram, test, predictor), (transfer_gram, other, transferred)):
            features = cross[np.ix_(indices, fit)].astype(float)
            features = features - features.mean(axis=1, keepdims=True) - column + grand
            output[indices] = features @ coef + center >= 0
    return predictor, transferred


def balanced_accuracy(prediction, labels):
    balanced = []
    for target in range(labels.shape[1]):
        group = [labels[:, target] == i for i in (0, 1)]
        pred_normal = prediction[:, target] == labels[:, target]
        balanced.append(float(np.mean([pred_normal[picked].mean() for picked in group]))
                        if all(picked.any() for picked in group) else None)
    return balanced


def probe_report(args):
    rows, train, identity, _ = load_mode(args, "probes", ("features", "targets"))
    transfer_rows, transfer, scan_identity, _ = load_mode(args, "late-scan", ("features", "targets"))
    if identity["weights"] != scan_identity["weights"] or identity["gpu"] != scan_identity["gpu"]:
        raise ValueError("Probe feature archives differ in checkpoint identity")
    original_transfer_count = len(transfer_rows)
    conditions = {f"{state}:{name}": np.asarray([i for i, row in enumerate(transfer_rows)
                                                if row["loss_state"] == state and row["comparison"] == name])
                  for state in (18, 30, 31, 32) for name in ("named_conflict", "named_agreement", "quoted_conflict")}
    if args.probe_complement is not None:
        settings = argparse.Namespace(input=args.input / "probe-complement", results=args.probe_complement)
        companion_rows, companion, companion_identity, _ = load_mode(settings, "probes", ("features", "targets"))
        if any(identity[key] != companion_identity[key] for key in ("weights", "gpu", "probe_states", "probe_positions", "probe_targets")):
            raise ValueError("The opposite-observation probe controls use a different runtime or feature layout")
        transfer_rows.extend(companion_rows)
        transfer = {field: np.concatenate((array, companion[field])) for field, array in transfer.items()}
        for state in (18, 30, 31, 32):
            for name in ("named_conflict", "quoted_conflict"):
                selected = np.asarray([i for i, row in enumerate(transfer_rows) if row["loss_state"] == state and row["comparison"] == name])
                labels = transfer["targets"][selected, TARGETS.index("answer")]
                if np.count_nonzero(labels) * 2 != len(labels):
                    raise ValueError(f"Opposite-observation targets are imbalanced in {state}:{name}")
                conditions[f"paired:{state}:{name}"] = selected
    folds = np.asarray([row["probe_fold"] for row in rows])
    holdouts = {row["item_id"]: row["probe_fold"] for row in rows}
    transfer_folds = np.asarray([holdouts[row["item_id"]] for row in transfer_rows])
    result, transfer_result = [], []
    for j, state in enumerate(identity["probe_states"]):
        for p, position in enumerate(POSITIONS):
            prediction, extended = probe_predictions(train["features"][:, j, p], train["targets"], folds,
                                                      transfer["features"][:, j, p], transfer_folds)
            base = (prediction == train["targets"]).mean(axis=0)
            result.append({"state": state, "position": position, **dict(zip(TARGETS, base.tolist(), strict=True))})
            for name, indices in conditions.items():
                accuracy = balanced_accuracy(extended[indices], transfer["targets"][indices])
                transfer_result.append({"state": state, "position": position, "group": name, "rows": len(indices),
                                        **dict(zip(TARGETS, accuracy, strict=True))})
        if state % 4 == 0:
            print(f"Probe readouts fitted through state {state}", flush=True)
    return {"runtime": identity, "source_rows": len(rows), "transfer_rows": original_transfer_count,
            "opposite_observation_rows": len(transfer_rows) - original_transfer_count,
            "held_out_originals": len(holdouts), "readouts": result}, transfer_result


def replication_report(args):
    fields = ("raw", "tuned", "raw_candidate_mass", "tuned_candidate_mass")
    validation = ("projection_drift", "projected_choice_changed")
    rows, arrays, identity, manifest = load_mode(args, "independent-replication", (*fields, *validation))
    tuned_states = identity["lens"]["states"]
    cells, by_item = defaultdict(list), defaultdict(list)
    pair = {row["item_id"]: row["pair"] for row in rows}
    grouped = {}
    for i, row in enumerate(rows):
        result = characterize({**row, **{field: arrays[field][i] for field in fields}}, tuned_states, THRESHOLDS[0])
        key = row["cue"], row["relation"]
        cells[key].append((row, result))
        margin = (1 - 2 * row["gold_index"]) * (arrays["raw"][i, :, 0] - arrays["raw"][i, :, 1])
        grouped[(row["item_id"], tuple(row["settings"]), *key)] = float(margin[18] - margin[17])
    for row in rows:
        if (row["cue"], row["relation"]) == ("pointer", "conflict"):
            key = row["item_id"], tuple(row["settings"]), row["cue"]
            by_item[row["item_id"]].append(grouped[(*key, "conflict")] - grouped[(*key, "agreement")])
    summary = {}
    for (cue, relation), records in cells.items():
        b18 = [row for row, result in records if result["persistent_loss_state"] == 18]
        summary[f"{cue}:{relation}"] = {"rows": len(records), "accuracy": sum(result["correct"] for _, result in records) / len(records),
                                          "losses_by_state": dict(Counter(result["persistent_loss_state"] for _, result in records
                                                                       if result["persistent_loss_state"] is not None)),
                                          "b18_originals": len({row["item_id"] for row in b18}),
                                          "b18_answer_pairs": sorted({row["pair"] for row in b18})}
    return {"runtime": identity, "rows": len(rows), "originals": len(manifest["originals"]), "cells": summary,
            "native_projection_max_logit_drift": float(arrays["projection_drift"].max()),
            "projected_choice_differences": int(arrays["projected_choice_changed"].sum()),
            "primary_conflict_minus_agreement_b17_to_b18": center_interval({item: np.mean(values) for item, values in by_item.items()}, pair)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("input", "results", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--probe-complement", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "late-scan":
        result, handoffs, token_routes = scan_report(args)
        write_csv(args.output / "adjacent-handoffs.csv", handoffs)
        write_csv(args.output / "token-routing-value.csv", token_routes)
    elif args.mode == "probes":
        result, transfer = probe_report(args)
        write_csv(args.output / "probe-transfer.csv", transfer)
    else:
        result = replication_report(args)
    write(args.output / f"{args.mode}-report.json", result)
    print(f"Wrote {args.mode} report", flush=True)


if __name__ == "__main__":
    main()
