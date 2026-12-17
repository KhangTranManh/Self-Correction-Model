"""Summarize descriptive Phase 21 head, source-role, and MLP traces."""

import argparse
from collections import defaultdict
import csv
from itertools import product
from pathlib import Path

import numpy as np

from phase20.conflict_map.design import digest, read, write

from .component_trace import BLOCKS, BRANCHES, CUE_TYPES, OBSERVED_HEADS, RELATIONS, ROLES, selected_rows


CONTRASTS = {
    "pointer_conflict_vs_agreement": (("pointer", "conflict"), ("pointer", "agreement")),
    "balanced_conflict_vs_agreement": (("balanced_quotes", "conflict"), ("balanced_quotes", "agreement")),
    "balanced_vs_pointer_under_conflict": (("balanced_quotes", "conflict"), ("pointer", "conflict")),
    "pointer_conflict_vs_neutral": (("pointer", "conflict"), ("pointer", "neutral")),
}
LANDMARKS = ((15, 14), (15, 18), (18, 21), (20, 25))


def load(root, manifest_path):
    manifest = read(manifest_path)
    selected = selected_rows(manifest["trials"])
    lookup = {row["row_id"]: row for row in selected}
    identity = read(root / "pair-01.json")["identity"]
    if (identity["clause_manifest_sha256"] != digest(manifest_path) or identity["blocks"] != list(BLOCKS)
            or identity["roles"] != list(ROLES) or identity["branches"] != list(BRANCHES)):
        raise ValueError("Trace identity does not match the frozen manifest and analysis layout")
    data, records, checks = defaultdict(list), [], defaultdict(float)
    seen = set()
    for pair in range(8):
        base = root / f"pair-{pair + 1:02}"
        index, archive = read(base.with_suffix(".json")), base.with_suffix(".npz")
        identifiers = index["row_ids"]
        if (index["identity"] != identity or index["sha256"] != digest(archive) or len(identifiers) != 288
                or len(set(identifiers)) != 288 or seen.intersection(identifiers)):
            raise ValueError(f"Invalid trace group at answer pair {pair + 1}")
        group_records = [lookup[name] for name in identifiers]
        groups = [[row["item_id"], row["settings"], row["cue"]] for row in group_records[::3]]
        if (groups != index["groups"] or any(row["pair"] != pair or row["relation"] != RELATIONS[i % 3]
                                            or [row["item_id"], row["settings"], row["cue"]] != groups[i // 3]
                                            for i, row in enumerate(group_records))):
            raise ValueError(f"Trace rows are out of order at answer pair {pair + 1}")
        shape = (288, len(BLOCKS), OBSERVED_HEADS)
        expected_shapes = {"head": (*shape, 2), "role_mass": (*shape, len(ROLES)),
                           "role_write": (*shape, len(ROLES), 2), "branches": (288, len(BLOCKS), len(BRANCHES), 2),
                           "qk": (96, 2, len(BLOCKS), OBSERVED_HEADS, len(ROLES))}
        with np.load(archive, allow_pickle=False) as bundle:
            if set(bundle.files) != set(expected_shapes):
                raise ValueError(f"Unexpected arrays in {archive}")
            for name, dimensions in expected_shapes.items():
                array = bundle[name]
                if array.shape != dimensions or not np.isfinite(array).all():
                    raise ValueError(f"Invalid {name} in {archive}")
                data[name].append(array)
        seen.update(identifiers)
        records.extend(group_records)
        for name, value in index["checks"].items():
            checks[name] = max(checks[name], value)
    if seen != lookup.keys():
        raise ValueError("Missing clause-access trace rows")
    arrays = {key: np.concatenate(values, axis=0) for key, values in data.items()}
    return records, arrays, dict(checks), identity


def orient(array, signs):
    shape = (len(signs),) + (1,) * (array.ndim - 2)
    return (array[..., 0] - array[..., 1]) * signs.reshape(shape)


def paired_intervals(values, originals, item_pair):
    """Use the same 10,000 draws for every component in a contrast."""
    unique = sorted(set(originals))
    groups = np.asarray(originals)
    originals_mean = np.stack([values[groups == item].mean(axis=0, dtype=np.float64) for item in unique])
    rng = np.random.default_rng(21)
    weights = np.zeros((10_000, len(unique)), dtype=np.float64)
    for pair in sorted(set(item_pair.values())):
        indices = [i for i, item in enumerate(unique) if item_pair[item] == pair]
        hits = rng.integers(len(indices), size=(len(weights), len(indices)))
        for j, target in enumerate(indices):
            weights[:, target] = (hits == j).sum(axis=1) / len(unique)
    samples = (weights @ originals_mean.reshape(len(unique), -1)).reshape(-1, *values.shape[1:])
    return originals_mean.mean(axis=0), *np.quantile(samples, [.025, .975], axis=0)


def effect_rows(name, head, branches, originals, item_pair):
    hm, hlo, hhi = paired_intervals(head, originals, item_pair)
    bm, blo, bhi = paired_intervals(branches, originals, item_pair)
    heads = [{"contrast": name, "block": block, "head": h, "margin_delta": float(hm[i, h]),
              "ci95_low": float(hlo[i, h]), "ci95_high": float(hhi[i, h])}
             for i, block in enumerate(BLOCKS) for h in range(OBSERVED_HEADS)]
    branches = [{"contrast": name, "block": block, "branch": branch, "margin_delta": float(bm[i, j]),
                 "ci95_low": float(blo[i, j]), "ci95_high": float(bhi[i, j])}
                for i, block in enumerate(BLOCKS) for j, branch in enumerate(BRANCHES)]
    return heads, branches


def write_csv(path, rows):
    pending = path.with_suffix(".pending")
    with pending.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def analyze(records, arrays):
    signs = np.asarray([1 - 2 * row["gold_index"] for row in records])
    heads = orient(arrays["head"], signs)
    branches = orient(arrays["branches"], signs)
    role_write = orient(arrays["role_write"], signs)
    order = sorted({(row["item_id"], tuple(row["settings"])) for row in records})
    pair_map = {row["item_id"]: row["pair"] for row in records}
    row_map = {(row["item_id"], tuple(row["settings"]), row["cue"], row["relation"]): i
               for i, row in enumerate(records)}
    cells = {cell: [row_map[(*key, *cell)] for key in order] for cell in product(CUE_TYPES, RELATIONS)}
    current = {cell: role_write[indices].mean(axis=0) for cell, indices in cells.items()}
    routing = {cell: arrays["role_mass"][indices].mean(axis=0) for cell, indices in cells.items()}
    qk_mean = {cue: arrays["qk"][[i for i, row in enumerate(records[::3]) if row["cue"] == cue]].mean(axis=0)
               for cue in CUE_TYPES}
    effects = [effect_rows(name, heads[cells[left]] - heads[cells[right]], branches[cells[left]] - branches[cells[right]],
                           [key[0] for key in order], pair_map) for name, (left, right) in CONTRASTS.items()]
    head_effects = [row for head, _ in effects for row in head]
    branch_effects = [row for _, branch in effects for row in branch]
    source_roles = [{"cue": cue, "relation": relation, "block": block, "head": h, "role": role,
                     "attention_mass": float(routing[cue, relation][i, h, j]),
                     "answer_margin_write": float(current[cue, relation][i, h, j])}
                    for cue, relation in cells for i, block in enumerate(BLOCKS) for h in range(OBSERVED_HEADS)
                    for j, role in enumerate(ROLES)]
    qk_roles = [{"cue": cue, "block": block, "head": h, "role": role,
                 "query_term": float(qk_mean[cue][0, i, h, j]), "key_term": float(qk_mean[cue][1, i, h, j])}
                for cue in CUE_TYPES for i, block in enumerate(BLOCKS) for h in range(OBSERVED_HEADS)
                for j, role in enumerate(ROLES)]
    return head_effects, branch_effects, source_roles, qk_roles


def make_report(summary):
    lines = ["# Phase 21 descriptive head and MLP trace", "",
             f"Traced {summary['rows']:,} rows on {summary['originals']} originals, with 384 heads and 12 MLP branches in blocks 9–20. "
             "These are measurements of uninterrupted forward passes on previously scored clause-access prompts.", "",
             "A positive margin write favors the correct answer. Contrast signs follow the order named. Brackets give nominal 95% "
             "paired bootstrap intervals over originals. The scan ranks candidates for validation."]
    for name, result in summary["contrasts"].items():
        lines.extend(["", f"## {name.replace('_', ' ').capitalize()}", "",
                      "| Component | Change in logit margin write |", "| --- | ---: |"])
        for row in (*result["top_heads"], *result["top_mlps"]):
            component = f"B{row['block']}H{row['head']}" if "head" in row else f"B{row['block']} MLP"
            lines.append(f"| {component} | {row['margin_delta']:+.3f} [{row['ci95_low']:+.3f}, {row['ci95_high']:+.3f}] |")
    lines.extend(["", "The Q/K table decomposes the change in centered pre-softmax attention scores from agreement to conflict. "
                  "The source table reports attention mass and signed value writes at the last query token. "
                  "The head and MLP measurements describe this task and readout. Internal swaps on Pythia remain pending under R21-5.", "",
                  "[All head effects](head-effects.csv) · [All branch effects](branch-effects.csv) · [Source roles](source-roles.csv) · "
                  "[Q/K terms](qk-roles.csv) · [Run identity and checks](summary.json)"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    records, arrays, checks, identity = load(args.run, args.manifest)
    heads, branches, roles, qk = analyze(records, arrays)
    for filename, values in (("head-effects.csv", heads), ("branch-effects.csv", branches),
                             ("source-roles.csv", roles), ("qk-roles.csv", qk)):
        write_csv(args.run / filename, values)
    contrasts = {}
    for name in CONTRASTS:
        candidates = [row for row in heads if row["contrast"] == name]
        mlp = [row for row in branches if row["contrast"] == name and row["branch"] == "mlp"]
        contrasts[name] = {"top_heads": sorted(candidates, key=lambda row: -abs(row["margin_delta"]))[:6],
                           "top_mlps": sorted(mlp, key=lambda row: -abs(row["margin_delta"]))[:3],
                           "landmarks": [row for row in candidates if (row["block"], row["head"]) in LANDMARKS]}
    summary = {"rows": len(records), "originals": len({row["item_id"] for row in records}), "identity": identity,
               "checks": checks, "contrasts": contrasts}
    write(args.run / "summary.json", summary)
    (args.run / "report.md").write_text(make_report(summary), encoding="utf-8", newline="\n")
    print(f"Verified and analyzed {len(records)} observational component traces.")


if __name__ == "__main__":
    main()
