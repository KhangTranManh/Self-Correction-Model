"""Summarize block-20 drivers, Q/K/V changes, functional groups, and validity swaps."""

import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np

from ..conflict_map.design import digest, read, write
from .window_trace import ARMS, BLOCKS, BRANCHES, CAPTURE_ROLES, PATHS, ROLES, verify_archive
from .window_trace_report import (
    CONTRASTS, QUERIES, branch_table, chain_tables, csv_file, head_tables, lens_rows, margin,
    orientation, paired, read_arrays,
)


def block20(output, groups, data):
    branches = paired(margin(data["branches"][:, :, -1, -1]), groups, 1)
    heads = paired(margin(data["heads"][:, :, -1, -1]), groups, 1)
    sources = paired(margin(data["source_writes"][:, :, -1, -1]), groups, 1)
    total = branches.sum(axis=-1)
    energy = np.square(total).mean(0)
    parts = np.concatenate((branches, heads, sources.sum(axis=2)), axis=-1)
    names = (*BRANCHES, *(f"H{i}" for i in range(heads.shape[-1])), *ROLES)
    factors = ("branch",) * len(BRANCHES) + ("head",) * heads.shape[-1] + ("source",) * len(ROLES)
    share = (parts * total[..., None]).mean(0) / energy[:, None]
    size = np.abs(parts).mean(0)
    csv_file(output / "block20-mapping.csv", ("condition", "measurement", "component", "signed_logit_change",
             "absolute_logit_change", "alignment_share"), ((arm, factors[i], name, parts[:, a, i].mean(),
             size[a, i], share[a, i]) for a, arm in enumerate(ARMS) for i, name in enumerate(names)))
    details = {}
    for a, arm in enumerate(ARMS):
        best = np.argsort(-size[a, len(BRANCHES):len(BRANCHES) + heads.shape[-1]], kind="stable")[:5]
        details[arm] = {"total_magnitude": float(np.abs(total[:, a]).mean()),
                        "branch_magnitude": dict(zip(BRANCHES, size[a, :len(BRANCHES)].tolist(), strict=True)),
                        "branch_share": dict(zip(BRANCHES, share[a, :len(BRANCHES)].tolist(), strict=True)),
                        "heads": [{"head": int(h), "magnitude": float(size[a, len(BRANCHES)+h]),
                                   "share": float(share[a, len(BRANCHES)+h]),
                                   "largest_source_role": ROLES[np.argmax(np.abs(sources[:, a, h]).mean(0))]}
                                  for h in best]}
    return details


def block20_source(output, groups, data, details):
    """Split the most mapping-sensitive head's focal token write into routing and value."""
    lookup = {group["name"]: i for i, group in enumerate(groups)}
    pairs = []
    for i, group in enumerate(groups):
        item, variant = group["name"].rsplit("-", 1)
        if variant[1] == "0":
            pairs.append((i, lookup[f"{item}-{variant[0]}1{variant[2]}"]))
    a, b = np.asarray(pairs).T
    rows = []
    for k, arm in enumerate(ARMS):
        top = details[arm]["heads"][0]
        head = top["head"]
        role = ROLES.index(top["largest_source_role"])
        weight = data["source_mass"][:, k, -1, -1, head, role].astype(np.float64)
        write = margin(data["source_writes"][:, k, -1, -1, head, role]).astype(np.float64)
        gold = write * orientation(groups, write.ndim)
        value = np.divide(write, weight, where=weight > 1e-12, out=np.zeros_like(write))
        valid = (weight[a] > 1e-12) & (weight[b] > 1e-12)
        route = ((weight[a] - weight[b]) * (value[a] + value[b]) / 4)[valid]
        content = ((weight[a] + weight[b]) * (value[a] - value[b]) / 4)[valid]
        change = (write[a] - write[b])[valid] / 2
        np.testing.assert_allclose(route + content, change, atol=1e-6, rtol=1e-6)
        alignment = lambda term: float(np.mean(term * change) / np.mean(change ** 2))
        rows.append({"arm": arm, "head": head, "role": top["largest_source_role"],
                     "mean_weight": float(weight.mean()), "mean_gold_write": float(gold.mean()),
                     "pairs": int(valid.sum()), "map_magnitude": float(np.abs(change).mean()),
                     "route_magnitude": float(np.abs(route).mean()), "ov_magnitude": float(np.abs(content).mean()),
                     "route_share": alignment(route), "ov_share": alignment(content)})
    csv_file(output / "block20-focal-source.csv", tuple(rows[0]), (row.values() for row in rows))
    return rows


def qkv_vectors(output, groups, folder, lock):
    row_index = {group["name"]: group for group in groups}
    matrix = []
    for contrast in range(len(CONTRASTS)):
        sums = None
        count = 0
        for name in row_index:
            item, variant = name.rsplit("-", 1)
            if variant[contrast] != "0":
                continue
            partner = item + "-" + variant[:contrast] + "1" + variant[contrast + 1:]
            a, b = (folder / f"{key}.npz" for key in (name, partner))
            verify_archive(a, lock)
            verify_archive(b, lock)
            with np.load(a) as first, np.load(b) as second:
                norms = []
                for qkv in PATHS:
                    key = f"{qkv}_vectors"
                    diff = first[key].astype(np.float32) - second[key].astype(np.float32)
                    norms.append(np.sqrt(np.square(diff).mean(axis=-1)))
            if sums is None:
                sums = norms
            else:
                for total, value in zip(sums, norms, strict=True):
                    total += value
            count += 1
        if count * 2 != len(groups):
            raise ValueError("Q/K/V capture lacks matched pairs")
        for i, (mode, values) in enumerate(zip(PATHS, sums, strict=True)):
            roles = QUERIES if i == 0 else (*CAPTURE_ROLES, *QUERIES)
            matrix.extend((CONTRASTS[contrast], arm, block, h, mode, role, values[a, j, h, r] / count)
                          for a, arm in enumerate(ARMS) for j, block in enumerate(BLOCKS)
                          for h in range(values.shape[2]) for r, role in enumerate(roles))
    csv_file(output / "qkv-vector-changes.csv", ("contrast", "condition", "block", "head", "path", "role", "rms"), matrix)


def classify(output, groups, data, selection):
    from scipy.cluster.hierarchy import fcluster, linkage

    oriented = margin(data["heads"][:, :, :, -1])
    source = data["source_mass"][:, :, :, -1]
    take = [ROLES.index(name) for name in CAPTURE_ROLES]
    labels = []
    for arm in ARMS:
        labels += [f"{arm}_gold_write", *(f"{arm}_{role}_weight" for role in CAPTURE_ROLES)]
    labels += [f"{arm}_{contrast}" for contrast in CONTRASTS for arm in ARMS]

    def features(pick):
        subset = [group for group, active in zip(groups, pick, strict=True) if active]
        values = oriented[pick]
        gold = values * orientation(subset, values.ndim)
        v = np.concatenate((gold.mean(0)[..., None], source[pick].mean(0)[..., take]), axis=-1)
        parts = [v.transpose(1, 2, 0, 3).reshape(len(BLOCKS), values.shape[-1], -1)]
        parts += [np.abs(paired(values, subset, i)).mean(0).transpose(1, 2, 0) for i in range(len(CONTRASTS))]
        return np.concatenate(parts, axis=-1).reshape(-1, len(labels))

    train = features([group["item_id"] in selection["discovery"] for group in groups])
    held = features([group["item_id"] in selection["held_out"] for group in groups])
    mean, std = train.mean(0), train.std(0).clip(1e-6)
    train_z = (train - mean) / std
    held_z = (held - mean) / std
    assigned = fcluster(linkage(train_z, method="ward"), 6, criterion="maxclust")
    observed_labels = sorted(set(assigned))
    centroids = np.stack([train_z[assigned == label].mean(0) for label in observed_labels])
    held_assigned = np.take(observed_labels, np.square(held_z[:, None] - centroids).sum(-1).argmin(axis=-1))
    summary = []
    for label in observed_labels:
        mask = assigned == label
        signature = train_z[mask].mean(0)
        highest = np.argsort(-np.abs(signature), kind="stable")[:4]
        summary.append({"group": int(label), "heads": int(mask.sum()), "held_out_same_group": float(
            (held_assigned[mask] == label).mean()), "features": {labels[i]: float(signature[i]) for i in highest}})
    nheads = oriented.shape[-1]
    csv_file(output / "head-groups.csv", ("block", "head", "group", "held_out_group",
             *(f"discovery_{label}" for label in labels), *(f"held_out_{label}" for label in labels)),
             ((BLOCKS[i // nheads], i % nheads, assigned[i], held_assigned[i], *train[i], *held[i])
              for i in range(len(assigned))))
    return {"agreement": float((assigned == held_assigned).mean()), "groups": summary}


def validity(output, path, folder):
    plan = read(path)
    lock = digest(path)
    cohorts = {}
    checks = []
    for index in range(0, len(plan["routing"]), 2):
        row = plan["routing"][index]
        if row["current"] != 0:
            raise ValueError("Unexpected validity-pair order")
        name = row["id"][:-1]
        source = folder / f"{name}.npz"
        checks.append(verify_archive(source, lock))
        with np.load(source) as raw:
            mass, writes = raw["mass"], raw["writes"]
            active_weight = ((mass[0, ..., 0] - mass[1, ..., 0]) + (mass[1, ..., 1] - mass[0, ..., 1])) / 2
            own = margin(writes) * (1 - 2*np.asarray(row["answers"]))
            active_write = ((own[0, ..., 0] - own[1, ..., 0]) + (own[1, ..., 1] - own[0, ..., 1])) / 2
            values = np.concatenate((active_weight[..., None], active_write[..., None],
                      np.abs(raw["qk_change"]).mean(-2), raw["qkv_rms"].mean(-2)), axis=-1)
        key = row["form"], "agreement" if row["mappings"][0] == row["mappings"][1] else "conflict"
        cohorts.setdefault(key, []).append(values)
    if len(checks) != 512 or any(item["identity"] != checks[0]["identity"] for item in checks):
        raise ValueError("The validity comparisons do not have one complete frozen run")
    semantic_summary = []
    for (form, relation), values in sorted(cohorts.items()):
        estimates = np.mean(values, axis=0)
        for b, block in enumerate(BLOCKS):
            for h in range(estimates.shape[1]):
                semantic_summary.append((form, relation, block, h, len(values), *estimates[b, h]))
    csv_file(output / "validity-heads.csv", ("form", "relation", "block", "head", "pairs", "active_weight_change",
             "active_own_write_change", "abs_q_score", "abs_k_score", "q_rms", "k_rms", "v_rms"), semantic_summary)
    return {"pairs": len(checks), "archive_max_delta": max(item["archive"] for item in checks),
            "focus": [{"form": row[0], "relation": row[1], "block": row[2], "head": row[3],
                       "active_weight_change": float(row[5]), "active_own_write_change": float(row[6])}
                      for row in semantic_summary if (row[2], row[3]) in ((15, 14), (15, 18), (18, 21))]}


def source_consistency(output, groups, data):
    mass = data["source_mass"][:, :, :, -1]
    rows = []
    for contrast, name in enumerate(CONTRASTS):
        unique = {group["name"]: i for i, group in enumerate(groups)}
        pairs = []
        for i, group in enumerate(groups):
            item, variant = group["name"].rsplit("-", 1)
            if variant[contrast] == "0":
                other = item + "-" + variant[:contrast] + "1" + variant[contrast + 1:]
                pairs.append((i, unique[other]))
        for slot in ("old", "current"):
            difference = mass[..., ROLES.index(f"{slot}_matched_answer")] - mass[..., ROLES.index(f"{slot}_other_answer")]
            left, right = (difference[np.array(pairs)[:, index]] for index in range(2))
            both = ((left > 0) & (right > 0)).mean(0)
            average = difference.mean(0)
            for a, arm in enumerate(ARMS):
                for i, block in enumerate(BLOCKS):
                    rows.extend((name, arm, block, h, slot, average[a, i, h], both[a, i, h], len(pairs))
                                for h in range(average.shape[-1]))
    csv_file(output / "source-role-consistency.csv", ("contrast", "condition", "block", "head", "slot",
             "mean_matched_minus_other_weight", "both_variants_prefer_matched", "pairs"), rows)


def qk_summary(output, data):
    qk = data["qk"].mean(0)
    magnitude = np.abs(data["qk"]).mean(0)
    arms = ("agreement_minus_neutral", "conflict_minus_neutral", "conflict_minus_agreement")
    csv_file(output / "qk.csv", ("contrast", "block", "path", "query", "head", "role",
                               "mean_score_change", "mean_absolute_score_change"),
             ((contrast, block, path, query, h, role, qk[c,b,p,q,h,r], magnitude[c,b,p,q,h,r])
              for c, contrast in enumerate(arms) for b, block in enumerate(BLOCKS)
              for p, path in enumerate(PATHS[:2]) for q, query in enumerate(QUERIES)
              for h in range(qk.shape[-2]) for r, role in enumerate(ROLES)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "scan", "selection", "output", "validity-manifest", "validity", "chain",
                 "tuned", "raw-reference"):
        parser.add_argument(f"--{name}", required=name in ("manifest", "scan", "selection", "output"), type=Path)
    args = parser.parse_args()
    groups = read(args.manifest)["groups"]
    lock = digest(args.manifest)
    data, identity = read_arrays(groups, args.scan, lock, ("branches", "heads", "source_mass", "source_writes", "ov", "qk"))
    args.output.mkdir(parents=True, exist_ok=True)
    result = {"runtime": identity["runtime"], "block20": block20(args.output, groups, data),
              "functional_groups": classify(args.output, groups, data, read(args.selection))}
    result["block20_focal_source"] = block20_source(args.output, groups, data, result["block20"])
    head_tables(args.output, groups, data, BLOCKS, archive=False)
    branch_table(args.output / "branches.csv", groups, data["branches"], BLOCKS, QUERIES)
    source_consistency(args.output, groups, data)
    qk_summary(args.output, data)
    qkv_vectors(args.output, groups, args.scan, lock)
    if args.chain:
        if args.selection.resolve() != (args.output / "selection.json").resolve():
            copyfile(args.selection, args.output / "selection.json")
        chains, intermediates, labels = chain_tables(args, groups, lock)
        strongest = []
        for i, contrast in enumerate(CONTRASTS):
            ordering = np.argsort(-intermediates[i], kind="stable")[:8]
            strongest.extend({"contrast": contrast, "path": labels[j], "magnitude": float(intermediates[i,j])}
                             for j in ordering)
        result["chains"] = {"head_only": chains[:12], "through_mlp": strongest, "mlp_paths": len(labels)}
    if args.tuned:
        raw, _ = read_arrays(groups, args.raw_reference, lock, ("logits",))
        tuned, record = read_arrays(groups, args.tuned, lock, ("logits",))
        states = list(range(BLOCKS[0] - 1, BLOCKS[-1] + 1))
        old = raw["logits"][:, :, states]
        direct = tuned["logits"][:, :, 0, [record["states"].index(state) for state in states]]
        lens = lens_rows(groups, direct, tuned["logits"], record["states"])
        archived = lens_rows(groups, old, tuned["logits"], record["states"])
        csv_file(args.output / "lens-block-steps.csv", ("contrast", "condition", "block", "raw_4080", "tuned_4080",
                 "raw_archived_blackwell"), ((*new, original[3]) for new, original in zip(lens, archived, strict=True)))
        copyfile(args.tuned / "fidelity.json", args.output / "lens-fidelity.json")
    if args.validity:
        result["validity"] = validity(args.output, args.validity_manifest, args.validity)
    write(args.output / "extended-summary.json", result)


if __name__ == "__main__":
    main()
