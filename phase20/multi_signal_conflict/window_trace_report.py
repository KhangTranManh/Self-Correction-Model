"""Report archived and newly scored I2 measurements within blocks 9–20."""

import argparse
import csv
from pathlib import Path

import numpy as np

from ..conflict_map.design import digest, read, write
from .attention_sources import ROLES
from .internal_common import same_checkpoint_runtime
from .token_lens import ARMS
from .window_trace import BLOCKS, BRANCHES, PATHS, PROTOCOL, mediated_keys, verify_archive


QUERIES = ("observation", "answer")
CONTRASTS = ("observation_flip", "mapping_flip")


def csv_file(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def read_arrays(groups, folder, lock, keys, token_axes=None):
    columns = {key: [] for key in keys}
    identity = None
    for group in groups:
        path = folder / (group["name"] + ".npz")
        meta = verify_archive(path, lock)
        if identity is None:
            identity = meta["identity"]
        elif identity != meta["identity"]:
            raise ValueError(f"Artifact identity changed in {folder}")
        with np.load(path) as result:
            for key in columns:
                values = result[key]
                if key == "logits" and values.ndim == 4 and "states" not in identity:
                    values = values[:, :, -1, :]
                if not np.isfinite(values).all():
                    raise ValueError(f"Nonfinite {key} in {path}")
                columns[key].append(values)
    for key, axis in (token_axes or {}).items():
        longest = max(value.shape[axis] for value in columns[key])
        padded = []
        for value in columns[key]:
            pads = [(0, 0)] * value.ndim
            pads[axis] = (0, longest - value.shape[axis])
            padded.append(np.pad(value, pads))
        columns[key] = padded
    return {key: np.stack(values) for key, values in columns.items()}, identity


def margin(values):
    return values[..., 0] - values[..., 1]


def orientation(groups, ndim):
    return np.asarray([1 - 2 * group["gold_index"] for group in groups]).reshape((-1,) + (1,) * (ndim - 1))


def paired(values, groups, contrast):
    index = {group["name"]: i for i, group in enumerate(groups)}
    pairs = []
    for i, group in enumerate(groups):
        name, variant = group["name"].rsplit("-", 1)
        if len(variant) != 3 or variant[contrast] not in "01":
            raise ValueError(f"Unrecognized matched pair {group['name']}")
        if variant[contrast] == "0":
            partner = name + "-" + variant[:contrast] + "1" + variant[contrast + 1:]
            pairs.append((values[i] - values[index[partner]]) / 2)
    if len(pairs) * 2 != len(groups):
        raise ValueError("The contrast does not cover the matched design")
    return np.stack(pairs)


def select(args, groups, lock):
    by_pair = {}
    for group in groups:
        by_pair.setdefault(group["pair"], set()).add(group["item_id"])
    if {len(items) for items in by_pair.values()} != {8}:
        raise ValueError("The candidate-pair split changed")
    discovery = {item for items in by_pair.values() for item in sorted(items)[:4]}
    held_out = {item for items in by_pair.values() for item in sorted(items)[4:]}
    examples = [group for group in groups if group["item_id"] in discovery]
    data, identity = read_arrays(examples, args.scan, lock, ("heads", "branches"))
    head_margin = margin(data["heads"][:, :, :, -1])
    receivers, senders = set(), set()
    ranks = []
    for contrast in range(len(CONTRASTS)):
        strength = np.abs(paired(head_margin, examples, contrast)).mean((0, 1))
        rank = np.argsort(-strength, axis=-1, kind="stable")
        for i, block in enumerate(BLOCKS):
            receivers.add((block, int(rank[i, 0])))
            senders.add((block, int(rank[i, 15])))
            ranks.append({"block": block, "contrast": CONTRASTS[contrast], "heads": rank[i].tolist(),
                          "effect": strength[i].tolist()})
    senders.update(receivers)
    mlp = margin(data["branches"][:, :, :, -1, 1])
    strength = np.stack([np.abs(paired(mlp, examples, i)).mean((0, 1)) for i in range(len(CONTRASTS))]).mean(0)
    middle_indices = np.argsort(-strength[1:-1], kind="stable")[:2] + 1
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "selection.json", {"manifest_sha256": lock, "protocol_sha256": digest(PROTOCOL),
          "discovery": sorted(discovery), "held_out": sorted(held_out), "scan_identity": identity,
          "receivers": sorted(receivers), "senders": [*sorted(senders), *((block, "mlp") for block in BLOCKS)],
          "middles": sorted(BLOCKS[i] for i in middle_indices), "rankings": ranks})


def component_rows(values, groups, indices):
    signed = values * orientation(groups, values.ndim)
    central = signed.mean(0)
    contrasts = [paired(values, groups, index) for index in range(len(CONTRASTS))]
    effect = np.stack([np.abs(item).mean(0) for item in contrasts])
    signed_flips = np.stack([item.mean(0) for item in contrasts])
    for index, labels in indices:
        yield (*labels, float(central[index]), *(float(central[(arm, *index[1:])] - central[(0, *index[1:])])
                    for arm in (1, 2)), *(float(value[index]) for value in signed_flips),
               *(float(value[index]) for value in effect))


def lens_rows(groups, raw, tuned, tuned_states):
    gap = margin(raw)
    step_raw = np.diff(gap, axis=-1)
    rows = []
    for contrast, label in enumerate(CONTRASTS):
        raw_strength = np.abs(paired(step_raw, groups, contrast)).mean(0)
        for i, block in enumerate(BLOCKS):
            if {block - 1, block}.issubset(tuned_states):
                a, b = map(tuned_states.index, (block - 1, block))
                step = margin(tuned[:, :, 1, b]) - margin(tuned[:, :, 1, a])
                tuned_strength = np.abs(paired(step, groups, contrast)).mean(0)
            else:
                tuned_strength = (None,) * len(ARMS)
            for arm, name in enumerate(ARMS):
                rows.append((label, name, block, float(raw_strength[arm, i]), tuned_strength[arm]))
    return rows


def head_tables(output, groups, data, blocks, archive):
    writes, mass = data["source_writes"], data["source_mass"]
    totals = data["heads"]
    head_rows = component_rows(margin(totals), groups, (
        ((a, b, q, h), (arm, block, query, h))
        for a, arm in enumerate(ARMS) for b, block in enumerate(blocks)
        for q, query in enumerate(QUERIES) for h in range(totals.shape[-2])))
    headers = ("gold_margin", "agreement_minus_neutral", "conflict_minus_neutral",
               "signed_observation_flip", "signed_mapping_flip", "abs_observation_flip", "abs_mapping_flip")
    prefix = "archived-" if archive else ""
    csv_file(output / f"{prefix}heads.csv", ("condition", "block", "query", "head", *headers), head_rows)
    orient = orientation(groups, writes.ndim - 1)
    source_margin = (orient * margin(writes)).mean(0)
    source_mass = mass.mean(0)
    candidates = np.take_along_axis(writes, np.asarray([[group["gold_index"], 1 - group["gold_index"]]
                  for group in groups]).reshape((-1, 1, 1, 1, 1, 1, 2)), -1).mean(0)
    ov = ((orient * margin(data["ov"])).mean(0) if "ov" in data else None)
    csv_file(output / f"{prefix}sources.csv",
             ("condition", "block", "query", "head", "role", "attention", "gold_write", "other_write",
              "gold_margin", "unweighted_ov_margin_sum"),
             ((arm, block, query, h, role, source_mass[a, b, q, h, r], *candidates[a, b, q, h, r],
               source_margin[a, b, q, h, r], ov[a, b, q, h, r] if ov is not None else None)
              for a, arm in enumerate(ARMS) for b, block in enumerate(blocks)
              for q, query in enumerate(QUERIES) for h in range(totals.shape[-2]) for r, role in enumerate(ROLES)))
    return source_mass, source_margin


def branch_table(path, groups, values, blocks, anchors):
    csv_file(path, ("condition", "block", "query", "branch", "gold_margin",
             "agreement_minus_neutral", "conflict_minus_neutral", "signed_observation_flip",
             "signed_mapping_flip", "abs_observation_flip", "abs_mapping_flip"),
             component_rows(margin(values), groups, (
                ((a, b, q, p), (arm, block, query, name))
                for a, arm in enumerate(ARMS) for b, block in enumerate(blocks) for q, query in enumerate(anchors)
                for p, name in enumerate(BRANCHES))))


def correlations(earlier, later, groups):
    """Correlate matched changes after removing pair and display-order means."""
    keys = np.array([f"{group['pair']}/{group['current_first']}" for group in groups])
    x, y = earlier.copy(), later.copy()
    for key in set(keys):
        mask = keys == key
        x[mask] -= x[mask].mean(axis=0)
        y[mask] -= y[mask].mean(axis=0)
    cross = np.einsum("nah,namr->ahmr", x, y)
    norm = np.sqrt((x * x).sum(0)[:, :, None, None] * (y * y).sum(0)[:, None])
    return np.divide(cross, norm, out=np.full_like(cross, np.nan), where=norm > 0)


def archive_associations(output, groups, data):
    values = margin(data["heads"][:, :, 0, -1])
    names = ("old_matched_answer", "current_matched_answer")
    target = np.take(data["source_mass"][:, :, 1, -1], [ROLES.index(name) for name in names], axis=-1)
    rows = []
    examples = {}
    for axis, contrast in enumerate(CONTRASTS):
        paired_groups = [group for group in groups if group["name"].rsplit("-", 1)[1][axis] == "0"]
        dx, dy = paired(values, groups, axis), paired(target, groups, axis)
        signed = correlations(dx, dy, paired_groups)
        unsigned = correlations(np.abs(dx), np.abs(dy), paired_groups)
        for a, arm in enumerate(ARMS):
            for h in range(signed.shape[1]):
                for j in range(signed.shape[2]):
                    for slot, role in enumerate(names):
                        x, y = signed[a, h, j, slot], unsigned[a, h, j, slot]
                        rows.append((contrast, arm, 15, h, 18, j, role, x, y, len(paired_groups)))
                        if (h, j, slot) in ((14, 21, 0), (18, 21, 0)):
                            examples[contrast, arm, h] = float(y)
    csv_file(output / "archived-cross-layer-association.csv", ("contrast", "condition", "sender_block",
             "sender_head", "receiver_block", "receiver_head", "receiver_source", "signed_r", "magnitude_r",
             "variant_pairs"), rows)
    return examples


def archive_routing_ov(output, groups, data, role_mask):
    alpha = data["weights"].astype(np.float64)
    valid = alpha > 1e-12
    count = valid.sum(axis=-1, keepdims=True)
    if (count == 0).any():
        raise ValueError("Missing nonzero attention in the archive")
    log_alpha = np.zeros_like(alpha)
    np.log(alpha, out=log_alpha, where=valid)
    qk = log_alpha - log_alpha.sum(axis=-1, keepdims=True) / count
    writes = margin(data["writes"]) * orientation(groups, alpha.ndim)
    values = np.divide(writes, alpha, out=np.zeros_like(alpha), where=valid)
    summary, rows = {}, []
    for left, right in ((1, 0), (2, 0), (2, 1)):
        both = valid[:, left] & valid[:, right]
        route = (alpha[:, left] - alpha[:, right]) * (values[:, left] + values[:, right]) / 2
        ov = (values[:, left] - values[:, right]) * (alpha[:, left] + alpha[:, right]) / 2
        delta = writes[:, left] - writes[:, right]
        if np.max(np.abs((route + ov - delta)[both])) > 1e-6:
            raise ValueError("Routing and value effects failed to reconstruct the archive")
        roles = role_mask[:, 0]
        totals = np.einsum("nbqht,ntr->bqhr", both, roles)
        qk_change = (qk[:, left] - qk[:, right]) * both
        qk_signed = np.divide(np.einsum("nbqht,ntr->bqhr", qk_change, roles), totals,
                              out=np.full_like(totals, np.nan), where=totals > 0)
        qk_abs = np.divide(np.einsum("nbqht,ntr->bqhr", np.abs(qk_change), roles), totals,
                           out=np.full_like(totals, np.nan), where=totals > 0)
        parts = [np.einsum("nbqht,ntr->bqhr", term * both, roles) / len(groups) for term in (route, ov, delta)]
        contrast = f"{ARMS[left]}_minus_{ARMS[right]}"
        for b, block in enumerate((15, 18)):
            for q, query in enumerate(QUERIES):
                for h in range(alpha.shape[-2]):
                    for r, role in enumerate(ROLES):
                        index = b, q, h, r
                        numbers = [part[index] for part in parts]
                        rows.append((contrast, block, query, h, role, int(totals[index]), qk_signed[index],
                                     qk_abs[index], *numbers))
                        if query == "answer" and role == "old_matched_answer":
                            summary[contrast, block, h] = numbers
    csv_file(output / "archived-routing-ov.csv", ("contrast", "block", "query", "head", "role", "eligible_tokens",
             "centered_qk_change", "abs_centered_qk_change", "routing_component", "ov_component", "total_change"), rows)
    return summary


def chain_tables(args, groups, lock):
    selection_path = args.output / "selection.json"
    selection = read(selection_path)
    groups = [group for group in groups if group["item_id"] in selection["held_out"]]
    data, identity = read_arrays(groups, args.chain, lock, ("edges", "via_mlp"))
    if identity["selection_sha256"] != digest(selection_path):
        raise ValueError("The chain results use a different discovery selection")
    senders, receivers = (list(map(tuple, selection[key])) for key in ("senders", "receivers"))
    edges = [(*s, *r) for s in senders for r in receivers if s[0] < r[0]]
    via = mediated_keys(senders, receivers, selection["middles"])
    strength = {}
    for key, labels, header in (
        ("edges", edges, ("sender_block", "sender", "receiver_block", "receiver_head")),
        ("via_mlp", via, ("sender_block", "sender", "mlp_block", "receiver_block", "receiver_head")),
    ):
        values = data[key]
        gold = (values * orientation(groups, values.ndim)).mean(0)
        flips = [paired(values, groups, contrast) for contrast in range(len(CONTRASTS))]
        unsigned = [np.abs(value).mean(0) for value in flips]
        csv_file(args.output / f"{key}.csv", (*header, "condition", "path", "role", "gold_margin_derivative",
                 *CONTRASTS), ((*edge, arm, path, role, gold[a, e, p, r],
                                *(value[a, e, p, r] for value in unsigned))
                               for e, edge in enumerate(labels) for a, arm in enumerate(ARMS)
                               for p, path in enumerate(PATHS) for r, role in enumerate(ROLES)))
        strength[key] = np.stack([np.abs(value.sum((-1, -2))) for value in flips])
    chain_rows = []
    edge_strength = strength["edges"]
    edge_means = edge_strength.mean((1, 2))
    for left, a in enumerate(edges):
        if tuple(a[:2]) not in receivers:
            continue
        for right, b in enumerate(edges):
            if a[2:] == b[:2]:
                joint = np.minimum(edge_strength[..., left], edge_strength[..., right]).mean((1, 2))
                chain_rows.extend((*a, *b[2:], name, float(edge_means[i, left]), float(edge_means[i, right]), float(joint[i]))
                                  for i, name in enumerate(CONTRASTS))
    chain_rows.sort(key=lambda row: -row[-1])
    csv_file(args.output / "head-chains.csv", ("start_block", "start_head", "middle_block", "middle_head",
             "end_block", "end_head", "contrast", "first_edge", "second_edge", "joint_minimum"), chain_rows)
    return chain_rows, strength["via_mlp"].mean((1, 2)), via


def report(args, groups, lock):
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.archive
    raw, identity = read_arrays(groups, source / "token-lens-v1" / "raw", lock, ("logits",))
    tuned_path = args.tuned or source / "internal-followup-v1" / "step3"
    tuned, tuned_identity = read_arrays(groups, tuned_path, lock, ("logits",))
    if not same_checkpoint_runtime(tuned_identity["runtime"], identity["runtime"]):
        raise ValueError("The two lenses use different runtime locks")
    tuned_states = tuned_identity["states"]
    fidelity = {row["state"]: row for row in read(tuned_path / "fidelity.json")["states"]}
    raw_window = raw["logits"][:, :, min(BLOCKS) - 1:max(BLOCKS) + 1]
    lens = lens_rows(groups, raw_window, tuned["logits"], tuned_states)
    csv_file(args.output / "lens-block-steps.csv", ("contrast", "condition", "block", "raw", "tuned"), lens)
    csv_file(args.output / "lens-fidelity.csv", ("state", "raw_kl", "tuned_kl", "eligible"),
             ((state, fidelity[state]["raw_kl"], fidelity[state]["tuned_kl"], fidelity[state]["eligible"])
              for state in BLOCKS if state in fidelity))
    prior = source / "attention-sources-v1"
    data, attn_identity = read_arrays(groups, prior / "raw", lock, ("writes", "weights"),
                                    {"writes": -2, "weights": -1})
    if attn_identity["runtime"] != identity["runtime"]:
        raise ValueError("The source projections use a different checkpoint")
    roles = read(prior / "layout.json")
    role_mask = np.zeros((*data["writes"].shape[:2], data["writes"].shape[-2], len(ROLES)), dtype=np.float32)
    for i, group in enumerate(groups):
        indices = roles["groups"][group["name"]]
        role_mask[i, :, :len(indices)] = np.eye(len(ROLES), dtype=np.float32)[indices]
    archived = {"heads": data["writes"].sum(axis=-2),
                "source_writes": np.einsum("nabqhtc,natr->nabqhrc", data["writes"], role_mask),
                "source_mass": np.einsum("nabqht,natr->nabqhr", data["weights"], role_mask)}
    old_blocks = (15, 18)
    mass, writes = head_tables(args.output, groups, archived, old_blocks, archive=True)
    associations = archive_associations(args.output, groups, archived)
    decomposition = archive_routing_ov(args.output, groups, data, role_mask)
    branch, branch_identity = read_arrays(groups, source / "internal-followup-v1" / "step1", lock, ("components",))
    if branch_identity["runtime"] != identity["runtime"]:
        raise ValueError("The branch decomposition uses a different checkpoint")
    blocks = [block for block in branch_identity["blocks"] if block in BLOCKS]
    values = branch["components"][:, :, :len(blocks)].swapaxes(3, 4)
    branch_table(args.output / "archived-branches.csv", groups, values, blocks,
                 ("old_slot", "current_rule", "observation", "answer"))
    old = ROLES.index("old_matched_answer")
    current = ROLES.index("current_matched_answer")
    lines = [
        "# I2 tracing across blocks 9–20", "",
        "Final Pythia 6.9B. The comparison uses 256 matched triplets from 32 originals. "
        "Blocks are one-based and heads are zero-based. Neutral rows use the aligned filler position in the old slot.", "",
        "## Lens landmarks", "",
        "Each entry is the mean absolute change in the paired half-difference from the input to the output of the block. "
        "Cells show neutral, agreement and conflict in that order, in logits. A dash marks a missing adjacent tuned state.", "",
        "| Block | Raw observation | Tuned observation | Raw mapping | Tuned mapping |",
        "| ---: | --- | --- | --- | --- |",
    ]
    for block in BLOCKS:
        cells = []
        for contrast in CONTRASTS:
            entries = [row for row in lens if row[0] == contrast and row[2] == block]
            cells.extend("–" if entries[0][i] is None else " / ".join(f"{row[i]:.3f}" for row in entries)
                         for i in (3, 4))
        lines.append(f"| {block} | {' | '.join(cells)} |")
    lines.extend(["", "## Measured head roles from the archive", "",
                  "The table shows the weights and signed contributions from the matching answer token in each physical rule slot.",
                  "", "| Head | Condition | Old weight | Old write | Current weight | Current write |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"])
    for block, head in ((15, 14), (15, 18), (18, 21)):
        for a, arm in enumerate(ARMS):
            b = old_blocks.index(block)
            lines.append(f"| B{block}H{head} | {arm} | {mass[a,b,1,head,old]:.2%} | {writes[a,b,1,head,old]:+.3f} | "
                         f"{mass[a,b,1,head,current]:.2%} | {writes[a,b,1,head,current]:+.3f} |")
    lines.extend(["", "For the old matching answer token, the agreement-to-conflict change can be decomposed exactly "
                  "into a change in attention weight and a change in the projected value. "
                  "The projected value includes the observed normalization scale.", "",
                  "| Head | Routing component | OV component | Total |", "| --- | ---: | ---: | ---: |"])
    for block, head in ((15, 14), (15, 18), (18, 21)):
        values = " | ".join(f"{value:+.3f}" for value in decomposition["conflict_minus_agreement", block, head])
        lines.append(f"| B{block}H{head} | {values} |")
    lines.extend(["", "Centered log attention reconstructs relative QK scores for the eligible tokens. "
                  "The archive omits the query and key vectors needed to split those scores into separate query and key changes.",
                  "", "[Relative QK and routing/OV decomposition](archived-routing-ov.csv)"])
    lines.extend(["", "## Evidence coverage", "",
                  f"The archived head tables cover {len(old_blocks) * archived['heads'].shape[-2]} "
                  f"of {len(BLOCKS) * archived['heads'].shape[-2]} head/block combinations. "
                  f"The archived native branch decomposition covers {', '.join(map(str, blocks))}. "
                  f"The tuned lens files used here cover {sum(state in tuned_states for state in BLOCKS)} "
                  "of the 12 output states. Both candidate logits remain available in the verified source archives."])
    lines.extend(["", "## Cross-layer association in the archive", "",
                  "These correlations relate the magnitude of each B15 head’s matched change in its answer write "
                  "to the magnitude of B18H21’s change in attention to the old matching answer. "
                  "Candidate pair and display-order means were removed separately for each condition. "
                  "Each estimate uses 128 matched variant pairs. Neutral measures the aligned filler position.", "",
                  "| B15 head | Flip | Neutral | Agreement | Conflict |", "| --- | --- | ---: | ---: | ---: |"])
    for head in (14, 18):
        for contrast in CONTRASTS:
            values = " | ".join(f"{associations[contrast, a, head]:+.3f}" for a in ARMS)
            lines.append(f"| H{head} | {contrast.replace('_', ' ')} | {values} |")
    lines.extend(["", "The correlations compare writes at the answer query with routing measured there at a later block. "
                  "Shared prompt inputs and intervening operations can produce the same association.",
                  "", "[All B15–B18 associations](archived-cross-layer-association.csv)"])
    if args.scan:
        scan, scan_identity = read_arrays(groups, args.scan, lock,
                                         ("heads", "source_mass", "source_writes", "ov", "branches", "qk"))
        if not same_checkpoint_runtime(scan_identity["runtime"], identity["runtime"]):
            raise ValueError("The new scan used a different runtime")
        head_tables(args.output, groups, scan, BLOCKS, archive=False)
        branch_table(args.output / "branches.csv", groups, scan["branches"], BLOCKS, QUERIES)
        qk = scan["qk"].mean(0)
        qk_magnitude = np.abs(scan["qk"]).mean(0)
        csv_file(args.output / "qk.csv", ("contrast", "block", "path", "query", "head", "role",
                                        "mean_score_change", "mean_absolute_score_change"),
                 ((contrast, block, path, query, h, role, qk[c, b, p, q, h, r], qk_magnitude[c, b, p, q, h, r])
                  for c, contrast in enumerate(("agreement_minus_neutral", "conflict_minus_neutral", "conflict_minus_agreement"))
                  for b, block in enumerate(BLOCKS) for p, path in enumerate(PATHS[:2])
                  for q, query in enumerate(QUERIES) for h in range(qk.shape[-2]) for r, role in enumerate(ROLES)))
        lines.extend(["", "The new scan covers every head and native branch at both query positions. "
                      "The QK table splits paired relative score changes into query and key terms. "
                      "The source table preserves both weighted candidate writes and pre-attention OV sums.",
                      "", "[All heads](heads.csv) · [Source roles and OV](sources.csv) · [QK](qk.csv) · [Branches](branches.csv)"])
    if args.chain:
        chains, mlp, labels = chain_tables(args, groups, lock)
        lines.extend(["", "## Held-out direct paths", "",
                      "| First head | Middle head | Last head | Contrast | Edge 1 | Edge 2 | Mean joint magnitude |",
                      "| --- | --- | --- | --- | ---: | ---: | ---: |"])
        for a, h, b, j, c, k, contrast, first, second, joint in chains[:8]:
            lines.append(f"| B{a}H{h} | B{b}H{j} | B{c}H{k} | {contrast} | {first:.4f} | {second:.4f} | {joint:.4f} |")
        lines.extend(["", f"The largest mean paired magnitude among {len(labels)} measured head–MLP–head paths "
                      f"was {mlp.max():.4f} logit per unit scaling of the donor write. "
                      "These are local direct-path derivatives on held-out originals.",
                      "", "[Direct edges](edges.csv) · [Head chains](head-chains.csv) · [MLP paths](via_mlp.csv)"])
    else:
        lines.extend(["", "Direct paths between heads remain unmeasured. The archived outputs summarize each "
                      "head separately and omit the residual vectors and Q/K/V needed to link them."])
    lines.extend(["", "[Lens changes](lens-block-steps.csv) · [Tuned fidelity](lens-fidelity.csv) · "
                  "[Archived heads](archived-heads.csv) · [Archived sources](archived-sources.csv) · "
                  "[Archived branches](archived-branches.csv)"])
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "report"))
    for name in ("manifest", "output", "archive", "scan", "chain", "tuned"):
        parser.add_argument(f"--{name}", type=Path, required=name in ("manifest", "output"))
    args = parser.parse_args()
    if args.action == "select" and not args.scan or args.action == "report" and not args.archive:
        parser.error("Selection requires --scan. Reporting requires --archive.")
    groups = read(args.manifest)["groups"]
    (select if args.action == "select" else report)(args, groups, digest(args.manifest))


if __name__ == "__main__":
    main()
