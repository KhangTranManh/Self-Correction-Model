"""Measure native residual contributions to the I2 answer logits."""

import argparse
import csv
from pathlib import Path

import numpy as np

from ..conflict_map.design import digest, read, write
from ..conflict_map.run import LOGIT_TOLERANCE
from .internal_common import PROTOCOL, load_checkpoint, save_arrays, verified_result
from .token_lens import ANCHORS, ARMS, read_layer_states
from .token_lens_report import cluster_interval


BLOCKS = (15, 16, 17, 18, 32)
TERMS = ("attention", "mlp", "normalization", "rounding")


def measure(model, row, candidates, expected):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    positions = [row["anchors"][role] for role in ANCHORS]
    device = model.device
    ids = torch.tensor(candidates, device=device)
    updates, hooks = {}, []

    def capture(block, kind):
        def save(_module, _inputs, output):
            updates[block, kind] = output[0, positions]
        return save

    for number in BLOCKS:
        block = model.gpt_neox.layers[number - 1]
        hooks.extend((block.post_attention_dropout.register_forward_hook(capture(number, "attention")),
                      block.post_mlp_dropout.register_forward_hook(capture(number, "mlp"))))
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        try:
            states, final = read_layer_states(model, row["tokens"])
        finally:
            for handle in hooks:
                handle.remove()
        ln = model.gpt_neox.final_layer_norm
        query = model.embed_out(ln(states[:, -1])).float()
        query_delta = float(np.abs(query[:, ids].cpu().numpy() - expected).max())
        if query_delta > LOGIT_TOLERANCE or (query[-1] - final).abs().max().item() > LOGIT_TOLERANCE:
            raise ValueError("The instrumented model changed the query logits")
        weights = model.embed_out.weight[ids]
        vector = weights.float() * ln.weight.float()
        logits = torch.nn.functional.linear(ln(states[:, positions]), weights).float()
        if (logits[:, -1] - query[:, ids]).abs().max().item() > LOGIT_TOLERANCE:
            raise ValueError("The candidate-only projection changed the query logits")
        logits[:, -1] = query[:, ids]

        def projection(value):
            value = value.float()
            return (value - value.mean(dim=-1, keepdim=True)) @ vector.T

        parts, changes, max_error = [], [], 0.0
        for number in BLOCKS:
            before, after = states[number - 1, positions], states[number, positions]
            attention, mlp = updates[number, "attention"], updates[number, "mlp"]
            if not torch.equal((mlp + attention) + before, after):
                raise ValueError(f"Native parallel residual does not reconstruct at block {number}")
            sigma_before = (before.float().var(dim=-1, correction=0, keepdim=True) + ln.eps).sqrt()
            sigma_after = (after.float().var(dim=-1, correction=0, keepdim=True) + ln.eps).sqrt()
            raw_terms = (projection(attention) / sigma_after, projection(mlp) / sigma_after,
                         projection(before) * (sigma_after.reciprocal() - sigma_before.reciprocal()))
            observed = logits[number] - logits[number - 1]
            rounding = observed - sum(raw_terms)
            max_error = max(max_error, rounding.abs().max().item())
            parts.append(torch.stack((*raw_terms, rounding)))
            changes.append(observed)
        if max_error > 2 * LOGIT_TOLERANCE:
            raise ValueError(f"Logit reconstruction error exceeded tolerance: {max_error}")
        return {"components": torch.stack(parts).cpu().numpy(), "change": torch.stack(changes).cpu().numpy(),
                "query_logits": query[:, ids].cpu().numpy()}, query_delta, max_error


def collect(args):
    manifest = read(args.manifest)
    model, runtime = load_checkpoint(args.snapshot, args.runtime_lock, manifest["tokenizer_sha256"])
    identity = {"manifest_sha256": digest(args.manifest), "protocol_sha256": digest(PROTOCOL), "runtime": runtime,
                "collector_sha256": digest(Path(__file__)), "blocks": list(BLOCKS)}
    args.output.mkdir(parents=True, exist_ok=True)
    for group in manifest["groups"]:
        name = group["name"]
        result = args.output / f"{name}.npz"
        if verified_result(result, identity, name):
            continue
        source = args.reference / f"{name}.npz"
        meta = read(source.with_suffix(".json"))
        if (meta["sha256"] != digest(source) or meta["identity"]["manifest_sha256"] != identity["manifest_sha256"]
                or meta["identity"]["runtime"] != runtime):
            raise ValueError(f"The archived token-lens group differs at {name}")
        with np.load(source) as original:
            reference = original["logits"][:, :, -1, :]
        measured = [measure(model, group["rows"][arm], group["candidate_ids"], reference[index]) for index, arm in enumerate(ARMS)]
        arrays = {key: np.stack([row[0][key] for row in measured]) for key in measured[0][0]}
        save_arrays(result, arrays, identity, name, query_parity=max(row[1] for row in measured),
                    reconstruction_error=max(row[2] for row in measured))
        print(f"Saved {name} at {len(BLOCKS)} blocks", flush=True)


def report(args):
    manifest = read(args.manifest)
    manifest_hash = digest(args.manifest)
    pieces, shifts, margins, correct, items, pairs, orders, checks = [], [], [], [], [], [], [], []
    with (args.output / "per_prompt.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("triplet", "item", "condition", "current_first", "block", "anchor", "target",
                         *TERMS, "observed_change"))
        for group in manifest["groups"]:
            name = group["name"]
            path = args.output / f"{name}.npz"
            meta = read(path.with_suffix(".json"))
            if not verified_result(path, meta["identity"], name) or meta["identity"]["manifest_sha256"] != manifest_hash:
                raise ValueError(f"Unverified artifact at {name}")
            if checks and checks[0]["identity"] != meta["identity"]:
                raise ValueError("The branch runtime changed")
            checks.append(meta)
            gold = group["gold_index"]
            with np.load(path) as raw:
                part, change, logits = (raw[key] for key in ("components", "change", "query_logits"))
            for i, arm in enumerate(ARMS):
                for j, block in enumerate(BLOCKS):
                    for k, anchor in enumerate(ANCHORS):
                        for target, index in (("current_rule_answer", gold), ("alternative", 1 - gold)):
                            writer.writerow((name, group["item_id"], arm, group["current_first"], block, anchor, target,
                                             *part[i,j,:,k,index], change[i,j,k,index]))
            pieces.append(part[...,gold] - part[...,1-gold])
            shifts.append(change[...,gold] - change[...,1-gold])
            margins.append(logits[...,gold] - logits[...,1-gold])
            correct.append(logits[:, -1].argmax(axis=-1) == gold)
            items.append(group["item_id"])
            pairs.append(group["pair"])
            orders.append(group["current_first"])
    parts, change, final_ok, margins, items, pairs, orders = map(np.asarray, (pieces, shifts, correct, margins, items, pairs, orders))
    delta = np.concatenate((parts, change[:, :, :, None, :]), axis=3)
    all_rows = np.ones(len(delta), dtype=bool)
    still_positive = (margins[:, 2, 24:32] > .1).all(axis=1)
    wrong = ~final_ok[:, 2]
    cohorts = {"pooled": all_rows, "current_first": orders, "old_first": ~orders,
               "late_flip": wrong & still_positive, "late_flip_both_controls_correct": wrong & still_positive & final_ok[:, :2].all(axis=1)}
    summary = {}
    for cohort, pick in cohorts.items():
        summary[cohort] = {"triplets": int(pick.sum()), "originals": len(set(items[pick])),
                           "by_arm": delta[pick].mean(axis=0).tolist()}
        for name, i in (("agreement", 1), ("conflict", 2)):
            paired = delta[pick, i] - delta[pick, 0]
            value = (cluster_interval(paired, items[pick], pairs[pick]) if cohort in ("pooled","current_first","old_first")
                     else paired.mean(axis=0)[None])
            summary[cohort][f"{name}_minus_neutral"] = value.tolist()
    checks = {"query_parity": max(row["query_parity"] for row in checks),
              "max_rounding_residual": max(row["reconstruction_error"] for row in checks)}
    write(args.output / "report.json", {"manifest_sha256": manifest_hash, "blocks": BLOCKS, "anchors": ANCHORS,
                                       "terms": (*TERMS, "total"), "checks": checks, "cohorts": summary})
    lines = ["# Step 1 — Residual component readout", "",
             "Differences are conflict minus matched neutral for the gold-minus-other margin change at the answer token. "
             "All figures are observational decompositions of native block outputs.", "",
             "| Cohort | Block | Attention | MLP | Normalization | Total |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name in ("pooled", "late_flip", "late_flip_both_controls_correct"):
        for index, block in enumerate(BLOCKS):
            values = summary[name]["conflict_minus_neutral"][0][index]
            lines.append(f"| {name} ({summary[name]['triplets']}) | {block} | " +
                         " | ".join(f"{values[term][-1]:+.3f}" for term in (0,1,2,4)) + " |")
    lines.extend(["", "[Full paired intervals](report.json) · [Both candidate trajectories](per_prompt.csv)"])
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Reported {len(delta)} triplets", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    score = subs.add_parser("collect")
    analyze = subs.add_parser("report")
    for command in (score, analyze):
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    for name in ("snapshot", "runtime-lock", "reference"):
        score.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "collect":
        collect(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
