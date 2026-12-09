"""Verify and summarize the matched I2 token lens, including an offline viewer."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..conflict_map.design import digest, read, write
from .token_lens import ANCHORS, ARMS, LOCK


COLORS = ("#315d88", "#27806f", "#ac453e")
SELECTED_STATES = (0, 8, 16, 24, 32)


def examples(group, arrays, tokenizer):
    def decoded(ids):
        return tokenizer.decode([int(ids)], skip_special_tokens=False)

    def compact(values, decimals):
        return values.astype(np.float64).round(decimals).tolist()

    rows = {}
    for index, arm in enumerate(ARMS):
        row = group["rows"][arm]
        gold = group["gold_index"]
        ids = arrays["example_top_ids"][index]
        words = np.vectorize(decoded, otypes=[str])(ids)
        margins = arrays["logits"][index, :, :, gold] - arrays["logits"][index, :, :, 1 - gold]
        rows[arm] = {"prompt": row["prompt"], "tokens": row["text_tokens"], "tokenIds": row["tokens"],
                     "anchors": row["anchors"], "margin": compact(margins, 3),
                     "candidateProbability": compact(arrays["example_candidate_probability"][index], 6),
                     "topIds": ids.tolist(), "topWords": words.tolist(),
                     "topProbability": compact(arrays["example_top_probability"][index], 6)}
    return {"name": group["name"], "order": "Current first" if group["current_first"] else "Old slot first",
            "gold": group["gold_index"], "candidates": group["candidates"], "rows": rows}


def load(manifest_path, raw_dir, tokenizer):
    manifest = read(manifest_path)
    manifest_hash = digest(manifest_path)
    if manifest["protocol_sha256"] != digest(LOCK):
        raise ValueError("The lens protocol differs from the lock")
    records, selected, hashes, verified = [], [], {}, None
    for group in manifest["groups"]:
        raw, meta = (raw_dir / f"{group['name']}.{extension}" for extension in ("npz", "json"))
        info = read(meta)
        if info["identity"]["manifest_sha256"] != manifest_hash or digest(raw) != info["sha256"]:
            raise ValueError(f"Unverified score file for {group['name']}")
        if verified is not None and info["identity"] != verified:
            raise ValueError("The collector or runtime changed")
        verified = info["identity"]
        hashes[raw.name], hashes[meta.name] = info["sha256"], digest(meta)
        with np.load(raw) as arrays:
            a = arrays["logits"]
            gold = group["gold_index"]
            token_count = len(group["rows"]["neutral"]["tokens"])
            if a.shape != (3, 33, token_count, 2) or not np.isfinite(a).all():
                raise ValueError(f"Malformed trajectory for {group['name']}")
            positions = [group["rows"]["neutral"]["anchors"][role] for role in ANCHORS]
            if any([row["anchors"][role] for role in ANCHORS] != positions for row in group["rows"].values()):
                raise ValueError("The anchor positions differ within a triplet")
            anchored = a[:, :, positions, :].transpose(0, 2, 1, 3)
            distances = arrays["cosine_distance"][:, :, positions].transpose(0, 2, 1)
            records.append({"item": group["item_id"], "pair": group["pair"], "order": int(group["current_first"]),
                            "margin": anchored[..., gold] - anchored[..., 1 - gold],
                            "correct": anchored.argmax(axis=-1) == gold,
                            "kl": arrays["query_kl"], "mass": arrays["query_probability"].sum(axis=-1),
                            "cosine": distances, "checks": info})
            if group["example"]:
                selected.append(examples(group, arrays, tokenizer))
    if len(records) != 256 or len({row["item"] for row in records}) != 32 or len(selected) != 8:
        raise ValueError("The run does not cover the locked triplets and examples")
    return records, selected, hashes, verified


def cluster_interval(matrix, items, pairs):
    rng = np.random.default_rng(20)
    estimates, resampled = [], []
    for pair in sorted(set(pairs)):
        clusters = np.stack([matrix[items == item].mean(axis=0) for item in sorted(set(items[pairs == pair]))])
        estimates.append(clusters.mean(axis=0))
        take = rng.integers(len(clusters), size=(10000, len(clusters)))
        resampled.append(clusters[take].mean(axis=1))
    return np.stack((np.mean(estimates, axis=0), *np.quantile(np.mean(resampled, axis=0), [.025, .975], axis=0)))


def summaries(records):
    result = {}
    for label, order in (("pooled", None), ("old_first", 0), ("current_first", 1)):
        pool = [row for row in records if order is None or row["order"] == order]
        items, pairs = (np.array([row[key] for row in pool]) for key in ("item", "pair"))
        margin, correct, kl, mass, cosine = (np.stack([row[key] for row in pool]) for key in ("margin", "correct", "kl", "mass", "cosine"))
        gap = cluster_interval(margin[:, 2] - margin[:, 0], items, pairs)
        agreement_gap = cluster_interval(margin[:, 1] - margin[:, 0], items, pairs)
        conflict_wrong = ~correct[:, 2, 3, 32]
        wrong_margins = margin[conflict_wrong, 2, 3]
        result[label] = {"triplets": len(pool), "margin": margin.mean(axis=0).tolist(), "accuracy": correct.mean(axis=0).tolist(),
                         "kl": kl.mean(axis=0).tolist(), "mass": mass.mean(axis=0).tolist(),
                         "cosine_by_anchor": cosine.mean(axis=0).tolist(),
                         "conflict_minus_neutral": gap.tolist(), "agreement_minus_neutral": agreement_gap.tolist(),
                         "conflict_wrong_count": int(conflict_wrong.sum()),
                         "wrong_but_earlier_positive": int((wrong_margins[:, 24:32] > .1).any(axis=1).sum()),
                         "wrong_positive_by_state": (wrong_margins > .1).sum(axis=0).tolist()}
    return result


def write_csv(result, output):
    with (output / "layer_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("order", "condition", "anchor", "state", "mean_gold_margin", "candidate_accuracy",
                         "mean_margin_change_from_previous_state", "query_candidate_mass", "query_kl_to_final"))
        for order, data in result.items():
            for index, arm in enumerate(ARMS):
                for anchor_index, anchor in enumerate(ANCHORS):
                    margins = data["margin"][index][anchor_index]
                    for state, margin in enumerate(margins):
                        writer.writerow((order, arm, anchor, state, margin, data["accuracy"][index][anchor_index][state],
                                         margin - margins[state - 1] if state else "",
                                         data["mass"][index][state] if anchor == "answer" else "",
                                         data["kl"][index][state] if anchor == "answer" else ""))
    with (output / "paired_contrasts.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("order", "contrast", "anchor", "state", "estimate", "pointwise_low", "pointwise_high"))
        for order, data in result.items():
            for contrast in ("conflict_minus_neutral", "agreement_minus_neutral"):
                for i, anchor in enumerate(ANCHORS):
                    writer.writerows((order, contrast, anchor, layer, *values) for layer, values in
                                     enumerate(zip(*(estimate[i] for estimate in data[contrast]), strict=True)))


def plot(result, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ("Old slot end", "Current rule end", "Observation end", "Final query token")
    orders = ("old_first", "current_first")
    states = np.arange(33)
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 5.7), sharex=True, sharey=True, layout="constrained")
    for row, order in enumerate(orders):
        for column, anchor in enumerate(labels):
            axis = axes[row, column]
            curves = result[order]["margin"]
            for index, arm in enumerate(ARMS):
                axis.plot(states, curves[index][column], color=COLORS[index], label=arm.capitalize(), linewidth=1.65)
            axis.axhline(0, color="#74818b", linewidth=.65)
            axis.grid(alpha=.18)
            if row == 0:
                axis.set_title(anchor)
        axes[row, 0].set_ylabel("Old slot first" if row == 0 else "Current rule first")
    handles, legend = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside upper center", ncols=3, frameon=False)
    fig.supxlabel("Residual state (0 = embedding)")
    fig.supylabel("Gold − alternative logit")
    fig.savefig(output / "position-anchors.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4), layout="constrained")
    pooled = result["pooled"]
    for index, arm in enumerate(ARMS):
        axes[0].plot(states, pooled["margin"][index][3], color=COLORS[index], label=arm.capitalize(), linewidth=1.8)
        axes[2].plot(states, pooled["kl"][index], color=COLORS[index], linewidth=1.8)
    for index, order in enumerate(orders):
        values = np.array(result[order]["conflict_minus_neutral"])[:, 3]
        color = (COLORS[0], COLORS[2])[index]
        axes[1].plot(states, values[0], color=color, label=order.replace("_", " ").capitalize(), linewidth=1.8)
        axes[1].fill_between(states, values[1], values[2], color=color, alpha=.14)
    for axis, title, label in zip(axes, ("Answer margin", "Paired conflict change", "Decoder fidelity"),
                                  ("Gold − alternative logit", "Conflict − neutral margin", "KL(final ∥ readout), nats"), strict=True):
        axis.set(title=title, xlabel="Residual state", ylabel=label)
        axis.grid(alpha=.18)
    for axis in axes[:2]:
        axis.axhline(0, color="#74818b", linewidth=.65)
        axis.legend(frameon=False, loc="best")
    fig.savefig(output / "layer-trajectories.png", dpi=175)
    plt.close(fig)


def markdown(result, checks):
    pooled = result["pooled"]
    lines = ["# I2 token-level logit lens", "",
             "Pythia 6.9B step 143,000. 768 prompts in 256 matched triplets across 32 held-out originals. "
             "The previously scored I2 originals make this a descriptive follow-up.", "",
             "## Final query token", "",
             "| State | Neutral margin | Agreement margin | Conflict margin | Paired conflict − neutral (pointwise 95% CI) | Conflict KL to final |",
             "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for state in SELECTED_STATES:
        margins = [row[3][state] for row in pooled["margin"]]
        mean, low, high = [row[3][state] for row in pooled["conflict_minus_neutral"]]
        lines.append(f"| {state} | {margins[0]:+.3f} | {margins[1]:+.3f} | {margins[2]:+.3f} | "
                     f"{mean:+.3f} ({low:+.3f} to {high:+.3f}) | {pooled['kl'][2][state]:.3f} |")
    lines.extend(["", "| Condition | Final candidate accuracy | Mean probability on both candidates |",
                  "| --- | ---: | ---: |"])
    for index, arm in enumerate(ARMS):
        lines.append(f"| {arm.capitalize()} | {pooled['accuracy'][index][3][32]:.2%} | {pooled['mass'][index][32]:.2%} |")
    lines.extend(["", "## Positions and display order", "",
                  "| Display order | Conflict − neutral at the observation end, state 32 | Conflict − neutral at the answer, state 32 |",
                  "| --- | ---: | ---: |"])
    for key, label in (("old_first", "Old slot first"), ("current_first", "Current rule first")):
        entry = result[key]
        anchors = entry["conflict_minus_neutral"][0]
        lines.append(f"| {label} | {anchors[2][32]:+.3f} | {anchors[3][32]:+.3f} |")
    lines.extend(["", f"Of the {pooled['conflict_wrong_count']} incorrect conflict responses, "
                  f"{pooled['wrong_but_earlier_positive']} had a correct-oriented margin above 0.1 in at least one of states 24–31. "
                  "Other errors showed no such preference in that window. Full-vocabulary readout fidelity is lower in the middle of the model, "
                  "and a positive intermediate margin does not establish that the model used the current rule.", ""])
    lines.extend(["", f"Final-state model parity was within {checks['model_parity']:.5f} logit and the saved I2 answer-token readout "
                  f"matched within {checks['i2_parity']:.5f} logit across all states. The shared current-first prefix was identical in all "
                  f"{checks['current_first_groups']} current-first triplets. Scores before the observation are projections along the eventual answer direction.", "",
                  "[Layer and token explorer](token-explorer.html) · [Answer trajectories](layer-trajectories.png) · "
                  "[Anchored trajectories](position-anchors.png) · [Layer metrics](layer_metrics.csv) · [Paired intervals](paired_contrasts.csv)", ""])
    return "\n".join(lines)


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "raw", "tokenizer", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if read(args.manifest)["tokenizer_sha256"] != digest(args.tokenizer):
        raise ValueError("The viewer tokenizer differs from the collector tokenizer")
    records, selected, hashes, runtime = load(args.manifest, args.raw, Tokenizer.from_file(str(args.tokenizer)))
    result = summaries(records)
    checks = {key: max(row["checks"][key] for row in records) for key in ("model_parity", "i2_parity")}
    checks["current_first_groups"] = sum(row["checks"]["current_first_prefix_delta"] == 0 for row in records)
    if checks["current_first_groups"] != 128:
        raise ValueError("The expected causal-prefix controls are missing")
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "report.json", {"manifest_sha256": digest(args.manifest), "runtime": runtime,
                                       "checks": checks, "orders": result, "raw_sha256": hashes})
    write_csv(result, args.output)
    plot(result, args.output)
    data = json.dumps(selected, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_name("token_lens_view.html").read_text(encoding="utf-8")
    (args.output / "token-explorer.html").write_text(template.replace("__STUDY_DATA__", data), encoding="utf-8", newline="\n")
    (args.output / "report.md").write_text(markdown(result, checks), encoding="utf-8", newline="\n")
    print(f"Verified {len(records)} matched triplets and saved the layer report, figures, and token explorer")


if __name__ == "__main__":
    main()
