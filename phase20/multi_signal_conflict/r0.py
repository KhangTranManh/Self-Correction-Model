"""Audit I2 discovery readouts and a single-rule positive control on CPU."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from ..conflict_map.design import MODEL, PAIRS, digest, read, write
from ..interference_tracing.i2_discovery import evaluate, labels, read_discovery
from ..interference_tracing.i2_prefill import ROLES


def distributions(rows, arrays, target):
    gold = np.array([labels(row, "gold") for row in rows])
    candidate = arrays["logits"]
    margins = np.take_along_axis(candidate, gold[:, None, None], axis=2).squeeze(2)
    margins -= np.take_along_axis(candidate, (1 - gold)[:, None, None], axis=2).squeeze(2)
    mass = arrays["probabilities"].sum(axis=2)
    conditional = 1 / (1 + np.exp(-np.clip(margins, -60, 60)))
    eps = 1e-12
    binary_entropy = -(conditional * np.log(np.maximum(conditional, eps))
                       + (1 - conditional) * np.log(np.maximum(1 - conditional, eps)))
    correct = candidate[:, -1].argmax(axis=1) == gold
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        condition = "neutral" if row["arm"] == "matched_neutral" else (
            "agreement" if row["gold"] == row["old_rule_answer"] else "conflict")
        for item in (row["item_id"], "all"):
            for outcome in ("all", "final_correct" if correct[index] else "final_incorrect"):
                grouped[row["split"], item, condition, outcome].append(index)
    output = []
    for (split, item, condition, outcome), indices in sorted(grouped.items()):
        values = margins[indices]
        quantiles = np.quantile(values, [.1, .25, .5, .75, .9], axis=0)
        for state in range(33):
            column = values[:, state]
            output.append({"split": split, "item_id": item, "condition": condition, "outcome": outcome, "state": state,
                           "rows": len(indices), "mean_margin": float(column.mean()),
                           **{f"q{percent}": float(value) for percent, value in zip((10, 25, 50, 75, 90), quantiles[:, state], strict=True)},
                           "positive": float((column > .1).mean()), "negative": float((column < -.1).mean()),
                           "near_zero": float((np.abs(column) <= .1).mean()), "mean_candidate_mass": float(mass[indices, state].mean()),
                           "mean_binary_entropy": float(binary_entropy[indices, state].mean())})
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=output[0].keys())
        writer.writeheader()
        writer.writerows(output)
    return next(row for row in output if (row["split"], row["item_id"], row["condition"], row["outcome"], row["state"])
                == ("tune", "all", "conflict", "all", 32))


def positive_control(rows, role_means, states, tokenizer):
    neutral = np.array([row["arm"] == "matched_neutral" for row in rows])
    train = neutral & np.array([row["split"] == "train" for row in rows])
    tune = neutral & np.array([row["split"] == "tune" for row in rows])
    originals = np.array([row["item_id"] for row in rows])
    pair_ids = np.array([row["pair"] for row in rows])
    gold = np.array([labels(row, "gold") for row in rows])
    lexical, position = [], []
    for row in rows:
        ids = np.asarray(tokenizer.encode(row["prompt"], add_special_tokens=False).ids)
        lexical.append(np.bincount(ids % 1024, minlength=1024))
        position.append([row["observation"], row["current_order"], row["current_first"], row["token_count"]])
    features = {"lexical": np.asarray(lexical, dtype=np.float32), "position": np.asarray(position, dtype=np.float32)}
    for state in states:
        features[f"last_state_{state}"] = role_means[:, states.index(state), ROLES.index("last_prompt_token")].astype(np.float32)
    results = {}
    for name, data in features.items():
        result = {"pooled": evaluate(data, gold, train, np.flatnonzero(tune), originals, np.random.default_rng(20))}
        for pair in sorted(set(pair_ids[tune])):
            match = pair_ids == pair
            indices = np.flatnonzero(tune & match)
            result["/".join(PAIRS[pair])] = {
                "within_pair": evaluate(data, gold, train & match, indices, originals, np.random.default_rng(20)),
                "cross_pair": evaluate(data, gold, train & ~match, indices, originals, np.random.default_rng(20))}
        results[name] = result
    return results


def main():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--i2-manifest", type=Path, required=True)
    parser.add_argument("--i2-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = Path(hf_hub_download(MODEL["repo"], "tokenizer.json", revision=MODEL["commit"], local_files_only=True))
    if digest(path) != read(args.i2_manifest)["tokenizer_sha256"]:
        raise ValueError("I2 tokenizer hash mismatch")
    rows, arrays, runtime, hashes, parity = read_discovery(args.i2_manifest, args.i2_run)
    metrics_path = args.output / "layer_metrics.csv"
    final = distributions(rows, arrays, metrics_path)
    probes = positive_control(rows, arrays["role_means"], runtime["role_states"], Tokenizer.from_file(str(path)))
    primary = probes["last_state_32"]["pooled"]
    passed = (primary["balanced_accuracy"] >= .80 and primary["balanced_accuracy"] > max(
        probes["lexical"]["pooled"]["balanced_accuracy"], probes["position"]["pooled"]["balanced_accuracy"],
        primary["random_label_95th_percentile"]))
    write(args.output / "probe_report.json", {"rows": len(rows), "positive_control": "single current rule with neutral filler",
          "pooled_state_32_passed": passed, "oracle_activations_available": False, "max_lens_parity_delta": parity,
          "tune_conflict_final_margin": final, "probes": probes, "source_sha256": hashes, "manifest_sha256": digest(args.i2_manifest)})
    (args.output / "report.md").write_text(
        "# MSC R0 — I2 diagnostic\n\n"
        f"Audited {len(rows):,} saved discovery rows and 33 states. On tune conflict, the final mean margin was "
        f"{final['mean_margin']:.3f}. Margins above +0.1 accounted for {final['positive']:.1%}, below −0.1 for "
        f"{final['negative']:.1%}, and within ±0.1 for {final['near_zero']:.1%}. The mixed signs are compatible with a near-zero group mean.\n\n"
        f"The final-state single-rule probe scored {primary['balanced_accuracy']:.2%} balanced accuracy on tune. "
        f"The pooled positive control {'passed' if passed else 'fell short of'} its 80% and baseline criteria. "
        "The saved arrays cover train/tune and omit oracle activations and individual clause spans. "
        "They support a diagnostic of the current probe. Formal G-M2 remains pending.\n\n"
        "[Per-item state distributions](layer_metrics.csv) · [Probe controls](probe_report.json)\n", encoding="utf-8", newline="\n")
    print((args.output / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
