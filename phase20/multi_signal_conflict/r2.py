"""Analyze locked I2 representations across development and held-out originals."""

import argparse
import csv
from pathlib import Path

import numpy as np

from ..conflict_map.design import digest, read, write
from ..interference_tracing.i2_discovery import evaluate, labels, read_discovery
from ..interference_tracing.i2_prefill import ROLES


def direction(features, gold, train):
    positive = features[train & (gold == 1)].mean(axis=0)
    negative = features[train & (gold == 0)].mean(axis=0)
    return (features - (positive + negative) / 2) @ (positive - negative) > 0


def interval(values, selection, originals, pairs):
    rng = np.random.default_rng(20)
    draws = []
    means = []
    for pair in sorted(set(pairs[selection])):
        chosen = selection & (pairs == pair)
        cluster = np.asarray([values[chosen & (originals == name)].mean() for name in sorted(set(originals[chosen]))])
        means.append(cluster.mean())
        indices = rng.integers(len(cluster), size=(10000, len(cluster)))
        draws.append(cluster[indices].mean(axis=1))
    return {"estimate": float(np.mean(means)), "ci95": np.quantile(np.mean(draws, axis=0), [.025, .975]).tolist()}


def analyze(rows, arrays, states, tokenizer):
    gold = np.array([labels(row, "gold") for row in rows])
    originals = np.array([row["item_id"] for row in rows])
    pairs = np.array([row["pair"] for row in rows])
    neutral = np.array([row["arm"] == "matched_neutral" for row in rows])
    conflict = np.array([row["arm"] == "rules" and row["gold"] != row["old_rule_answer"] for row in rows])
    splits = np.array([row["split"] for row in rows])
    train = (splits == "train") & neutral
    candidate_correct = arrays["logits"].argmax(axis=2) == gold[:, None]
    outputs = {}
    pointers = {split: {"neutral": (splits == split) & neutral, "conflict": (splits == split) & conflict}
                for split in ("tune", "held_out")}
    lexical = np.asarray([np.bincount(np.asarray(tokenizer.encode(row["prompt"], add_special_tokens=False).ids) % 1024, minlength=1024)
                          for row in rows], dtype=np.float32)
    positions = np.asarray([[row["observation"], row["old_order"], row["current_order"], row["current_first"], row["token_count"]]
                            for row in rows], dtype=np.float32)
    predictions = {"lexical": direction(lexical, gold, train), "position": direction(positions, gold, train)}
    for axis, state in enumerate(states):
        roles = arrays["role_means"][:, axis]
        last = roles[:, ROLES.index("last_prompt_token")].astype(np.float32)
        current = roles[:, ROLES.index("current_rule")].astype(np.float32)
        old = roles[:, ROLES.index("old_slot")].astype(np.float32)
        for label, features in (("last", last), ("current", current), ("current_minus_old", current - old)):
            predictions[f"{label}_{state}"] = direction(features, gold, train)
        if state == 32:
            for split, conditions in pointers.items():
                mask = conditions["conflict"]
                outputs[split] = {"permutation": evaluate(last, gold, train, np.flatnonzero(mask), originals,
                                                          np.random.default_rng(20))}
    for split, conditions in pointers.items():
        outputs[split]["conditions"] = {}
        for name, mask in conditions.items():
            outputs[split]["conditions"][name] = {"rows": int(mask.sum()),
                "model_candidate_accuracy": candidate_correct[mask].mean(axis=0).tolist(),
                "probe_accuracy": {label: interval(guess == gold, mask, originals, pairs) for label, guess in predictions.items()}}
        wrong = conditions["conflict"] & ~candidate_correct[:, -1]
        outputs[split]["incorrect_output_probe_accuracy"] = float((predictions["last_32"][wrong] == gold[wrong]).mean()) if wrong.any() else None
    primary = predictions["last_32"] == gold
    held = pointers["held_out"]["conflict"]
    comparisons = {label: interval(primary.astype(float) - (predictions[label] == gold), held, originals, pairs)
                   for label in ("lexical", "position", "last_0")}
    values = outputs["held_out"]["conditions"]
    threshold = max(.5, outputs["held_out"]["permutation"]["random_label_95th_percentile"])
    passed = (values["neutral"]["probe_accuracy"]["last_32"]["estimate"] >= .80
              and values["conflict"]["probe_accuracy"]["last_32"]["ci95"][0] > threshold
              and all(value["ci95"][0] > 0 for value in comparisons.values()))
    return {"G-M2_primary_passed": passed, "held_out_differences": comparisons, "splits": outputs}


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = read(args.manifest)
    if digest(args.tokenizer) != manifest["tokenizer_sha256"]:
        raise ValueError("I2 tokenizer hash mismatch")
    rows, arrays, runtime, hashes, parity = read_discovery(args.manifest, args.run_dir, ("train", "tune", "held_out"))
    if runtime["role_states"] != [0, 8, 16, 24, 32]:
        raise ValueError("R2 requires the five prespecified probe states")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    report = analyze(rows, arrays, runtime["role_states"], tokenizer)
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "probe_report.json", {**report, "runtime": runtime, "source_sha256": hashes, "max_lens_parity_delta": parity})
    with (args.output / "layer_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("split", "arm", "state", "rows", "candidate_accuracy"))
        for split, metrics in report["splits"].items():
            for arm, condition in metrics["conditions"].items():
                writer.writerows((split, arm, index, condition["rows"], score)
                                 for index, score in enumerate(condition["model_candidate_accuracy"]))
    held = report["splits"]["held_out"]["conditions"]
    (args.output / "report.md").write_text("# R2 held-out representation\n\n"
        f"State-32 probe accuracy was {held['neutral']['probe_accuracy']['last_32']['estimate']:.2%} on the neutral positive control and "
        f"{held['conflict']['probe_accuracy']['last_32']['estimate']:.2%} under conflict. "
        f"The registered G-M2 check {'passed' if report['G-M2_primary_passed'] else 'fell short'}.\n\n"
        "[Probe audit](probe_report.json) · [State metrics](layer_metrics.csv)\n", encoding="utf-8", newline="\n")
    print((args.output / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
