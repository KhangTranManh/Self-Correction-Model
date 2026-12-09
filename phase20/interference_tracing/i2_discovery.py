"""Summarize the pinned Pythia I2 prefill, using only train and tune originals."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..conflict_map.design import digest, read, write
from .i2_prefill import ROLES


TASKS = (("old_mapping", "old_slot"), ("old_mapping", "last_prompt_token"),
         ("current_mapping", "current_rule"), ("current_mapping", "last_prompt_token"),
         ("gold", "last_prompt_token"))


def read_discovery(manifest, root, splits=("train", "tune")):
    groups = defaultdict(list)
    manifest_hash = digest(manifest)
    for row in read(manifest)["trials"]:
        if row["split"] in splits:
            groups[(row["split"], row["item_id"])].append(row)
    rows, arrays, hashes, runtime, parity = [], defaultdict(list), {}, None, []
    for (split, name), entries in groups.items():
        npz = root / split / f"{name}.npz"
        index = root / split / f"{name}.json"
        metadata = read(index)
        info = metadata["identity"]
        checksum = digest(npz)
        if (info["manifest_sha256"] != manifest_hash or metadata["npz_sha256"] != checksum
                or metadata["rows"] != [row["row_id"] for row in entries]):
            raise ValueError(f"The discovery group changed for {name}")
        if runtime is None:
            runtime = info
        if info != runtime or info["roles"] != list(ROLES):
            raise ValueError(f"The discovery runtime or role layout changed for {name}")
        with np.load(npz) as loaded:
            for key, shape in (("logits", (128, 33, 2)), ("probabilities", (128, 33, 2)),
                               ("role_means", (128, len(info["role_states"]), len(ROLES), 4096))):
                values = loaded[key]
                if values.shape != shape or not np.isfinite(values).all():
                    raise ValueError(f"Invalid {key} for {name}")
                arrays[key].append(values)
        if (not np.isfinite(metadata["lens_parity_delta"]) or metadata["lens_parity_delta"] > .10
                or not np.logical_and(arrays["probabilities"][-1] >= 0, arrays["probabilities"][-1] <= 1).all()):
            raise ValueError(f"Invalid probability or final-state parity for {name}")
        parity.append(metadata["lens_parity_delta"])
        hashes[npz.relative_to(root).as_posix()] = checksum
        hashes[index.relative_to(root).as_posix()] = digest(index)
        rows.extend(entries)
    return rows, {key: np.concatenate(values) for key, values in arrays.items()}, runtime, hashes, max(parity)


def labels(row, target):
    return row["candidates"].index(row["gold"]) if target == "gold" else row[target]


def lens_summary(rows, logits, probabilities):
    index = np.array([labels(row, "gold") for row in rows])
    gold = np.take_along_axis(logits, index[:, None, None], axis=2).squeeze(2)
    alternative = np.take_along_axis(logits, (1 - index)[:, None, None], axis=2).squeeze(2)
    correct = logits.argmax(axis=2) == index[:, None]
    gold_probability = np.take_along_axis(probabilities, index[:, None, None], axis=2).squeeze(2)
    output = {}
    for split in ("train", "tune"):
        pairs = defaultdict(dict)
        for row_index, row in enumerate(rows):
            if row["split"] == split:
                pairs[row["variant_id"]][row["arm"]] = row_index
        conditions = defaultdict(list)
        for pair in pairs.values():
            rule, neutral = pair["rules"], pair["matched_neutral"]
            condition = "agreement" if rows[rule]["gold"] == rows[rule]["old_rule_answer"] else "conflict"
            conditions[condition].append((rule, neutral))
        output[split] = {}
        for condition, indices in conditions.items():
            rule, neutral = np.array(indices).T
            result = {}
            for name, values in (("rule", rule), ("matched_neutral", neutral)):
                result[name] = {"rows": len(values), "accuracy": correct[values].mean(axis=0).tolist(),
                                "mean_gold_margin": (gold[values] - alternative[values]).mean(axis=0).tolist(),
                                "mean_gold_probability": gold_probability[values].mean(axis=0).tolist()}
            incorrect = rule[~correct[rule, -1]]
            result["incorrect_at_final"] = {"rows": len(incorrect), "mean_gold_margin": (
                (gold[incorrect] - alternative[incorrect]).mean(axis=0).tolist() if len(incorrect) else None)}
            output[split][condition] = result
    return output


def order_diagnostic(rows, logits):
    output = {}
    for split in ("train", "tune"):
        matched = defaultdict(dict)
        for row, predicted in zip(rows, logits[:, -1].argmax(axis=1), strict=True):
            if row["split"] == split and row["arm"] == "rules" and row["gold"] != row["old_rule_answer"]:
                key = tuple(row[field] for field in ("item_id", "observation", "old_mapping", "current_mapping", "old_order", "current_order"))
                matched[key][row["current_first"]] = predicted == labels(row, "gold")
        patterns = Counter((values[True], values[False]) for values in matched.values())
        output[split] = {"matched_pairs": len(matched),
                         "both_correct": patterns[True, True], "both_wrong": patterns[False, False],
                         "consistent_with_last_rule": patterns[False, True], "consistent_with_first_rule": patterns[True, False],
                         "current_first_accuracy": float(np.mean([values[True] for values in matched.values()])),
                         "current_last_accuracy": float(np.mean([values[False] for values in matched.values()]))}
    return {"status": "post-hoc position diagnostic", **output}


def balanced_accuracy(predictions, index):
    return ((predictions[index == 0] == 0).mean(axis=0) + (predictions[index == 1] == 1).mean(axis=0)) / 2


def evaluate(features, index, train, tuning, original, rng):
    train_values, gold = features[train], index[train]
    positive, negative = train_values[gold == 1].mean(axis=0), train_values[gold == 0].mean(axis=0)
    midpoint = (positive + negative) / 2
    direction = positive - negative
    prediction = (features[tuning] - midpoint) @ direction > 0
    original_ids = original[train]
    original_deltas = []
    for name in np.unique(original_ids):
        mask = original_ids == name
        original_deltas.append(train_values[mask & (gold == 1)].mean(axis=0) - train_values[mask & (gold == 0)].mean(axis=0))
    signs = rng.choice((-1, 1), size=(100, len(original_deltas))).astype(np.float32)
    random_directions = signs @ np.stack(original_deltas)
    shuffled = balanced_accuracy((features[tuning] - midpoint) @ random_directions.T > 0, index[tuning])
    return {"rows": len(tuning), "balanced_accuracy": float(balanced_accuracy(prediction, index[tuning])),
            "random_label_median": float(np.median(shuffled)), "random_label_95th_percentile": float(np.quantile(shuffled, 0.95))}


def probe_summary(rows, role_means, states, tokenizer):
    output = {}
    originals = np.array([row["item_id"] for row in rows])
    is_train = np.array([row["split"] == "train" and row["arm"] == "rules" for row in rows])
    is_tune_rule = np.array([row["split"] == "tune" and row["arm"] == "rules" for row in rows])
    is_tune_neutral = np.array([row["split"] == "tune" and row["arm"] == "matched_neutral" for row in rows])
    conflict = np.array([row["arm"] == "rules" and row["gold"] != row["old_rule_answer"] for row in rows])
    positions = np.array([[row["observation"], row["current_first"], row["old_order"], row["current_order"], row["token_count"]]
                          for row in rows], dtype=np.float32)
    token_ids = [tokenizer.encode(row["prompt"], add_special_tokens=False).ids for row in rows]
    lexical_by_role = {}
    for target, role in TASKS:
        if role not in lexical_by_role:
            lexical = []
            for row, ids in zip(rows, token_ids, strict=True):
                start, end = row["spans"][role]
                lexical.append(np.bincount(np.asarray(ids[start:end]) % 1024, minlength=1024))
            lexical_by_role[role] = np.array(lexical, dtype=np.float32)
        target_labels = [labels(row, target) for row in rows]
        gold = np.array([value if value is not None else -1 for value in target_labels])
        tuning = {"rules": np.flatnonzero(is_tune_rule), "conflict": np.flatnonzero(is_tune_rule & conflict)}
        if target != "old_mapping":
            tuning["matched_neutral"] = np.flatnonzero(is_tune_neutral)
        features = {f"state_{state}": role_means[:, axis, ROLES.index(role)].astype(np.float32) for axis, state in enumerate(states)}
        features.update({"lexical": lexical_by_role[role], "position": positions})
        output[f"{target}/{role}"] = {name: {label: evaluate(data, gold, is_train, indices, originals, np.random.default_rng(20))
                                              for label, indices in tuning.items()} for name, data in features.items()}
    return output


def main():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    model = read(args.manifest)["model"]
    path = args.tokenizer or Path(hf_hub_download(model["repo"], "tokenizer.json", revision=model["commit"], local_files_only=True))
    if digest(path) != read(args.manifest)["tokenizer_sha256"]:
        raise ValueError("Use the pinned tokenizer for lexical baselines")
    rows, arrays, runtime, hashes, parity = read_discovery(args.manifest, args.run_dir)
    report = {"rows": len(rows), "originals": len({row["item_id"] for row in rows}), "stage": "discovery train and tune",
              "runtime": runtime, "artifact_sha256": hashes, "max_lens_parity_delta": parity,
              "order_diagnostic": order_diagnostic(rows, arrays["logits"]),
              "lens": lens_summary(rows, arrays["logits"], arrays["probabilities"]), "probes": probe_summary(
                  rows, arrays["role_means"], runtime["role_states"], Tokenizer.from_file(str(path)))}
    write(args.output, report)
    print(f"Saved {args.output} from {len(rows)} discovery rows")


if __name__ == "__main__":
    main()
