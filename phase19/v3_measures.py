"""Question-level scores for the direct-answer pilot."""

from collections import defaultdict
from math import prod

import numpy as np


def source_outcomes(rows, score=None):
    if score is None:
        score = lambda row: row["prediction"] == row["gold"]
    per_variant = defaultdict(list)
    for row in rows:
        if row["arm"] in {"B", "E"}:
            key = (row["family"], row["arm"], row["item_id"], row["variant_id"])
            per_variant[key].append(score(row))

    per_item = defaultdict(list)
    for (family, arm, item, _), probes in per_variant.items():
        per_item[family, arm, item].append(prod(probes))

    per_arm = defaultdict(dict)
    for (family, arm, item), variants in per_item.items():
        per_arm[family, arm][item] = float(np.mean(variants))
    return per_arm


def mean_and_interval(values, rng):
    values = np.asarray(values)
    samples = rng.choice(values, size=(10000, len(values)), replace=True)
    return float(values.mean()), np.quantile(samples.mean(axis=1), [0.025, 0.975]).tolist()


def source_accuracy(rows):
    rng = np.random.default_rng(1907)
    result = []
    for (family, arm), items in sorted(source_outcomes(rows).items()):
        score, interval = mean_and_interval(list(items.values()), rng)
        result.append({
            "family": family,
            "arm": arm,
            "source_items": len(items),
            "accuracy": score,
            "item_bootstrap_ci95": interval,
        })
    return result
