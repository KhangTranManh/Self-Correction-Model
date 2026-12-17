"""The R21-1 primary contrast and original-level paired interval."""

from collections import defaultdict
from itertools import product

import numpy as np


CELLS = tuple(product(("active", "expired"), (1, 2)))


def estimates(scored, *, resamples=10_000, seed=20):
    """Use A's answer orientation in every cell, including when A is expired."""
    groups = defaultdict(dict)
    pair_ids = {}
    for row in scored:
        if row["arm"] != "core" or row["relation"] != "conflict":
            continue
        item = row["item_id"]
        if pair_ids.setdefault(item, row["pair"]) != row["pair"]:
            raise ValueError(f"Inconsistent answer pair at {item}")
        controls = (row["order"], row["observation"], row["a_mapping"], row["wording"])
        cells = groups[item].setdefault(controls, {})
        cell = ("active" if row["active"] == "A" else "expired", row["dose"])
        if cell in cells or cell not in CELLS:
            raise ValueError(f"Invalid primary cell at {item}")
        logits = np.asarray(row["logits"], dtype=float)
        if logits.shape != (2,) or not np.isfinite(logits).all():
            raise ValueError(f"Invalid candidate logits at {item}")
        left = row["observation"] ^ row["a_mapping"]
        cells[cell] = logits[left] - logits[1 - left]
    if not groups:
        raise ValueError("No scored conflict rows")
    expected = set(product(("AB", "BA"), (0, 1), (0, 1), (0, 1)))
    by_pair = defaultdict(list)
    for item, controls in groups.items():
        if controls.keys() != expected or any(cells.keys() != set(CELLS) for cells in controls.values()):
            raise ValueError(f"Incomplete paired contrast at {item}")
        means = np.asarray([[cells[key] for key in CELLS] for cells in controls.values()]).mean(axis=0)
        active = means[1] - means[0]
        expired = means[3] - means[2]
        by_pair[pair_ids[item]].append([*means, active, expired, active - expired])
    rng = np.random.default_rng(seed)
    centers, draws = [], []
    for pair in sorted(by_pair):
        values = np.asarray(by_pair[pair])
        centers.append(values.mean(axis=0))
        indices = rng.integers(len(values), size=(resamples, len(values)))
        draws.append(values[indices].mean(axis=1))
    mean = np.mean(centers, axis=0)
    low, high = np.quantile(np.mean(draws, axis=0), [.025, .975], axis=0)
    keys = ("active_low", "active_high", "expired_low", "expired_high", "active_slope", "expired_slope", "J")
    return {
        "originals": len(groups),
        "answer_pairs": len(by_pair),
        "resamples": resamples,
        "seed": seed,
        "estimates": {key: {"mean": mu, "ci95": [lo, hi]}
                      for key, mu, lo, hi in zip(keys, mean.tolist(), low.tolist(), high.tolist(), strict=True)},
    }


def fixture():
    """Exercise both mapping orientations on an exact +0.75-logit contrast."""
    rows = []
    for pair, index in product(range(8), range(2)):
        for order, obs, orientation, wording, active, dose in product(
            ("AB", "BA"), (0, 1), (0, 1), (0, 1), ("A", "B"), (1, 2)
        ):
            slope = 1.25 if active == "A" else .5
            margin = index + .5 * pair + .125 * obs + slope * (dose - 1)
            logits = [margin, 0.] if obs ^ orientation == 0 else [0., margin]
            rows.append({"arm": "core", "relation": "conflict", "item_id": f"fixture-{pair}-{index}",
                         "pair": pair, "order": order, "observation": obs, "a_mapping": orientation,
                         "wording": wording, "active": active, "dose": dose, "logits": logits})
    result = estimates(rows)
    for name, expected in (("active_slope", 1.25), ("expired_slope", .5), ("J", .75)):
        if result["estimates"][name] != {"mean": expected, "ci95": [expected, expected]}:
            raise ValueError(f"The known-interaction fixture failed at {name}")
    return result
