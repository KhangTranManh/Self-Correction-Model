"""Compare answer-axis and remainder effects, paired by original."""

import csv

import numpy as np

from .s19_signal import ARMS, NOISE, STATES
from .trajectory import CONDITIONS


def summarize(rows, manifest):
    n = len(rows)
    pairs = np.asarray([row["pair"] for row in rows])
    if n != 24 or list(np.bincount(pairs)) != [3] * 8 or len({row["item_id"] for row in rows}) != n:
        raise ValueError("Expected 24 distinct originals stratified over eight answer pairs")
    rng = np.random.default_rng(22)
    strata = [np.flatnonzero(pairs == index) for index in range(8)]
    bootstrap = np.concatenate([rng.choice(group, size=(10000, len(group))) for group in strata], axis=1)
    gold = np.asarray([row["gold_index"] for row in rows])
    sign = (1 - 2 * gold)[:, None]

    def stat(values):
        return {"mean": float(values.mean()), "ci95": np.quantile(values[bootstrap].mean(axis=1), [.025, .975]).tolist()}

    parity_values, changed, outputs = [], 0, {}
    for condition in CONDITIONS:
        scores = [row["directions"][condition]["arms"] for row in rows]
        if any(set(arms) != set(ARMS) for arms in scores):
            raise ValueError("Missing arm in the S19 scores")
        arrays = {arm: np.asarray([entry[arm]["logits"] for entry in scores]) for arm in ARMS}
        if any(x.shape != (n, len(STATES), 2) or not np.isfinite(x).all() for x in arrays.values()):
            raise ValueError("Unexpected S19 score dimensions")
        for arm in ("native", "upstream"):
            reference = np.asarray([case["t1_logits"][condition][arm] for case in manifest["cases"]])
            parity_values.append(np.abs(arrays[arm] - reference).max(axis=-1))
            changed += int((arrays[arm].argmax(axis=-1) != reference.argmax(axis=-1)).sum())
        effects = {}
        for arm, logits in arrays.items():
            paired = logits - arrays["self_sham"]
            effects[arm] = (paired[..., 0] - paired[..., 1]) * sign
        averages = {arm: {str(state): stat(effects[arm][:, STATES.index(state)]) for state in (19, 20, 22, 32)}
                    for arm in ARMS}
        native = arrays["native"][:, -1].argmax(axis=-1) == gold
        choices = {}
        for arm, value in arrays.items():
            correct = value[:, -1].argmax(axis=-1) == gold
            choices[arm] = {"correct": int(correct.sum()), "fixed": int((correct & ~native).sum()),
                            "harmed": int((~correct & native).sum())}
        axis = effects["answer_axis"][:, -1]
        full = effects["full_s19"][:, -1]
        noise = np.mean([effects[arm][:, -1] for arm in NOISE], axis=0)
        axis_draws = axis[bootstrap].mean(axis=1)
        full_draws = full[bootstrap].mean(axis=1)
        ratio = (np.quantile(axis_draws / full_draws, [.025, .975]).tolist()
                 if (full_draws > .05).all() or (full_draws < -.05).all() else None)
        orientation = 1 if condition == "conflict" else -1
        outputs[condition] = {"arms": averages, "choices": choices, "final_noise_mean": stat(noise),
                              "final_axis_above_noise_oriented": stat(orientation * (axis - noise)),
                              "final_axis_minus_remainder": stat(axis - effects["orthogonal_remainder"][:, -1]),
                              "final_interaction": stat(full - axis - effects["orthogonal_remainder"][:, -1]),
                              "final_axis_fraction_of_full": {"mean": float(axis.mean() / full.mean()) if abs(full.mean()) >= .05 else None,
                                                              "ci95": ratio},
                              "axis_fraction_of_delta_l2": stat(np.asarray([row["directions"][condition]["axis_norm"] / np.hypot(
                                  row["directions"][condition]["axis_norm"], row["directions"][condition]["complement_norm"]) for row in rows])),
                              "fixed_scale_sigma_change": stat(np.asarray([arms["axis_fixed_scale"]["s19_sigma"] -
                                                                           arms["native"]["s19_sigma"] for arms in scores]))}
    parity = np.concatenate([np.ravel(values) for values in parity_values])
    return {"originals": n, "states": list(STATES), "directions": outputs,
            "t1_parity": {"compared": len(parity), "max_logit_drift": float(parity.max()),
                          "outside_tolerance": int((parity > manifest["tolerance"]).sum()), "choice_changes": changed}}


def export(root, rows):
    with (root / "s19_state_effects.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("original", "pair", "recipient", "arm", "state", "gold_logit", "alt_logit", "margin", "effect_vs_sham",
                         "s19_sigma", "patch_norm", "projection_delta"))
        for row in rows:
            gold = row["gold_index"]
            for side, direction in row["directions"].items():
                dataset = direction["arms"]
                for arm, scores in dataset.items():
                    for idx, state in enumerate(STATES):
                        logits = scores["logits"][idx]
                        sham = dataset["self_sham"]["logits"][idx]
                        margin = logits[gold] - logits[1 - gold]
                        writer.writerow((row["item_id"], row["pair"], side, arm, state, logits[gold], logits[1 - gold], margin,
                                         margin - sham[gold] + sham[1 - gold], scores["s19_sigma"], scores.get("patch_norm"),
                                         scores.get("projection_delta")))
