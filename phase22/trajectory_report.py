"""Summarize same-runtime paired trajectories and export state-level evidence."""

import csv

import numpy as np

from .trajectory import ARMS, CONDITIONS, NOISE


def effect_array(rows, condition, arm):
    """Return gold-oriented effects versus exact self-sham across S0–S32."""
    selected = []
    for row in rows:
        arms = row["directions"][condition]["arms"]
        difference = np.asarray(arms[arm]["logits"]) - np.asarray(arms["self_sham"]["logits"])
        gold = row["gold_index"]
        selected.append(difference[:, gold] - difference[:, 1 - gold])
    return np.asarray(selected)


def adjusted_holm(values):
    order = np.argsort(values)
    adjusted = np.empty(len(values))
    adjusted[order] = np.minimum(1., np.maximum.accumulate(np.asarray(values)[order] * np.arange(len(values), 0, -1)))
    return adjusted


def summarize(rows):
    rng = np.random.default_rng(22)
    pairs = np.asarray([row["pair"] for row in rows])
    if sorted(np.bincount(pairs)) != [3] * 8 or len({row["item_id"] for row in rows}) != len(rows):
        raise ValueError("Expected three separate originals per answer pair")
    groups = [np.flatnonzero(pairs == pair) for pair in range(8)]
    bootstrap = np.concatenate([rng.choice(group, size=(10000, len(group))) for group in groups], axis=1)
    signs = rng.choice((-1., 1.), size=(10000, len(rows)))

    def estimate(values):
        draws = values[bootstrap].mean(axis=1)
        return {"mean": float(np.mean(values)), "ci95": np.quantile(draws, [.025, .975]).tolist()}

    summary, p_values, steps = {}, [], []
    for condition in CONDITIONS:
        all_values = {arm: effect_array(rows, condition, arm) for arm in ARMS}
        full = all_values["donor_head_context"]
        noise = np.mean([all_values[arm] for arm in NOISE], axis=0)
        draws = full[bootstrap].mean(axis=1)
        effects = full.mean(axis=0)
        intervals = np.quantile(draws, [.025, .975], axis=0)
        increments = np.diff(full, axis=1)
        increments_draws = np.diff(draws, axis=1)
        increment_intervals = np.quantile(increments_draws, [.025, .975], axis=0)
        direction = {"s18": estimate(full[:, 18]), "s32": estimate(full[:, 32]),
                     "d_s32_minus_s18": estimate(full[:, 32] - full[:, 18]),
                     "retention_ratio": float(effects[32] / effects[18]) if abs(effects[18]) >= .10 else None,
                     "retention_ci95": np.quantile(draws[:, 32] / draws[:, 18], [.025, .975]).tolist()
                     if (draws[:, 18] > .10).all() or (draws[:, 18] < -.10).all() else None,
                     "signed_s18_above_noise": estimate((1 if condition == "conflict" else -1) * (full[:, 18] - noise[:, 18])),
                     "endpoint_sign_reversals": int((full[:, 18] * full[:, 32] < 0).sum()),
                     "intermediate_opposite_sign": int(np.any(full[:, 19:32] * full[:, 18:19] < 0, axis=1).sum()),
                     "states": [], "controls": {}}
        for state in range(33):
            cell = {"state": state, "mean": float(effects[state]), "median": float(np.median(full[:, state])),
                    "ci95": intervals[:, state].tolist(), "mean_noise": float(noise[:, state].mean()),
                    "mean_half_dose": float(all_values["half_dose"][:, state].mean())}
            if state:
                step = increments[:, state - 1]
                cell.update(step_mean=float(step.mean()), step_ci95=increment_intervals[:, state - 1].tolist())
                if state >= 19:
                    null = signs @ step / len(rows)
                    p_values.append(float((1 + (np.abs(null) >= abs(step.mean()) - 1e-12).sum()) / (len(signs) + 1)))
                    steps.append(cell)
            direction["states"].append(cell)
        for arm in ("half_dose", "head7_control", "donor_head_context", *NOISE):
            scores = [row["directions"][condition]["arms"][arm] for row in rows]
            direction["controls"][arm] = {"s18": float(np.mean(all_values[arm][:, 18])),
                                         "s32": float(np.mean(all_values[arm][:, 32])),
                                         "patch_norm_mean": float(np.mean([score["patch_norm"] for score in scores]))}
        native, patched = [], []
        for row in rows:
            arms = row["directions"][condition]["arms"]
            gold = row["gold_index"]
            native.append(int(np.argmax(arms["native"]["logits"][32])) == gold)
            patched.append(int(np.argmax(arms["donor_head_context"]["logits"][32])) == gold)
        direction["final_choices"] = {"native_correct": sum(native), "patched_correct": sum(patched),
                                      "fixed": sum(b and not a for a, b in zip(native, patched, strict=True)),
                                      "harmed": sum(a and not b for a, b in zip(native, patched, strict=True))}
        summary[condition] = direction
    for cell, raw, adjusted in zip(steps, p_values, adjusted_holm(p_values), strict=True):
        cell.update(step_p=raw, step_p_holm=float(adjusted))
    return {"rows": len(rows), "states": 33, "arms": list(ARMS), "summaries": summary,
            "max_projection_error": max(arm["projection_error"] for row in rows for side in row["directions"].values()
                                        for arm in side["arms"].values())}


def export(root, rows, output):
    fields = ("original", "pair", "condition", "arm", "state", "gold_logit", "alt_logit", "gold_probability",
              "alt_probability", "candidate_mass", "margin", "residual_l2", "patch_norm", "effect_vs_native",
              "effect_vs_sham", "step_effect_change", "candidate_choice")
    with (root / "state_effects.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for row in rows:
            gold = row["gold_index"]
            for condition, direction in row["directions"].items():
                arms = direction["arms"]
                for arm, scores in arms.items():
                    previous = None
                    for state, logits in enumerate(scores["logits"]):
                        margin = logits[gold] - logits[1 - gold]
                        base = arms["native"]["logits"][state]
                        sham = arms["self_sham"]["logits"][state]
                        corrected = margin - (sham[gold] - sham[1 - gold])
                        probs = scores["probabilities"][state]
                        writer.writerow((row["item_id"], row["pair"], condition, arm, state, logits[gold], logits[1 - gold],
                                         probs[gold], probs[1 - gold], sum(probs), margin, scores["residual_l2"][state],
                                         scores["patch_norm"], margin - (base[gold] - base[1 - gold]), corrected,
                                         None if previous is None else corrected - previous, int(logits[1] > logits[0])))
                        previous = corrected

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, ax = plt.subplots(figsize=(8.5, 4.6), layout="constrained")
    for condition, label, color in (("conflict", "Agreement → conflict", "#176d83"),
                                     ("agreement", "Conflict → agreement", "#ad5737")):
        cells = output["summaries"][condition]["states"][18:]
        states = [cell["state"] for cell in cells]
        ax.plot(states, [cell["mean"] for cell in cells], marker="o", markersize=3, label=label, color=color)
        ax.fill_between(states, *np.array([cell["ci95"] for cell in cells]).T, color=color, alpha=.16)
    ax.axhline(0, color="#777777", linewidth=.8)
    ax.set(xlabel="State after block", ylabel="Sham-corrected answer margin (logit)", xticks=range(18, 33),
           title="B18H21 output swap across layers on 24 paired originals")
    ax.legend(frameon=False)
    figure.savefig(root / "trajectory.png", dpi=180)
    plt.close(figure)
