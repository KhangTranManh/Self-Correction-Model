"""Checkpoint metrics with counterbalanced items as the sampling unit."""

from math import log, sqrt

import numpy as np

from .tasks import BASELINES, LABELS, Trial


def compare_baselines(trials: list[Trial], gold: np.ndarray, prediction: np.ndarray) -> dict:
    expected = gold.ravel()
    answers = {"model": prediction.astype(float)}
    for i, baseline in enumerate(BASELINES):
        answers[baseline] = np.asarray([
            0.5 if trial.baselines[i] is None else float(trial.baselines[i] == LABELS[1])
            for trial in trials
        ])
    accuracy = {name: np.where(expected, p, 1 - p) for name, p in answers.items()}
    result = {
        "baseline_accuracy": {name: float(accuracy[name].mean()) for name in BASELINES}
    }
    if trials[0].prior is None:
        return result

    true_last = np.asarray([trial.true_last for trial in trials], dtype=bool)
    prior_is_b = np.asarray([trial.prior == LABELS[1] for trial in trials])
    prior_correct = prior_is_b == expected
    conditions = {}
    for name, p in answers.items():
        correct = accuracy[name]
        changed = np.where(prior_is_b, 1 - p, p)
        correction = float(changed[true_last & ~prior_correct].mean())
        disruption = float(changed[~true_last & prior_correct].mean())
        conditions[name] = {
            "accuracy_true_last": float(correct[true_last].mean()),
            "accuracy_misleading_last": float(correct[~true_last].mean()),
            "correct_wrong_prior_misleading_last": float(correct[~true_last & ~prior_correct].mean()),
            "keep_correct_prior_misleading_last": float(correct[~true_last & prior_correct].mean()),
            "change_wrong_prior_true_last": correction,
            "change_correct_prior_misleading_last": disruption,
            "selectivity_true_vs_misleading_last": correction - disruption,
        }
    result["revision"] = conditions
    result["accuracy_over_latest_copy"] = float(
        accuracy["model"].mean() - accuracy["latest_copy"].mean()
    )
    return result


def _rank_groups(error: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, ...]:
    order = np.argsort(score)
    boundaries = np.flatnonzero(np.diff(score[order])) + 1
    return order, np.r_[0, boundaries], error[order]


def _weighted_auc(weights: np.ndarray, bins: np.ndarray, error: np.ndarray) -> np.ndarray:
    positive = np.add.reduceat(weights * error, bins, axis=-1)
    negative = np.add.reduceat(weights * ~error, bins, axis=-1)
    wins = np.sum(positive * (np.cumsum(negative, axis=-1) - 0.5 * negative), axis=-1)
    pairs = positive.sum(axis=-1) * negative.sum(axis=-1)
    return np.divide(wins, pairs, out=np.full(wins.shape, np.nan), where=pairs != 0)


def summarize(gold: np.ndarray, logits: np.ndarray, alpha: float | None = None) -> dict:
    """gold is [items, variants], and logits is [items, variants, 2]."""
    margins = logits[..., 0] - logits[..., 1]
    correct = (margins < 0) == gold
    accuracy = float(correct.mean())
    confidence = 1 / (1 + np.exp(-np.abs(margins)))
    ece = 0.0
    buckets = np.minimum((confidence * 10).astype(int), 9)
    for bucket in range(10):
        mask = buckets == bucket
        if mask.any():
            ece += mask.mean() * abs(confidence[mask].mean() - correct[mask].mean())

    error = ~correct.ravel()
    order, bins, ordered_error = _rank_groups(error, -np.abs(margins).ravel())
    auc = float(_weighted_auc(np.ones(len(order)), bins, ordered_error))
    metrics = {
        "accuracy": accuracy,
        "accuracy_lower": None,
        "error_auroc": auc if np.isfinite(auc) else None,
        "error_auroc_lower": None,
        "brier": float(np.mean((confidence - correct) ** 2)),
        "ece_10": float(ece),
        "errors": int(error.sum()),
        "ties": int((margins == 0).sum()),
    }
    if alpha is None:
        return metrics

    items, variants = gold.shape
    metrics["accuracy_lower"] = max(0.0, accuracy - sqrt(log(1 / alpha) / (2 * items)))
    if min(correct.any(axis=1).sum(), (~correct).any(axis=1).sum()) < 20:
        return metrics

    rng = np.random.default_rng(1903)
    probabilities = np.full(items, 1 / items)
    ordered_items = order // variants
    # A cluster gets the same bootstrap multiplicity in all of its variants.
    estimates = np.concatenate([
        _weighted_auc(rng.multinomial(items, probabilities, size=100)[:, ordered_items],
                      bins, ordered_error)
        for _ in range(500)
    ])
    # An undefined resample cannot support a lower bound above chance.
    metrics["error_auroc_lower"] = float(np.quantile(np.nan_to_num(estimates, nan=0.0), alpha))
    return metrics
