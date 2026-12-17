"""Reconstruct raw lens steps and estimate paired branch differences."""

import csv

import numpy as np

from .branch_trace import BLOCKS
from .trajectory import CONDITIONS, CORE
from .trajectory_report import adjusted_holm


TERMS = ("attention", "mlp", "normalization", "residual_rounding", "readout_rounding")


def decompose(raw, *, blocks=BLOCKS, extra_endpoint=True):
    residual, attention, mlp, projection, logits = (raw[name].astype(np.float64) for name in
                                                    ("residual", "attention", "mlp", "projection_directions", "logits"))
    n, sides, arms, states, hidden = residual.shape
    if ((sides, arms, states) != (2, 3, len(blocks) + 1) or attention.shape != (n, 2, 3, len(blocks), hidden)
            or mlp.shape != attention.shape or logits.shape != (n, 2, 3, states + int(extra_endpoint), 2)
            or projection.shape != (n, 2, hidden)):
        raise ValueError("Unexpected T2 tensor layout")
    direction = projection - projection.mean(axis=-1, keepdims=True)
    scale = 1 / np.sqrt(residual.var(axis=-1) + raw["epsilon"][:, None, None, None])

    def project(vector):
        return np.einsum("nijsh,nch->nijsc", vector, direction)

    previous, current = residual[..., :-1, :], residual[..., 1:, :]
    at_current = scale[..., 1:, None]
    ideal = project(residual) * scale[..., None]
    roundoff = current - (previous + attention + mlp)
    parts = (project(attention) * at_current, project(mlp) * at_current,
             project(previous) * (at_current - scale[..., :-1, None]), project(roundoff) * at_current)
    ideal_steps = np.diff(ideal, axis=-2)
    observed_steps = np.diff(logits[..., :states, :], axis=-2)
    closure = max(float(np.max(np.abs(ideal_steps - sum(parts)))),
                  float(np.max(np.abs(observed_steps - (sum(parts) + observed_steps - ideal_steps)))))
    if closure > 1e-6:
        raise ValueError(f"Branch decomposition does not reconstruct the paired step: {closure}")
    # Store the FP16 lens readout difference separately from residual addition rounding.
    terms = np.stack((*parts, observed_steps - ideal_steps), axis=-1)
    return terms, observed_steps, closure, float(np.abs(roundoff).max())


def summarize(raw, cases, tolerance):
    terms, observed, error, roundoff = decompose(raw)
    if any(not np.isfinite(value).all() for value in raw.values()):
        raise ValueError("Nonfinite tensors in T2")
    n = len(cases)
    rng = np.random.default_rng(22)
    pairs = np.asarray([case["pair"] for case in cases])
    strata = [np.flatnonzero(pairs == pair) for pair in range(8)]
    if [len(group) for group in strata] != [3] * 8:
        raise ValueError("Expected three originals per answer pair")
    bootstrap = np.concatenate([rng.choice(group, size=(10000, len(group))) for group in strata], axis=1)
    signs = rng.choice((-1., 1.), size=(10000, n))

    def stat(values):
        draws = values[bootstrap].mean(axis=1)
        return {"mean": round(float(values.mean()), 9), "ci95": np.round(np.quantile(draws, [.025, .975]), 9).tolist()}

    logits = raw["logits"].astype(float)
    reference = np.asarray([case["t1_logits"] for case in cases])
    drift = np.max(np.abs(logits - reference), axis=-1)
    choices = int((logits.argmax(axis=-1) != reference.argmax(axis=-1)).sum())
    t1_comparison = {"comparisons": int(drift.size), "max_candidate_delta": float(drift.max()),
                     "tolerance": tolerance, "outside_tolerance": int((drift > tolerance).sum()), "choice_changes": choices}
    directions, test_entries, probabilities = {}, [], []
    cells = []
    for di, condition in enumerate(CONDITIONS):
        delta = terms[:, di, 2] - terms[:, di, 1]
        step_change = observed[:, di, 2] - observed[:, di, 1]
        orientation = np.asarray([1 - 2 * case["cells"]["conflict"]["gold_index"] for case in cases])
        margins = (delta[:, :, 0] - delta[:, :, 1]) * orientation[:, None, None]
        observed_margins = (step_change[:, :, 0] - step_change[:, :, 1]) * orientation[:, None]
        blocks = []
        for i, block in enumerate(BLOCKS):
            summary = {"block": block, "total": stat(observed_margins[:, i]), "terms": {}}
            for j, label in enumerate(TERMS):
                values = margins[:, i, j]
                entry = stat(values)
                entry["negative_originals"] = int((values < 0).sum())
                entry["positive_originals"] = int((values > 0).sum())
                if j < 3:
                    null = signs @ values / n
                    probabilities.append(float((1 + (np.abs(null) >= abs(values.mean()) - 1e-10).sum()) / (len(signs) + 1)))
                    test_entries.append(entry)
                summary["terms"][label] = entry
            blocks.append(summary)
        for row, case in enumerate(cases):
            gold = case["cells"]["conflict"]["gold_index"]
            for arm_id, arm in enumerate(CORE):
                for i, block in enumerate(BLOCKS):
                    branch = terms[row, di, arm_id, i]
                    candidate_change = observed[row, di, arm_id, i]
                    cells.append({"original": case["item_id"], "pair": case["pair"], "condition": condition, "arm": arm, "block": block,
                                  "gold_logit_change": candidate_change[gold], "alt_logit_change": candidate_change[1-gold],
                                  **{name: value for name, value in zip(TERMS, branch[gold] - branch[1-gold], strict=True)}})
            for i, block in enumerate(BLOCKS):
                cells.append({"original": case["item_id"], "pair": case["pair"], "condition": condition, "arm": "patched_minus_sham", "block": block,
                              "gold_logit_change": step_change[row, i, gold], "alt_logit_change": step_change[row, i, 1-gold],
                              **{name: value for name, value in zip(TERMS, margins[row, i], strict=True)}})
        directions[condition] = {"blocks": blocks, "combined_change": stat(observed_margins.sum(axis=1)),
                                 "combined_terms": {name: stat(margins[:, :, j].sum(axis=1)) for j, name in enumerate(TERMS)}}
    for entry, p, adjusted in zip(test_entries, probabilities, adjusted_holm(probabilities), strict=True):
        entry.update(p=p, p_holm=float(adjusted))
    # Round only the published numerical checks so the report is portable across NumPy builds.
    return {"originals": n, "blocks": list(BLOCKS), "t1_parity": t1_comparison, "directions": directions,
            "reconstruction": {"max_error": round(error, 12), "max_residual_roundoff": roundoff,
                               "max_projection_error": float(raw["projection_error"].max())}}, cells


def export(root, rows, output):
    with (root / "branch_effects.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, panels = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True, layout="constrained")
    palette = ("#276d81", "#a64f3d", "#94752c", "#849099", "#5b676f")
    for ax, condition, caption in zip(panels, CONDITIONS, ("Agreement → conflict", "Conflict → agreement"), strict=True):
        cells = output["directions"][condition]["blocks"]
        x = np.asarray([cell["block"] for cell in cells])
        for j, (term, color) in enumerate(zip(TERMS, palette, strict=True)):
            values = [cell["terms"][term]["mean"] for cell in cells]
            ax.bar(x + (j - 2) * .14, values, width=.13, label=term.replace("_", " ").capitalize(), color=color)
        ax.plot(x, [cell["total"]["mean"] for cell in cells], "ko-", linewidth=.85, markersize=3, label="Total")
        ax.axhline(0, color="#666666", linewidth=.7)
        ax.set(title=caption, xlabel="Block", xticks=x)
    panels[0].set_ylabel("Change to swap effect (logit)")
    panels[-1].legend(frameon=False, fontsize=8)
    figure.suptitle("B18H21 swap effect by downstream branch · 24 paired originals")
    figure.savefig(root / "branch_effects.png", dpi=180)
    plt.close(figure)
