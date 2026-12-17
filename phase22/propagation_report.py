"""Export 22G branch rankings, locked lens sensitivity and 22H factorial scores."""

import csv
from pathlib import Path

import numpy as np

from phase20.conflict_map.design import digest, read, write
from .branch_report import TERMS, decompose
from .branch_trace import shards, verify_index
from .discovery_report import paired_statistics
from .propagation import BLOCKS, LATE
from .trajectory import CONDITIONS
from .trajectory_report import adjusted_holm


def translators(weights):
    import torch
    from phase20.multi_signal_conflict.tuned_readout import Translator

    folder = Path("outputs/phase20/multi-signal-conflict/internal-followup-v1/step3")
    lock = read(folder / "translators.json")
    path = folder / "translators.pt"
    if digest(path) != lock["sha256"] or lock["identity"]["runtime"]["weights"] != weights:
        raise ValueError("Tuned lens identity mismatch")
    bank = torch.nn.ModuleDict({str(i): Translator(4096) for i in lock["identity"]["states"] if i != 32})
    bank.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return bank.eval().requires_grad_(False)


def tuned_effects(raw, bank):
    import torch

    result = {}
    for key, translator in bank.items():
        state = int(key)
        if state < 18:
            continue
        hidden = torch.from_numpy(raw["residual"][:, :, 1:, state - 18])
        values = translator(hidden).numpy().astype(float)
        centered = values - values.mean(axis=-1, keepdims=True)
        normalized = centered / np.sqrt(values.var(axis=-1, keepdims=True) + raw["epsilon"][:, None, None, None])
        direction = raw["projection_directions"][:, 0] - raw["projection_directions"][:, 1]
        result[state] = np.einsum("nsh,nh->ns", normalized[:, :, 1] - normalized[:, :, 0], direction)
    return result


def analyze(root):
    plan = read(root / "manifest.json")
    runtime = read(root / "report.json")["identity"]
    bank = translators(runtime["weights"])
    cases, branch, steps, endpoints, late, lengths = [], [], [], [], [], []
    tuned = {int(i): [] for i in bank if int(i) >= 18}
    closure = 0.
    for _, path, group in shards(root, plan):
        verify_index(path, runtime, group)
        cases.extend(group)
        with np.load(path, allow_pickle=False) as archive:
            raw = {k: archive[k] for k in archive.files if k != "context"}
        raw["projection_directions"] = raw["decoder"] * raw["gamma"][:, None]
        parts, observed, error, _ = decompose(raw, blocks=BLOCKS, extra_endpoint=False)
        closure = max(closure, error)
        for values, target in ((parts, branch), (observed[..., None], steps)):
            diff = values[:, :, 2] - values[:, :, 1]
            target.append(diff[..., 0, :] - diff[..., 1, :])
        for state, values in tuned_effects(raw, bank).items():
            tuned[state].append(values)
        endpoints.append(raw["logits"])
        late.append(raw["clamps"])
        lengths.append(raw["patch_norm"])
    stat, family = paired_statistics(cases)
    parts, observed = np.concatenate(branch), np.concatenate(steps)[..., 0]
    logits, clamps, norms = map(np.concatenate, (endpoints, late, lengths))
    margins = logits[..., 0] - logits[..., 1]
    effects = margins[:, :, 2] - margins[:, :, 1]
    np.testing.assert_allclose(parts.sum(-1), np.diff(effects, axis=-1), atol=1e-6)
    rankings, cells, factorial, summary = [], [], [], {}
    for j, block in enumerate(BLOCKS):
        for t, term in enumerate(TERMS[:3]):
            oriented = (parts[:, 0, j, t] - parts[:, 1, j, t]) / 2
            entry = stat(oriented, True)
            entry.update(block=block, term=term)
            rankings.append(entry)
    rankings.sort(key=lambda entry: -abs(entry["mean"]))
    for side, condition in enumerate(CONDITIONS):
        scores = clamps[:, side]
        changes = scores[..., 0] - scores[..., 1]
        np.testing.assert_array_equal(changes[:, :, 0], np.repeat(margins[:, side, 0, -1:], 3, axis=1))
        np.testing.assert_array_equal(changes[:, :, 1], np.repeat(margins[:, side, 2, -1:], 3, axis=1))
        doses = {}
        for j, block in enumerate(LATE):
            delta = changes[:, j] - changes[:, j, 1:2]
            doses[block] = dict(half=stat(delta[:, 2], True), full=stat(delta[:, 3], True),
                                mean_norm=float(norms[:, side, j, 2].mean()))
        incoming = margins[:, side, 0, -2]
        bins = np.digitize(incoming, plan["s31_bins"])
        interaction = changes[:, 2, 3] - changes[:, 2, 1] - (changes[:, 2, 0] - margins[:, side, 0, -1])
        summary[condition] = dict(doses=doses, interaction=stat(interaction), bins=[
            dict(bin=i, variants=int(mask.sum()), originals=len({c["item_id"] for c, keep in zip(cases, mask) if keep}),
                 mean=float(interaction[mask].mean()) if mask.any() else None) for i in range(4) for mask in [bins == i]],
            lens={s: dict(raw=stat(effects[:, side, s - 18]), tuned=stat(np.concatenate(v)[:, side]))
                  for s, v in tuned.items()})
        for i, case in enumerate(cases):
            base = dict(original=case["item_id"], variant=case["id"], pair=case["pair"], recipient=condition)
            for j, block in enumerate(BLOCKS):
                cells.append(dict(base, block=block, total=observed[i, side, j],
                                  **dict(zip(TERMS, parts[i, side, j]))))
            for j, block in enumerate(LATE):
                for name, index, arm in (("M00", None, 0), ("M01", 0, 0), ("M10", 1, 2),
                                         ("half", 2, 2), ("M11", 3, 2)):
                    candidate = logits[i, side, 0, -1] if index is None else scores[i, j, index, :2]
                    factorial.append(dict(base, block=block, cell=name, s31_bin=bins[i],
                                          incoming=margins[i, side, arm, block - 19],
                                          gold=candidate[0], alternative=candidate[1], margin=candidate[0] - candidate[1],
                                          mass=scores[i, j, index or 0, 2],
                                          norm=norms[i, side, j, max((index or 0) - 1, 0)]))
    for entry, p in zip(family, adjusted_holm([item["p"] for item in family]), strict=True):
        entry["p_holm"] = float(p)
    for name, rows in (("branch_effects.csv", cells), ("factorial.csv", factorial)):
        with (root / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    write(root / "ranking.json", [entry for entry in rankings if entry["block"] < 32])
    write(root / "analysis.json", dict(closure=closure, directions=summary, all_terms=rankings))
    print("Verified", len(cases), "variants, reconstruction error", closure)


if __name__ == "__main__":
    analyze(Path("outputs/phase22/iip/r22-3-gh"))
