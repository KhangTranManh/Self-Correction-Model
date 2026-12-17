"""Paired analysis of the Phase 22C/D discovery run."""

from pathlib import Path

import numpy as np

from phase20.conflict_map.design import digest, read, write
from .trajectory import CONDITIONS, load_lines, score_paths
from .trajectory_report import adjusted_holm


def paired_statistics(cases):
    for start in range(0, 96, 4):
        group = cases[start:start + 4]
        if len({c["item_id"] for c in group}) != 1 or [(c["mapping"], c["validity"]) for c in group] != [
                (0, 0), (0, 1), (1, 0), (1, 1)]:
            raise ValueError("Incomplete factorial")
    if len({c["item_id"] for c in cases}) != 24 or [c["pair"] for c in cases] != list(np.repeat(range(8), 12)):
        raise ValueError("Unexpected discovery strata")
    rng = np.random.default_rng(22)
    draws = np.concatenate([rng.integers(i, i + 3, (10000, 3)) for i in range(0, 24, 3)], axis=1)
    signs = rng.choice([-1, 1], (100000, 24))
    family = []

    def stat(values, test=False):
        means = values.reshape(24, 4).mean(axis=1)
        estimate = means.mean()
        ci = np.quantile(means[draws].mean(axis=1), [.025, .975])
        result = dict(mean=float(estimate), ci95=ci.tolist())
        if test:
            null = (signs * means).mean(axis=1)
            result["p"] = (1 + int((abs(null) >= abs(estimate) - 1e-12).sum())) / (1 + len(null))
            family.append(result)
        return result

    return stat, family


def analyze(root):
    for line in (root / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ")
        if digest(root / name) != checksum:
            raise ValueError(name)
    plan = read(root / "manifest.json")
    report = read(root / "report.json")
    cases, rows, clamps = [], [], []
    for _, path, group in score_paths(root, plan):
        cases.extend(group)
        rows.extend(load_lines(path))
        clamps.extend(load_lines(path.with_name("clamp-" + path.name)))
    for case, row, clamp in zip(cases, rows, clamps, strict=True):
        if case["id"] != row["id"] or case["id"] != clamp["id"]:
            raise ValueError("Unmatched variant")
    stat, family = paired_statistics(cases)
    output, initial, damping = {}, {}, {}
    for side, sign in zip(CONDITIONS, (1, -1)):
        scores = []
        for row, clamp in zip(rows, clamps, strict=True):
            data = row["sides"][side]
            scores.append({**data["arms"], **data["b32"], **clamp["sides"][side]})
        logits = {k: np.array([s[k]["final"] for s in scores]) for k in scores[0]}
        margins = {k: a[:, 0] - a[:, 1] for k, a in logits.items()}
        effects = {k: v - margins["sham"] for k, v in margins.items()}
        for key, expected in report["mean_margin_vs_sham"][side].items():
            np.testing.assert_allclose(effects[key].mean(), expected, atol=1e-12)
        gold = np.array([c["cells"][side]["gold_index"] for c in cases])
        correct = {k: (v > 0) | ((v == 0) & (gold == 0)) for k, v in margins.items()}
        outcomes = {}
        for key, value in effects.items():
            outcomes[key] = dict(effect=stat(value), correct=int(correct[key].sum()),
                                 fixes=int((correct[key] & ~correct["sham"]).sum()),
                                 harms=int((~correct[key] & correct["sham"]).sum()),
                                 ties=int((margins[key] == 0).sum()))
        noise = np.mean([effects[f"noise{k}"] for k in range(5)], axis=0)
        tests = {"remainder_vs_noise": stat(sign * (effects["remainder"] - noise), True)}
        for site in report["selected"]:
            tests[site] = stat(sign * (effects["remainder"] - effects[site]), True)
        mlp = effects["11"] - effects["10"]
        initial[side] = np.asarray([np.subtract(*row["sides"][side]["arms"]["full"]["logits"][0])
                                    - np.subtract(*row["sides"][side]["arms"]["sham"]["logits"][0])
                                    for row in rows])
        damping[side] = -sign * mlp
        tests["B32_MLP_damping"] = stat(-sign * mlp, True)
        tests["B32_interaction"] = stat(mlp - effects["01"], True)
        by_variant = {}
        for key, values in {"mlp_change": mlp, "remainder": effects["remainder"],
                            "B23MLP_change": effects["B23MLP"] - effects["remainder"]}.items():
            by_variant[key] = values.reshape(24, 4).mean(axis=0).tolist()
        delta = logits["11"] - logits["10"]
        pair_effects = {"/".join(cases[i]["cells"][side]["candidates"]): float(mlp[i:i + 12].mean())
                        for i in range(0, 96, 12)}
        leave_one_out = {pair: float((8 * mlp.mean() - effect) / 7) for pair, effect in pair_effects.items()}
        output[side] = dict(outcomes=outcomes, tests=tests, by_variant=by_variant,
                            mlp_by_pair=pair_effects, mlp_leave_one_pair_out=leave_one_out,
                            mlp_gold=stat(delta[:, 0]), mlp_alternative=stat(delta[:, 1]),
                            mlp_choice_changes=int((correct["11"] != correct["10"]).sum()),
                            mlp_mass_change=stat(np.array([s["11"]["mass"] - s["10"]["mass"] for s in scores])))
    for test, p in zip(family, adjusted_holm([t["p"] for t in family]), strict=True):
        test["p_holm"] = float(p)
    matched = (initial["conflict"] > 0) & (initial["agreement"] < 0)
    matched &= abs(initial["conflict"] + initial["agreement"]) <= .02
    sensitivity = {}
    for name, mask in (("matched", matched), ("excluding_on_off", matched & np.array([
            c["cells"]["conflict"]["candidates"] != ["on", "off"] for c in cases]))):
        keep = mask.reshape(24, 4)
        counts = keep.sum(axis=1)
        sensitivity[name] = dict(variants=int(mask.sum()), originals=int((counts > 0).sum()))
        for side in CONDITIONS:
            sums = (damping[side].reshape(24, 4) * keep).sum(axis=1)
            sensitivity[name][side] = float((sums[counts > 0] / counts[counts > 0]).mean())
    return dict(report_sha256=digest(root / "report.json"), originals=24, variants=96, sensitivity=sensitivity,
                variant_order=["00", "01", "10", "11"], directions=output)


if __name__ == "__main__":
    root = Path("outputs/phase22/iip/r22-3-cd")
    results = analyze(root)
    write(root / "paired-analysis.json", results)
    for side, data in results["directions"].items():
        print(side, data["mlp_choice_changes"], data["by_variant"])
        for name, test in data["tests"].items():
            print(name, *(round(x, 6) for x in (test["mean"], *test["ci95"], test["p_holm"])))
        for name in ("sham", "full", "axis", "remainder", "10"):
            print(name, data["outcomes"][name])
