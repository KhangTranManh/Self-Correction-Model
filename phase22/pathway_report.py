"""Locked original-level tests for 22I discovery and 22F confirmation."""

import argparse
import csv
from pathlib import Path

import numpy as np

from phase20.conflict_map.design import digest, read, write
from .pathway import SITES, STATES, verified_rows
from .trajectory import CONDITIONS
from .trajectory_report import adjusted_holm


def analyze(root):
    plan = read(root / "manifest.json")
    confirm = plan["confirmation"]
    if confirm and digest(Path(__file__)) != plan["analysis_sha256"]:
        raise ValueError("Confirmation analysis has changed")
    rows, identity = verified_rows(root, plan)
    if identity != read(root / "report.json"):
        raise ValueError("Report identity changed")
    count, variants = (32, 16) if confirm else (24, 4)
    original = list(dict.fromkeys(r["item_id"] for r in rows))
    groups = [[i for i, r in enumerate(rows) if r["item_id"] == name] for name in original]
    if len(groups) != count or any(len(group) != variants for group in groups):
        raise ValueError("Unexpected original coverage")
    pair = np.array([rows[g[0]]["pair"] for g in groups])
    rng = np.random.default_rng(22)
    draws = np.concatenate([rng.choice(np.flatnonzero(pair == i), (10000, count // 8)) for i in range(8)], axis=1)
    signs = rng.choice((-1., 1.), (100000, count))
    family = []

    def stat(values, test=False):
        means = values[groups].mean(axis=1)
        samples = means[draws].mean(axis=1)
        estimate = means.mean()
        out = dict(mean=float(estimate), ci95=np.quantile(samples, [.025, .975]).tolist(),
                   by_pair=[float(means[pair == i].mean()) for i in range(8)],
                   without_on_off=float(means[pair != 3].mean()))
        if test:
            null = (signs * means).mean(axis=1)
            out["p"] = (1 + int((abs(null) >= abs(estimate) - 1e-12).sum())) / (1 + len(null))
            family.append((out, samples))
        return out

    cases = {c["id"]: c for c in plan["cases"]}
    gold = np.array([r["gold_index"] for r in rows])
    summary = {}
    for side in rows[0]["sides"]:
        arms = [r["sides"][side]["arms"] for r in rows]
        if any(a.keys() != arms[0].keys() for a in arms):
            raise ValueError("Missing intervention")
        logits = {k: np.asarray([a[k]["logits"] for a in arms]) for k in arms[0]}
        margins = {k: v[..., 0] - v[..., 1] for k, v in logits.items()}
        correct = {k: ((m[:, -1] > 0) | ((m[:, -1] == 0) & (gold == 0))).astype(int) for k, m in margins.items()}
        effects = {k: v - margins["native"] for k, v in margins.items()}
        outcomes = {}
        for name, v in effects.items():
            acc = correct[name] - correct["native"]
            outcomes[name] = dict(final=stat(v[:, -1]), correct=int(correct[name].sum()),
                                  accuracy_change=stat(acc), fixes=int((acc > 0).sum()), harms=int((acc < 0).sum()),
                                  ties=int((margins[name][:, -1] == 0).sum()))
        tests = {}
        if side in CONDITIONS:
            if np.any(effects["sham"]):
                raise ValueError("Nonzero sham")
            tests["anchor"] = stat(effects["swap"][:, 0])
            tests["attenuation"] = stat(effects["swap"][:, -1] - effects["swap"][:, 0])
            if confirm:
                tests["anchor_vs_noise"] = stat(effects["swap"][:, 0] - effects["head_noise"][:, 0])
            for block in ((31,) if confirm else SITES):
                key = f"B{block}"
                if np.any(effects[key + "_self"]):
                    raise ValueError("Nonzero self-clamp")
                delta = effects[key] - effects["swap"] - effects[key + "_self"]
                noises = [v for k, v in effects.items() if k.startswith(key + "_noise")]
                if len(noises) != (1 if confirm else 3):
                    raise ValueError("Wrong noise count")
                primary = not confirm or side == "conflict"
                tests[key + "_local"] = stat(delta[:, STATES.index(block)])
                tests[key + "_clamp"] = stat(delta[:, -1], primary)
                tests[key + "_vs_noise"] = stat((effects[key] - np.mean(noises, axis=0))[:, -1], primary)
                if not confirm:
                    tests[key + "_transfer"] = stat(effects[key + "_transfer"][:, -1], True)
            if not confirm:
                for block in (20, 23):
                    key = f"B{block}"
                    interaction = effects[key + "_B31"] - effects[key] - effects["B31"] + effects["swap"]
                    tests[key + "_B31_interaction"] = stat(interaction[:, -1], True)
        summary[side] = dict(outcomes=outcomes, tests=tests)
    for (entry, samples), p in zip(family, adjusted_holm([e["p"] for e, _ in family]), strict=True):
        tail = .025 / len(family)
        entry.update(p_holm=float(p), simultaneous_ci=np.quantile(samples, [tail, 1 - tail]).tolist())
    gates = {}
    if confirm:
        tests = summary["conflict"]["tests"]
        gates["anchor"] = bool(tests["anchor"]["mean"] >= .1 and tests["anchor"]["ci95"][0] > 0
                               and tests["anchor_vs_noise"]["ci95"][0] > 0
                               and summary["agreement"]["tests"]["anchor"]["mean"] < 0)
        gates["attenuation"] = bool(tests["attenuation"]["mean"] <= -.1 and tests["attenuation"]["ci95"][1] < 0)
        gates["mechanism"] = all(e["p_holm"] < .05 and e["simultaneous_ci"][0] > 0 for e, _ in family)
        gates["preservation"] = "inconclusive"
        for side in ("single", "neutral", "agreement"):
            arm = summary[side]["outcomes"]["B31"]
            if arm["accuracy_change"]["ci95"][1] < -.02:
                gates["preservation"] = "failed"
    write(root / "analysis.json", dict(originals=count, variants=len(rows), identity=identity,
                                       directions=summary, gates=gates, family=len(family)))
    with (root / "mediation.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("original", "variant", "pair", "recipient", "receiver_id", "source_id", "arm",
                         "observation", "mapping", "state", "gold_logit", "alternative_logit", "margin",
                         "final_mass", "norm", "seed", "final_correct", "checkpoint", "dtype"))
        for row in rows:
            case = cases[row["id"]]
            for side, result in row["sides"].items():
                cell = case["cells"][side]
                for key, data in result["arms"].items():
                    final = data["logits"][-1]
                    correct = final[0] > final[1] or (final[0] == final[1] and row["gold_index"] == 0)
                    for state, (a, b) in zip(STATES, data["logits"], strict=True):
                        writer.writerow((row["item_id"], row["id"], row["pair"], side, cell["row_id"],
                                         case["cells"][result["donor"]]["row_id"], key, cell["settings"][2],
                                         cell["gold_index"] ^ cell["settings"][2], state, a, b, a - b, data["mass"],
                                         data.get("norm", 0), data.get("seed"), int(correct), plan["model"]["commit"],
                                         identity["identity"]["dtype"]))
    print(count, "originals", len(family), "tests", gates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    analyze(parser.parse_args().run)
