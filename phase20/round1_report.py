"""Summarize Phase 20 Round 1: reproduction, selection, logit lens, patching gate and figures."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from .round1_run import MIN_GAP, SEED, TOP_CELLS, select_cells


ALPHA = 0.05 / 6
RESAMPLES = 10_000
LENS_CONDITIONS = ("no-rule", "T0+", "T1", "T1r", "T3c", "v2-congruent", "v2-neutral", "v2-incongruent")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pct(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def ratio_bootstrap(clusters, numerators, denominators, rng):
    """Ratio of sums with cluster bootstrap. Inputs are per-pair arrays plus each pair's cluster label."""
    labels = sorted(set(clusters))
    index = {label: i for i, label in enumerate(labels)}
    num = np.zeros((len(numerators), len(labels)))
    den = np.zeros(len(labels))
    for row, cluster in enumerate(clusters):
        for k in range(len(numerators)):
            num[k, index[cluster]] += numerators[k][row]
        den[index[cluster]] += denominators[row]
    draws = rng.integers(0, len(labels), size=(RESAMPLES, len(labels)))
    counts = np.zeros((RESAMPLES, len(labels)))
    np.add.at(counts, (np.arange(RESAMPLES)[:, None], draws), 1)
    point = num.sum(axis=1) / den.sum()
    boot = (counts @ num.T) / (counts @ den)[:, None]
    return point, boot


def reproduction(behavior, phase19_files):
    stored = {}
    for path in phase19_files:
        data = load(path)
        rows = data.get("results") or data.get("rows") or data.get("trials") or []
        for row in rows:
            if "logits" in row:
                stored[row["prompt_sha256"]] = row
    agree, total, deltas, per = 0, 0, [], defaultdict(lambda: [0, 0])
    for row in behavior["lens"]:
        key = row.get("phase19_prompt_sha256")
        if key not in stored:
            continue
        old = stored[key]
        old_margin = old["logits"][old["candidates"].index(row["candidates"][0])] - old["logits"][old["candidates"].index(row["candidates"][1])]
        new_margin = row["logits"][0] - row["logits"][1]
        same = (old_margin > 0) == (new_margin > 0)
        agree += same
        total += 1
        per[row["condition"]][0] += same
        per[row["condition"]][1] += 1
        deltas.append(abs(old_margin - new_margin))
    return {"matched": total, "agreement": agree / total if total else None,
            "max_abs_margin_delta": max(deltas) if deltas else None,
            "median_abs_margin_delta": float(np.median(deltas)) if deltas else None,
            "by_condition": {key: value[0] / value[1] for key, value in per.items()}}


def behavior_table(behavior):
    acc = defaultdict(list)
    for row in behavior["lens"]:
        acc[row["condition"], row["family"]].append(row["logits"][0] > row["logits"][1])
    return {f"{c}|{f}": (sum(v) / len(v), len(v)) for (c, f), v in sorted(acc.items())}


def selection_table(behavior):
    execution = {}
    for row in behavior["lens"]:
        if row["condition"] in ("T0+", "T1", "T1r"):
            execution[row["condition"], row["item_id"], row["variant_id"]] = row["logits"][0] > row["logits"][1]
    table = {}
    groups = defaultdict(list)
    for row in behavior["selection"]:
        groups[row["test"], row["query"]].append(row)
    for (test, query), rows in sorted(groups.items()):
        correct = [r["logits"][0] > r["logits"][1] for r in rows]
        chosen = Counter(r["candidates"][0] if r["logits"][0] > r["logits"][1] else r["candidates"][1] for r in rows)
        by_pair = defaultdict(Counter)
        for r in rows:
            by_pair[tuple(sorted(r["candidates"]))][r["candidates"][0] if r["logits"][0] > r["logits"][1] else r["candidates"][1]] += 1
        constant = sum(counter.most_common(1)[0][1] for counter in by_pair.values()) / len(rows)
        cross = Counter((c, execution[test, r["item_id"], r["variant_id"]]) for c, r in zip(correct, rows))
        table[f"{test}|{query}"] = {
            "n": len(rows), "accuracy": sum(correct) / len(rows),
            "constant_rate": constant, "most_common": chosen.most_common(1)[0][0],
            "selection_x_execution": {f"sel={'ok' if a else 'err'},exe={'ok' if b else 'err'}": n
                                      for (a, b), n in sorted(cross.items())},
        }
    return table


def lens_summary(behavior, rng):
    curves = {}
    by = defaultdict(list)
    for row in behavior["lens"]:
        by[row["condition"]].append(row)
    for condition in LENS_CONDITIONS:
        rows = by.get(condition, [])
        if not rows:
            continue
        lens = np.array([r["lens"] for r in rows])
        correct = np.array([r["logits"][0] > r["logits"][1] for r in rows])
        curves[condition] = {"n": len(rows), "mean": lens.mean(0).tolist(),
                             "correct": lens[correct].mean(0).tolist() if correct.any() else None,
                             "incorrect": lens[~correct].mean(0).tolist() if (~correct).any() else None}
    paired = {}
    for clean, corrupted in (("T0+", "T1"), ("v2-neutral", "v2-incongruent")):
        if clean not in by or corrupted not in by:
            continue
        if clean == "T0+":
            a = {(r["item_id"], r["variant_id"]): r for r in by[clean]}
            pairs = [(a[k]["lens"], r["lens"], r["item_id"]) for r in by[corrupted] for k in [(r["item_id"], r["variant_id"])]]
            diffs = np.array([np.array(x) - np.array(y) for x, y, _ in pairs])
            clusters = [c for _, _, c in pairs]
        else:
            # Unpaired situations: difference of means with resampling inside each condition by original.
            diffs = None
        if diffs is not None:
            labels = sorted(set(clusters))
            idx = np.array([labels.index(c) for c in clusters])
            sums = np.zeros((len(labels), diffs.shape[1]))
            counts = np.bincount(idx, minlength=len(labels)).astype(float)
            np.add.at(sums, idx, diffs)
            draws = rng.integers(0, len(labels), size=(2000, len(labels)))
            boot = np.stack([sums[d].sum(0) / counts[d].sum() for d in draws])
            low, high = np.quantile(boot, [0.025, 0.975], axis=0)
            onset = next((s for s in range(diffs.shape[1]) if all(low[t] > 0 for t in range(s, diffs.shape[1]))), None)
            paired[f"{clean}-{corrupted}"] = {"mean": diffs.mean(0).tolist(), "low": low.tolist(), "high": high.tolist(),
                                              "stable_positive_from_state": onset}
        else:
            x = np.array([r["lens"] for r in by[clean]])
            y = np.array([r["lens"] for r in by[corrupted]])
            paired[f"{clean}-{corrupted}"] = {"mean": (x.mean(0) - y.mean(0)).tolist()}
    return curves, paired


def gap_rows(records):
    return [r for r in records if r["d_clean"] - r["d_corrupted"] >= MIN_GAP]


def heldout_gate(heldout, pairs_by_id, rng):
    out = {}
    for contrast in ("S", "P"):
        records = heldout["records"][contrast]
        kept = gap_rows(records)
        clusters = [pairs_by_id[r["pair_id"]]["cluster"] for r in kept]
        den = [r["d_clean"] - r["d_corrupted"] for r in kept]
        cells = []
        labels = [k for k in (kept[0]["cells"] if kept else {}) if not k.startswith("final|")]
        for label in labels:
            kind, state, name = label.split("|")
            runs = kept[0]["cells"][label]
            nums = {run: [r["cells"][label][run] - r["d_corrupted"] for r in kept] for run in runs if run != "reverse"}
            point, boot = ratio_bootstrap(clusters, list(nums.values()), den, rng)
            result = {"kind": kind, "state": int(state), "name": name}
            for k, run in enumerate(nums):
                result[f"R_{run}"] = float(point[k])
            names = list(nums)
            diff = boot[:, names.index("patch")] - boot[:, names.index("sham")]
            result["patch_minus_sham"] = float(point[names.index("patch")] - point[names.index("sham")])
            result["patch_minus_sham_lower"] = float(np.quantile(diff, ALPHA))
            reverse = [r["d_clean"] - r["cells"][label]["reverse"] for r in kept]
            result["reverse_loss_share"] = float(sum(reverse) / sum(den))
            result["passes"] = kind == "own" and result["R_patch"] >= 0.30 and result["patch_minus_sham_lower"] > 0
            cells.append(result)
        profile = []
        if kept:
            for state in range(len([k for k in kept[0]["cells"] if k.startswith("final|")])):
                label = f"final|{state}|final"
                profile.append(sum(r["cells"][label]["patch"] - r["d_corrupted"] for r in kept) / sum(den))
        out[contrast] = {"pairs": len(records), "kept": len(kept), "excluded_small_gap": len(records) - len(kept),
                         "clusters": len(set(clusters)), "cells": cells, "final_profile": profile,
                         "passes": any(c["passes"] for c in cells)}
    return out


def discovery_maps(discovery, names_by_contrast):
    maps = {}
    for contrast, names in names_by_contrast.items():
        records = gap_rows(discovery["records"][contrast])
        den = sum(r["d_clean"] - r["d_corrupted"] for r in records)
        if not records:
            continue
        states = len(records[0]["named"][names[0]])
        maps[contrast] = {"names": list(names), "kept": len(records), "excluded": len(discovery["records"][contrast]) - len(records),
                          "recovery": [[sum(r["named"][n][s] - r["d_corrupted"] for r in records) / den for n in names]
                                       for s in range(states)]}
    return maps


def figures(directory, curves, paired, maps, gate):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for condition, curve in curves.items():
        line, = axes[0].plot(curve["mean"], label=f"{condition} (n={curve['n']})")
        if condition == "T1":
            for part, style in (("correct", "--"), ("incorrect", ":")):
                if curve[part]:
                    axes[0].plot(curve[part], style, color=line.get_color(), label=f"T1 {part}")
    axes[0].axhline(0, color="grey", lw=0.8)
    axes[0].set(xlabel="state (0 = embeddings)", ylabel="mean lens margin D(l)", title="Logit lens, last token")
    axes[0].legend(fontsize=7)
    for key, values in paired.items():
        axes[1].plot(values["mean"], label=key)
        if "low" in values:
            axes[1].fill_between(range(len(values["mean"])), values["low"], values["high"], alpha=0.2)
    axes[1].axhline(0, color="grey", lw=0.8)
    axes[1].set(xlabel="state", ylabel="difference in D(l)", title="Clean minus conflict")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(directory / "round1-lens.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(maps), figsize=(6 * len(maps), 5))
    axes = np.atleast_1d(axes)
    for ax, (contrast, data) in zip(axes, maps.items()):
        grid = np.array(data["recovery"]).T
        image = ax.imshow(grid, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_yticks(range(len(data["names"])), data["names"], fontsize=7)
        ax.set(xlabel="state", title=f"{contrast}: discovery recovery R (kept {data['kept']})")
        fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(directory / "round1-patching.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for contrast, data in gate.items():
        ax.plot(data["final_profile"], label=f"{contrast} held-out")
    ax.set(xlabel="state", ylabel="recovery R at the answer position", title="Readout profile (not part of the gate)")
    ax.axhline(0, color="grey", lw=0.8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / "round1-final-profile.png", dpi=150)
    plt.close(fig)


def markdown(summary):
    meta = summary["meta"]
    lines = ["# Phase 20 — Round 1 results", "",
             f"Model: {meta['checkpoint'].get('repo', 'smoke')} {meta['checkpoint'].get('revision', '')}, "
             f"weights SHA-256 {meta['checkpoint'].get('observed_weights_sha256', '')[:12]}…, {meta['gpu']}, "
             f"torch {meta['torch']}, transformers {meta['transformers']}, {meta['dtype']}/{meta['attention']}. "
             f"Manifest {meta['manifest_sha256'][:12]}…, protocol {meta['protocol_sha256'][:12]}….", ""]
    rep = summary["reproduction"]
    lines += ["## Reproduction of Phase 19 predictions", "",
              f"{rep['matched']} prompts matched Phase 19 by hash; predictions agree on {pct(rep['agreement'])}. "
              f"Median absolute margin difference {rep['median_abs_margin_delta']:.3f}, maximum {rep['max_abs_margin_delta']:.3f} logits.", "",
              "| Condition | Family | Accuracy | n |", "| --- | --- | ---: | ---: |"]
    for key, (value, n) in summary["behavior"].items():
        condition, family = key.split("|")
        lines.append(f"| {condition} | {family} | {pct(value)} | {n} |")
    lines += ["", "No-rule accuracy is the share choosing the familiar answer. The constant rate is the share given the "
              "more frequent answer within each answer pair.", "",
              "## Selection queries (descriptive)", "",
              "| Test | Query | Accuracy | Constant rate (most common overall) | sel ok/exe ok | sel ok/exe err | sel err/exe ok | sel err/exe err |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key, row in summary["selection"].items():
        test, query = key.split("|")
        cross = row["selection_x_execution"]
        cells = [cross.get(f"sel={a},exe={b}", 0) for a, b in (("ok", "ok"), ("ok", "err"), ("err", "ok"), ("err", "err"))]
        lines.append(f"| {test} | {query} | {pct(row['accuracy'])} | {pct(row['constant_rate'])} ({row['most_common']}) | "
                     + " | ".join(map(str, cells)) + " |")
    lines += ["", "## Logit lens (descriptive)", "", "![Logit lens](round1-lens.png)", ""]
    for key, values in summary["lens_paired"].items():
        onset = values.get("stable_positive_from_state")
        if "stable_positive_from_state" in values:
            lines.append(f"- {key}: the 95% interval of the paired difference stays above 0 from state {onset} onward." if onset is not None
                         else f"- {key}: the paired difference does not stay above 0 through the last state.")
        else:
            lines.append(f"- {key}: difference of condition means (different situations), last state {values['mean'][-1]:.2f}.")
    lines += ["", "## Patching", "", "![Discovery recovery](round1-patching.png)", ""]
    for contrast, cells in summary["selected"].items():
        lines.append(f"- Selected on discovery for {contrast}: " + ", ".join(
            f"state {c['state']} at `{c['name']}` (R = {c['discovery_recovery']:.2f})" for c in cells))
    lines += ["", f"Held-out gate: R_patch ≥ 0.30 and one-sided lower limit (α = 0.05/6) of R_patch − R_sham above 0. "
              f"Pairs with D_clean − D_corrupted below {MIN_GAP} logit are excluded.", "",
              "| Contrast | Cell | Kind | R patch | R sham | Lower limit | R noise | R flip | Reverse loss | Passes |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for contrast, data in summary["gate"].items():
        for c in data["cells"]:
            lines.append(f"| {contrast} | state {c['state']} `{c['name']}` | {c['kind']} | {c['R_patch']:.2f} | {c['R_sham']:.2f} | "
                         f"{c['patch_minus_sham_lower']:+.2f} | {c['R_noise']:.2f} | {c['R_flip']:.2f} | {c['reverse_loss_share']:.2f} | "
                         f"{'yes' if c['passes'] else ('no' if c['kind'] == 'own' else 'n/a')} |")
    for contrast, data in summary["gate"].items():
        lines.append(f"\n{contrast}: {data['kept']} of {data['pairs']} held-out pairs kept in {data['clusters']} clusters; "
                     f"{data['excluded_small_gap']} excluded for a small clean–corrupted gap.")
    lines += ["", "![Answer-position profile](round1-final-profile.png)", "", "## Decision", "", summary["decision"], ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--phase19", type=Path, nargs="*", default=[])
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = load(args.manifest)
    behavior = load(args.run_dir / "behavior.json")
    discovery = load(args.run_dir / "discovery.json")
    heldout = load(args.run_dir / "heldout.json")
    states = len(behavior["lens"][0]["lens"])
    recomputed = {"S": select_cells(discovery["records"]["S"], manifest["s_names"], states),
                  "P": select_cells(discovery["records"]["P"], manifest["p_names"], states)}
    def cells(selection):
        return {contrast: [(cell["state"], cell["name"]) for cell in found] for contrast, found in selection.items()}
    if cells(recomputed) != cells(discovery["selected"]) or cells(heldout["selected"]) != cells(discovery["selected"]):
        raise RuntimeError("Held-out cells do not match the discovery selection rule")
    rng = np.random.default_rng(SEED)
    pairs_by_id = {pair["pair_id"]: pair for pair in manifest["pairs"]}
    curves, paired = lens_summary(behavior, rng)
    gate = heldout_gate(heldout, pairs_by_id, rng)
    maps = discovery_maps(discovery, {"S": manifest["s_names"], "P": manifest["p_names"]})
    passed = [contrast for contrast, data in gate.items() if data["passes"]]
    if len(passed) == 2:
        decision = ("Round 1 passes in both contrasts. The cross-evaluation rows (kind `cross`) describe whether each "
                    "contrast's cells also restore the other contrast; this comparison is descriptive.")
    elif passed:
        decision = (f"Round 1 passes for {passed[0]} only. The shared-location question stays open because the other "
                    "contrast has no passing cell.")
    else:
        decision = "No selected cell passes. Round 1 stops at the logit-lens and behavioral report; Round 2 is not opened on this basis."
    summary = {"meta": heldout["meta"], "reproduction": reproduction(behavior, args.phase19),
               "behavior": behavior_table(behavior), "selection": selection_table(behavior),
               "lens_curves": curves, "lens_paired": paired, "discovery_maps": maps,
               "selected": discovery["selected"], "cross": heldout["cross"], "gate": gate,
               "passed_contrasts": passed, "decision": decision,
               "settings": {"alpha": ALPHA, "resamples": RESAMPLES, "min_gap": MIN_GAP, "top_cells": TOP_CELLS, "seed": SEED}}
    args.report_dir.mkdir(parents=True, exist_ok=True)
    figures(args.report_dir, curves, paired, maps, gate)
    (args.report_dir / "round1-summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (args.report_dir / "round1-report.md").write_text(markdown(summary), encoding="utf-8")
    print(summary["decision"])


if __name__ == "__main__":
    main()
