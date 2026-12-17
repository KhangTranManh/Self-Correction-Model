"""Render the Phase 22 closeout from verified discovery and confirmation scores."""

from pathlib import Path

import numpy as np

from phase20.conflict_map.design import digest, read, write
from .pathway import verified_rows
from .trajectory import CONDITIONS


ROOT = Path("outputs/phase22/iip")


def interval(entry, key="ci95", scale=1):
    low, high = entry[key]
    return f"{scale * entry['mean']:+.4f} [{scale * low:+.4f}, {scale * high:+.4f}]"


def verified(run):
    root = ROOT / run
    for line in (root / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ")
        if digest(root / name) != checksum:
            raise ValueError(name)
    plan = read(root / "manifest.json")
    if plan["collector_sha256"] != digest(Path(__file__).with_name("pathway.py")):
        raise ValueError("Collector changed")
    if plan["confirmation"] and plan["analysis_sha256"] != digest(Path(__file__).with_name("pathway_report.py")):
        raise ValueError("Analysis changed")
    rows, identity = verified_rows(root, plan)
    analysis = read(root / "analysis.json")
    if identity != analysis["identity"] or len(rows) != analysis["variants"]:
        raise ValueError("Analysis identity mismatch")
    return analysis, rows


def endpoint_counts(rows, side):
    def effect(record):
        arms = record["sides"][side]["arms"]
        delta = np.subtract(arms["swap"]["logits"], arms["native"]["logits"])
        return delta[:, 0] - delta[:, 1]

    values = np.array([effect(row) for row in rows])
    before, after = values[:, 0], values[:, -1]
    return dict(smaller=int((abs(after) < abs(before)).sum()), equal=int((abs(after) == abs(before)).sum()),
                larger=int((abs(after) > abs(before)).sum()), reversal=int((after * before < 0).sum()))


def plot_confirmation(root, rows, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .pathway import STATES

    names = list(dict.fromkeys(r["item_id"] for r in rows))
    pairs = ["/".join(c["cells"]["conflict"]["candidates"])
             for c in read(root / "manifest.json")["cases"][::64]]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for side, color, shift in (("conflict", "#006d77", -.13), ("agreement", "#b64d17", .13)):
        trajectories = []
        for name in names:
            arms = [row["sides"][side]["arms"] for row in rows if row["item_id"] == name]
            diff = np.array([np.subtract(a["swap"]["logits"], a["native"]["logits"]) for a in arms])
            trajectories.append((diff[..., 0] - diff[..., 1]).mean(axis=0))
        mean = np.mean(trajectories, axis=0)
        left.plot(STATES, mean, "o-", color=color, lw=2, label=side.title())
        values = summary["directions"][side]["tests"]["B31_clamp"]["by_pair"]
        right.scatter(values, np.arange(8) + shift, color=color, s=35)
    left.axhline(0, color="#677583", lw=.8)
    left.set(xticks=STATES, xlabel="State after block", ylabel="Swap minus native (logits)")
    left.legend(frameon=False)
    right.axvline(0, color="#677583", lw=.8)
    right.set(yticks=range(8), yticklabels=pairs, xlabel="Clamped minus natural swap (logits)")
    right.invert_yaxis()
    for ax, title in ((left, "B18H21 swap across measured states"), (right, "B31 MLP clamp by answer pair")):
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.18)
    fig.suptitle("Independent confirmation  /  32 originals · 512 matched sets", fontsize=15, weight="bold")
    fig.savefig(root / "confirmation.png", dpi=170)
    plt.close(fig)


def render():
    discovery, old = verified("r22-3-i")
    confirmation, fresh = verified("r22-4")
    if {r["item_id"] for r in old}.intersection(r["item_id"] for r in fresh):
        raise ValueError("Overlapping cohorts")
    root = ROOT / "r22-4"
    plot_confirmation(root, fresh, confirmation)
    gates = confirmation["gates"]
    lines = [
        "# Phase 22 closeout",
        "",
        "Pythia 6.9B, step 143,000. We changed the output of B18H21 at the final query position with "
        "frozen weights. The discovery and confirmation samples contain 24 and 32 distinct originals respectively. "
        "All intervals group variants by original and resample within answer pair.",
        "",
        "## 22I · Discovery",
        "",
        "Each entry is a change in final correct-minus-alternative margin. The clamp restores the native MLP "
        "write on a swapped pass. Transfer puts the induced write on a native pass. A joint interaction subtracts "
        "both single-clamp effects from the joint effect. A nonzero interaction alone cannot establish a directed path.",
        "",
        "| Contrast | Conflict [95% CI] | Agreement [95% CI] | Holm p, conflict / agreement |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, value in discovery["directions"]["conflict"]["tests"].items():
        if "p_holm" in value:
            other = discovery["directions"]["agreement"]["tests"][key]
            lines.append(f"| {key.replace('_', ' ')} | {interval(value)} | {interval(other)} "
                         f"| {value['p_holm']:.5f} / {other['p_holm']:.5f} |")
    lines.extend(["", "## 22F · Independent confirmation", "",
                  "![Independent confirmation results](confirmation.png)", "",
                  "All 512 matched sets were retained. The swap uses agreement as donor for conflict and "
                  "conflict as donor for agreement. Positive effects favor the correct token.", "",
                  "| Measurement | Conflict [95% CI] | Agreement [95% CI] |", "| --- | ---: | ---: |"])
    for key in ("anchor", "anchor_vs_noise", "attenuation", "B31_local", "B31_clamp", "B31_vs_noise"):
        values = [confirmation["directions"][side]["tests"][key] for side in CONDITIONS]
        lines.append(f"| {key.replace('_', ' ')} | {interval(values[0])} | {interval(values[1])} |")
    counts = {}
    for side in CONDITIONS:
        counts[side] = c = endpoint_counts(fresh, side)
        delta = confirmation["directions"][side]["outcomes"]["swap"]["final"]
        lines.extend(["", f"With {side} as recipient the S32 effect was {interval(delta)}. Absolute influence "
                      f"decreased in {c['smaller']} variants, stayed equal in {c['equal']} and increased in "
                      f"{c['larger']}. Sign reversals occurred in {c['reversal']} variants."])
    lines.extend(["", "### Primary conflict tests", "",
                  "Intervals below use a Bonferroni adjustment for two contrasts. Holm p values use 100,000 "
                  "paired sign flips. The on/off exclusion is a descriptive sensitivity check.", ""])
    for key in ("B31_clamp", "B31_vs_noise"):
        entry = confirmation["directions"]["conflict"]["tests"][key]
        lines.append(f"- {key.replace('_', ' ')} gave {interval(entry, 'simultaneous_ci')} logit, "
                     f"adjusted p = {entry['p_holm']:.5f}. Excluding on/off gave {entry['without_on_off']:+.4f}.")
    lines.extend(["", "### Accuracy and preservation", "",
                  "Counts are out of 512 per condition. Fixes, harms and changes compare the combined B18H21 "
                  "swap and B31 clamp with native. Ties use original candidate order. Agreement is a reverse "
                  "stress test. The shorter single-rule prompt retains the selected rule, pointer and query.", "",
                  "| Condition | Native | Swap | Swap + clamp | Fixes / harms | Δ accuracy, pp [95% CI] | Δ margin |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for side, data in confirmation["directions"].items():
        outcomes = data["outcomes"]
        arm = outcomes["B31"]
        lines.append(f"| {side} | {outcomes['native']['correct']} | {outcomes['swap']['correct']} | "
                     f"{arm['correct']} | {arm['fixes']} / {arm['harms']} | "
                     f"{interval(arm['accuracy_change'], scale=100)} | {arm['final']['mean']:+.4f} |")
    lines.extend(["", "### Incremental effect of the B31 clamp", "",
                  "These counts compare the combined intervention with the head swap alone.", "",
                  "| Recipient | Additional fixes | Additional harms | Ties, native / swap / combined |",
                  "| --- | ---: | ---: | ---: |"])
    for side, data in confirmation["directions"].items():
        changes = []
        for row in fresh:
            arms = row["sides"][side]["arms"]
            choices = []
            for key in ("swap", "B31"):
                a, b = arms[key]["logits"][-1]
                choices.append(int(a > b or (a == b and row["gold_index"] == 0)))
            changes.append(choices[1] - choices[0])
        ties = " / ".join(str(data["outcomes"][key]["ties"]) for key in ("native", "swap", "B31"))
        lines.append(f"| {side} | {changes.count(1)} | {changes.count(-1)} | {ties} |")
    lines.extend(["", "## Decision log", "",
                  "The B31 hypothesis was chosen from 22G/H before confirmation scoring. The power review "
                  "estimated 92% power for the clamp versus sham under the discovery effect and variance. "
                  "With 32 independent units even zero harmed originals allows a one-sided 95% upper bound "
                  "of 8.94% on the probability of any harm per original. Preservation is underpowered for "
                  "the prespecified two-point tolerance.", ""])
    for name, value in gates.items():
        decision = ("passed" if value else "failed") if isinstance(value, bool) else value
        lines.append(f"- {name.title()} {decision}.")
    lines.extend(["", "These results concern a temporary perturbation on synthetic rules at one checkpoint. "
                  "A change in swap strength does not establish intent, selective suppression of correct "
                  "answers, or preservation in deployment.", "",
                  "[Locked design](lock.md) · [Analysis](analysis.json) · [All measurements](mediation.csv) "
                  "· [Discovery analysis](../r22-3-i/analysis.json)"])
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    write(root / "decision-log.json", dict(gates=gates, counts=counts, power=read(root / "audit.json")["power"],
                                            discovery=digest(ROOT / "r22-3-i/analysis.json"),
                                            confirmation=digest(root / "analysis.json")))
    for folder in (root, ROOT / "r22-3-i"):
        names = ["analysis.json", "mediation.csv", "lock.md"]
        if folder == root:
            names.extend(["report.md", "decision-log.json", "audit.json", "confirmation.png"])
        (folder / "ANALYSIS_SHA256SUMS").write_text("".join(
            f"{digest(folder / name)}  {name}\n" for name in names), encoding="utf8", newline="\n")
    print(gates)


if __name__ == "__main__":
    render()
