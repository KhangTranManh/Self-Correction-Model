"""Write a combined discovery report from the verified I1 and I2 run artifacts."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

from ..conflict_map.design import PAIRS, digest, read, write
from .i1_report import interval_text


def render(original, filler, i2, pairs):
    lines = ["# Phase 20 v1.2 discovery follow-up", "", "Pythia 6.9B at 143k, frozen, on Colab L4.", "",
             "## I1 neutral context", "", "The original G0 decision remains below threshold. F2 is a matched sensitivity check on the same discovery originals.", "",
             "| Condition | Accuracy % (95% CI) |", "| --- | ---: |"]
    conditions = [(name, original["conditions"][arm]["accuracy"]) for name, arm in (("Conflict A", "A"), ("Archive F", "F"), ("Fresh G", "G"), ("Oracle O", "O"))]
    conditions.append(("Museum F2", filler["F2"]["accuracy"]))
    lines.extend(f"| {name} | {interval_text(values, 100)} |" for name, values in conditions)
    original_identity = original["identity_contrasts"]["D-A"]["accuracy"]
    lines.extend(["", f"Original matched F − A in points was {interval_text(original['matched_conflict_F-A'], 100)}. "
                  f"The original D − A accuracy contrast was {interval_text(original_identity, 100)} after correction.", "",
                  "| Follow-up contrast | Accuracy difference in points | Logit-margin difference |", "| --- | ---: | ---: |"])
    for name, result in filler["accuracy"].items():
        lines.append(f"| {name} | {interval_text(result, 100)} | {interval_text(filler['logit_margin'][name])} |")
    lines.extend(["", "The three follow-up contrasts use corrected intervals within each metric. Comparing either neutral arm with fresh G changes both the amount and the content of the earlier text.", "",
                  "| Answer pair | A % | F % | F2 % | G % |", "| --- | ---: | ---: | ---: | ---: |"])
    for name, record in pairs.items():
        values = " | ".join(f"{100 * record[arm] / record['rows']:.2f}" for arm in ("A", "F", "F2", "G"))
        lines.append(f"| {name} | {values} |")
    tune = i2["lens"]["tune"]
    lines.extend(["", "## I2 pre-answer readout", "", f"{i2['rows']:,} rows from {i2['originals']} train and tune originals. The output records the full-vocabulary candidate probabilities and lens logits at all 33 residual states. "
                  f"The maximum difference in final-state lens parity was {i2['max_lens_parity_delta']:.4f} logit.", "",
                  "| State | Tune agreement accuracy % | Matched neutral % | Tune conflict accuracy % | Matched neutral % |", "| --- | ---: | ---: | ---: | ---: |"])
    for state in i2["runtime"]["role_states"]:
        values = " | ".join(f"{100 * tune[kind][arm]['accuracy'][state]:.2f}" for kind in ("agreement", "conflict") for arm in ("rule", "matched_neutral"))
        lines.append(f"| {state} | {values} |")
    order = i2["order_diagnostic"]["tune"]
    lines.extend(["", f"In a post-hoc position check of tune conflict prompts, current-rule accuracy was {100 * order['current_first_accuracy']:.2f}% "
                  f"with the current rule first and {100 * order['current_last_accuracy']:.2f}% with it last. "
                  f"Reordering produced the pattern predicted by following the last rule in {order['consistent_with_last_rule']} of {order['matched_pairs']} pairs. "
                  f"Both orders were answered correctly in {order['both_correct']} pairs.", "",
                  "Probe directions were fitted on train and evaluated on tune. The table uses only the conflict slice. The full JSON contains all saved states and controls.", "",
                  "| Probe and span | State 0 % | State 32 % | Lexical % | Position % | Permutation 95th percentile at state 32 % |", "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for name, result in i2["probes"].items():
        entries = [result[key]["conflict"]["balanced_accuracy"] for key in ("state_0", "state_32", "lexical", "position")]
        entries.append(result["state_32"]["conflict"]["random_label_95th_percentile"])
        values = " | ".join(f"{100 * item:.2f}" for item in entries)
        lines.append(f"| `{name}` | {values} |")
    lines.extend(["", "The I1 independent confirmation and I2 held-out probes and generation tests are pending. I3, I4, and I8 remain gated. I9 remains at the observation design stage.", "",
                  "[Original I1 report](../i1-pilot-v1/verified-results/report.md) · [F2 paired CSV](i1/filler-behavior.csv) · [I2 discovery data](i2-discovery.json) · [I2 chart](i2-discovery.png) · [Run log](run.log) · [File checksums](SHA256SUMS)"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    args = parser.parse_args()
    root = args.base / "v1.2-followup"
    original = args.base / "i1-pilot-v1" / "verified-results" / "report.json"
    filler = root / "i1" / "filler-report.json"
    discovery = root / "i2-discovery.json"
    pairs = defaultdict(Counter)
    with (root / "i1" / "filler-behavior.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            pair = "/".join(PAIRS[int(row["item_id"].split("-")[1]) - 1])
            pairs[pair]["rows"] += 1
            for arm in ("A", "F", "F2", "G"):
                pairs[pair][arm] += row[f"{arm}_prediction"] == row["F2_gold"]
    (root / "summary.md").write_text(render(read(original), read(filler), read(discovery), pairs), encoding="utf-8", newline="\n")
    write(root / "summary.json", {"inputs_sha256": {p.name: digest(p) for p in (original, filler, discovery)}, "by_answer_pair": dict(pairs)})
    print(f"Saved {root / 'summary.md'}")


if __name__ == "__main__":
    main()
