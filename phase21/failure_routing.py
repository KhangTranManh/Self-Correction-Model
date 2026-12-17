"""Separate routing and normalized signed value terms in archived traces."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from phase20.conflict_map.design import write

from .component_trace import BLOCKS, OBSERVED_HEADS, RELATIONS, ROLES
from .join_signal_trace import GROUPS, key, loss_group
from .report_clause_access import load_run
from .report_component_trace import load, orient, write_csv
from .signal_failures import THRESHOLDS, characterize


TOKENS = ("selected_match", "selected_other", "competing_match", "competing_other")
MIN_ATTENTION = 1e-8
COMPARISONS = {
    "named_conflict_minus_agreement": (("pointer", "agreement"), ("pointer", "conflict")),
    "quoted_conflict_minus_agreement": (("balanced_quotes", "agreement"), ("balanced_quotes", "conflict")),
    "quote_rescue_under_conflict": (("pointer", "conflict"), ("balanced_quotes", "conflict")),
}


def conditional_mean(values, original_rows, valid):
    # Give the same weight to each represented original at each site.
    means = []
    for rows in original_rows.values():
        mask = valid[rows]
        counts = mask.sum(axis=0)
        sums = np.where(mask, values[rows], 0).sum(axis=0, dtype=np.float64)
        means.append(np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0))
    stack = np.stack(means)
    support = np.isfinite(stack).sum(axis=0)
    combined = np.divide(np.nansum(stack, axis=0), support, out=np.zeros_like(stack[0]), where=support > 0)
    return combined, support


def decompose(attention_before, attention_after, write_before, write_after):
    valid = (attention_before >= MIN_ATTENTION) & (attention_after >= MIN_ATTENTION)
    before = np.divide(write_before, attention_before, out=np.zeros_like(write_before), where=valid)
    after = np.divide(write_after, attention_after, out=np.zeros_like(write_after), where=valid)
    routing = (attention_after - attention_before) * (after + before) * .5
    value = (attention_after + attention_before) * (after - before) * .5
    difference = write_after - write_before
    residual = np.where(valid, routing + value - difference, 0.)
    return valid, difference, routing, value, float(np.abs(residual).max())


def summarize(rows, traces, arrays, tuned_states):
    source = {row["row_id"]: row for row in rows}
    by_setting = {key(row): i for i, row in enumerate(traces)}
    sign = np.asarray([1 - 2 * row["gold_index"] for row in traces])
    filtered_roles = [ROLES.index(role) for role in TOKENS]
    mass = arrays["role_mass"][..., filtered_roles].astype(float)
    writes = orient(arrays["role_write"][..., filtered_roles, :], sign)
    groups = defaultdict(list)
    for row in traces:
        if (row["cue"], row["relation"]) == ("pointer", "conflict"):
            entry = characterize(source[row["row_id"]], tuned_states, THRESHOLDS[0])
            groups[loss_group(entry)].append(row)
    results, counts, worst = [], {}, 0.
    for category in GROUPS:
        anchors = groups[category]
        originals = defaultdict(list)
        for i, row in enumerate(anchors):
            originals[row["item_id"]].append(i)
        counts[category] = {"rows": len(anchors), "originals": len(originals), "answer_pairs": len({r["pair"] for r in anchors})}
        for comparison, (before, after) in COMPARISONS.items():
            i0 = [by_setting[(*key(r)[:2], *before)] for r in anchors]
            i1 = [by_setting[(*key(r)[:2], *after)] for r in anchors]
            valid, difference, routing, value, error = decompose(mass[i0], mass[i1], writes[i0], writes[i1])
            worst = max(worst, error)
            quantities = {"attention_before": mass[i0], "attention_after": mass[i1],
                          "margin_write_before": writes[i0], "margin_write_after": writes[i1],
                          "delta_margin_write": difference, "routing_term": routing, "normalized_value_term": value}
            qk_available = comparison != "quote_rescue_under_conflict"
            if qk_available:
                qk = arrays["qk"][np.asarray(i1) // len(RELATIONS)][..., filtered_roles]
                quantities.update(query_score_term=qk[:, 0], key_score_term=qk[:, 1])
            summarized = {name: conditional_mean(values, originals, valid)[0] for name, values in quantities.items()}
            _, original_support = conditional_mean(difference, originals, valid)
            row_support = valid.sum(axis=0)
            for b, block in enumerate(BLOCKS):
                for h in range(OBSERVED_HEADS):
                    for k, token in enumerate(TOKENS):
                        site = (b, h, k)
                        support = int(original_support[site])
                        values = {name: float(value[site]) if support else None for name, value in summarized.items()}
                        if not qk_available:
                            values.update(query_score_term=None, key_score_term=None)
                        results.append({"group": category, "comparison": comparison, "block": block, "head": h,
                                        "token_role": token, "rows": int(row_support[site]), "originals": support, **values})
    return results, counts, worst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("clause-run", "trace", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    rows, identity, _ = load_run(args.clause_run)
    traces, arrays, _, trace_identity = load(args.trace, args.clause_run / "manifest.json")
    if (identity["manifest_sha256"] != trace_identity["clause_manifest_sha256"]
            or identity["weights"] != trace_identity["weights"]):
        raise ValueError("Candidate data and traces came from different runs")
    results, counts, worst = summarize(rows, traces, arrays, identity["tuned_lens"]["states"])
    if worst > 1e-8:
        raise ValueError(f"The finite routing/value split differs from the observed write by {worst}")
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "per-role-effects.csv", results)
    landmarks = [r for r in results if (r["block"], r["head"]) in ((9, 11), (11, 1), (15, 18), (18, 21), (20, 25))]
    write(args.output / "summary.json", {"manifest_sha256": identity["manifest_sha256"], "groups": counts,
                                         "min_attention": MIN_ATTENTION, "decomposition_max_error": worst,
                                         "landmarks": landmarks})
    print(f"Computed {len(results):,} head and token-role summaries. Maximum reconstruction error {worst:.2g}.")


if __name__ == "__main__":
    main()
