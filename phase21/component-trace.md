# Head and MLP tracing for clause access

The trace uses 24 of the 32 originals from the completed clause-access diagnostic, with three originals per answer pair. Selection alternates which member of each four-original group is excluded so the initial rule mappings remain balanced overall. It measures both cues for every neutral, agreement and conflict prompt across both labelings, both source orders, both observations and both quote orders. The trace has 2,304 rows. This is a descriptive follow-up on an existing cohort. [Clause-access design](clause-access.md)

## Measurements

- For the 384 heads in blocks 9–20, collect the signed candidate-logit contributions at the last query token and record how much each head attends to each source role. Track the matching and nonmatching answer tokens separately in both rule records, the marked and other quotes, status lines and the pointer.
- At every block in the same window, separate the attention write, MLP write, change in residual normalization and numerical remainder. Keep the two candidate contributions separately in the raw files. The reported margin is the correct candidate minus its alternative in that row.
- For conflict minus agreement, hold the cue, positions and correct answer fixed and decompose the change in centered attention scores into query and key terms. Compute the algebraic identity in FP64. Use paired 95% intervals resampled across originals for the head and branch effects. The intervals are descriptive for this scan.
- Recheck native candidate scores against the clause-access run. Check attention reconstruction from Q/K/V, the sum of source writes and the model's parallel attention/MLP residual update.

## Results

| Component | Conflict vs agreement with the pointer | Both quotes vs pointer under conflict |
| --- | ---: | ---: |
| B18H21 | −0.524 [−0.581, −0.466] | +0.591 [+0.551, +0.629] |
| B15H18 | −0.244 [−0.276, −0.213] | +0.249 [+0.223, +0.276] |
| B11H1 | −0.187 [−0.220, −0.154] | +0.251 [+0.231, +0.270] |
| B20 MLP | +0.026 [+0.020, +0.031] | −0.067 [−0.074, −0.058] |

The table gives changes in the projected correct-answer margin, with paired 95% intervals. B18H21 had the largest absolute change among the 384 heads in both comparisons. With only the pointer, it continued to read the matching answer in the competing rule under agreement and conflict. Attention to that token changed from **28.1% to 25.3%**, while its projected contribution changed from **+0.365 to −0.348 logit** as the token's answer changed. When both clauses were quoted under conflict, B18H21 gave the marked quote's answer token **52.6%** of its attention. That token contributed **+0.670 logit**. B15H18 and B11H1 also shifted attention toward the marked quote.

The largest MLP change when adding both quotes under conflict was **−0.067 logit** at block 20. The MLP and head contrasts identify candidates with opposite projected changes on this task. The measurements track attention and writes on ordinary forward passes. [Ranked report](../outputs/phase21/iir/component-trace/report.md) · [All heads](../outputs/phase21/iir/component-trace/head-effects.csv) · [All branches](../outputs/phase21/iir/component-trace/branch-effects.csv) · [Source roles](../outputs/phase21/iir/component-trace/source-roles.csv) · [Q/K terms](../outputs/phase21/iir/component-trace/qk-roles.csv)

All 2,304 rows matched the native candidate logits from the clause-access run exactly. The maximum attention context reconstruction error was 0.00428, and the maximum source-write reconstruction error was 0.000443 logit. The 16 trace files passed the local checksum audit. [Run identity and checks](../outputs/phase21/iir/component-trace/summary.json) · [Raw trace checksums](../outputs/phase21/iir/component-trace/SHA256SUMS)

## Activation replacement preparation

The replacement module attaches to one head before the attention output projection or one MLP branch before it joins the residual stream. It accepts token positions, makes both donor/recipient swaps and retains native, self-sham, full-swap and half-dose candidate logits. A small GPT-NeoX CPU fixture exercised both hooks, checked that each self-swap reproduced the native logits, and confirmed that hooks were removed after the measurement. [Replacement module](component_patch.py)

R21-5 is pending under the source specification, which opens it after G21-0, G21-1 and G21-2. To validate a candidate path, use aligned fresh originals, same-position shams, norm-matched noise, random heads, unrelated donors and independent preservation controls. Compare node replacements and path-specific replacements. A change in an observed attention or logit contribution qualifies a component for testing. [Phase 21 gates](protocol-draft.md#proposed-gates)

## Reproduce the descriptive trace

```bash
run=outputs/phase21/iir/component-trace
clause=outputs/phase21/iir/clause-access
bash phase21/run_component_trace.sh "$run" "$clause" /path/to/pinned/snapshot
python -m phase21.report_component_trace --run "$run" --manifest "$clause/manifest.json"
```
