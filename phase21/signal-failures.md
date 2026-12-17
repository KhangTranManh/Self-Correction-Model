# Formation and preservation of the answer signal

This analysis reuses the 4,608 verified clause-access rows on frozen Pythia 6.9B and the same 32 original situations. It follows the two candidate logits at the final query token. The logit lens covers all states and the tuned lens provides a second readout at its calibrated states. The output decision uses the native logits. [Clause-access experiment](clause-access.md)

## Classification

The answer signal is the correct candidate's logit minus the alternative's logit. A working signal exceeds +0.10 logit and the candidate pair holds at least 10% of the full-vocabulary probability. Stable signal formation requires both lenses to meet those conditions at two successive available tuned-lens checkpoints before the output. The raw lens must also meet both conditions at every state between them. The analysis repeats the classification at +0.25 and +0.50 logit. These are exploratory thresholds on a previously studied cohort.

| Outcome among wrong final choices | Evidence |
| --- | --- |
| No strong readout | Neither lens meets both thresholds at an observed intermediate state. This is consistent with weak formation at the measured token. |
| Formed then lost | Both lenses support a sustained correct-answer advantage before the model ends on the alternative. |
| Uncertain | The signal appears briefly, appears in one lens, or fails the continuity criterion. |

## Results for the matched prompts

| Prompt condition | Stable formation | Wrong final choices | No strong readout | Formed then lost | Uncertain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Name the source and clause, neutral | 390 / 512 | 22 | 0 | 8 | 14 |
| Name the source and clause, agreement | 368 / 512 | 36 | 8 | 10 | 18 |
| Name the source and clause, conflict | 240 / 512 | 222 | 78 | 64 | 80 |
| Quote the selected clause, conflict | 411 / 512 | 12 | 1 | 3 | 8 |
| Quote both clauses, conflict | 375 / 512 | 17 | 5 | 0 | 12 |

With the source and clause named, conflict lowered stable formation by **25.00 percentage points** [18.36, 31.25] compared with agreement. The interval uses paired bootstrap draws over originals within answer pair. Among rows where a stable signal formed, the final answer was wrong in **64 of 240 (26.67%)** conflict rows and **10 of 368 (2.72%)** agreement rows. Conflict was associated with fewer stable signals and more losses after a signal could be read.

Quoting both clauses under conflict increased stable formation by **26.37 points** [21.48, 31.05] relative to naming the clause. All 375 detected stable signals in this condition ended with the correct choice. Both candidate answer words are present in the quotes, so this comparison measures what the model can do with an explicitly marked clause in context.

| Margin threshold | No strong readout | Formed then lost | Uncertain |
| ---: | ---: | ---: | ---: |
| +0.10 | 78 | 64 | 80 |
| +0.25 | 93 | 60 | 69 |
| +0.50 | 107 | 58 | 57 |

The threshold table concerns the same 222 wrong final choices with a named clause under conflict. Restricting to errors with a final margin below −0.10 leaves 200 cases. At the primary threshold, they include 76 with no strong readout, 52 with a formed signal that later lost and 72 uncertain.

## Where the advantage was lost

For each of the 64 formed-then-lost cases under conflict with the clause named, find the first raw-lens state after the last positive margin. The raw margin stays nonpositive from that state through the output. This occurred at **state 18 in 12 cases, state 30 in 2, state 31 in 8 and the native output in 42**. From the last jointly supported state to the output, the correct logit rose on average by **6.383**, the alternative by **8.300**, and the correct answer's mean full-vocabulary probability fell from **41.49% to 35.90%**. The full-vocabulary measurement helps interpret changes in raw logits across layers.

At the state where the persistent loss began, the alternative logit rose by more than 0.02 in **56 cases** with no corresponding correct-logit drop beyond that threshold. In **6 cases** the alternative rose and the correct logit fell. In **2 cases** the correct logit fell and the alternative did not rise beyond the threshold. The individual changes describe the measured transition. They leave the head or MLP mechanism to be tested.

## CPU comparison with the head and MLP traces

All 2,304 saved component traces matched the source manifest and checksums. The join covered 384 named-clause conflict rows with 24 originals. Each selected row matched the same original, observation, source labels, rule order and quote order under agreement, neutral filler and both quoted clauses in conflict. The correct token was constant within each matched set. The sum of the saved branch changes reproduced the archived candidate-logit changes exactly at blocks 9–20. Means below give equal weight to each original represented in the group.

| Named-clause conflict group | Rows | Distinct prompts | Originals | Answer pairs |
| --- | ---: | ---: | ---: | ---: |
| Correct at the output | 223 | 122 | 24 | 8 |
| No strong readout | 54 | 27 | 11 | 6 |
| Formed then lost at block 18 | 10 | 8 | 2 | 1 |
| Formed then lost at states 30–32 | 38 | 20 | 10 | 4 |
| Uncertain | 59 | 31 | 11 | 5 |

**Weak formation.** At state 11, the mean answer margin was **−0.150** under conflict, **+0.402** under matched agreement and **+0.456** with neutral filler. Comparing conflict with agreement, B9H11, B11H1 and B15H18 gave projected margin changes of **−0.206**, **−0.272** and **−0.263** at their respective blocks. At block 18 the competing rule's matching answer received about the same B18H21 attention in both conditions (**29.2%** in conflict, **30.1%** in agreement), while its projected write changed from **+0.225 to −0.299 logit**. These cases show early differences in the answer readout and a later change in what that head writes to it.

**Loss at block 18.** The average advantage went from **+1.543 to −0.792 logit**. Both candidates' logits rose. The correct answer gained **+1.146** and the alternative **+3.481**. Attention accounted for **−2.264 logit** of the margin change, MLP contributed **+0.108**, and normalization contributed **−0.180**, with a **+0.001** numerical remainder. B18H21's projected margin contribution changed from **−0.193** in matched agreement to **−1.443** under conflict. Its attention to the competing answer rose from **17.8% to 43.4%**. In the centered pre-softmax score decomposition for that token, the key term was **+1.379** and the query term **−0.243**. B18H3 had a comparably negative write in both conditions (**−1.055** in agreement and **−1.052** in conflict). The B18H21 contrast is specific to this two-original `full`/`empty` subset. All ten matched prompts were answered correctly when both clauses were quoted and the selected one marked.

**Late loss.** The 38 rows that lost at states 30–32 still had a mean margin of **+1.188** at state 20, falling to **−0.349** at the native output. Layerwise logits cover that later transition. The saved head and MLP decomposition ends at block 20. [Matched trajectories](../outputs/phase21/iir/signal-component-join/trajectories.png) · [Matched rows](../outputs/phase21/iir/signal-component-join/matched-rows.csv) · [All head profiles](../outputs/phase21/iir/signal-component-join/head-profiles.csv) · [Branch profiles](../outputs/phase21/iir/signal-component-join/branch-profiles.csv) · [Role and Q/K summaries](../outputs/phase21/iir/signal-component-join/summary.json)

## How the signal travels through the two loss windows

This comparison uses all 64 conflict rows with a formed signal followed by a persistent loss. Each row is matched to the same original, observation, source labels, order and answer token under agreement, neutral filler and both clauses quoted under conflict. The loss onset is taken from the original named-clause conflict prompt. The same step is measured in its controls. Means give equal weight to each original within a group.

| Group | Rows | Distinct prompts | Originals | State 17 | State 18 | State 20 | State 31 | Native output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mid-layer loss | 12 | 9 | 3 | +1.412 | −0.681 | −0.612 | −0.141 | −0.927 |
| Late-layer loss | 52 | 27 | 13 | +1.964 | +1.169 | +1.113 | +0.426 | −0.326 |

**Mid-layer loss.** Stable readouts first appeared at states 14–16. At block 18 the correct logit rose **+1.303** and the alternative **+3.396**. Even the full-vocabulary probability of the correct answer rose from **14.4% to 21.1%**, while the alternative gained **37.9 percentage points**. The relative lead went negative at this step and stayed nonpositive for every selected row. The matched agreement margin fell by **1.012 logit** at the same step, compared with **2.093** under conflict and **0.335** after quoting both clauses. All 12 rows were answered correctly when both clauses were quoted. The separate component scan above identified a large negative attention write in the 10 overlapping rows. This mid-layer subgroup spans one answer pair, `full`/`empty`.

**Late-layer loss.** The signal was still positive after block 18 and through state 31 on average. The onset split was **2 rows at state 30, 8 at state 31 and 42 at the output**. At each row's own crossing, the mean margin drop was approximately **0.78 logit** in each matched condition. The conflict drop was within 0.25 logit of matched agreement in **50 of 52 rows**. That comparison points to a smaller lead before the crossing in these conflict rows.

For the 42 rows that first lost persistently at the output, the table compares the same state-31-to-output transition in all four conditions.

| Condition | State 31 margin | Final margin | Step change | Final choices correct |
| --- | ---: | ---: | ---: | ---: |
| Conflict, named clause | +0.690 | −0.292 | −0.982 | 0 / 42 |
| Agreement, named clause | +1.515 | +0.560 | −0.954 | 36 / 42 |
| Neutral filler, named clause | +1.725 | +0.779 | −0.946 | 42 / 42 |
| Conflict, both clauses quoted | +2.156 | +1.214 | −0.942 | 42 / 42 |

The final-step margin change was within 0.25 logit of matched agreement in all 42 rows. Quoting both clauses left a larger mean lead at state 31. The late group still lost a similar amount of margin at the last step. The observed trajectories support tracing how the earlier lead is built and retained, alongside measuring the final step. Localization to particular heads, MLPs or normalization at blocks 30–32 still requires a component trace. [Mid- and late-layer trajectories](../outputs/phase21/iir/signal-loss-windows/trajectories.png) · [Matched transitions](../outputs/phase21/iir/signal-loss-windows/matched-transitions.csv) · [Per-state logits and probabilities](../outputs/phase21/iir/signal-loss-windows/summary.json)

## Distinguishing the mechanisms

- **Formation.** Fit separate probes for the active source, the clause matching the observation and its answer. Read those variables at the source labels, clause tokens and final query token, splitting by original and checking transfer under label and order swaps. Compare matched agreement, conflict and quoted prompts. A signal recovered at the rule token and weak at the final query would localize where to look for failed transfer. The probes would supplement the two answer lenses. [Tuned Lens](https://arxiv.org/abs/2303.08112)
- **Preservation.** The CPU join decomposed the early transition at block 18. To localize the late loss by component, collect attention and MLP writes and residual normalization for the matched cases around states 29–32. Keep each candidate logit and its full-vocabulary probability. [Existing head and MLP scan](component-trace.md)
- **Causal validation.** Once the intervention gates open, patch a candidate route in both directions while preserving the observation and label. Compare early replacement that helps a signal form with late replacement that keeps an established advantage. Use sham interventions, matched controls and independent originals. [Phase 21 gates](protocol-draft.md#proposed-gates) · [Activation patching methods](https://arxiv.org/abs/2309.16042)

```bash
python -m phase21.signal_failures --run outputs/phase21/iir/clause-access
python -m phase21.join_signal_trace --clause-run outputs/phase21/iir/clause-access \
  --trace outputs/phase21/iir/component-trace --output outputs/phase21/iir/signal-component-join --plot
python -m phase21.report_loss_windows --clause-run outputs/phase21/iir/clause-access \
  --output outputs/phase21/iir/signal-loss-windows --plot
```

[Per-row classifications](../outputs/phase21/iir/clause-access/signal-failures.csv) · [Counts, intervals and threshold checks](../outputs/phase21/iir/clause-access/signal-failures.json)
