# Information transfer across depth

This follow-up uses the same frozen Pythia 6.9B checkpoint and the 64 prespecified rows in which an earlier answer advantage was followed by a persistent wrong choice. It also measures each row's matched agreement, filler and balanced-quote controls. The original loss-time analysis classified the rows before the new component scan. [Matched loss windows](signal-failures.md#how-the-signal-travels-through-the-two-loss-windows)

## Measurements by region

| Blocks | What to measure |
| --- | --- |
| 1–8 | Decode the active label, corresponding rule position, matching clause and answer separately at the ordered rule-record ends, status registry, observation and query. |
| 9–14 | Compare when the answer becomes readable under matched agreement and conflict. Examine early writes from B9H11, B9H24 and B11H1. |
| 15–17 | Measure how attention and MLP writes change the two candidates' logits. Compare B15H14, B15H18, B16H17 and B17H3 by condition. |
| 18–20 | Separate a change in which token is read from a change in its projected signed value. Compare B18H21, B18H3 and B20H25 with their neighbors under the same observation. |
| 21–28 | Follow the margin and candidate probabilities through the intervening blocks. Measure adjacent head-to-head and MLP-to-head sensitivity over this previously unscanned region. |
| 29–32 | Disaggregate late reversals by crossing block. Measure attention, MLP and normalization at each transition against matched controls. |

The full-depth scan covers 256 matched rows, 32 blocks and all 32 heads per block. For each adjacent block pair, the projection measures how an observed sender head or MLP write aligns with the receiver head's local Q, K and V sensitivity at the final query token. This is a first-order estimate at the observed activations. The residual path can also carry information across nonadjacent blocks. The table identifies candidate dependencies for later experiments. [Collector](collect_signal_followups.py)

## Measurements by research question

| ID | Evidence |
| --- | --- |
| ITD-01 Origin | First layer and position with decodable source, clause and answer on held-out originals. |
| ITD-02 Transmission | Adjacent sender-to-receiver Q/K/V sensitivity, alongside changes in decode accuracy between the source and query positions. |
| ITD-03 Routing | Attention to candidate-bearing token roles and the query/key split of the centered attention score. |
| ITD-04 Transformation | Whether source, clause and answer targets become readable at different positions, plus signed value and MLP contributions. |
| ITD-05 Amplification | Positive writes to the correct or alternative logit and their relative margin change. |
| ITD-06 Attenuation | Negative changes in projected margin, separated into attention, MLP and normalization contributions. |
| ITD-07 Integration | Compare which source and quote writes coexist in the same block under matched agreement and conflict. |
| ITD-08 Dependency | Rank local Q/K/V sensitivity candidates. Verify with controlled swaps after the protocol gates. |
| ITD-09 Redundancy | Flag heads with similar source roles and aligned writes. Test joint and individual effects after the intervention gates. |
| ITD-10 Persistence | Follow stable readouts across the depth and report the time to persistent loss. |
| ITD-11 Reversal | Separate the two candidate logits at the measured crossing and reconcile the change with attention, MLP and normalization. |
| ITD-12 Context dependency | Repeat the same per-head comparisons under the paired agreement, filler and quote controls. |

The 1,024 probe-training rows balance label, record order, registry order, active rule and observation. Four folds hold out entire originals with each answer pair represented. Fitting uses a linear ridge readout. Transfer to the loss-window prompts excludes the same original from training and reports balanced accuracy where both targets occur. The early-position readouts help distinguish information present in the record from information still readable at the final query.

The independent replication has 48 new originals, six per answer pair, and 4,608 rows. Primary comparison is the conflict-minus-agreement difference in the state 17→18 margin change with the source and clause named. Persistent block-18 reversals by original and answer pair and quote rescue are secondary. Causal interventions remain gated under R21-5. [Phase 21 gates](protocol-draft.md#proposed-gates)

## Archived QK and signed value results

The CPU analysis decomposed the matched change in a source token's margin write into two parts. Let `a` be the attention weight to the token and `v` the token's signed value projected toward the answer margin, scaled by residual normalization. The routing term is `Δa × mean(v)` and the value term is `Δv × mean(a)`. Their sum equals the measured change in `a × v` on rows with measurable attention in both conditions. The value term reflects both the projected value and its normalization scale. The query and key terms describe changes in the pre-softmax attention score.

| Named-clause conflict group | Rows / originals | B18H21 attention to competing answer under agreement → conflict | Routing term | Normalized value term | Query term | Key term |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No strong answer readout | 54 / 11 | 30.1% → 29.2% | −0.001 | −0.523 | −0.362 | +0.255 |
| Persistent loss at B18 | 10 / 2 | 17.8% → 43.4% | −0.258 | −1.429 | −0.243 | +1.379 |
| Persistent loss at states 30–32 | 38 / 10 | 32.9% → 32.7% | −0.018 | −1.135 | −0.452 | +0.274 |

Across the archived B18H21 rows, the normalized signed value term accounts for most of the negative change from the competing answer token in all three groups. The block-18 reversal subset also shows a larger key term and attention shift toward the competing token. That subset has two originals in one answer pair. [All 23,040 head and role summaries](../outputs/phase21/iir/failure-routing/per-role-effects.csv) · [Support and reconstruction checks](../outputs/phase21/iir/failure-routing/summary.json)

## Scan on the Vast RTX 3090

The full-depth run measured all 256 matched prompts. The saved branch changes reproduced the newly measured margin changes within 0.000001 logit. The maximum difference from the earlier GPU was 0.21875 logit for an individual candidate and three of 256 final choices differed. The loss cohorts use the original run's labels. A sensitivity analysis checks the same conclusions using only anchors for which all four new and original scores agreed within 0.10 logit per candidate and retained their choices.

| Persistent loss state in the original run | Rows | Attention at the named-clause conflict transition | MLP | Normalization |
| --- | ---: | ---: | ---: | ---: |
| 18 | 12 | −2.009 | +0.076 | −0.160 |
| 30 | 2 | +0.048 | −1.197 | +0.005 |
| 31 | 8 | +0.071 | −0.321 | −0.000 |
| 32 | 42 | −0.039 | −1.012 | +0.066 |

At block 18, B18H21 gave a projected margin write of **−1.216** under conflict and **−0.072** under agreement. B18H3 gave **−1.017** and **−1.046**. The local sensitivity from **B17 MLP to B18H21 through K** differed by **+1.074** under conflict versus agreement. The scan tracks this association separately from either head's native margin write. In the late-loss group at state 32, the largest observed negative head write at that step was **−0.014**. The MLP margin write was negative in every matched condition, from **−1.012** in conflict to **−1.180** with both quotes. The B32 sensitivity subset retained 16 anchors from five originals and the MLP term remained negative in all four conditions. Only five block-18 anchors passed the stricter device comparison, and none of the block-30 or block-31 anchors did. [Scan and device sensitivity](../outputs/phase21/iir/signal-followups/full-depth-v1/vast-65095790/late-audit/late-scan-report.json) · [Adjacent handoffs by receiver block](../outputs/phase21/iir/signal-followups/full-depth-v1/vast-65095790/late-audit/adjacent-handoffs.csv)

The same-block screen ranks pairs by similarity of attention over token roles and correlation of their conflict-minus-agreement margin writes across originals. In this screen B30H0 and B30H4 had role cosine **1.000** to three decimals and write-change correlation **0.973**. It is a candidate list for a joint test. The scan also records adjacent Q/K/V contributions through blocks 21–28. [All measurement results across depth](../outputs/phase21/iir/signal-followups/full-depth-v1/vast-65095790/late-audit/late-scan-report.json)

## What separate probes recover

| Position and state | Printed source label | Active rule position | Matching clause index | Correct answer |
| --- | ---: | ---: | ---: | ---: |
| Registry end, state 8 | 100.0% | 100.0% | 50.0% | 49.9% |
| Observation end, state 8 | 96.4% | 81.7% | 100.0% | 50.5% |
| Query end, state 14 | 86.0% | 76.1% | 100.0% | 50.4% |
| Query end, state 18 | 79.0% | 67.6% | 100.0% | 52.0% |
| Query end, state 32 | 73.1% | 63.7% | 99.9% | 50.4% |

The held-out linear readout recovered the active label and matching observation at the query while answer readout peaked at **51.95%** there. The matching-clause target is the index selected by the explicit observation. The probe evidence supports availability of that index and source information. It leaves open how the model binds them to the answer. The selected failure cohorts have a single correct-answer candidate label within each tested group. Balanced accuracy for answer transfer is undefined there. Source and clause transfer results are retained when both classes are present. [Probe trajectories](../outputs/phase21/iir/signal-followups/full-depth-v1/vast-65095790/reports/probe-accuracy.png) · [Held-out measurements](../outputs/phase21/iir/signal-followups/full-depth-v1/vast-65095790/reports/probes-report.json) · [Transfer by condition](../outputs/phase21/iir/signal-followups/full-depth-v1/vast-65095790/reports/probe-transfer.csv)

## Independent replication at block 18

The frozen comparison scored all 4,608 rows across 48 new originals. With the clause named, the conflict-minus-agreement margin change across state 17→18 was **−0.472 logit** [−0.517, −0.427]. The interval resamples originals within answer pairs. This reproduces the pooled block-18 penalty on unseen situations with the same prompt templates. Exact persistent loss at block 18 occurred in **6 of 768** named-clause conflict rows, across three new originals. All six used the `full`/`empty` pair, the same pair as the original block-18 loss cohort. None occurred with both clauses quoted.

| Cue | Neutral accuracy | Agreement accuracy | Conflict accuracy |
| --- | ---: | ---: | ---: |
| Named clause | 96.88% | 94.01% | 52.60% |
| Both clauses quoted | 97.53% | 97.92% | 92.19% |

The named-clause conflict rows had 2 persistent losses at state 17, 6 at state 18, 2 at state 19, 2 at state 30, 6 at state 31 and 104 at the final output. The replication scored native logits after checking the lens projection. Maximum projection drift was 0.015625 logit. Three projected near-tie choices differed before they were replaced with the native output, and those rows are recorded. [Replication results and counts](../outputs/phase21/iir/signal-followups/full-depth-v1/vast-65095790/replication/independent-replication-report.json)
