# Multi-signal mechanisms — sequential follow-up

This study follows the source-token result at blocks 15 and 18. It uses the frozen Pythia 6.9B checkpoint, with exact arithmetic readouts of the observed forward pass. Block numbers are one-based and head indices zero-based. The earlier causal intervention gates remain closed. [Protocol](protocol.md) · [Earlier source-token results](../results/attention-sources-v1/report.md)

## P0. Does block-18 head 21 follow rule status?

The 1,024 prompts cross the two rule mappings, two observations, physical slot, and two types of status cue on the same 32 held-out I2 originals. The inline cue appears before each rule. The registry follows both rules. Changing which letter it calls active preserves the token prefixes through both source answers.

| Cue | Relationship | Native answer accuracy | Both status assignments correct | Head-21 routing toward the active matching answer |
| --- | --- | ---: | ---: | ---: |
| Inline | Agreement | 87.11% | 84.38% | +4.67 pp (+3.43 to +5.95) |
| Inline | Conflict | 54.69% | 12.50% | +3.73 pp (+2.62 to +4.86) |
| Registry | Agreement | 82.81% | 82.03% | +0.24 pp (+0.12 to +0.37) |
| Registry | Conflict | 49.61% | 3.12% | +0.86 pp (+0.71 to +1.01) |

With status held fixed and the printed answer changed, head 21's signed projection moved toward that answer in both active and expired slots. The effect was +0.447 and +0.382 logit with inline labels, and +0.372 and +0.363 with the registry. This supports content retrieval with some status-sensitive routing. The small share of conflict pairs solved under both status assignments limits what the result establishes about validity selection.

## P0. Does block 32 suppress the current-rule answer?

The confirmation uses 384 triplets from 24 new situations across four answer pairs, with an instruction and a guide format. The original I2 comparison retains 256 triplets. A reversal in this section starts above +0.1 logit at state 31 and ends below zero at state 32.

| Set | Condition | Final accuracy | Reversals among cases with a state-31 lead |
| --- | --- | ---: | ---: |
| I2 | Neutral | 87.50% | 11/211 |
| I2 | Agreement | 85.16% | 13/188 |
| I2 | Conflict | 55.47% | 33/129 |
| New | Neutral | 92.19% | 8/301 |
| New | Agreement | 91.15% | 6/299 |
| New | Conflict | 55.47% | 35/198 |
| New guide | Conflict | 54.17% | 12/98 |
| New instruction | Conflict | 56.77% | 23/100 |

The correct answer's native logit and its block-32 MLP projection both increased in all 106 selected reversals across sets and conditions. On the 33 I2 conflict reversals, the mean native logit increases were +3.983 for the correct token and +4.873 for the alternative. On the 35 new conflict reversals, they were +4.404 and +5.069. The alternative overtakes the correct token through a larger increase. Its full-vocabulary probability rose by 22.01 points in the I2 conflict reversals and 21.48 points in the new ones. The full-cohort gold-minus-alternative MLP difference for conflict minus neutral was +0.005 logit in I2 and +0.020 in the new wording set.

Changing the centered residual numerator while holding the observed state-31 scale fixed sufficed for 33/33 I2 and 32/35 new conflict reversals. Changing only the scale sufficed for zero. Three new cases required the two changes jointly in this arithmetic comparison. This decomposes the native readout. The forward computation uses its original LayerNorm.

### Upstream heads and later reversals

| Conflict reversal set | Block 15, head 18 | Block 15, head 14 | Block 18, head 21 | Block-32 MLP | Block-32 attention |
| --- | ---: | ---: | ---: | ---: | ---: |
| I2, 33 prompts | −0.132 | −0.076 | −0.093 | −0.909 | −0.041 |
| New, 35 prompts | +0.023 | −0.019 | +0.367 | −0.691 | −0.056 |

All entries are mean native-branch contributions to the answer margin. On the full cohorts, head 21 at block 18 contributes −0.659 logit less in conflict than neutral on I2 and −0.616 less on the new wording. Among the reversal prompts, those paired differences are −0.906 and −0.692 logit. Comparing reversals to retained correct answers within the same original and similar positive state-31 margin bands, the head-21 difference is −0.065 logit (−0.343 to +0.179) on I2 and −0.296 (−0.436 to −0.178) on the new wording. The early head remains associated with the conflict gap, with mixed evidence for the specific late reversal.

The candidate-level measurements show where the earlier conflict-minus-neutral margin changes come from. The table gives the difference in each head's direct logit write under conflict relative to the matched neutral prompt, over the full cohorts.

| Set | Block:head | Correct answer | Alternative |
| --- | --- | ---: | ---: |
| I2 | 15:18 | −0.083 | +0.131 |
| I2 | 15:14 | −0.083 | +0.069 |
| I2 | 18:21 | −0.307 | +0.352 |
| New | 15:18 | −0.052 | +0.121 |
| New | 15:14 | −0.067 | +0.075 |
| New | 18:21 | −0.288 | +0.328 |

At block 18, head 21 contributes less toward the correct answer and more toward the alternative in both cohorts under conflict. Its mean correct-answer write remains positive in both conditions.

At the observed final scale, removing any single block-32 head's projected contribution in the arithmetic readout would change the sign in at most two conflict reversals per cohort. The 25 earlier persistent I2 reversals have zero such sign changes. The largest mean negative block-32 term in the table comes from the MLP.

Two examples illustrate the wording variation. In the guide format, the badge shows a moon and the effective airlock rule specifies open. The margin for open moves from +0.797 to −0.609, with a −0.238 contribution from block-18 head 21. In the instruction format, the counter displays zero and the current side-chamber rule specifies light. The margin for light moves from +0.141 to −0.250, with a +0.337 contribution from that same head. The complete prompts are in the frozen manifest.

## P0. Why a high flip rank can coexist with chance accuracy

| Readout | Single-rule flip rank | Absolute conflict accuracy | Tune-only global threshold | Quartet-centered conflict accuracy | Both mappings flip, within conflict |
| --- | ---: | ---: | ---: | ---: | ---: |
| Old, state 18 | 90.23% | 48.44% | 48.44% | 47.66% | 48.44% |
| Current, state 18 | 89.06% | 52.73% | 54.30% | 53.12% | 52.34% |
| Old, state 32 | 77.34% | 50.00% | 48.83% | 46.09% | 42.97% |
| Current, state 32 | 81.64% | 50.00% | 50.00% | 58.20% | 56.25% |

At state 18, flipping both rules while staying within agreement gives a 99.22% ranking for both readouts. Staying within conflict brings the same comparison close to chance, even though the original single-rule flips have high ranks. The latter flips cross agreement and conflict. The exploratory same-relation comparison tests a different estimand. A tune-only threshold gives only small gains, and even quartet centering leaves substantial errors. The prior diagnostic criterion for recovering absolute answers remains unmet.

## Candidate-sensitive windows across all 32 blocks

An exploratory replay uses the final query token from the same verified I2 logit-lens run. Each condition has 128 pairs in each comparison. Observation flips keep both rule texts fixed. Mapping flips keep the observation and the neutral, agreement, or conflict relation fixed. The statistic is the per-block absolute change in half the paired difference of the two candidate logits, averaged across pairs. Both directions count equally.

| Pair comparison | Block | Neutral | Agreement | Conflict |
| --- | ---: | ---: | ---: | ---: |
| Mapping changes | 9 | 0.197 | 0.204 | 0.305 |
| Observation changes | 13 | 0.175 | 0.159 | 0.155 |
| Observation changes | 15 | 0.659 | 0.743 | 0.142 |
| Observation changes | 18 | 0.776 | 0.586 | 0.165 |
| Mapping changes | 15 | 0.659 | 0.746 | 0.223 |
| Mapping changes | 18 | 0.852 | 0.614 | 0.389 |
| Mapping changes | 20 | 0.505 | 0.343 | 0.221 |

Blocks 15 and 18 are the main shared landmarks across comparisons and display orders. Block 13 shows an earlier response to the observation. Blocks 9–12 show earlier mapping sensitivity, including the block-9 peak under conflict with the old slot first. Block 20 shows a secondary mapping-sensitive change. This puts the main candidate-sensitive window at blocks 13–20, with block 9 useful as an earlier comparison. The all-block lens sweep measures the changes at the query. The source-token attention measurements at blocks 15 and 18 identify which earlier positions supply candidate-directed writes there. [Token-level source evidence](../results/attention-sources-v1/report.md)

## P1. Signal asymmetry and within-neutral competition

On the 40 independent A4 confirmation originals, the familiar mapping advantage was +2.367 logit (2.154 to 2.599) with archive text and +0.979 (0.840 to 1.129) with a conflicting old rule. The expired-rule cost was +2.345 (2.218 to 2.476) for familiar mappings and +0.957 (0.865 to 1.048) for reversed mappings. The difference of differences reproduces the +1.388 logit interaction. In the separate I2 task, both old-slot and current-rule contributions enter the measured conflict gap. [A4 confirmation](../results/vast-v1/report.md#confirmation-on-new-situations) · [I2 source-token results](../results/attention-sources-v1/report.md)

| Block | Condition | Matching answer in the current rule | Other answer in the current rule | Matching positive and other negative |
| ---: | --- | ---: | ---: | ---: |
| 15 | Neutral | +0.518 | +0.079 | 33.98% |
| 15 | Agreement | +0.388 | +0.024 | 34.77% |
| 15 | Conflict | +0.290 | −0.053 | 50.39% |
| 18 | Neutral | +1.253 | −0.396 | 87.89% |
| 18 | Agreement | +0.658 | −0.267 | 87.11% |
| 18 | Conflict | +0.647 | −0.295 | 91.80% |

Neutral has a strong opposing contribution at the nonmatching answer token in the same current rule, while its matching token contributes more. This identifies opposing local projections even in the single-rule task. A source-level interpretation requires the condition roles and the net margin, since opposite-signed writes are widespread under agreement too.

## P2. Developmental tracing

Pythia 6.9B checkpoints 8K, 16K, 32K, 64K and 143K used the same 16 originals for status routing, final-block reversals, and current-rule competition. The state-18 probes were independently refitted at each checkpoint on the unchanged I2 train/tune split and evaluated on the unchanged held-out split. The head weights use conflict prompts in the status-cue task. Final neutral accuracy and reversals use the separate I2 triplets.

| Checkpoint | Head 21 inline route | Head 21 registry route | Neutral accuracy | Conflict reversals among state-31 leads | Current-rule single-flip rank | Current-rule rank within conflict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8K | +0.84 pp | +0.02 pp | 50.78% | 4/61 | 49.22% | 50.78% |
| 16K | +1.39 pp | −0.46 pp | 50.78% | 3/61 | 44.14% | 50.00% |
| 32K | +2.56 pp | −0.26 pp | 69.53% | 5/62 | 55.86% | 50.00% |
| 64K | +4.59 pp | +0.45 pp | 80.47% | 11/65 | 67.58% | 50.00% |
| 143K | +5.21 pp | +0.90 pp | 89.06% | 16/64 | 89.06% | 52.34% |

Head 21's sensitivity to the printed answer in an expired registry slot rose from +0.055 logit at 8K to +0.196 at 32K, +0.388 at 64K, and +0.372 at 143K on the developmental subset. Positive routing toward the registry's active slot first appears at 64K among the sampled checkpoints, at +0.45 points (0.30 to 0.62). Native validity selection remained weak. At 143K, both registry status assignments were solved in 1.56% of the conflict pairs in this subset.

At 8K, the nonmatching answer in the neutral current rule already contributes a mean −0.369 logit at block 18, with matching-positive and nonmatching-negative writes on 62.50% of neutral prompts. That proportion reaches 90.62% at 64K and 87.50% at 143K. Hence the opposing projections appear at a sampled checkpoint with near-chance neutral performance. The increase in single-rule flip rank also coexists with within-conflict ranking near chance.

The archived A4 developmental subset provides a separate source-asymmetry check with the same confirmation prompts at every checkpoint.

| Checkpoint | Familiar advantage with archive | Familiar advantage with conflict | Expired rule cost on familiar | Expired rule cost on reversed | A4 interaction | Earlier validity check |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 8K | +0.292 | +0.205 | +0.566 | +0.479 | +0.087 | Fell short |
| 16K | +0.273 | +0.385 | +0.804 | +0.917 | −0.113 | Fell short |
| 32K | +1.270 | +0.795 | +1.403 | +0.928 | +0.475 | Fell short |
| 64K | +1.396 | +0.776 | +1.795 | +1.176 | +0.620 | Passed |
| 143K | +2.166 | +0.875 | +2.219 | +0.929 | +1.291 | Passed |

The earlier A4 interaction estimates were reproduced from the saved checkpoint scores. The sampling schedule bounds these observed changes. It leaves the behavior between checkpoints unmeasured.

## Artifacts

Local inputs and outputs are under outputs/phase20/multi-signal-conflict/mechanism-followup-v1/. The P0/P1 archive contains the frozen wording and status prompts, raw candidate terms, per-head contributions, routing and competition CSVs, and paired intervals. The file readout-same-relation-exploratory.json preserves the within-relation readout check. The file upstream-head-candidates.json preserves the candidate-level head differences. The earlier token-level report and A4 files retain their independent inventories.

The developmental archive retains routing, normalization, and probe features for all four new checkpoint runs, with 143K linked back to the verified final readings. Checksums matched eight files in the final-checkpoint archive and 30 in the developmental archive. The refitted final probe's scores agreed with its archived results within 0.000009. Recomputing the native P0 trajectories reproduced the earlier exact query logits and the measured upstream per-head projections within 0.00042 logit. The final public Pythia weight cache was restored after the checkpoint sweep.

The all-block replay files answer-change-landmarks.json, answer-change-landmarks.csv, and answer-change-landmarks.png contain both contrasts, display-order splits, and pointwise paired bootstrap intervals.
