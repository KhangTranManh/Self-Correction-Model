# Phase 20 — Multi-Signal Conflict results

The study asks how a familiar expectation and an expired rule influence which rule Pythia 6.9B applies. It covers behavioral replication, checkpoint trajectories, token and head measurements, and an exploratory path-patching pilot.

- **Two conflicts interact.** Across 40 new situations, the joint margin reduction was 1.388 logit smaller than the sum of the separate reductions. I1 independently replicated the effect of adding a matching expired rule. [Behavioral confirmation](#confirmation-on-new-situations)
- **Blocks 15 and 18 show large observation-driven changes.** B18H21 reads the old matching answer with similar attention under agreement and conflict. Its write changes direction with the printed answer. [Source tokens](#source-tokens-at-blocks-15-and-18)
- **B20H25 gives the largest head contribution to the later mapping change.** Its strongest source is the answer token of the nonmatching current clause. Its write from that token favors the current-rule answer. [Blocks 9–20](#blocks-920-head-and-mlp-tracing)
- **Swapping B18H21’s output changed 15.6%, 21.9%, and 14.8% of candidate choices** in neutral, agreement, and conflict. The tested B12H1 → B15H16 → B18H21 chain changed zero choices. [Path-patching pilot](#exploratory-path-patching)

## Confirmation on new situations

| Contrast | Discovery, 40 originals | Confirmation, 40 new originals |
| --- | ---: | ---: |
| Pooled fresh accuracy | 83.59% | 84.22% |
| Pooled oracle accuracy | 92.03% | 94.53% |
| Fresh accuracy with a reversed familiar mapping | 70.00% | 74.06% |
| Familiar minus reversed mapping with archive text | +2.515 logit (2.315 to 2.720) | +2.367 logit (2.154 to 2.599) |
| Archive text minus expired conflicting rule | +1.468 logit (1.376 to 1.562) | +1.651 logit (1.564 to 1.742) |
| A4 margin interaction | **+1.272 logit (1.160 to 1.385)** | **+1.388 logit (1.259 to 1.521)** |

Both runs scored 3,920 prompts and cleared G-M0 on the pooled fresh and oracle controls. The independent A4 estimate cleared the registered 0.5-logit G-M1 threshold. Each interval resamples original situations within answer pair. Interpret the interaction on the gold-minus-alternative logit scale and within this prompt family. [A4 protocol](../../protocol.md) · [Confirmation protocol](../../a4_confirmation_protocol.md)

Independent I1 used 80 new neutral originals and 11,520 prompts. The matching old rule improved the margin over its matched neutral control by **+0.624 logit (0.564 to 0.684)** and accuracy by **+6.17 points (4.14 to 8.20)**. The separate drop from the neutral context to the expired conflicting rule was 9.77 points (7.58 to 12.03), below the original 15-point I1 G0 criterion. [I1 replication protocol](../../i1_replication_protocol.md)

## Representation, output, and scope

| Experiment | Coverage | Result |
| --- | ---: | --- |
| R2 held-out representation | 8,192 rows across 64 originals and 33 residual states, including 32 held-out originals | The final-state neutral positive control reached 72.27% on unseen answer pairs. The conflict probe was 52.54%. G-M2 fell short. |
| D1 output | 1,024 held-out inputs | Free output was valid on 100%. Free and direct accuracies were both 87.50% for neutral, 85.16% for agreement, and 55.47% for conflict. |
| R3 scope | 3,840 prompts across 40 originals | Selection scored 51.48% overall, 44.06% with the active rule first and 58.91% with it last. Only 5.00% of pairs were correct under both validity assignments. Execution scored 50.47%, and the oracle scored 95.63%. |
| D2 formatting | 512 matched inputs in each prompt format | Valid output stayed at 100%. Accuracy was 80.08% zero-shot and 78.13% with format examples, a change of −1.95 points (−4.88 to +0.98). |
| C2/I9 state directions | 600 passages across five concepts | No direction cleared the primary-state holdout criterion. The confidence direction reached 95.83%, equal to its label-permutation reference. |

D1 shows that the task error survives free generation even when the output uses a valid word. R2 leaves formation, cancellation, and readout open. R3 gives a separate behavioral reason to leave scope interventions closed. The spec conditions causal attribution and intervention work on both representation and the relevant behavior. The registered stages therefore provide no G-M3 intervention or G-M4 preservation estimates. [R2 protocol](../../r2_protocol.md) · [R3 protocol](../../scope_protocol.md) · [I9 protocol](../../state_protocol.md)

## Evidence, commitment, and rule length

The A3 and C1 diagnostics reused 40 A4 confirmation situations and scored 2,000 prompts, including the no-rule check. A3 answered 50.63% correctly when an audited update disagreed with the initial reading. In that same update condition, C1 revised 61.25% of commitments that the update made wrong and preserved 73.13% of commitments that the update made right. An unverified opposing reading reduced retention of an initially correct commitment to 35.00%. Each C1 cell has 160 rows. [Supplemental protocol](../../supplement_protocol.md)

| Current rule steps | Neutral | Oracle | One expired rule | Two expired rules |
| --- | ---: | ---: | ---: | ---: |
| 1 | 98.13% | 95.94% | 81.56% | 76.88% |
| 2 | 14.38% | 10.31% | 34.38% | 32.50% |
| 3 | 80.31% | 86.25% | 56.56% | 57.50% |

The difficulty run scored 3,840 prompts, 320 per cell. A separate label audit replayed every rule from the displayed text and verified all 3,840 gold labels and oracle cues. In the two-step neutral and oracle conditions, 85.63% and 89.69% of answers respectively matched the shortcut that uses the initial signal's index directly at the final step. In the one- and three-step chains that shortcut produces the same answer as solving the chain. The three-step accuracy therefore leaves multi-step execution unresolved, even though it cleared the nominal accuracy criterion. Read the dose comparisons as properties of the fixed prompt design. [Difficulty protocol](../../difficulty_protocol.md)

## A4 across checkpoints

Each row uses the same 1,040 prompts from the independent A4 confirmation, with one wording and clause order per variant. The final row for Pythia reuses its exact matches from the confirmation archive. The estimates from the full 3,920-prompt design are reported above.

| Model and step | Fresh | Oracle | A4 margin interaction, logit (95% CI) | Validity |
| --- | ---: | ---: | ---: | --- |
| Pythia 6.9B 8K | 63.13% | 75.63% | +0.087 (0.030 to 0.144) | Below threshold |
| Pythia 6.9B 16K | 63.13% | 80.63% | −0.113 (−0.187 to −0.040) | Below threshold |
| Pythia 6.9B 32K | 75.63% | 90.00% | +0.475 (0.370 to 0.581) | Below threshold |
| Pythia 6.9B 64K | 81.88% | 90.63% | +0.620 (0.520 to 0.721) | Passed |
| Pythia 6.9B 143K | 85.63% | 96.88% | +1.291 (1.128 to 1.460) | Passed |
| OLMo-2 base 1B | 71.88% | 90.63% | +0.437 (0.324 to 0.549) | Below threshold |

64K is the first sampled checkpoint where both competence controls and the 0.5-logit interaction criterion passed. The estimate was larger at 143K on the same prompts. The second-family check fell short on both fresh accuracy and the interaction threshold. OLMo-2 1B was selected to fit the available checkpoint cache and is smaller than Pythia 6.9B. Its result leaves architecture and scale unresolved. [Checkpoint protocol](../../development_protocol.md)

## I2 token-by-layer trajectory

The frozen Pythia 6.9B step-143,000 checkpoint was measured at every input token and all 33 residual states, including the embeddings at state 0. The 768 prompts form 256 matched triplets across 32 previously held-out I2 originals. Within a triplet, the current rule, observation, answer query, and aligned token positions are held fixed. The earlier slot contains a length-matched archive note in **neutral**, an expired rule that gives the same answer in **agreement**, or an expired rule that gives the opposite answer in **conflict**. Both display orders are included. This is a follow-up on the existing I2 prompts. [Token lens protocol](../../token_lens_protocol.md) · [Detailed results](../token-lens-v1/report.md)

The answer margin is the logit of the answer required by the current rule minus the alternative's logit. At the final query token, the native logit lens gives the following means. The intervals are pointwise paired 95% intervals resampled by original situation within answer pair.

| Residual state | Neutral margin | Agreement margin | Conflict margin | Conflict minus neutral |
| ---: | ---: | ---: | ---: | ---: |
| 8 | +0.006 | +0.001 | +0.001 | −0.005 (−0.008 to −0.003) |
| 16 | +0.724 | +0.749 | +0.071 | −0.653 (−0.697 to −0.607) |
| 24 | +1.494 | +1.175 | +0.131 | −1.363 (−1.442 to −1.281) |
| 32 | +1.265 | +0.993 | +0.106 | −1.159 (−1.231 to −1.083) |

Among the two candidates, final accuracy was 87.50% in neutral, 85.16% in agreement, and 55.47% in conflict. The combined probability of the two candidate tokens was 85.34%, 86.15%, and 86.74%, respectively. When the current rule appeared first, all 128 shared prefixes through that rule had identical hidden states across conditions. At state 32, the conflict-minus-neutral gap grew from −0.109 logit at the last observation token to −1.332 at the final query token with the current rule first. With the old slot first, those two gaps were −0.055 and −0.986 logit. Each position predicts the following token.

Of the 114 incorrect conflict responses, 50 had a margin above +0.1 logit at least once in states 24–31, and 45 held it for three consecutive states or more. In 25 prompts from 13 originals, the margin stayed above +0.1 throughout states 24–31 and became negative at state 32. In those prompts, mean probability across the last block fell from 55.24% to 36.44% for the current-rule answer and rose from 28.24% to 51.71% for the expired-rule answer. Among conflict errors for which both matched controls answered correctly, 16 of 75 followed this pattern. These are descriptive subsets selected using the final answers. [Persistence analysis](../token-lens-v1/report.md)

## Three internal follow-up methods

All three methods use the same frozen checkpoint. The attention and tuned-lens comparisons reuse the same 256 triplets. The supervised readout retains I2's train, tune, and held-out split by original. These three methods use observed forward passes and fitted readouts. [Internal protocol](../../internal_followup_protocol.md) · [Detailed results](../internal-followup-v1/report.md)

### 1. Attention, MLP, and normalization

The table gives the conflict-minus-neutral difference in each block's change to the answer margin at the final query token. Normalization describes the rescaling of the incoming residual by the observed post-block standard deviation. The three components and the small rounding residual reconstruct the measured margin change.

| Block | Attention | MLP | Normalization | Total change (95% CI where shown) |
| ---: | ---: | ---: | ---: | ---: |
| 15 | −0.597 | −0.002 | +0.004 | −0.594 (−0.631 to −0.556) |
| 16 | −0.117 | +0.043 | +0.089 | +0.014 |
| 17 | −0.115 | +0.012 | +0.087 | −0.016 |
| 18 | −0.822 | +0.009 | +0.091 | −0.722 (−0.778 to −0.668) |
| 32 | −0.003 | +0.005 | −0.152 | −0.150 (−0.164 to −0.135) |

Attention accounts for the largest measured margin reductions at blocks 15 and 18. In the 25 late reversals, the block-32 MLP update was −1.072 logit in conflict and −1.161 in the matched neutral prompts. The normalization term was positive in both arms, at +0.070 and +0.253 logit, respectively. The smaller normalization increase accounts for the largest conflict-minus-neutral component in that block. The native residual sum was reconstructed exactly, and the largest per-candidate logit rounding term was 0.01167. [Branch contribution details](../internal-followup-v1/report.md)

### 2. Separate readouts for the old and current rules

The 1,536 prompts span 24 training, eight tuning, and 32 held-out originals. The two readouts were trained across all combinations of old and current rule mappings. The held-out cases use unseen answer pairs and wording. Flip direction is the fraction of matched pairs where changing only the probed rule moves the readout score in the predicted direction. Neutral accuracy measures the positive control with a single rule.

| State | Probed rule | Correct flip direction | Conflict accuracy | Neutral accuracy |
| ---: | --- | ---: | ---: | ---: |
| 18 | Old | 90.23% (85.94%–94.14%) | 48.44% | 71.09% |
| 18 | Current | 89.06% (84.77%–92.58%) | 52.73% | 72.27% |
| 31 | Old | 79.69% | 50.00% | 50.39% |
| 31 | Current | 80.86% | 50.78% | 56.64% |
| 32 | Old | 77.34% | 50.00% | 50.00% |
| 32 | Current | 81.64% | 50.00% | 50.00% |

The scores track paired changes in the rule, while every tested state and position fell short of the registered diagnostic criterion for absolute answer recovery, which requires at least 80% neutral accuracy. An exploratory refit used a fixed-condition target at the rule spans, allowing evaluation before the observation. At state 32, the old and current span readouts tracked the direction of the flip in 70.31% and 78.13% of pairs, respectively. Their absolute conflict accuracies were 57.81% and 52.34%. The exploratory readouts also fell short of the control criteria. [Role readout details](../internal-followup-v1/report.md)

### 3. Tuned lens on the same checkpoint

Rank-16 residual translators were fitted to the frozen model's final full-vocabulary distribution using 512 WikiText-103 calibration windows. Fidelity was measured on 128 separate windows from 43 test articles. Every fitted state cleared the fidelity threshold. The I2 prompts were held out from calibration. KL is in nats and the I2 contrast is conflict minus neutral in logits.

| State | Held-out KL, logit lens | Held-out KL, tuned lens | I2 contrast, logit lens | I2 contrast, tuned lens |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 5.010 | 2.908 | −0.005 | −0.005 |
| 14 | 2.944 | 2.098 | −0.073 | −0.078 |
| 15 | 2.813 | 1.967 | −0.667 | −0.713 |
| 16 | 2.749 | 1.923 | −0.653 | −0.705 |
| 17 | 2.730 | 1.853 | −0.669 | −0.731 |
| 18 | 2.651 | 1.774 | −1.391 | −1.562 |
| 20 | 2.541 | 1.567 | −1.413 | −1.633 |
| 24 | 2.076 | 1.062 | −1.363 | −1.556 |
| 27 | 1.668 | 0.692 | −1.333 | −1.524 |
| 30 | 1.012 | 0.316 | −1.164 | −1.337 |
| 31 | 0.648 | 0.177 | −1.009 | −1.148 |
| 32, native | 0.000 | 0.000 | −1.159 | −1.159 |

At state 31, held-out KL improved by 0.471 nats (article-bootstrap 95% CI 0.441 to 0.502). In the same 25 late reversals, the mean state-31 answer margin was +0.687 under the logit lens and +0.204 under the tuned lens. The count above +0.1 logit decreased from 25 to **17**. The common state-32 native margin was −0.356. The tuned comparison therefore preserves the later reversal on a subset and shows how its measured frequency depends on the readout. [Calibration and comparison details](../internal-followup-v1/report.md)

## Source tokens at blocks 15 and 18

The source analysis reconstructs the native attention weights and projects each source token's value contribution onto the two candidate logits. The table reports attention averaged over heads and projected contributions summed over heads at the final query token. The old matching answer is the token in the expired clause whose condition matches the observation. The neutral column uses the aligned position from the archive note. [Attention source protocol](../../attention_sources_protocol.md) · [Token and head results](../attention-sources-v1/report.md)

| Block | Condition | Attention on old slot | Attention on current rule | Old-slot margin | Matching old answer weight | Matching old answer margin |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 15 | Neutral | 14.25% | 30.87% | −0.001 | 0.23% | +0.000 |
| 15 | Agreement | 21.86% | 24.07% | +0.310 | 3.79% | +0.293 |
| 15 | Conflict | 21.65% | 22.94% | −0.191 | 2.94% | −0.257 |
| 18 | Neutral | 11.57% | 41.14% | +0.001 | 0.17% | +0.000 |
| 18 | Agreement | 24.92% | 29.71% | +0.301 | 7.38% | +0.508 |
| 18 | Conflict | 26.00% | 30.26% | −0.292 | 6.95% | −0.550 |

Under conflict, the rule label had the highest summed attention among the old-slot roles at both blocks, 11.78% and 9.67%, with a contribution within 0.001 logit of zero. The answer from the matching old clause made the largest negative margin contribution within the old slot. The answer token from the other old clause contributed +0.079 and +0.263 logit at blocks 15 and 18. The matching **current-rule** answer token also contributed less under conflict than neutral, by 0.228 and 0.607 logit. The entire current-rule region accounted for −0.408 (−0.441 to −0.376) and −0.533 (−0.568 to −0.499) logit of the respective paired attention differences. [Full source results](../attention-sources-v1/report.md)

| Display order | Block | Old-slot conflict minus neutral (95% CI) | All sources conflict minus neutral (95% CI) |
| --- | ---: | ---: | ---: |
| Pooled | 15 | −0.190 (−0.209 to −0.171) | −0.597 (−0.635 to −0.557) |
| Pooled | 18 | −0.293 (−0.321 to −0.265) | −0.822 (−0.879 to −0.765) |
| Old slot first | 15 | −0.133 (−0.152 to −0.115) | −0.421 (−0.460 to −0.382) |
| Old slot first | 18 | −0.288 (−0.343 to −0.240) | −0.753 (−0.864 to −0.655) |
| Current rule first | 15 | −0.247 (−0.274 to −0.221) | −0.773 (−0.832 to −0.711) |
| Current rule first | 18 | −0.298 (−0.329 to −0.265) | −0.890 (−0.966 to −0.819) |

At block 15, heads 18 and 14 had the most negative conflict-minus-neutral contributions across all source tokens, at −0.214 and −0.153 logit, respectively. Head 21 at block 18 allocated 26.09% of its attention to the matching old answer in agreement and 26.31% in conflict. Its contribution from that token was +0.372 and −0.394 logit, respectively. Head indices are zero-based. The source-token projections reproduced the prior attention decomposition within 0.001 logit. A token's value can incorporate context from earlier positions. [Head and token breakdown](../attention-sources-v1/report.md)

### Loading-bay example

In `i2-2-1-000`, the flag is striped, the current-rule answer is `open`, and the old slot is displayed first. The matching position in the earlier slot contains `archive` in neutral, `open` in agreement, and `closed` in conflict. Its block-18 contributions across all heads are +0.000, +0.624, and −1.257 logit, respectively. In conflict, head 21 assigns 74.53% of its weight to `closed` and contributes −1.012 logit from that position. The corresponding all-head conflict contribution is −0.465 logit when the current rule appears first. [Example source tokens](../attention-sources-v1/report.md)

The same example shows how the next-token display depends on query position. At state 23 after `is` in the second clause of the old rule, agreement assigns `closed` 44.45% and conflict assigns it 5.84%. The printed continuations at that location are `closed` and `open`, respectively. At the final `is` in the question, state-32 probabilities for `closed` are 10.32% in neutral, 7.83% in agreement, and 51.51% in conflict. [Token explorer interpretation](../internal-followup-v1/report.md#token-explorer-example)

## Mechanism follow-up across conditions and checkpoints

The follow-up tests rule status, final-block reversals, readout limits, opposing writes, and when each signal appears across pretraining. It uses the frozen final checkpoint and a matched five-checkpoint subset. [Mechanism protocol](../../mechanism_followup/protocol.md)

### Rule status and answer content

The 1,024 prompts cross the two rule mappings, two observations, physical slot, and two types of status cue on the same 32 held-out I2 originals. The inline cue appears before each rule. The registry follows both rules. Changing which letter it calls active preserves the token prefixes through both source answers.

| Cue | Relationship | Native answer accuracy | Both status assignments correct | Head-21 routing toward the active matching answer |
| --- | --- | ---: | ---: | ---: |
| Inline | Agreement | 87.11% | 84.38% | +4.67 pp (+3.43 to +5.95) |
| Inline | Conflict | 54.69% | 12.50% | +3.73 pp (+2.62 to +4.86) |
| Registry | Agreement | 82.81% | 82.03% | +0.24 pp (+0.12 to +0.37) |
| Registry | Conflict | 49.61% | 3.12% | +0.86 pp (+0.71 to +1.01) |

With status held fixed and the printed answer changed, head 21's signed projection moved toward that answer in both active and expired slots. The effect was +0.447 and +0.382 logit with inline labels, and +0.372 and +0.363 with the registry. This supports content retrieval with some status-sensitive routing. The small share of conflict pairs solved under both status assignments limits what the result establishes about validity selection.

### What changes at block 32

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

#### Upstream heads and later reversals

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

### Relative and absolute readouts

| Readout | Single-rule flip rank | Absolute conflict accuracy | Tune-only global threshold | Quartet-centered conflict accuracy | Both mappings flip, within conflict |
| --- | ---: | ---: | ---: | ---: | ---: |
| Old, state 18 | 90.23% | 48.44% | 48.44% | 47.66% | 48.44% |
| Current, state 18 | 89.06% | 52.73% | 54.30% | 53.12% | 52.34% |
| Old, state 32 | 77.34% | 50.00% | 48.83% | 46.09% | 42.97% |
| Current, state 32 | 81.64% | 50.00% | 50.00% | 58.20% | 56.25% |

At state 18, flipping both rules while staying within agreement gives a 99.22% ranking for both readouts. Staying within conflict brings the same comparison close to chance, even though the original single-rule flips have high ranks. The latter flips cross agreement and conflict. The exploratory same-relation comparison tests a different estimand. A tune-only threshold gives only small gains, and even quartet centering leaves substantial errors. The prior diagnostic criterion for recovering absolute answers remains unmet.

### Signal asymmetry and opposing writes in neutral

On the 40 independent A4 confirmation originals, the familiar mapping advantage was +2.367 logit (2.154 to 2.599) with archive text and +0.979 (0.840 to 1.129) with a conflicting old rule. The expired-rule cost was +2.345 (2.218 to 2.476) for familiar mappings and +0.957 (0.865 to 1.048) for reversed mappings. The difference of differences reproduces the +1.388 logit interaction. In the separate I2 task, both old-slot and current-rule contributions enter the measured conflict gap. [A4 confirmation](#confirmation-on-new-situations) · [I2 source-token results](../attention-sources-v1/report.md)

| Block | Condition | Matching answer in the current rule | Other answer in the current rule | Matching positive and other negative |
| ---: | --- | ---: | ---: | ---: |
| 15 | Neutral | +0.518 | +0.079 | 33.98% |
| 15 | Agreement | +0.388 | +0.024 | 34.77% |
| 15 | Conflict | +0.290 | −0.053 | 50.39% |
| 18 | Neutral | +1.253 | −0.396 | 87.89% |
| 18 | Agreement | +0.658 | −0.267 | 87.11% |
| 18 | Conflict | +0.647 | −0.295 | 91.80% |

Neutral has a strong opposing contribution at the nonmatching answer token in the same current rule, while its matching token contributes more. This identifies opposing local projections even in the single-rule task. A source-level interpretation requires the condition roles and the net margin, since opposite-signed writes are widespread under agreement too.

### Development of routing and readout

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

## Blocks 9–20 head and MLP tracing

The RTX 4080 SUPER run covers all 384 heads on 256 matched triplets. Local paths use 128 triplets from 16 held-out originals. The validity test uses 512 matched swaps. The scan retains Q at the observation and answer queries and K/V at those queries and four rule-answer positions. It records attention and candidate writes at every source token and the Q and K contributions to relative attention scores by source role. [Tracing protocol](../../window_trace_protocol.md) · [Priority measurements](../../window_trace_extension_protocol.md)

In the earlier source measurements, the agreement-to-conflict change at the matching old answer splits into attention-weight and projected-value terms of +0.000 and −0.203 logit for B15H14, −0.019 and −0.305 for B15H18, and −0.019 and −0.746 for B18H21. In conflict, the magnitude correlations between B15H14/B15H18 answer writes and B18H21’s old-answer routing were +0.078/−0.148 for observation flips and −0.035/−0.028 for mapping flips. These associations motivated the full scan and left the direct paths open.

### Logit lens and tuned lens at every block

For this table the margin is candidate 0 minus candidate 1, with the same token order for both prompts in a pair. Each cell reports the mean absolute change in the paired half-difference of that margin across the block, in logits. Values are ordered neutral / agreement / conflict. Observation flips hold rule text fixed. Mapping flips hold the observation and relationship between rules fixed. Both lenses use the same 4080 run.

| Block | Observation, raw | Observation, tuned | Mapping, raw | Mapping, tuned |
| ---: | --- | --- | --- | --- |
| 9 | 0.101 / 0.100 / 0.088 | 0.105 / 0.105 / 0.093 | 0.197 / 0.204 / 0.305 | 0.194 / 0.203 / 0.302 |
| 10 | 0.080 / 0.048 / 0.045 | 0.088 / 0.056 / 0.052 | 0.100 / 0.170 / 0.133 | 0.097 / 0.172 / 0.147 |
| 11 | 0.069 / 0.054 / 0.054 | 0.074 / 0.056 / 0.057 | 0.191 / 0.300 / 0.137 | 0.197 / 0.317 / 0.140 |
| 12 | 0.068 / 0.057 / 0.063 | 0.069 / 0.061 / 0.064 | 0.238 / 0.253 / 0.149 | 0.238 / 0.254 / 0.173 |
| 13 | 0.175 / 0.159 / 0.156 | 0.186 / 0.168 / 0.164 | 0.139 / 0.096 / 0.100 | 0.138 / 0.097 / 0.112 |
| 14 | 0.097 / 0.086 / 0.081 | 0.104 / 0.094 / 0.086 | 0.088 / 0.060 / 0.041 | 0.096 / 0.068 / 0.049 |
| 15 | 0.659 / 0.743 / 0.141 | 0.704 / 0.791 / 0.152 | 0.660 / 0.746 / 0.223 | 0.704 / 0.794 / 0.241 |
| 16 | 0.100 / 0.097 / 0.080 | 0.102 / 0.099 / 0.085 | 0.099 / 0.129 / 0.081 | 0.107 / 0.141 / 0.087 |
| 17 | 0.120 / 0.096 / 0.092 | 0.128 / 0.102 / 0.098 | 0.116 / 0.100 / 0.063 | 0.120 / 0.097 / 0.063 |
| 18 | 0.777 / 0.586 / 0.164 | 0.856 / 0.649 / 0.182 | 0.851 / 0.614 / 0.387 | 0.936 / 0.678 / 0.428 |
| 19 | 0.098 / 0.106 / 0.076 | 0.083 / 0.086 / 0.078 | 0.120 / 0.090 / 0.096 | 0.118 / 0.080 / 0.092 |
| 20 | 0.131 / 0.065 / 0.062 | 0.159 / 0.075 / 0.069 | 0.509 / 0.342 / 0.226 | 0.563 / 0.389 / 0.252 |

Blocks 15 and 18 show the largest observation effects in neutral and agreement. Mapping sensitivity is visible by block 9 and shows a secondary peak at block 20.

### Block 20 and mapping changes

| Condition | Mean absolute block change | B20H25 alignment with total change | B20H25 weight on nonmatching current answer | Write from that token toward the correct answer |
| --- | ---: | ---: | ---: | ---: |
| Neutral | 0.509 | 73.4% | 15.7% | +0.390 |
| Agreement | 0.342 | 72.5% | 9.7% | +0.207 |
| Conflict | 0.226 | 66.2% | 8.3% | +0.187 |

B20H25 draws its largest mapping-sensitive contribution from the answer token in the nonmatching clause of the current rule. Its projected write from that token favors the correct answer under all three conditions. For that source, the value term accounts for 99.1%, 99.4% and 99.4% of the mapping change in neutral, agreement and conflict. The value term includes the observed normalization scale. B20's total MLP branch accounts for 1.6%, 0.3% and 2.8% of the aligned mapping change. Normalization contributes 16.1% in conflict.

The alignment share is a signed dot product with the paired block change, divided by the squared norm of that change. It includes cancellation across components. The separate source-weight/value split is an arithmetic decomposition of the observed weighted write.

The result archive includes `tables/block20-mapping.csv`, `tables/block20-focal-source.csv`, and `tables/heads.csv`. [Published artifacts](#published-artifacts)

### Local paths between heads and through MLPs

| Matched change | Candidate sequence | First edge | Second edge | Mean joint magnitude |
| --- | --- | ---: | ---: | ---: |
| Mapping | B12H1 → B15H16 → B18H21 | 0.0973 | 0.0715 | 0.0403 |
| Mapping | B12H1 → B15H16 → B20H25 | 0.0973 | 0.0382 | 0.0357 |
| Observation | B13H30 → B17H3 → B20H25 | 0.0364 | 0.1030 | 0.0320 |
| Mapping | B13H30 → B16H17 → B20H25 | 0.0502 | 0.0822 | 0.0306 |

The B12H1→B15H16 edge is dominated by Q at the final query position, with a mean absolute local effect of 0.0960. B15H16 feeds B18H21 through Q at the query and K at the matching and nonmatching current answers, with respective magnitudes of 0.0439, 0.0242 and 0.0243. B16H17→B20H25 has visible Q and K terms. Q at the final query contributes 0.1171, and K at the nonmatching and matching current answers contributes 0.0994 and 0.0868. These term magnitudes can cancel when combined, as the total edge measurements show.

The strongest measured composed MLP path is B13H30 → MLP14 → B18H21. The local derivative changes by 0.0614 on observation flips and 0.0709 on mapping flips. This path includes the MLP LayerNorm and GELU derivative. For the three-head table, joint magnitude is the average of the smaller of the two edge magnitudes on the same variant pair. Those two-edge measurements identify candidate sequences. The MLP result specifically composes two local derivatives.

Direct Q/K/V paths, ranked head sequences, and composed MLP paths are in `tables/edges.csv`, `tables/head-chains.csv`, and `tables/via_mlp.csv`. [Published artifacts](#published-artifacts)

### Source roles, validity and groups

In conflict, the measured heads respond differently when a slot containing a matching answer is declared active. For B15H18 the increase is +8.40 percentage points with inline status and +0.62 with the appended registry. B18H21 changes by +3.82 and +0.87 points. B20H25 changes by +1.38 and +0.11 points at those matching positions. For all registry pairs, K/V at the two fixed candidate-answer positions are identical across the suffix swap. Attention can still move through the query.

Six exploratory head groups were fitted on the discovery originals. On the held-out originals, 374 of 384 heads were assigned to the same group. B15H14, B15H16, B15H18 and B20H25 form the group with strong mapping sensitivity across conditions. B18H21 forms its own group, with a large write toward the correct answer and strong observation sensitivity in neutral and agreement. Another group of 20 heads gives exceptional weight to the current rule's answer positions. The largest group has 278 heads with relatively little weight on the tested answer positions. Neutral old-slot roles refer to aligned archive filler tokens.

The archive includes source consistency, validity, and grouping tables alongside `tables/qk.csv` and `tables/qkv-vector-changes.csv`. [Published artifacts](#published-artifacts)

### Tuned lens, checks and scope

All 12 output states within the window passed the held-out WikiText fidelity criterion. At state 20, WikiText held-out KL falls from 2.539 to 1.594. The B20 mapping change remains visible under tuned readout, at 0.563, 0.389 and 0.252 logit across neutral, agreement and conflict, compared with 0.509, 0.342 and 0.226 on the raw 4080 lens.

All eight frozen instrumentation check triplets reproduced the uninstrumented 4080 forward pass bit for bit. The largest candidate-projection reconstruction discrepancy was 0.000637 logit. Relative to the archived Blackwell run, the maximum native candidate difference was 0.28125 logit and the selected candidate changed on 18 of 768 prompts. Reported 4080 measurements use the new native forward pass. The subsequent pilot tests the strongest measured mapping sequence. [Path-patching pilot](#exploratory-path-patching)

The full per-prompt arrays are retained on Vast at `/workspace/agi-window-trace/window-trace-v1/`. All 1,286 files in the main inventory, all 1,024 files in the validity inventory and all 17 derived table files passed SHA-256 verification on Vast. The local package includes the derived tables, the inventories and the scan audit.

The archive contains `tables/lens-block-steps.csv` and `tables/lens-fidelity.json`. [Scan audit](window-scan-audit.json) · [Published artifacts](#published-artifacts)

## Exploratory path patching

Final frozen Pythia 6.9B on the Vast RTX 4080 SUPER. The pilot uses 64 mapping pairs across the 16 originals held out from head selection, in neutral, agreement and conflict. Both donor directions produce 128 interventions per condition. Effects below are changes in the final candidate-logit margin toward the donor’s correct answer. Brackets show 95% intervals bootstrapped over originals within answer pair.

| Intervention | Neutral | Agreement | Conflict |
| --- | ---: | ---: | ---: |
| Swap B12H1 output | +0.0215 [0.0115, 0.0327] | +0.0380 [0.0286, 0.0476] | −0.0029 [−0.0067, 0.0009] |
| Swap B15H16 output | +0.0547 [0.0354, 0.0740] | +0.0511 [0.0361, 0.0677] | +0.0139 [0.0089, 0.0194] |
| Swap B18H21 output at the final query | +0.5848 [0.5372, 0.6315] | +0.4780 [0.4125, 0.5354] | +0.0269 [0.0076, 0.0446] |
| B12H1 into B15H16 Q, with downstream processing free | −0.0013 [−0.0034, 0.0013] | +0.0013 [−0.0005, 0.0032] | −0.0005 [−0.0023, 0.0012] |
| B15H16 into B18H21 Q and the two source keys | +0.0060 [0.0020, 0.0098] | +0.0068 [0.0048, 0.0089] | −0.0007 [−0.0023, 0.0009] |
| Full sequence restricted to Q at each edge | −0.0013 [−0.0033, 0.0008] | +0.0003 [−0.0010, 0.0016] | +0.0010 [−0.0005, 0.0024] |
| Full sequence with Q/K/V available at both edges | −0.0020 [−0.0038, −0.0001] | +0.0005 [−0.0019, 0.0030] | +0.0000 [−0.0016, 0.0017] |
| Norm-matched B12H16 control for the Q-to-Q sequence | +0.0004 [−0.0009, 0.0016] | +0.0003 [−0.0014, 0.0020] | +0.0007 [−0.0009, 0.0022] |

The reported two-edge path produced zero candidate-choice changes in all three conditions, including when Q/K/V were allowed at both hops. The Q-to-Q mean absolute final-margin changes were 0.0082 in neutral, 0.0068 in agreement and 0.0051 in conflict. Its mean effect showed no donorward advantage over the norm-matched control in any arm.

Swapping B18H21’s context at the answer query changed candidate choice on 15.6%, 21.9% and 14.8% of cases. In conflict the mean absolute change was 0.1965 logit and the mean donorward change was +0.0269. Both directions of response therefore matter when interpreting conflict. The unmodified mapping swaps shifted the mean margin by 2.3770, 1.8811 and 0.1848 logit, respectively.

The earlier derivative analysis ranked the two edges by co-occurring local changes. This intervention passed only the first edge’s *induced* write through the second edge. The tiny composed effects and the large direct receiver effect leave the sources of B18H21’s mapping response unresolved. This exploratory pilot reuses the originals from the earlier head-tracing holdout. The registered causal confirmation gate remains below threshold.

The first preflight measured 0.171875 logit of batch-shape drift. The completed run captured and scored all cases at the same batch size. The sham matched the natural forward at the candidate logits, and the structural null matched the sham, both bit for bit. Maximum receiver context reconstruction discrepancy was 0.002190. All 130 files in the artifact inventory verified locally against their SHA-256 checksums.

The pilot archive includes all intervention estimates in `results/scores.csv` and the machine-readable summary in `results/summary.json`. [Complete pilot archive](path-patch-pilot.tar.gz) · [Pilot protocol](../../window_path_patch_protocol.md)

## Run records

The original Vast run used an RTX PRO 4000 Blackwell with 24,467 MiB of VRAM, FP16, the SDPA math backend, PyTorch 2.13.0+cu130, and Transformers 4.57.1. The full head scan and finite patching pilot used an RTX 4080 SUPER and record that hardware separately. The earlier Colab T4 archive retains 3,430 scores from a separate interrupted run.

All local study data are under `outputs/phase20/multi-signal-conflict/`. Each listed folder contains its frozen inputs or bundle and its scored outputs. The `vast-evidence` folder holds workstation copies of the remote checksums, launch scripts, and run logs, including failed attempts and recovery.

Local verification checked all 166 R2 files and all 55 development files against their SHA-256 inventory. Recomputing the R2 primary estimates from the saved activations reproduced the Vast results. Both A4 reports reproduced the per-prompt CSV byte for byte, with only floating-point rounding differences in the aggregate JSON. The development run retains 5,200 newly scored rows and reuses 1,040 matching rows from the full A4 confirmation.

The original internal follow-up inventories verified 514 token-lens files, 515 branch files, 132 role-readout files, 520 tuned-lens files, and 514 attention-source files. The local folders contain the per-prompt scores, layouts, calibration lock, raw activations or projections, charts, and worker logs. The token lens folder also contains the offline token explorer. The attention source folder contains role, head, and literal example-token CSVs.

| Study | Local run folder |
| --- | --- |
| A4 discovery | `a4-discovery-vast-64809577` |
| A4 confirmation | `a4-confirmation-vast-v1` |
| Independent I1 | `i1-replication-v1` |
| R2 I2 and D1 | `r2-vast-v1` |
| R3 scope | `r3-scope-v1` |
| A3, C1, and D2 | `supplement-vast-v1` |
| C2/I9 | `state-vast-v1` |
| R5 difficulty and label audit | `r5-difficulty-vast-v1` |
| A4 checkpoint trajectory and second-family check | `development-vast-v1` |
| Token-by-layer logit lens | `token-lens-v1` |
| Branch decomposition, two role readouts, and tuned lens | `internal-followup-v1` |
| Source-token and head measurements | `attention-sources-v1` |
| P0–P2 status, late reversals, readout, and checkpoint tracing | `mechanism-followup-v1` |
| Blocks 9–20 archive analysis and full RTX 4080 SUPER rerun | `window-trace-v1` and `window-trace-v1/vast-4080` |
| Exploratory finite path patching on B12H1 → B15H16 → B18H21 | `path-patch-pilot-v1` |

### Published artifacts

- The 17 head-scan result tables, including the Q/K/V and MLP paths, validity swaps, head groups, and lens comparison. The archive includes the checksum inventories for derived tables and retained raw captures. [Head-scan tables](window-trace-tables.tar.gz) · [Scan audit](window-scan-audit.json)
- The 64 path-patching result pairs, per-intervention estimates, summary, and run logs. The archive includes the SHA-256 inventory for all 130 result files. [Path-patching pilot](path-patch-pilot.tar.gz)

[Decision log](../../decision_log.md) · [Execution map](../../execution.md) · [Prior work](../../literature.md)
