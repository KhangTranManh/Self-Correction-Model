# Exploratory B17 MLP → B18H21 key intervention

This pilot tests whether the B17 MLP changes what B18H21 attends to through the key of the competing rule's matching answer token, and whether that key changes the answer margin. It includes the 12 archived persistent B18 losses from three `full`/`empty` originals and 24 distinct originals from the prior B18 replication, three per answer pair. Replication originals and settings were fixed by ID before inspection of their intervention results. Each case pairs a named-clause conflict with its aligned agreement. Both swap directions are evaluated. The replication subset tests transfer across answer pairs; the exact B18 loss was used to select only the 12 archived rows. The frozen input hash is `99c4749e2d9b5b8d2383be5bb9a98f253a9137dd6995c540537eba7614addced`.

## Intervention

At B18's input, replace only the B17 MLP addend when computing the candidate key update. Project the difference after layer normalization through the receiver's K weights, and add it to its native key at the aligned competing-answer token. The hook changes only the pre-RoPE K slice at that token and head. Q, V, other heads and the B18 input residual are checked against the native run. Later components run normally, including queries at other positions that can attend to the changed key.

| Control or comparison | What changes |
| --- | --- |
| Native and exact self-sham | Native computations or a zero key update. |
| Half dose | Half the B17 MLP-derived K update at the competing answer. |
| All keys | Apply the B17 MLP difference to B18H21's K computation at every prompt position. |
| Other clause and noise | Use the B17 MLP difference at the competing rule's other answer, or a fixed random key direction with the target update's norm. |
| V, Q and H3 | Route the B17 MLP difference through the matching token's V, the final token's Q, or B18H3's K. |
| Complete donor key | Swap the matching token's entire key for the donor's corresponding key in B18H21. |
| Complete donor head context | Replace B18H21's output at the final query with the aligned donor head output. |

Read the final query's attention to both competing answer tokens, the correct-minus-alternative margin at B17 and B18 through the raw logit lens, and the native final logits and choices. Compare the targeted K update with native and sham, the opposite swap direction, the 24 previously studied replication originals, and the other controls. The whole-head context control measures the consequence of replacing a broader part of the computation. Its reconstructed attention belongs to the native Q/K/V, because the replacement happens downstream of attention. This is an exploratory intervention following the focused user request. The protocol's confirmation reserve and gated validation remain separate. [Phase 21 design](causal-intervention.md)

## Sensitivity of the original route estimate

The archived full-depth scan's **+1.074** conflict-minus-agreement difference sums local K sensitivity over token positions and averages equally across the three loss originals. Recomputing from the individual rows gave **+3.836** (2 rows), **−0.626** (4 rows) and **+0.014** (6 rows). Excluding the first original changed the mean to **−0.306**. The archived cross-GPU filter retained five rows from two originals. Their mean was **+1.763**, with original-level means of **+3.836** and **−0.310**. The signed and token-specific intervention tests the route indicated by this heterogeneous, loss-selected association. [Archived per-row scan](../outputs/phase21/iir/signal-followups/full-depth-v1/vast-65095790/portable/pair-04.npz) · [Device sensitivity filter](../outputs/phase21/iir/signal-followups/full-depth-v1/vast-65095790/late-audit/late-scan-report.json)

## Key intervention results

Kaggle completed all **36 pairs and 864 forward readouts** on a Tesla T4 with the pinned Pythia 6.9B FP16 checkpoint. The eight score shards reproduced the report byte for byte locally. All self-shams matched native logits exactly. The largest attention-context reconstruction error was **0.00389** and the largest final-logit readout drift was **0.015625**. [Kaggle run](https://www.kaggle.com/code/khangkxcp/phase-21-b18-key-pilot/1) · [Verified report](../outputs/phase21/iir/b18-key-pilot/report.json) · [Per-pair scores](../outputs/phase21/iir/b18-key-pilot/scores/)

The table measures agreement-derived interventions on conflict prompts. Attention is the change in B18H21's weight on the competing rule's matching answer token, in percentage points. Both margin columns are changes in the correct-minus-alternative logit gap. Means weight originals equally. The whole-head replacement happens after attention and retains the native attention map in the saved readout.

| Cohort and intervention | Attention Δ | B18 margin Δ | Final margin Δ | Final answers correct |
| --- | ---: | ---: | ---: | ---: |
| 12 B18 losses, native | — | — | — | 0/12 |
| B17 MLP → K at competing answer | −0.02 | +0.003 | −0.010 | 0/12 |
| B17 MLP → all K positions | +3.33 | −0.204 | −0.043 | 0/12 |
| B17 MLP → V at competing answer | +0.00 | +0.081 | +0.036 | 0/12 |
| Complete donor K at competing answer | −23.13 | +0.829 | +0.195 | 0/12 |
| Complete donor head context | — | +1.120 | +0.227 | 0/12 |
| 24 replication originals, native | — | — | — | 13/24 |
| B17 MLP → K at competing answer | −2.07 | +0.020 | +0.025 | 13/24 |
| Norm-matched random K direction | −0.67 | +0.015 | +0.035 | 13/24 |
| Complete donor K at competing answer | +0.42 | −0.001 | +0.022 | 12/24 |
| Complete donor head context | — | +0.454 | +0.167 | 16/24 |

- **The isolated B17 MLP contribution had little effect on the answer.** For the three B18-loss originals, the targeted B18 margin changes were −0.141, +0.035 and +0.115. The mean was +0.003, with zero restorations of a positive B18 margin and zero final-choice changes. Across the 24 replication originals, targeted K shifted attention by 2.07 points and the B18 margin by 0.020 logit, with zero final-choice changes on conflict prompts. With the swap reversed, B18 margin changes were −0.104 on the loss set and −0.022 on the replication set. [Full intervention grid](../outputs/phase21/iir/b18-key-pilot/report.json)
- **The complete key could restore the lead locally in selected losses.** On the 12 losses, replacing the entire key reduced attention to the competing token by 23.13 points and restored a positive B18 margin in **6/12** prompts across two originals. The final choice was wrong in all 12. Across the 24 replication originals, the same replacement gave essentially zero mean B18 gain and changed one final choice from correct to wrong. The full key includes upstream contributions beyond B17 MLP. [Per-pair outcomes](../outputs/phase21/iir/b18-key-pilot/scores/)
- **The broader head output had the clearest transfer across originals.** In the 24 replication conflict prompts it fixed four wrong choices and disrupted one correct choice, giving **16/24** correct from **13/24** native. In the reverse direction on agreement prompts, the mean B18 margin fell **0.455 logit** and final accuracy was 22/24 before and after. The 12 loss prompts gained **1.120 logit** at B18 under head replacement, with **0/12** correct final answers. [Verified report](../outputs/phase21/iir/b18-key-pilot/report.json)

The pilot supports a causal effect of the complete B18H21 key on the intermediate margin in the selected loss cohort, and of the broader head context in the sampled replication prompts. The isolated **B17 MLP → K** route had near-zero average influence on conflict answers under this matched replacement. The sample, donor prompts and scope of the intervention define these conclusions. The independent confirmation reserve and formal G21 path validation have yet to be scored. [Causal protocol](protocol-draft.md#proposed-gates)
