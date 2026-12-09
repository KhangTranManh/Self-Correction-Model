# I2 internal follow-up — Vast

The three stages used the frozen Pythia 6.9B step-143,000 checkpoint. The branch and tuned-lens comparisons reused 256 matched I2 triplets. The role analysis retained the original separation of observations and split identities. The earlier causal intervention gates remain closed. [Protocol](../../internal_followup_protocol.md)

## 1. Attention and MLP contributions

The table shows how the contribution to the gold-minus-alternative logit change differed between conflict and its matched neutral prompt. Each component is read at the token immediately before the answer. The normalization term is the change in how the incoming residual is rescaled. Intervals are paired, pointwise 95% intervals across original situations.

| Block | Attention | MLP | Normalization | Total change |
| ---: | ---: | ---: | ---: | ---: |
| 15 | −0.597 | −0.002 | +0.004 | −0.594 (−0.631 to −0.556) |
| 16 | −0.117 | +0.043 | +0.089 | +0.014 |
| 17 | −0.115 | +0.012 | +0.087 | −0.016 |
| 18 | −0.822 | +0.009 | +0.091 | −0.722 (−0.778 to −0.668) |
| 32 | −0.003 | +0.005 | −0.152 | −0.150 (−0.164 to −0.136) |

Across all 256 triplets, attention explains the largest measured reductions in the answer margin at blocks 15 and 18. In the 25 selected late flips, the block-32 MLP moves the margin toward the alternative by **1.072 logit in conflict and 1.161 in neutral**. The normalization term increases the margin by **0.070 in conflict and 0.253 in neutral**, accounting for the largest conflict–neutral difference at that block. The absolute negative MLP update and the smaller normalization boost are both observable. The selected late flips are a descriptive subset.

The native sum of attention, MLP, and the incoming residual reconstructed the saved hidden states exactly. The query logits matched the archived token lens exactly. The maximum residual rounding term per candidate logit was 0.01167.

## 2. Old and current rule readouts

The 1,536 trials span 24 train, eight tune, and 32 held-out originals. Both readouts were trained across the crossed old and current mappings. Held-out originals also have unseen answer pairs and wording. At the final query token after block 18, changing the old rule moved the old-rule score in the correct direction in **90.23%** of pairs (85.94–94.14%). Changing the current rule moved the current-rule score in the correct direction in **89.06%** (84.77–92.58%).

The absolute answer classifications under conflict at the same state were **48.44%** for the old-rule readout and **52.73%** for the current-rule readout. Their respective neutral controls were **71.09%** and **72.27%**, below the 80% requirement. At state 32, both conflict classifications were 50.00%, while the matched flip ranks were 77.34% and 81.64%. This is evidence of directional sensitivity under the paired changes. No state or readout position cleared the registered diagnostic criterion for absolute rule-answer recovery.

An exploratory refit used the answer assigned to a fixed condition as its target. This makes the mapping target available even at rule tokens before the actual condition is observed. At state 32 on the corresponding rule spans, the matched flip ranks were 70.31% for old and 78.13% for current. Absolute conflict classifications were 57.81% and 52.34%, respectively. The mapping readouts also fell short of their control criteria. The refit reused the saved features and preserved the original answer-readout outputs.

## 3. Same-checkpoint tuned lens

Rank-16 residual translators were fitted to the model's final full-vocabulary distribution using 512 WikiText-103 validation windows. Fidelity was tested on 128 WikiText test windows across 43 articles. All eleven fitted states cleared the fidelity criterion. For state 31, the test KL fell from **0.648 to 0.177 nats**, an improvement of 0.471 (article-bootstrap 95% CI 0.441 to 0.502). None of the I2 prompts was used in fitting.

The tuned lens showed a conflict–neutral margin gap of **−0.713 logit at state 15** and **−1.562 at state 18**. In the 25 late flips selected by the prior logit lens, the mean gold margin at state 31 was +0.687 with the logit lens and +0.204 with the tuned lens. Gold led by more than 0.1 logit on 25 prompts with the logit lens and **17 with the tuned lens**. At state 32 the common native margin was −0.356 on average. These are paired checks of readout dependence on the same prompts. [Tuned Lens](https://arxiv.org/abs/2303.08112)

## Token explorer example

In `i2-2-1-000`, the choices are `open` and `closed`. The early `:` token at state 0 favors `closed` by 3.523 logits in all three arms while assigning it only 0.15% full-vocabulary probability. At state 23 after `is` in the second clause of the old rule, the agreement arm assigns `closed` 44.45% and conflict assigns it 5.84%. The printed continuations there are `closed` and `open`, respectively. At the final `is` at state 32, the probabilities of `closed` are 10.32% in neutral, 7.83% in agreement, and 51.51% in conflict.

## Saved artifacts

Local results are under `outputs/phase20/multi-signal-conflict/internal-followup-v1/`. `step1`, `step2`, and `step3` retain the per-prompt scores, raw records, summaries, worker logs and checksum inventories. Step 2 includes candidate-aligned residual features and fitted coefficients. Step 3 includes the calibration lock, full-vocabulary KL diagnostics, training loss, and fitted translators. [Token lens report](../token-lens-v1/report.md)

The source-token follow-up locates the attention contributions at blocks 15 and 18 across all three arms and both display orders. [Attention sources](../attention-sources-v1/report.md)
