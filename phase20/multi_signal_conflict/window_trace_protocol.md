# Block 9–20 tracing protocol

Use final Pythia 6.9B, the same FP16 runtime and weights as the archived I2 run, and all 256 held-out matched triplets. Each of the 32 originals has both observation values, both current-rule mappings and both display orders. Measure blocks 9–20 inclusive. State 8 supplies the input boundary of block 9. State 32 supplies the frozen teacher distribution and native score reference.

## Measurements

At the observation and final query tokens, save every head’s native output projection onto each of the two candidate logits, its attention mass and projected write by source token and role, the dense bias, the MLP projection, and the normalization and rounding terms. A head’s contribution uses the observed output-state normalization scale. Check the source sum and native head sum against the full attention projection. Check the native residual sum and reproduce the previously saved query logits. Neutral old-slot roles identify positions aligned to the two-rule prompts and contain filler.

The OV report retains both the weighted candidate contributions and the value-only projections aggregated by role. For each pair of conditions, split the change in pre-softmax score into two exact terms using the difference in one of Q or K and the mean of the other. Subtract each term’s mean over causally visible tokens. Report both signed and absolute role-averaged changes. In the existing B15/B18 archive, recover centered QK scores from log attention and unweighted projections by dividing a token’s write by its attention when the weight exceeds 1e-12. The resulting value term includes the observed normalization scale.

Compare changes in the candidate 0 minus candidate 1 margin. Match observation alternatives at fixed rule text and display order. Match mapping alternatives at fixed observation, display order and arm. In agreement and conflict, the two mappings reverse together. Record the signed and absolute half-difference. Use the mean absolute half-difference for ranking. Retain both candidate logits in the raw files.

Fit rank-16 tuned lenses with the same locked WikiText-103 calibration and article-disjoint validation data, two epochs, and full-vocabulary teacher loss used in the prior run. Fit every state from the block 9 input to the block 20 output. Report the original held-out KL eligibility rule and both lens trajectories across each block. [Tuned Lens](https://arxiv.org/abs/2303.08112)

## Direct paths between components

Split the eight originals in each candidate pair into the first four and last four by item ID. Rank heads on the first four. Select the top head at each block for observation changes and mapping changes. Include the median-ranked head per block as a sender control and each MLP as a possible sender. Run chain measurements on the last four originals per pair and all their variants. Evaluate every forward edge among selected components within blocks 9–20.

For an earlier head, use its observed output-projected vector at each token position. For an earlier MLP, use its observed residual update at each position. Contract each vector with the gradient of a later head’s local candidate-margin write at its input residual. Record query, key and value paths separately at each source role. Include the receiver’s input LayerNorm Jacobian and rotary-position transformations. Hold the receiver’s output-state normalization scale fixed. The derivative describes a direct path through the residual connection at the measured input. Effects through intervening nonlinear branches and through the receiver’s changing output normalization are outside this derivative. [Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)

Use held-out paired changes to describe edge strength. Candidate three-head sequences must have both measured edges, in temporal order, with a common middle head. Report the paired changes and co-occurrence on the same held-out variants. Test MLP mediation through the two internal MLPs with the largest mean matched discovery changes by composing the donor’s write, the corresponding MLP’s local LayerNorm and GELU derivative, and the receiver’s attention derivative.

Path patching is conditional on the original causal gates. The archived G-M2 neutral control scored 72.27% against 80%. The R3 paired scope check scored 5.00%. The current run measures observational associations and local derivatives within blocks 9–20. [Run decisions](decision_log.md)
