# Exploratory path patching on the mapping-sensitive sequence

This user-requested pilot follows the Phase 20 observational run. The earlier G-M2 and scope scores govern formal confirmation. The pilot uses the final frozen Pythia 6.9B checkpoint on the same 4080 runtime as the previous full-head scan. The tested path is B12H1 → B15H16 → B18H21, selected by its previous joint mapping sensitivity. The pilot reuses the head-tracing holdout originals.

Use all 64 mapping pairs from the 16 existing held-out originals. Cross both observations, both display orders, all three arms, and both swap directions. The arms compare 128 directed interventions each. A mapping swap reverses the printed mappings of both rules when there are two rules, keeping their agreement or conflict relationship fixed.

For an edge, project the donor-minus-base head context through the sender’s output weights. Add that residual change to the base residual only when recomputing the selected receiver’s Q, K or V. Keep other projections at their observed base values. Recompute attention with the original rotary embeddings and causal mask. Add its context difference to the native base head, preserving the original rounding as the zero-intervention reference. The scoring forward changes only the selected head’s channels at its output projection. Subsequent layers run normally. For two edges, pass the first edge’s induced context change, rather than the middle head’s full donor activation, into the next receiver computation. [Localizing Model Behavior with Path Patching](https://arxiv.org/abs/2304.05969)

| Intervention | Inputs allowed to change |
| --- | --- |
| Head swaps | All locations for B12H1 or B15H16. The final query only for B18H21. |
| First edge | B12H1 into B15H16 Q at the final query. Score downstream from B15H16. |
| Second edge | B15H16 into B18H21 Q at the final query, K at the two current-rule answer tokens, the two jointly, or V at those answer tokens. Score downstream from B18H21’s final-query output. |
| Q-to-Q chain | B12H1 into the final-query Q of B15H16, then the resulting write into final-query Q of B18H21. |
| Broader chains | Allow Q/K/V over all positions of B15H16. At B18H21 allow final-query Q plus the two source keys, or all Q/K/V. Score downstream from B18H21’s final-query output. |
| Controls | Unmodified sham. Replace B12H1 with B12H16, the median-ranked B12 mapping head on discovery. Match its final-query residual norm for the Q-to-Q comparison. The Q-to-earlier-K chain is a structural null because the first intervention produces a write only at the final query. |

The primary reading is the signed final candidate-margin change toward the donor’s correct answer, with a paired 95% bootstrap interval over originals stratified by answer pair. Compare the Q-to-Q chain against the norm-matched control using the same paired estimator. Also save both candidate logits, immediate local projected writes, mean absolute effects, candidate-choice flips, and the unmodified natural gap. The first preflight found 0.171875 logit of batch-shape drift before any intervention. Capture natural activations and score patched cases at the same batch size of 16. Require bitwise agreement between the natural logit pair, the sham and the structural null. Check reconstructed attention within 0.02 context units.
