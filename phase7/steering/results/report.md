# Phase 7 steering — results (exploratory)

Model Kxck/Self_Correction_v1, BF16, NVIDIA A16, NVIDIA A16; transformers 4.57.1. Manifest `223ad5e357c5…`, protocol `eefd51991ba5…`. The Phase 7 sets were already opened, so nothing here is confirmatory. [Protocol](../protocol.md)

Agreement of per-item correctness with Phase 7 vLLM outputs: blind 91.5%, visible 86.5%.

## Base behavior on all 200 items

| Arm | Accuracy, old answer wrong | Wrong uptake | Change rate | Fixed, given a change | Accuracy, old answer right |
| --- | ---: | ---: | ---: | ---: | ---: |
| blind | 35.0% | 18.0% | 82.0% | 42.7% | 95.0% |
| visible | 8.0% | 49.0% | 51.0% | 15.7% | 82.0% |

Uptake means the final answer equals the earlier answer, checked with the same verifier. For blind runs it measures coincidence, because the earlier answer is not in the prompt.

Blind minus visible, paired over items: wrong uptake -31 points (-43 to -19; 8 / 39 discordant, p = 6e-06); accuracy with a wrong earlier answer +27 (+17 to +37; 31 / 4, p = 3e-06); accuracy with a right earlier answer +13 (+4 to +22; 18 / 5, p = 0.011).

## Layer map (teacher forcing, no steering)

130 items where the blind re-solve is correct; the digit margin D is defined on 21 of them. ![layer map](layer_map.png)

| State | D blind | D visible | Gap (95% CI) | log p(old digit) blind | visible |
| ---: | ---: | ---: | --- | ---: | ---: |
| 0 | -0.10 | -0.10 | +0.00 (+0.00 to +0.00) | -17.17 | -17.17 |
| 4 | -0.09 | -0.04 | -0.05 (-0.19 to +0.06) | -8.07 | -8.50 |
| 8 | +0.20 | +0.10 | +0.09 (-0.06 to +0.24) | -11.71 | -12.62 |
| 12 | -0.09 | -0.15 | +0.06 (-0.17 to +0.32) | -17.94 | -18.82 |
| 16 | +0.03 | +0.01 | +0.02 (-0.22 to +0.26) | -18.60 | -18.06 |
| 20 | +0.31 | +0.37 | -0.07 (-0.21 to +0.07) | -17.98 | -17.38 |
| 24 | +9.17 | +7.89 | +1.29 (+0.72 to +1.96) | -13.99 | -11.99 |
| 28 | +14.22 | +9.83 | +4.39 (+3.17 to +5.84) | -14.22 | -9.84 |

Final-state D in the visible context, by what free generation did: copied the old answer (n = 10) +8.71; answered correctly (n = 3) +12.83.

![attention](attention.png)

Heads with the most attention to the old answer digits at the decision position (visible context):

| Block | Head | Share |
| ---: | ---: | ---: |
| 15 | 0 | 0.634 |
| 15 | 8 | 0.398 |
| 21 | 8 | 0.381 |
| 21 | 9 | 0.332 |
| 17 | 13 | 0.293 |
| 10 | 8 | 0.250 |
| 20 | 14 | 0.247 |
| 15 | 3 | 0.244 |
| 23 | 4 | 0.233 |
| 20 | 21 | 0.219 |

Attention weight alone does not show that a head causes the copying.

## Steering

Not available in this run directory: the sweep and steered-generation files were not recovered.

