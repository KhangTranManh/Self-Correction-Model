# Phase 20 v1.2 discovery follow-up

Pythia 6.9B at 143k, frozen, on Colab L4.

## I1 neutral context

The original G0 decision remains below threshold. F2 is a matched sensitivity check on the same discovery originals.

| Condition | Accuracy % (95% CI) |
| --- | ---: |
| Conflict A | 85.47 (81.72 to 89.06) |
| Archive F | 97.34 (95.62 to 99.06) |
| Fresh G | 88.12 (83.75 to 92.34) |
| Oracle O | 98.12 (97.19 to 99.06) |
| Museum F2 | 95.31 (93.59 to 96.88) |

Original matched F − A in points was 11.88 (9.22 to 14.53). The original D − A accuracy contrast was 10.78 (7.34 to 14.38) after correction.

| Follow-up contrast | Accuracy difference in points | Logit-margin difference |
| --- | ---: | ---: |
| F2-F | -2.03 (-3.44 to -0.62) | -0.26 (-0.31 to -0.20) |
| F2-A | 9.84 (6.56 to 13.28) | 0.76 (0.65 to 0.86) |
| F2-G | 7.19 (3.44 to 11.25) | 0.64 (0.54 to 0.75) |

The three follow-up contrasts use corrected intervals within each metric. Comparing either neutral arm with fresh G changes both the amount and the content of the earlier text.

| Answer pair | A % | F % | F2 % | G % |
| --- | ---: | ---: | ---: | ---: |
| wet/dry | 93.75 | 96.25 | 96.25 | 85.00 |
| open/closed | 92.50 | 100.00 | 100.00 | 97.50 |
| hot/cold | 82.50 | 100.00 | 97.50 | 83.75 |
| on/off | 86.25 | 100.00 | 100.00 | 93.75 |
| full/empty | 83.75 | 100.00 | 98.75 | 91.25 |
| light/dark | 86.25 | 96.25 | 97.50 | 85.00 |
| awake/asleep | 88.75 | 100.00 | 100.00 | 98.75 |
| loud/quiet | 70.00 | 86.25 | 72.50 | 70.00 |

## I2 pre-answer readout

The I2 metrics file records original checksums for the raw activation arrays stored outside Git.

4,096 rows from 32 train and tune originals. The output records the full-vocabulary candidate probabilities and lens logits at all 33 residual states. The maximum difference in final-state lens parity was 0.0156 logit.

| State | Tune agreement accuracy % | Matched neutral % | Tune conflict accuracy % | Matched neutral % |
| --- | ---: | ---: | ---: | ---: |
| 0 | 50.00 | 50.00 | 50.00 | 50.00 |
| 8 | 50.00 | 50.78 | 50.00 | 50.78 |
| 16 | 83.59 | 84.38 | 52.73 | 84.38 |
| 24 | 77.73 | 96.88 | 51.17 | 96.88 |
| 32 | 89.84 | 100.00 | 53.12 | 100.00 |

In a post-hoc position check of tune conflict prompts, current-rule accuracy was 58.59% with the current rule first and 47.66% with it last. Reordering produced the pattern predicted by following the last rule in 4 of 128 pairs. Both orders were answered correctly in 57 pairs.

Probe directions were fitted on train and evaluated on tune. The table uses only the conflict slice. The full JSON contains all saved states and controls.

| Probe and span | State 0 % | State 32 % | Lexical % | Position % | Permutation 95th percentile at state 32 % |
| --- | ---: | ---: | ---: | ---: | ---: |
| `old_mapping/old_slot` | 50.00 | 50.00 | 50.00 | 50.00 | 51.60 |
| `old_mapping/last_prompt_token` | 50.00 | 51.56 | 50.00 | 50.00 | 50.82 |
| `current_mapping/current_rule` | 50.00 | 50.78 | 50.00 | 50.00 | 52.34 |
| `current_mapping/last_prompt_token` | 50.00 | 51.95 | 50.00 | 50.00 | 51.95 |
| `gold/last_prompt_token` | 50.00 | 51.56 | 50.00 | 50.00 | 51.97 |

The I1 independent confirmation and I2 held-out probes and generation tests are pending. I3, I4, and I8 remain gated. I9 remains at the observation design stage.

[Original I1 report](../i1-pilot-v1/verified-results/report.md) · [F2 paired CSV](i1/filler-behavior.csv) · [I2 discovery data](i2-discovery.json) · [I2 chart](i2-discovery.png) · [Run log](run.log) · [Behavioral records and manifests](behavior-records.tar.gz) ? [Published file checksums](SHA256SUMS)
