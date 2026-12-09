# I2 token-level logit lens — Vast

The final Pythia 6.9B checkpoint was measured at every token position and all 33 residual states. The dataset contains 256 matched triplets across 32 held-out I2 originals. Each triplet holds the current rule, observation, query, and token positions fixed. The other text is neutral, an agreeing expired rule, or a conflicting expired rule. The originals were scored in the previous I2 run. [Protocol](../../token_lens_protocol.md)

| State at the final query token | Neutral margin | Agreement margin | Conflict margin | Conflict − neutral (pointwise 95% CI) |
| ---: | ---: | ---: | ---: | ---: |
| 8 | +0.006 | +0.001 | +0.001 | −0.005 (−0.008 to −0.003) |
| 16 | +0.724 | +0.749 | +0.071 | −0.653 (−0.697 to −0.607) |
| 24 | +1.494 | +1.175 | +0.131 | −1.363 (−1.442 to −1.281) |
| 32 | +1.265 | +0.993 | +0.106 | −1.159 (−1.231 to −1.083) |

Margins compare the logit of the answer required by the current rule with that of the other candidate. At the final state, candidate accuracy was 87.50% for neutral, 85.16% for agreement, and 55.47% for conflict. Probability mass on the two candidates remained high across the three conditions at 85.34%, 86.15%, and 86.74%, respectively.

With the current rule displayed first, all 128 shared current-rule prefixes had identical residuals at every layer across the three arms. By state 32, the conflict − neutral gap measured −0.109 logit on the final observation token and −1.332 on the final query token. With the old slot first, the corresponding gaps were −0.055 and −0.986. These positions predict different next tokens. Their difference is descriptive of where the eventual answer contrast is strongest.

On 50 of the 114 incorrect conflict responses, the gold answer temporarily led by more than 0.1 logit during states 24–31. The other 64 showed no such positive margin in that window. This mixture leaves open the roles of forming, maintaining, and reading out the answer. The pointwise layer contrast had its largest pooled drop from states 17 to 18. The largest drop depended on display order, occurring at state 18 with the old slot first and state 15 with the current rule first. These are exploratory locations in a fixed decoder's trajectory. Full-vocabulary KL divergence to the model's final distribution under conflict was 3.506 nats at state 16 and 1.116 at state 24.

An exploratory persistence check counted 45 of the 114 errors with a gold margin above 0.1 logit for at least three consecutive states in the 24–31 window. In 25 prompts from 13 originals the gold margin stayed above 0.1 across all eight states, then changed sign at state 32. In these 25 prompts, mean conflict probability moved from 55.24% to 36.44% on the current-rule answer and from 28.24% to 51.71% on the expired-rule answer across the final block. The matched neutral prompts also moved probability toward the alternative, with a smaller change by 8.61 points. In the subset where both matched controls answered correctly, 16 of 75 conflict errors held the positive margin through all eight states. These subsets were selected using the final predictions, so the results describe those paths.

The run verified SHA-256 for 514 files, reproduced the archived I2 candidate logits exactly at every answer-token state, and matched the model's native final logits within 0.015625 logit. The local result folder `outputs/phase20/multi-signal-conflict/token-lens-v1/` includes the manifest, all token readouts, run log, checksum inventory, two figures, and an offline token-by-layer explorer with 24 prompts and the top three next-token predictions for each displayed cell. [Decision log](../../decision_log.md)

The next study compares native attention and MLP contributions, independent role readouts, and a same-checkpoint tuned lens. It also records the numeric values from the explorer's loading-bay example at internal positions and at the answer. [Internal follow-up](../internal-followup-v1/report.md)
