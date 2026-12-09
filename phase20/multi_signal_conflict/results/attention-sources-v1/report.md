# I2 attention sources at blocks 15 and 18

The final Pythia 6.9B checkpoint scored all 256 matched triplets across the 32 I2 held-out originals. The attention weights come from the token immediately before the answer unless stated otherwise. In neutral, the old-slot positions index the aligned archive note. Blocks are numbered from one and heads from zero. [Protocol](../../attention_sources_protocol.md)

| Block | Condition | Attention on old slot | Attention on current rule | Old-slot contribution to answer margin |
| ---: | --- | ---: | ---: | ---: |
| 15 | Neutral | 14.25% | 30.87% | −0.001 |
| 15 | Agreement | 21.86% | 24.07% | +0.310 |
| 15 | Conflict | 21.65% | 22.94% | −0.191 |
| 18 | Neutral | 11.57% | 41.14% | +0.001 |
| 18 | Agreement | 24.92% | 29.71% | +0.301 |
| 18 | Conflict | 26.00% | 30.26% | −0.292 |

The old rule label had the largest mean attention among old-slot roles in conflict, at 11.78% in block 15 and 9.67% in block 18. Its projected contribution was within 0.001 logit of zero. The answer token in the old clause matching the actual observation made the largest negative contribution within that slot.

| Block | Condition | Weight on the matching old answer position | Contribution |
| ---: | --- | ---: | ---: |
| 15 | Neutral | 0.23% | +0.000 |
| 15 | Agreement | 3.79% | +0.293 |
| 15 | Conflict | 2.94% | −0.257 |
| 18 | Neutral | 0.17% | +0.000 |
| 18 | Agreement | 7.38% | +0.508 |
| 18 | Conflict | 6.95% | −0.550 |

At block 18, head 21 assigned 26.09% of its weight to that answer token in agreement and 26.31% in conflict. Its respective contributions were +0.372 and −0.394 logit. In the loading-bay example with the old slot first, the token at that position is `archive` in neutral, `open` in agreement, and `closed` in conflict. Across heads its block-18 contributions were +0.000, +0.624, and −1.257 logit, respectively. In conflict, head 21 placed 74.53% of its weight on this `closed` token and contributed −1.012 logit from that position. In the current-first version of the example, the corresponding conflict contribution across heads was −0.465 logit.

The paired conflict-minus-neutral old-slot effects were −0.190 logit (95% CI −0.209 to −0.171) at block 15 and −0.293 (−0.321 to −0.265) at block 18. These aggregate differences had the same sign in both display orders. The other old-clause answer in conflict contributed in the opposite direction, by +0.079 and +0.263 logit. At the matching **current-rule** answer token, the conflict-minus-neutral contributions were also negative, by −0.228 and −0.607 logit. The current-rule region accounts for more than half of the total paired attention margin reduction at both blocks.

These are projections of native attention writes using the observed post-block normalization scale. The token values are contextual and can carry information from earlier positions. The maximum reconstruction discrepancy in a candidate projection was 0.000662 logit. The direct branch comparison matched within 0.0000015 logit. All 514 files in the raw inventory were checksum-verified locally.

Local outputs in `outputs/phase20/multi-signal-conflict/attention-sources-v1/` retain all per-head and per-token weights and candidate projections, the token layout, run log, plot, and tables. The tables cover the observation and answer queries and the two display orders. [Earlier internal follow-up](../internal-followup-v1/report.md)
