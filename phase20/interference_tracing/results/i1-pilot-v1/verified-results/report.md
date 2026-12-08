# I1 discovery pilot

G0 **fell short** on this pilot.

| G0 check | Decision |
| --- | --- |
| Fresh accuracy at least 80% | Pass |
| Oracle accuracy at least 80% | Pass |
| Matched conflict cost at least 15 points with lower interval above zero | Fail |

| Arm | Accuracy % (95% interval) | Variants | Ties |
| --- | ---: | ---: | ---: |
| A | 85.47 (81.72 to 89.06) | 640 | 3 |
| B | 95.94 (93.59 to 98.12) | 640 | 0 |
| C | 88.13 (84.22 to 91.72) | 640 | 4 |
| D | 96.25 (93.75 to 98.44) | 640 | 0 |
| E | 96.41 (94.38 to 98.28) | 640 | 3 |
| F | 97.34 (95.62 to 99.06) | 640 | 0 |
| G | 88.12 (83.75 to 92.34) | 640 | 1 |
| O | 98.12 (97.19 to 99.06) | 640 | 1 |

Matched F − A accuracy cost in points is 11.88 (9.22 to 14.53).

| Identity contrast | Accuracy difference in points | Logit margin difference |
| --- | ---: | ---: |
| D-A | 10.78 (7.34 to 14.38) | 0.69 (0.59 to 0.79) |
| F-B | 1.41 (-0.47 to 3.28) | 0.34 (0.28 to 0.39) |
| F-D | 1.09 (-0.78 to 2.81) | 0.32 (0.27 to 0.37) |
| F-C | 9.22 (5.47 to 13.44) | 0.87 (0.77 to 0.97) |
| E-F | -0.94 (-3.28 to 1.09) | -0.02 (-0.08 to 0.03) |
| B-A | 10.47 (7.03 to 14.06) | 0.67 (0.59 to 0.76) |

Identity intervals use the locked correction across six comparisons per metric.

The primary discovery D − A contrast fell short of the pilot screening criterion. G1 requires a new confirmation set.

[Per-prompt behavior](behavior.csv) · [Full results](report.json)
