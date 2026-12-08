## Addendum: leak-free controls (post-hoc, descriptive)

This section was added after the Round 1 gate and does not change it. The cells are the same ones selected on discovery, and the held-out pairs are the same. No donor prompt contains either candidate word of its target (audit: {"S": {"cross_skipped": 0, "mean_excluded": 0}, "P": {"cross_skipped": 0, "mean_excluded": 0}}). [Addendum protocol](../round1_sham_protocol.md)

Run: Tesla T4, torch 2.14.1+cu130, transformers 4.57.1; control manifest 37a9412fedbe….

| Contrast | Cell | R patch | R old sham | R cross-item | R mean | R noise | Lower: patch − cross | patch − mean | patch − noise | Label |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| S | state 7 `old_clause1_answer` | 0.48 | 0.67 | 0.38 | 0.38 | 0.48 | +0.05 | +0.07 | -0.10 | location-only (disruption) |
| S | state 8 `old_clause1_answer` | 0.46 | 0.64 | 0.38 | 0.38 | 0.46 | +0.04 | +0.05 | -0.13 | location-only (disruption) |
| S | state 6 `old_clause1_answer` | 0.45 | 0.70 | 0.35 | 0.36 | 0.46 | +0.03 | +0.03 | -0.08 | location-only (disruption) |
| P | state 8 `subject_last` | 0.28 | 0.03 | 0.05 | 0.11 | 0.19 | +0.06 | +0.04 | -0.12 | below 0.30 |
| P | state 11 `obs_condition_last` | 0.28 | -0.10 | 0.09 | 0.10 | 0.34 | -0.01 | -0.00 | -0.75 | below 0.30 |
| P | state 12 `obs_condition_last` | 0.30 | -0.10 | 0.09 | 0.07 | 0.59 | -0.00 | +0.05 | -0.66 | location-only (disruption) |

S: 75 of 128 held-out pairs kept in 16 clusters.

P: 29 of 140 held-out pairs kept in 16 clusters.

Lower limits are one-sided at α = 0.0083 from 10,000 cluster resamples.
