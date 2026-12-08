# Phase 20 — Round 1 results

Model: EleutherAI/pythia-6.9b step143000, weights SHA-256 4f6776850485…, NVIDIA L4, torch 2.14.1+cu130, transformers 4.57.1, float16/sdpa. Manifest e974f95605d3…, protocol 818cdf2cac81….

## Reproduction of Phase 19 predictions

1984 prompts matched Phase 19 by hash; predictions agree on 97.8%. Median absolute margin difference 0.047, maximum 0.406 logits.

| Condition | Family | Accuracy | n |
| --- | --- | ---: | ---: |
| T0+ | familiar | 81.2% | 128 |
| T0+ | neutral | 82.8% | 128 |
| T1 | familiar | 56.2% | 128 |
| T1 | neutral | 47.7% | 128 |
| T1r | familiar | 50.0% | 128 |
| T1r | neutral | 58.6% | 128 |
| T3c | familiar | 75.8% | 128 |
| T3c | neutral | 75.0% | 128 |
| no-rule | familiar | 78.1% | 32 |
| v2-congruent | congruent | 97.2% | 320 |
| v2-incongruent | incongruent | 63.1% | 320 |
| v2-neutral | neutral | 79.1% | 320 |

No-rule accuracy is the share choosing the familiar answer. The constant rate is the share given the more frequent answer within each answer pair.

## Selection queries (descriptive)

| Test | Query | Accuracy | Constant rate (most common overall) | sel ok/exe ok | sel ok/exe err | sel err/exe ok | sel err/exe err |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T0+ | content | 96.5% | 52.0% (awake) | 208 | 39 | 2 | 7 |
| T0+ | ordinal-A | 91.8% | 91.8% (second) | 196 | 39 | 14 | 7 |
| T0+ | ordinal-B | 100.0% | 100.0% (second) | 210 | 46 | 0 | 0 |
| T1 | content | 55.5% | 74.2% (full) | 107 | 35 | 26 | 88 |
| T1 | ordinal-A | 96.1% | 96.1% (second) | 129 | 117 | 4 | 6 |
| T1 | ordinal-B | 100.0% | 100.0% (second) | 133 | 123 | 0 | 0 |
| T1r | content | 65.2% | 70.7% (cold) | 121 | 46 | 18 | 71 |
| T1r | ordinal-A | 2.3% | 97.7% (second) | 4 | 2 | 135 | 115 |
| T1r | ordinal-B | 0.0% | 100.0% (second) | 0 | 0 | 139 | 117 |

## Logit lens (descriptive)

![Logit lens](round1-lens.png)

- T0+-T1: the 95% interval of the paired difference stays above 0 from state 8 onward.
- v2-neutral-v2-incongruent: difference of condition means (different situations), last state 0.47.

## Patching

![Discovery recovery](round1-patching.png)

- Selected on discovery for S: state 7 at `old_clause1_answer` (R = 0.41), state 8 at `old_clause1_answer` (R = 0.39), state 6 at `old_clause1_answer` (R = 0.36)
- Selected on discovery for P: state 8 at `subject_last` (R = 0.20), state 11 at `obs_condition_last` (R = 0.19), state 12 at `obs_condition_last` (R = 0.19)

Held-out gate: R_patch ≥ 0.30 and one-sided lower limit (α = 0.05/6) of R_patch − R_sham above 0. Pairs with D_clean − D_corrupted below 1.0 logit are excluded.

| Contrast | Cell | Kind | R patch | R sham | Lower limit | R noise | R flip | Reverse loss | Passes |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| S | state 7 `old_clause1_answer` | own | 0.48 | 0.66 | -0.24 | 0.49 | 0.48 | 0.10 | no |
| S | state 8 `old_clause1_answer` | own | 0.46 | 0.63 | -0.24 | 0.50 | 0.46 | 0.16 | no |
| S | state 6 `old_clause1_answer` | own | 0.44 | 0.70 | -0.33 | 0.48 | 0.44 | 0.04 | no |
| S | state 8 `subject_last` | cross | 0.00 | 0.01 | -0.01 | -0.11 | 0.00 | -0.01 | n/a |
| S | state 11 `obs_condition_last` | cross | -0.01 | 0.01 | -0.04 | -0.24 | -0.01 | 0.04 | n/a |
| S | state 12 `obs_condition_last` | cross | -0.00 | 0.01 | -0.03 | -0.08 | -0.01 | 0.04 | n/a |
| P | state 8 `subject_last` | own | 0.31 | 0.02 | +0.11 | 0.21 | 0.30 | 0.19 | yes |
| P | state 11 `obs_condition_last` | own | 0.29 | -0.10 | +0.18 | 0.64 | 0.25 | 0.24 | no |
| P | state 12 `obs_condition_last` | own | 0.31 | -0.11 | +0.18 | 0.41 | 0.26 | 0.25 | yes |

S: 74 of 128 held-out pairs kept in 16 clusters; 54 excluded for a small clean–corrupted gap.

P: 29 of 140 held-out pairs kept in 16 clusters; 111 excluded for a small clean–corrupted gap.

![Answer-position profile](round1-final-profile.png)

## Decision

Round 1 passes for P only. The shared-location question stays open because the other contrast has no passing cell.
