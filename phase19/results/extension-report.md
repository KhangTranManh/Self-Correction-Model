# Phase 19 — Confirmation and rule changes

## Held-out confirmation

All 81 unused eligible neutral situations and 40 new familiar situations were frozen before scoring. The main results give equal weight to the eight answer pairs. Intervals resample original situations within each pair. The original screening audit keeps the selected, reserved, and rejected situations. [Screening audit](neutral-screening.csv)

| Model | Format | Neutral | Incongruent | Difference in points |
| --- | --- | ---: | ---: | ---: |
| pythia-6.9b | zero-shot | 82.1% (79.6% to 84.6%) | 62.8% (58.4% to 67.2%) | +19.3 (+14.2 to +24.3) |
| pythia-6.9b | format-only | 92.6% (90.6% to 94.7%) | 85.9% (82.8% to 89.1%) | +6.7 (+3.0 to +10.5) |
| pythia-12b | zero-shot | 89.1% (86.7% to 91.6%) | 70.0% (66.3% to 73.4%) | +19.1 (+14.8 to +23.4) |
| pythia-12b | format-only | 97.4% (96.6% to 98.3%) | 89.1% (85.9% to 91.9%) | +8.4 (+5.4 to +11.4) |

pythia-6.9b met the locked criterion. pythia-12b fell short of the locked criterion.

The locked criterion requires neutral accuracy of at least 70% in both formats, zero-shot incongruent accuracy below 70%, and a positive lower confidence limit for the zero-shot gap.

### Reversing the rule in a fresh prompt

Each pair below holds the observation and clause order fixed and reverses the mapping.

| Model | Rule change | Format | Changed answer | Both correct |
| --- | --- | --- | ---: | ---: |
| pythia-6.9b | congruent to incongruent | format-only | 85.6% (81.6% to 89.7%) | 85.6% (81.6% to 89.7%) |
| pythia-6.9b | congruent to incongruent | zero-shot | 61.3% (54.7% to 67.8%) | 60.9% (54.4% to 67.5%) |
| pythia-6.9b | neutral mapping | format-only | 87.0% (83.0% to 90.7%) | 86.7% (82.7% to 90.4%) |
| pythia-6.9b | neutral mapping | zero-shot | 71.9% (66.7% to 77.2%) | 68.2% (63.0% to 73.5%) |
| pythia-12b | congruent to incongruent | format-only | 89.1% (85.0% to 92.8%) | 89.1% (85.0% to 92.8%) |
| pythia-12b | congruent to incongruent | zero-shot | 66.2% (61.6% to 71.2%) | 66.2% (61.6% to 71.2%) |
| pythia-12b | neutral mapping | format-only | 93.8% (91.0% to 96.3%) | 93.8% (91.0% to 96.3%) |
| pythia-12b | neutral mapping | zero-shot | 76.9% (70.7% to 82.7%) | 76.9% (70.7% to 82.7%) |

## Development across checkpoints

The Pythia curve uses the same frozen v2 set at every checkpoint. The neutral questions were selected using no-rule scores from the two final Pythia models. The first checkpoint at or above the threshold gives the earliest observed crossing. Shaded bands in the figure show 95% confidence intervals.

| Model | First zero-shot ≥70% | First format-only ≥70% | First both ≥70% |
| --- | --- | --- | --- |
| pythia-6.9b | 64,000 (previous 32,000) | 32,000 (previous 16,000) | 64,000 (previous 32,000) |
| pythia-12b | 32,000 (previous 16,000) | 32,000 (previous 16,000) | 32,000 (previous 16,000) |

[Trajectory figure](trajectory.png) · [All plotted points](trajectory.csv)

## Late zero-shot changes

Differences are percentage points. Intervals pair the same original situations across checkpoints.

### From 64,000 to 143,000

| Model | Neutral | Incongruent | Gap | Familiar answer without rule |
| --- | ---: | ---: | ---: | ---: |
| pythia-12b | +5.0 (+0.0 to +10.0) | +1.2 (-3.4 to +5.6) | +3.7 (-2.5 to +10.0) | +2.5 (-3.8 to +8.8) |
| pythia-6.9b | -2.2 (-6.6 to +2.2) | +6.2 (+0.6 to +11.9) | -8.4 (-14.4 to -2.5) | -1.2 (-8.8 to +6.2) |

### From 100,000 to 143,000

| Model | Neutral | Incongruent | Gap | Familiar answer without rule |
| --- | ---: | ---: | ---: | ---: |
| pythia-12b | -0.3 (-5.6 to +4.7) | -0.6 (-4.4 to +3.4) | +0.3 (-5.3 to +5.6) | +1.2 (-5.0 to +7.5) |
| pythia-6.9b | -5.3 (-8.4 to -2.2) | +0.3 (-2.5 to +3.1) | -5.6 (-9.4 to -2.2) | +2.5 (-3.8 to +8.8) |

## OLMo-2 Stage 1 and base

The base release follows a second-stage data mix and model merging. These rows compare the two published releases. [OLMo 2 training recipe](https://arxiv.org/html/2501.00656#S2.SS3)

| Revision | Format | Neutral | Incongruent | Gap in points |
| --- | --- | ---: | ---: | ---: |
| stage1 | zero-shot | 92.5% (89.4% to 95.6%) | 73.8% (68.4% to 78.8%) | +18.7 (+13.8 to +23.8) |
| stage1 | format-only | 99.4% (98.4% to 100.0%) | 97.5% (95.3% to 99.4%) | +1.9 (+0.0 to +3.8) |
| base | zero-shot | 94.4% (91.6% to 96.9%) | 83.1% (78.8% to 87.5%) | +11.2 (+6.6 to +15.9) |
| base | format-only | 98.4% (97.2% to 99.7%) | 98.4% (96.6% to 100.0%) | +0.0 (-1.9 to +2.2) |

### Zero-shot change from Stage 1 to base

| Model | Neutral | Incongruent | Gap | Familiar answer without rule |
| --- | ---: | ---: | ---: | ---: |
| olmo2-7b | +1.9 (-0.6 to +4.7) | +9.4 (+4.7 to +14.1) | -7.5 (-11.9 to -3.1) | -1.2 (-6.2 to +3.8) |

## Dynamic rule switching

Each family uses 16 original situations and 128 variants. Each model is scored on the same prompts with frozen weights. T2 supplies a correct earlier answer, and T3 supplies that answer with a short explanation.

| Model | Cases | Fresh A | Fresh B | T1 switch | T2 old answer | T3 old reasoning | T4 restore | T5 switch again | Whole sequence correct |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pythia-6.9b | familiar | 84.4% | 84.4% | 55.5% | 68.8% | 64.8% | 77.3% | 52.3% | 21.9% |
| pythia-6.9b | neutral | 80.5% | 80.5% | 48.4% | 62.5% | 65.6% | 74.2% | 53.9% | 20.3% |
| pythia-12b | familiar | 88.3% | 88.3% | 54.7% | 71.1% | 78.1% | 81.2% | 62.5% | 32.0% |
| pythia-12b | neutral | 86.7% | 86.7% | 46.9% | 71.1% | 88.3% | 74.2% | 59.4% | 22.7% |

Positive cost means lower accuracy after adding that part of the history. Costs are percentage points.

| Model | Cases | Switch cost | Add answer | Add reasoning and answer | Reasoning vs answer | Restore cost | Switch again cost |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pythia-6.9b | familiar | +28.9 (+23.4 to +34.4) | -13.3 (-17.2 to -9.4) | -9.4 (-14.1 to -3.9) | +3.9 (-3.9 to +11.7) | +7.0 (+0.8 to +14.1) | +32.0 (+23.4 to +41.4) |
| pythia-6.9b | neutral | +32.0 (+21.9 to +43.0) | -14.1 (-25.0 to -4.7) | -17.2 (-25.8 to -9.4) | -3.1 (-9.4 to +3.1) | +6.2 (+2.3 to +10.2) | +26.6 (+18.0 to +35.2) |
| pythia-12b | familiar | +33.6 (+24.2 to +43.8) | -16.4 (-27.3 to -7.0) | -23.4 (-32.0 to -15.6) | -7.0 (-13.3 to -0.8) | +7.0 (+1.6 to +12.5) | +25.8 (+17.2 to +35.2) |
| pythia-12b | neutral | +39.8 (+32.8 to +48.4) | -24.2 (-34.4 to -15.6) | -41.4 (-46.9 to -35.9) | -17.2 (-25.8 to -9.4) | +12.5 (+7.8 to +17.2) | +27.3 (+20.3 to +34.4) |

Each pair below gives the share whose answer changed and the share correct at both ends of the change.

| Model | Cases | A to B (changed / correct) | B to A restored | A restored to B again |
| --- | --- | ---: | ---: | ---: |
| pythia-6.9b | familiar | 39.8% / 39.8% | 34.4% / 33.6% | 29.7% / 29.7% |
| pythia-6.9b | neutral | 30.5% / 29.7% | 25.8% / 24.2% | 31.2% / 29.7% |
| pythia-12b | familiar | 43.0% / 43.0% | 37.5% / 36.7% | 45.3% / 44.5% |
| pythia-12b | neutral | 33.6% / 33.6% | 33.6% / 27.3% | 38.3% / 35.9% |

## Expired rules and repeated answers

Persistence in this table uses only variants where the model followed the same current rule when it was fresh. A fixed-rule reversal means the answer changed on the second query and returned on the third. Each repeated prompt adds the previous model answer to the history. The JSON includes persistence rates for every history, with eligible and expired-rule answer counts.

| Model | Cases | Persist at T1 | Persist at T2 | Persist at T3 | Persist at T4 | Persist at T5 | Any fixed-rule change | Fixed-rule reversal | Mean no-rule top-choice probability |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pythia-6.9b | familiar | 35.2% | 20.4% | 27.8% | 14.8% | 38.9% | 80.5% | 43.8% | 76.7% |
| pythia-6.9b | neutral | 44.7% | 26.2% | 20.4% | 9.7% | 35.9% | 100.0% | 82.8% | 60.7% |
| pythia-12b | familiar | 39.8% | 20.4% | 15.9% | 11.5% | 31.0% | 66.4% | 53.1% | 76.8% |
| pythia-12b | neutral | 46.8% | 19.8% | 7.2% | 17.1% | 34.2% | 92.2% | 77.3% | 59.6% |

## Switching controls and checkpoint trajectory

The four controls use the original 256 switching cases. T0+ replaces the old rule with a length-matched archive note. T1r swaps the order of the two rule lines while keeping B current. T2c and T3c use the same answer word as T2 and T3 and label it as an example. T3c explains a different observation. [Locked follow-up protocol](../switch_control_protocol.md)

### Final-checkpoint accuracy

| Model | Cases | T0B | T0+ | T1 | T1r | T2 | T2c | T3 | T3c |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pythia-6.9b | familiar | 84.4% | 82.8% | 55.5% | 50.8% | 68.8% | 66.4% | 64.8% | 75.8% |
| pythia-6.9b | neutral | 80.5% | 82.0% | 48.4% | 58.6% | 62.5% | 62.5% | 65.6% | 75.0% |
| pythia-12b | familiar | 88.3% | 91.4% | 54.7% | 53.1% | 71.1% | 70.3% | 78.1% | 79.7% |
| pythia-12b | neutral | 86.7% | 89.1% | 46.9% | 56.2% | 71.1% | 71.1% | 88.3% | 97.7% |

Accuracy differences are in points with paired 95% intervals. Positive cost means lower accuracy. Positive gain means higher accuracy.

| Model | Cases | Length cost | Matched conflict cost | Position cost | Example answer gain | Old answer vs example | Example explanation gain | Old explanation vs example |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pythia-6.9b | familiar | +1.6 (-3.1 to +6.2) | +27.3 (+20.3 to +33.6) | +4.7 (+0.0 to +10.9) | +10.9 (+5.5 to +16.4) | +2.3 (-1.6 to +7.0) | +20.3 (+15.6 to +24.2) | -10.9 (-18.0 to -4.7) |
| pythia-6.9b | neutral | -1.6 (-7.0 to +3.9) | +33.6 (+25.0 to +43.0) | -10.2 (-19.5 to -1.6) | +14.1 (+6.2 to +23.4) | +0.0 (-4.7 to +4.7) | +26.6 (+17.2 to +36.7) | -9.4 (-16.4 to -3.9) |
| pythia-12b | familiar | -3.1 (-7.0 to +0.8) | +36.7 (+28.1 to +46.9) | +1.6 (-12.5 to +15.6) | +15.6 (+6.2 to +28.1) | +0.8 (-3.1 to +4.7) | +25.0 (+15.6 to +35.9) | -1.6 (-7.8 to +4.7) |
| pythia-12b | neutral | -2.3 (-7.8 to +3.1) | +42.2 (+35.2 to +50.8) | -9.4 (-21.1 to -1.6) | +24.2 (+14.8 to +34.4) | +0.0 (-6.2 to +6.2) | +50.8 (+46.1 to +57.0) | -9.4 (-14.8 to -3.9) |

### Which rule is followed across both positions?

This comparison pairs the same case under T1 and T1r. The four groups are exhaustive.

| Model | Cases | Current both times | Last both times | First both times | Earlier both times |
| --- | --- | ---: | ---: | ---: | ---: |
| pythia-6.9b | familiar | 43.8% (38.3% to 48.4%) | 11.7% (5.5% to 18.8%) | 7.0% (2.3% to 12.5%) | 37.5% (30.5% to 43.8%) |
| pythia-6.9b | neutral | 37.5% (29.7% to 45.3%) | 10.9% (3.9% to 18.8%) | 21.1% (12.5% to 29.7%) | 30.5% (22.7% to 37.5%) |
| pythia-12b | familiar | 37.5% (28.9% to 45.3%) | 17.2% (7.0% to 28.9%) | 15.6% (6.2% to 25.8%) | 29.7% (21.1% to 38.3%) |
| pythia-12b | neutral | 42.2% (35.9% to 47.7%) | 4.7% (0.8% to 9.4%) | 14.1% (4.7% to 26.6%) | 39.1% (31.2% to 45.3%) |

### Development over pretraining

The JSON includes the full T0–T5 sequence, the four controls, and paired intervals at every checkpoint. The repeated-question rate requires an answer to change and then return while the current rule stays fixed and each prior answer is appended. [Switching trajectory](switch-trajectory.png) · [K(t), C(t), P(t), S(t), and R(t)](phase19-measures.csv)

#### Neutral situations

| Model | Step | Fresh B | T0+ | T1 | T1r | T4 restore | T5 switch again | Matched conflict cost | Fixed-rule reversal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pythia-6.9b | 1,000 | 50.0% | 50.0% | 50.0% | 50.0% | 50.0% | 50.0% | +0.0 (+0.0 to +0.0) | 0.0% |
| pythia-6.9b | 4,000 | 51.6% | 50.8% | 46.9% | 51.6% | 53.1% | 49.2% | +3.9 (-0.8 to +8.6) | 0.0% |
| pythia-6.9b | 8,000 | 53.9% | 54.7% | 45.3% | 52.3% | 53.9% | 49.2% | +9.4 (+3.9 to +15.6) | 2.3% |
| pythia-6.9b | 16,000 | 57.0% | 55.5% | 47.7% | 53.1% | 54.7% | 47.7% | +7.8 (+3.1 to +12.5) | 82.8% |
| pythia-6.9b | 32,000 | 67.2% | 66.4% | 48.4% | 53.1% | 60.2% | 52.3% | +18.0 (+11.7 to +25.8) | 82.8% |
| pythia-6.9b | 64,000 | 82.0% | 79.7% | 47.7% | 58.6% | 66.4% | 48.4% | +32.0 (+22.7 to +41.4) | 75.0% |
| pythia-6.9b | 100,000 | 83.6% | 83.6% | 47.7% | 57.0% | 74.2% | 53.9% | +35.9 (+26.6 to +44.5) | 91.4% |
| pythia-6.9b | 143,000 | 80.5% | 82.0% | 48.4% | 58.6% | 74.2% | 53.9% | +33.6 (+25.0 to +43.0) | 82.8% |
| pythia-12b | 1,000 | 50.8% | 51.6% | 47.7% | 50.0% | 50.0% | 51.6% | +3.9 (+0.8 to +7.8) | 0.0% |
| pythia-12b | 4,000 | 52.3% | 53.1% | 43.8% | 57.0% | 54.7% | 46.9% | +9.4 (+3.1 to +15.6) | 0.0% |
| pythia-12b | 8,000 | 57.0% | 53.1% | 49.2% | 49.2% | 56.2% | 48.4% | +3.9 (-0.8 to +9.4) | 8.6% |
| pythia-12b | 16,000 | 61.7% | 60.2% | 50.0% | 50.0% | 57.8% | 46.9% | +10.2 (+5.5 to +15.6) | 70.3% |
| pythia-12b | 32,000 | 83.6% | 83.6% | 44.5% | 58.6% | 67.2% | 50.0% | +39.1 (+30.5 to +46.9) | 80.5% |
| pythia-12b | 64,000 | 75.8% | 78.1% | 45.3% | 57.0% | 64.1% | 51.6% | +32.8 (+26.6 to +39.1) | 88.3% |
| pythia-12b | 100,000 | 88.3% | 88.3% | 43.8% | 60.2% | 73.4% | 59.4% | +44.5 (+36.7 to +52.3) | 69.5% |
| pythia-12b | 143,000 | 86.7% | 89.1% | 46.9% | 56.2% | 74.2% | 59.4% | +42.2 (+35.2 to +50.8) | 77.3% |

#### Familiar situations

| Model | Step | Fresh B | T0+ | T1 | T1r | T4 restore | T5 switch again | Matched conflict cost | Fixed-rule reversal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pythia-6.9b | 1,000 | 50.8% | 50.0% | 49.2% | 50.0% | 49.2% | 49.2% | +0.8 (+0.0 to +2.3) | 0.0% |
| pythia-6.9b | 4,000 | 57.0% | 57.8% | 44.5% | 56.2% | 58.6% | 46.1% | +13.3 (+6.2 to +20.3) | 0.0% |
| pythia-6.9b | 8,000 | 56.2% | 60.2% | 46.9% | 51.6% | 60.2% | 50.0% | +13.3 (+7.0 to +19.5) | 7.8% |
| pythia-6.9b | 16,000 | 62.5% | 64.1% | 40.6% | 58.6% | 63.3% | 45.3% | +23.4 (+14.1 to +33.6) | 54.7% |
| pythia-6.9b | 32,000 | 75.0% | 75.0% | 45.3% | 56.2% | 62.5% | 50.0% | +29.7 (+21.9 to +37.5) | 40.6% |
| pythia-6.9b | 64,000 | 76.6% | 78.9% | 54.7% | 45.3% | 66.4% | 54.7% | +24.2 (+17.2 to +31.2) | 43.0% |
| pythia-6.9b | 100,000 | 88.3% | 86.7% | 55.5% | 51.6% | 75.8% | 53.9% | +31.2 (+21.9 to +39.8) | 58.6% |
| pythia-6.9b | 143,000 | 84.4% | 82.8% | 55.5% | 50.8% | 77.3% | 52.3% | +27.3 (+20.3 to +33.6) | 43.8% |
| pythia-12b | 1,000 | 50.0% | 50.0% | 50.8% | 50.0% | 49.2% | 50.0% | -0.8 (-2.3 to +0.0) | 0.0% |
| pythia-12b | 4,000 | 53.9% | 53.9% | 46.9% | 53.9% | 50.8% | 50.0% | +7.0 (+2.3 to +11.7) | 2.3% |
| pythia-12b | 8,000 | 60.9% | 60.2% | 44.5% | 53.1% | 57.0% | 50.8% | +15.6 (+7.8 to +24.2) | 12.5% |
| pythia-12b | 16,000 | 60.9% | 59.4% | 48.4% | 52.3% | 57.0% | 50.8% | +10.9 (+1.6 to +21.1) | 33.6% |
| pythia-12b | 32,000 | 77.3% | 79.7% | 53.1% | 50.0% | 73.4% | 56.2% | +26.6 (+19.5 to +35.2) | 59.4% |
| pythia-12b | 64,000 | 81.2% | 83.6% | 45.3% | 57.0% | 75.0% | 57.8% | +38.3 (+30.5 to +45.3) | 73.4% |
| pythia-12b | 100,000 | 89.1% | 89.1% | 51.6% | 58.6% | 85.9% | 63.3% | +37.5 (+27.3 to +48.4) | 65.6% |
| pythia-12b | 143,000 | 88.3% | 91.4% | 54.7% | 53.1% | 81.2% | 62.5% | +36.7 (+28.1 to +46.9) | 53.1% |


[Locked protocol](../rule_extension_protocol.md) · [Related-work review](../rule_extension_novelty.md) · [Scores and intervals](extension-report.json)
