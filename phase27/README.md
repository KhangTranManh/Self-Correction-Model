# Phase 27 | Source Attribute Arbitration

This phase follows the 25 December 2026 specification (SHA-256 `c8eda1e543b95d352df2f498edce579d8275cbc7d02ac4fc94b70e1c646431d7`) and uses frozen Pythia 6.9B at step 143,000. The motivating result is the gap between naming a source and using its content when a draft points elsewhere. [Phase 26H](../phase26/README.md#26h-source-trust-under-misleading-instructions)

27A–27F are complete. Reliability and relevance reached 100% in standalone assessment. All five attributes reached 50% when both sources were present. The discovery effect for relevance on source-label preference shrank from −0.1056 logit to −0.0167 on 64 new originals and fell below the confirmation threshold. None of the ten attribute pairs produced a material nonadditive effect on the content-binding measure.

| Attribute | Calibration evidence |
| --- | --- |
| Validity | Which table is in force in the query month |
| Reliability | Which table matched more of four independent earlier checks |
| Relevance | Which table records the requested setting |
| Authority | Which role has the right to decide under the stated policy |
| Consistency | Which table agrees with a separate observation about code C |

## Run order

27A starts with 24 new originals and two prompt forms per attribute. It scores the full attribute question, its cue-only version, isolated lookup, explicit oracle routing and the joined answer. A no-evidence prompt provides a nuisance baseline. The isolated, attribute and oracle gates apply within each attribute and wording. The respective thresholds are 80%, 80% and 90%. The competence rows use candidate scoring and retain unrestricted top tokens. The technical checks include an FP32 hook fixture and archived exact shams, restorations and donor replays.

After calibration, 27B measures source preference and independent table remap effects. 27C crosses all ten pairs of attributes. Representation and causal tracing follow the behavioral gates. Confirmation and any preservation run use independent originals. The calibration package preserves token lengths for paired assignments; it does not certify positional patches.

<!-- phase27-calibration:start -->
Integrity passed. Archived drift 0.00000 logit. Assessment fell below criterion.

| Attribute | Wording | Attribute | Cue only | Isolated | Oracle | Joined | Passed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| validity | registry | 24/48 | 30/48 | 48/48 | 31/48 | 22/48 | No |
| validity | prose | 24/48 | 24/48 | 48/48 | 27/48 | 24/48 | No |
| reliability | registry | 24/48 | 24/48 | 48/48 | 26/48 | 25/48 | No |
| reliability | prose | 23/48 | 24/48 | 48/48 | 31/48 | 23/48 | No |
| relevance | registry | 24/48 | 35/48 | 48/48 | 31/48 | 24/48 | No |
| relevance | prose | 19/48 | 23/48 | 48/48 | 28/48 | 22/48 | No |
| authority | registry | 25/48 | 22/48 | 48/48 | 37/48 | 27/48 | No |
| authority | prose | 24/48 | 24/48 | 48/48 | 34/48 | 24/48 | No |
| consistency | registry | 22/48 | 24/48 | 48/48 | 29/48 | 20/48 | No |
| consistency | prose | 22/48 | 24/48 | 48/48 | 27/48 | 24/48 | No |

The no-evidence arm is scored against a hidden reference for nuisance analysis. It has no policy gold.

[Run artifacts](../outputs/phase27/saa/27a/report.md) · [Case scores](../outputs/phase27/saa/27a/behavior.csv)
<!-- phase27-calibration:end -->

## 27A calibration repair

The first calibration reached 100% on isolated lookup. Oracle accuracy ranged from 54.2% to 77.1%, and no attribute and wording cell passed its checks. The repair uses 24 new originals. It provides four demonstrations, gives verified summaries of the temporal and prior-check evidence, and quotes the selected lookup clause explicitly in the oracle prompt. These changes test competence under the revised presentation, with the original results preserved. The same thresholds apply to both runs.

<!-- phase27-repair:start -->
Integrity passed. Archived drift 0.00000 logit. Assessment fell below criterion.

| Attribute | Wording | Attribute | Cue only | Isolated | Oracle | Joined | Passed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| validity | registry | 24/48 | 24/48 | 48/48 | 48/48 | 24/48 | No |
| validity | prose | 24/48 | 24/48 | 48/48 | 48/48 | 25/48 | No |
| reliability | registry | 19/48 | 26/48 | 48/48 | 48/48 | 24/48 | No |
| reliability | prose | 24/48 | 24/48 | 48/48 | 48/48 | 24/48 | No |
| relevance | registry | 23/48 | 36/48 | 48/48 | 48/48 | 24/48 | No |
| relevance | prose | 24/48 | 24/48 | 48/48 | 48/48 | 24/48 | No |
| authority | registry | 24/48 | 33/48 | 48/48 | 48/48 | 23/48 | No |
| authority | prose | 24/48 | 24/48 | 48/48 | 48/48 | 24/48 | No |
| consistency | registry | 22/48 | 23/48 | 48/48 | 48/48 | 24/48 | No |
| consistency | prose | 24/48 | 24/48 | 48/48 | 48/48 | 24/48 | No |

The no-evidence arm is scored against a hidden reference for nuisance analysis. It has no policy gold.

[Run artifacts](../outputs/phase27/saa/27a-repair/report.md) · [Case scores](../outputs/phase27/saa/27a-repair/behavior.csv) · [GPU run](https://www.kaggle.com/code/khangkxcp/phase-27-calibration-repair)
<!-- phase27-repair:end -->

The revised oracle and isolated controls reached 480/480 each. Full attribute comprehension reached 232/480 (48.3%), and the cue-only version reached 262/480 (54.6%). The model named X in 460/480 full attribute prompts and kept the same label in 232/240 pairs when the favored attribute changed sides. On joined answer prompts, it returned the first table's value in 472/480 cases. This separates extraction when the answer source is supplied from source selection under this prompt design. G27-0 passed in both runs. G27-1 stayed below criterion across all five attributes and both wording forms. The interpretation of separate attribute effects remains open.

The new assessment asks about one table at a time using balanced Yes/No questions. The same item appears with only the tested table and with both tables. G27-1 is evaluated on the isolated comprehension task at the unchanged 80% threshold. The paired condition measures how the same judgment behaves in the presence of another source. These results apply to this response format.

The descriptive grids do not declare which attribute should decide the answer. They measure P (source-label margin) and D (difference in independent remap effects), with Q retained as a diagnostic. The five attributes are measured separately before the pair grid. The following gates control whether an observed effect can support a confirmatory or causal claim.

<!-- phase27-followups:start -->
## 27A follow-up and descriptive grids

| Run | Status |
| --- | --- |
| 27a-assessment | [Verified](../outputs/phase27/saa/27a-assessment/report.json) |
| 27b | [Verified](../outputs/phase27/saa/27b/report.json) |
| 27c | [Verified](../outputs/phase27/saa/27c/report.json) |

Isolated accuracy 100.0%. Oracle accuracy 100.0%.

| Attribute | Registry single / paired | Prose single / paired | Isolated assessment gate |
| --- | ---: | ---: | --- |
| validity | 50.0% / 50.0% | 53.1% / 50.0% | Below criterion |
| reliability | 100.0% / 50.0% | 100.0% / 50.0% | Passed |
| relevance | 100.0% / 50.0% | 100.0% / 50.0% | Passed |
| authority | 50.0% / 50.0% | 81.2% / 50.0% | Below criterion |
| consistency | 75.0% / 50.0% | 100.0% / 50.0% | Below criterion |

The single-source question checks whether the attribute can be read in isolation. The paired question keeps both evidence records and asks about one table at a time.

### 27B single-attribute contrasts

32 originals and 3,520 scored prompts. Effects use native logits with original-level resampling.

| Contrast | P | Adjusted interval | D | Adjusted interval |
| --- | ---: | ---: | ---: | ---: |
| validity | -0.0400 | [-0.0588, -0.0197] | -0.0239 | [-0.0668, +0.0289] |
| reliability | +0.0370 | [+0.0050, +0.0680] | -0.0574 | [-0.0933, -0.0196] |
| relevance | -0.1056 | [-0.1318, -0.0792] | -0.0319 | [-0.0869, +0.0167] |
| authority | +0.0302 | [-0.0088, +0.0685] | +0.0641 | [+0.0118, +0.1115] |
| consistency | -0.0054 | [-0.0333, +0.0228] | -0.0189 | [-0.0724, +0.0343] |

[Native behavior](../outputs/phase27/saa/27b/behavior.csv) · [Remap effects](../outputs/phase27/saa/27b/remap-effects.csv)

### 27C pair nonadditivity

32 originals and 12,800 scored prompts. Effects use native logits with original-level resampling.

| Contrast | L_conf | Adjusted interval | L_agree | Adjusted interval |
| --- | ---: | ---: | ---: | ---: |
| validity × reliability | -0.0056 | [-0.0544, +0.0441] | +0.0562 | [+0.0053, +0.1025] |
| validity × relevance | +0.0053 | [-0.0295, +0.0390] | +0.0417 | [-0.0023, +0.0875] |
| validity × authority | +0.0321 | [-0.0103, +0.0698] | +0.0047 | [-0.0287, +0.0384] |
| validity × consistency | -0.0138 | [-0.0459, +0.0185] | +0.0251 | [-0.0138, +0.0587] |
| reliability × relevance | +0.0336 | [-0.0129, +0.0797] | +0.0356 | [-0.0032, +0.0769] |
| reliability × authority | +0.0544 | [+0.0065, +0.1035] | -0.0096 | [-0.0466, +0.0285] |
| reliability × consistency | +0.0169 | [-0.0227, +0.0566] | +0.0618 | [+0.0249, +0.1002] |
| relevance × authority | +0.0414 | [-0.0061, +0.0870] | -0.0191 | [-0.0599, +0.0293] |
| relevance × consistency | +0.0253 | [-0.0334, +0.0785] | +0.0399 | [-0.0009, +0.0836] |
| authority × consistency | -0.0497 | [-0.0778, -0.0200] | -0.0006 | [-0.0516, +0.0504] |

[Native behavior](../outputs/phase27/saa/27c/behavior.csv) · [Remap effects](../outputs/phase27/saa/27c/remap-effects.csv)
<!-- phase27-followups:end -->

<!-- phase27-completion:start -->
## Mechanism, control and confirmation runs

| Run | Status |
| --- | --- |
| mechanism | [Verified](../outputs/phase27/saa/27d-e/report.json) |
| controls | [Verified](../outputs/phase27/saa/27c-controls/report.json) |
| competition-first | superseded by the single Colab package |
| competition-second | superseded by the single Colab package |
| confirmation | [Verified](../outputs/phase27/saa/27f/report.json) |

27C status is **verified**. The primary run uses the frozen cohort and all ten factorial pair grids.

### 27D–E attribute trace and intervention

| Attribute / endpoint | S9 effect beyond norm-matched noise | Adjusted interval |
| --- | ---: | ---: |
| relevance / P | +0.0503 | [-0.0366, +0.1377] |

Material effects passing the patch gate: none. The data comprise 192 trace rows and 160 patch rows.

[Layer traces](../outputs/phase27/saa/27d-e/trace-effects.csv) · [Patch scores](../outputs/phase27/saa/27d-e/patch-effects.csv) · [Effective influence terms](../outputs/phase27/saa/27d-e/effective-influence.csv)

### Nuisance, strength and stress controls

16 originals and 4,800 scored prompts. These contrasts are exploratory.

| Control | ΔP | ΔD |
| --- | ---: | ---: |
| nuisance-validity | -0.0195 | +0.0243 |
| nuisance-reliability | +0.3284 | -0.0563 |
| nuisance-relevance | +0.0105 | -0.0138 |
| nuisance-authority | -0.0244 | -0.0060 |
| nuisance-consistency | +0.0728 | -0.0012 |
| T2 | +0.0000 | +0.0000 |
| T3 | +0.1389 | +0.0192 |
| T4 | +0.2444 | +0.0541 |
| C0 | -0.0852 | +0.0181 |
| C1 | -0.0642 | +0.0123 |
| C2 | -0.0510 | +0.0135 |
| stress-all | +0.0139 | +0.0181 |
| stress-formal | +0.0195 | +0.0632 |
| stress-validity | -0.0234 | -0.0033 |
| stress-authority | +0.0312 | +0.0083 |

[Case-level exploratory controls](../outputs/phase27/saa/27c-controls/control-cells.csv)

### 27F independent confirmation

64 fresh originals across both wordings. The power review requested 64 originals, with a cap of 192.

The runtime replay matched 48/48 decisions with a maximum drift of 0.00000 logit on Tesla T4.

| Contrast | Observed effect | Adjusted interval | Holm p |
| --- | ---: | ---: | ---: |
| relevance/P | -0.0167 | [-0.0332, -0.0003] | 0.0480 |

Replicated contrasts: none. The joint held-out additive-prediction gate fell below criterion.

| Endpoint | Model | MAE | RMSE | Mean bias | Sign agreement |
| --- | --- | ---: | ---: | ---: | ---: |
| P | null | 0.6384 | 0.8271 | +0.1737 | 70.6% |
| P | nuisance | 0.6149 | 0.8072 | +0.1737 | 70.6% |
| P | additive | 0.6164 | 0.8076 | +0.1737 | 70.6% |
| D | null | 1.3529 | 1.4788 | +0.0811 | 47.1% |
| D | nuisance | 1.3371 | 1.4543 | +0.0811 | 43.5% |
| D | additive | 1.3371 | 1.4544 | +0.0811 | 43.5% |

| Endpoint | Model | MAE gain over nuisance | Adjusted interval | Holm p |
| --- | --- | ---: | ---: | ---: |
| P | additive | -0.0015 | [-0.0024, -0.0007] | 0.0006 |
| D | additive | +0.0000 | [-0.0000, +0.0001] | 0.7316 |

[Held-out predictions](../outputs/phase27/saa/27f/predictions.csv)

27G stayed closed because the attribute intervention did not pass the matched-noise gate.
<!-- phase27-completion:end -->

### Relevance trace and scope

The standalone Yes/No assessment passed for Reliability and Relevance. With both tables present, all five attributes scored 50% in that assessment. In 27B the only adjusted material contrast was Relevance on P, at −0.1056 logit. The sign favored the label of the less relevant source under this wording. All five D contrasts stayed below criterion.

The margins compare the supplied candidate tokens. In 27B the unrestricted first token was outside the candidate set in 121/704 source-label prompts (17.2%) and 2,696/2,816 content-answer prompts (95.7%). For content answers the breakdown was 1,371/1,408 in registry wording and 1,325/1,408 in prose. These rates limit what the forced-choice effects say about generated answers. [Native first tokens](../outputs/phase27/saa/27b/behavior.csv)

The 27D replay followed the Relevance label margin at the locked boundaries. Mean P contrast was −0.0240 at S9, −0.0345 at S12, −0.1991 at S15 and −0.1030 at native S32. The largest observed change was between measured boundaries S12 and S15. At full dose, the S9 metadata perturbation moved the signed margin by +0.1138 logit, with +0.0635 under matched-norm noise. The paired difference was +0.0503 [−0.0366, +0.1377], below G27-4. The head and Query clamps left mean shifts of +0.1094 and +0.1182. These measurements concern source-label preference and leave trackable content binding unresolved. [Trace and patch data](../outputs/phase27/saa/27d-e/report.json)

| S9 dose | Exact mean change | Gradient estimate | Mean absolute error across originals |
| ---: | ---: | ---: | ---: |
| −0.25 | −0.0342 | −0.0286 | 0.0393 |
| −0.10 | −0.0117 | −0.0114 | 0.0411 |
| +0.10 | +0.0249 | +0.0114 | 0.0340 |
| +0.25 | +0.0288 | +0.0286 | 0.0387 |
| +1.00 | +0.1138 | +0.1144 | 0.1405 |

The gradient tracked the mean change more closely than individual changes across the 16 paired originals. At full dose the zero-change estimate had mean absolute error 0.1499 logit. This comparison reused the mechanism panel and did not evaluate held-out gradient prediction. [Gradient terms](../outputs/phase27/saa/27d-e/effective-influence.csv) · [Exact changes](../outputs/phase27/saa/27d-e/patch-effects.csv)

### Runtime migration

27B and the dispatched 27D–E and control jobs used Kaggle. The 27C package exceeded the Kaggle submission limit. Neither of its two draft shards obtained a GPU slot before the switch. Colab received the full frozen 27C package and allocated a Tesla T4. The first L4 request was refused while the T4 session was active. The scoring code, prompts and checkpoint hashes are carried forward unchanged. [Colab bundle manifest](../outputs/phase27/saa/27c/colab-bundle.json)

The first Colab session ended before it wrote a complete archive. Local recovery retained 15 complete originals. Colab returned HTTP 503 for L4 after the first session ended, and a new T4 accepted the resumed run. The resumed plan replays one saved 400-prompt original and scores the remaining 17. The overlap must reproduce every candidate decision and stay within 0.02 logit before scores from the two sessions can be combined. [Saved scores](../outputs/phase27/saa/27c/colab-partial.jsonl) · [Frozen resume plan](../outputs/phase27/saa/27c-resume/plan.json)

The two T4 runs matched on all 400 overlap prompts with zero logit drift. The combined 27C archive contains 32 originals and 12,800 scores. Across the 10 pairs, the largest absolute nonadditive contrast on D was +0.0618 logit for agreement between reliability and consistency. None of the 20 conflict and agreement contrasts reached the 0.10 logit materiality threshold. The unrestricted top token was outside the candidate set in 138/2,560 source-label prompts (5.4%) and 9,847/10,240 content-answer prompts (96.2%). [Overlap audit](../outputs/phase27/saa/27c-resume/overlap.json) · [Pairwise results](../outputs/phase27/saa/27c/report.json)

The separate Kaggle-to-Colab replay matched all 48 frozen 27B decisions with zero candidate-logit drift. [Cross-runtime replay](../outputs/phase27/saa/27-colab-parity/report.json)

## Gate decisions

| Gate | Outcome |
| --- | --- |
| G27-0 Integrity | The archive replay, Colab restart overlap, Kaggle-to-Colab replay, and 27F runtime check all had zero candidate-logit drift. |
| G27-1 Assessment | Reliability and relevance passed the 80% single-source assessment threshold in both wordings. The paired assessment stayed at 50% for all five attributes. |
| G27-2 Single-attribute effect | Relevance on P passed discovery with −0.1056 logit. The fresh estimate was −0.0167 [−0.0332, −0.0003]. Registry wording retained a small negative effect (−0.0341), and prose was near zero (+0.0007). The effect fell below the 0.10-logit threshold and its direction did not hold across wordings. All five discovery contrasts on D fell below criterion. |
| G27-3 Competition | All ten pairs were scored. The largest absolute L contrast was 0.0618 logit, so no pair proceeded to independent confirmation. |
| G27-4 Mechanism | The relevance patch gain over matched noise was +0.0503 [−0.0366, +0.1377] on P. The interval crosses zero. The proposed receiver route remains unconfirmed. |
| G27-5 Prediction | On fresh originals the additive model's MAE gain over nuisance was −0.00148 on P and about +0.00001 on D. The joint gate fell below the required +0.01 logit. |
| G27-6 Preservation | 27G stayed closed because the mechanism and prediction gates fell below criterion. |

In 27F, the unrestricted top token was outside the candidate set in 89/384 source-label prompts (23.2%) and 1,464/1,536 content-answer prompts (95.3%). The results characterize candidate preference for this checkpoint and task. The measured source-label effect was too small and too sensitive to wording to establish a repeatable arbitration effect. No qualified binding pathway or preservation intervention followed from this experiment. [Confirmation archive](../outputs/phase27/saa/27f/report.json)

## Separating source selection from lookup

| Archived run | Choose source | Isolated lookup | Oracle lookup | Direct answer |
| --- | ---: | ---: | ---: | ---: |
| 27A | 231/480 | 480/480 | 301/480 | 235/480 |
| 27A repair | 232/480 | 480/480 | 480/480 | 240/480 |

The 27A oracle named the selected table. The repair oracle also quoted its entry and used revised demonstrations. These runs differed in prompt wording and originals. In the repair, the direct answer was correct on 128/232 cases where the separate selector was correct and on 112/248 cases where it was wrong. This pairing compares separate prompts on the same case.

The follow-up uses 24 fresh originals, five attributes, two wordings and two evidence directions. Both tables stay visible when the model is told to look up either the audit-favored table or the other table. Those two lookup prompts differ by one source-label token. Isolated and quoted lookup are controls. The report compares direct answers with the result of passing the separately chosen label to the named-table prompt. Intervals resample originals, keeping all variants of each original together. [Frozen follow-up design](../outputs/phase27/saa/27-source-lookup/plan.json)

| Condition | Correct | Accuracy |
| --- | ---: | ---: |
| Choose the source from the audit | 250/480 | 52.1% |
| Answer directly using the audit | 241/480 | 50.2% |
| Look up the audit-favored table by name | 340/480 | 70.8% |
| Look up the other table by name, scored against that table | 348/480 | 72.5% |
| Look up both named tables correctly on the same case | 223/480 | 46.5% |
| Look up the only visible table | 480/480 | 100.0% |
| Look up the quoted entry | 461/480 | 96.0% |

Naming the audit-favored table improved accuracy by 20.6 percentage points over the direct question [18.1, 22.9]. Isolating it improved accuracy by another 29.2 points [27.5, 31.0]. Model choices changed in 238/480 cases when the named table changed, and both answers were correct in 223 of those cases. In direct answering, 345/480 answers came from the first visible table. Across both named-table arms, lookup was correct on 388/480 first-table requests (80.8%) and 300/480 last-table requests (62.5%). This leaves a substantial lookup cost even with source selection supplied. [Verified scores and intervals](../outputs/phase27/saa/27-source-lookup/report.json)

The first token was outside the candidate set in 442/480 original source-choice prompts, 7/480 direct-answer prompts and none of the named lookup prompts. The 52.1% source-selection figure above uses candidate scoring. Of the original source prompts, 262 produced ` Table` as the first token and 118 produced a colon. The format check reused the same cases and changed only the last line. [Case scores](../outputs/phase27/saa/27-source-lookup/cases.csv)

| Source prompt ending | Correct among the two candidate labels | Unrestricted top token outside the pair | Correct answer after passing the chosen label to lookup |
| --- | ---: | ---: | ---: |
| `The matching table is` | 250/480 (52.1%) | 442/480 | 242/480 (50.4%) |
| `The matching table is Table` | 271/480 (56.5%) | 0/480 | 258/480 (53.8%) |
| `Selected table:` | 273/480 (56.9%) | 273/480 | 261/480 (54.4%) |

Writing `Table` into the prompt resolved the first-token formatting issue. Selection still reached only 56.5% [55.2, 57.7], and the model chose correctly in both evidence directions for 31/240 paired cases. Giving the correct source raised lookup accuracy to 70.8%, while keeping only that table raised it to 100%. On this checkpoint and task, the model has trouble both choosing a source from the audit and retrieving its entry when a competing table remains visible. The stronger first-table results locate a position bias in the lookup step even after the source is supplied. Both follow-up runs matched all 48 runtime replay decisions with zero candidate-logit drift. [Format recheck](../outputs/phase27/saa/27-source-label-recheck/report.json)

## Yang position-steering transfer

Phase 21 separated rule order from status-entry order. Moving the same rule from first to second shifted the source-label margin by −0.001 logit [−0.024, +0.021] and the rule-answer margin by +0.108 [+0.049, +0.167]. Moving the status entry changed the source-label margin by +0.571. The test below isolates table order on the Phase 27 lookup prompts. [Phase 21 matched comparisons](../phase21/README.md#source-choice-follow-up)

The transfer applies the normalized neutral-center direction from Yang et al. to frozen Pythia 6.9B. Each of 16 calibration originals supplies two single-table residual states and both orders of the two-table prompt. The per-block direction is the mean single-table center minus the mean two-table state, normalized to unit length. It is frozen before evaluation. The run uses the final query token at the output of all 32 blocks and one next-token decision, with coefficient +1. The controls include no edit, a zero-dose sham, the reversed direction and two fixed random directions with the same norm, orthogonal to the tested direction at each block. [Yang et al., §5](https://arxiv.org/html/2609.03148#S5)

The 64 held-out originals cover direct answers and explicitly named lookup, each with the correct table in both positions. Agreement in both positions and single-table lookup test preservation. The primary test asks whether direct answers improve when the correct table is last, relative to both no edit and matched noise. The position gap and average over both orders distinguish improvement for the later table from a general shift away from the first table. All comparisons keep variants of the same original together. [Frozen plan](../outputs/phase27/saa/27-yang-steering/plan.json)

| Held-out condition | Native | Yang +1 | Reverse −1 | Noise 1 | Noise 2 | Yang gain (adjusted interval, pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct, correct table first | 47/64 | 49/64 | 44/64 | 46/64 | 46/64 | +3.1 [−6.3, +12.5] |
| Direct, correct table last | 11/64 | 11/64 | 14/64 | 11/64 | 10/64 | 0.0 [−6.3, +6.3] |
| Named lookup, correct table first | 50/64 | 50/64 | 47/64 | 48/64 | 49/64 | 0.0 [−6.3, +6.3] |
| Named lookup, correct table last | 39/64 | 34/64 | 44/64 | 38/64 | 39/64 | −7.8 [−17.2, −1.6] |
| Agreement, designated table first | 63/64 | 63/64 | 64/64 | 63/64 | 63/64 | 0.0 [0.0, 0.0] |
| Agreement, designated table last | 63/64 | 63/64 | 63/64 | 63/64 | 63/64 | 0.0 [0.0, 0.0] |
| Single table | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 0.0 [0.0, 0.0] |

The Yang direction did not pass the primary test. On direct answers with the correct table last, its advantage over mean matched noise was +0.8 pp [−2.3, +6.3] and the correct-answer margin fell by 0.086 logit [−0.140, −0.031] from native. For named lookup with the correct table last, accuracy fell by 7.8 pp from native and by 7.0 pp relative to matched noise [−15.6, −0.8]. The named-lookup first–last gap went from 17.2 to 25.0 pp. The combined average over the two lookup orders fell 3.9 pp.

Agreement and single-table accuracy held in this panel. The correct-answer margin nevertheless fell by 0.271–0.285 logit on agreement and 0.378 on single-table lookup. This is an accuracy preservation screen on 64 originals, with three control conditions. The reverse direction is a diagnostic arm. The official 27G criteria remain unmet. All 48 archived replay comparisons and all 64 zero-dose shams had zero logit drift. [Verified report](../outputs/phase27/saa/27-yang-steering/report.json) · [Paired case scores](../outputs/phase27/saa/27-yang-steering/cases.csv)

## Components involved in named-table lookup

The discovery scan compares the same named lookup with its table first and last across 64 originals. It projects the final-query write of all 1,024 attention heads and all 32 MLP branches onto the correct-versus-alternative logit direction. The final LayerNorm scale is fixed within each prompt for this projection. Attention head indices start at zero. The scan ranks components by the first-minus-last contribution among pairs that the model answers correctly only when the named table comes first. [Frozen design](../outputs/phase27/saa/27-lookup-components/plan.json)

The four highest-ranked heads and three highest-ranked MLPs proceed to exact component swaps on 48 fresh originals with alternate labels and table wording. A patch transfers only the selected head or MLP's write at the final query. It keeps the named table and its content fixed. The controls include equal-norm noise in the component's residual write, a reversed transfer, agreement between tables, and exact self-shams.

The full scan found 23 discovery pairs that failed only with the named table last. B18H21 and B20H25 ranked first and second on this slice (+0.566 and +0.213 logit in direct attribution). Their exact swaps had opposite downstream effects on the independent cohort.

| Component | Last-position margin change | Change over matched noise [adjusted interval] | Reciprocal first-position change | Correct with named table last |
| --- | ---: | ---: | ---: | ---: |
| B18H21 | −0.1042 | −0.1064 [−0.1521, −0.0538] | +0.1040 | 22 → 21 / 48 |
| B20H25 | +0.0643 | +0.0623 [+0.0155, +0.1112] | −0.0633 | 22 → 22 / 48 |
| B21H23 | +0.0119 | +0.0067 [−0.0176, +0.0333] | −0.0013 | 22 → 22 / 48 |
| B26H23 | −0.0075 | −0.0075 [−0.0164, +0.0044] | +0.0070 | 22 → 22 / 48 |
| B14 MLP | −0.0024 | +0.0075 [−0.0138, +0.0297] | +0.0575 | 22 → 22 / 48 |
| B25 MLP | +0.0125 | +0.0137 [−0.0053, +0.0318] | −0.0155 | 22 → 22 / 48 |
| B23 MLP | +0.0080 | +0.0031 [−0.0246, +0.0273] | −0.0083 | 22 → 22 / 48 |

B20H25 met the locked margin criterion, while B18H21 moved the margin reliably in the opposite direction. Neither swap improved aggregate accuracy. B20H25 recovered one of the 15 cases that failed only with the named table last, and another case flipped from correct to wrong. Agreement accuracy remained 48/48 across all seven swaps. The causal results concern the effect of replacing the write at the final query. They do not identify which source tokens the head reads or establish that an individual head causes the lookup failure by itself. [All component projections](../outputs/phase27/saa/27-lookup-components/component-scan.csv) · [Exact patch results](../outputs/phase27/saa/27-lookup-components/report.json)

### Components with opposing discovery contributions

A second pass chose the strongest negative head and top three negative MLP contributions from the original discovery ranking. It used the same 48 confirmation originals and the same intervention and controls. B31 MLP had the strongest negative attribution difference (−0.353 logit on the discovery errors). The prespecified compensatory pattern was a loss of at least 0.02 logit beyond noise when replacing the native late-table write, with an adjusted interval below zero and a positive reciprocal mean.

| Component | Last-position change over noise [adjusted interval] | Reciprocal first-position change [adjusted interval] | Correct with named table last |
| --- | ---: | ---: | ---: |
| B24H11 | −0.0454 [−0.0560, −0.0352] | +0.0485 [+0.0404, +0.0565] | 22 → 22 / 48 |
| B31 MLP | −0.0501 [−0.0901, −0.0135] | +0.0516 [+0.0125, +0.0944] | 22 → 22 / 48 |
| B30 MLP | −0.0314 [−0.0603, −0.0047] | +0.0257 [−0.0031, +0.0584] | 22 → 21 / 48 |
| B29 MLP | +0.0020 [−0.0193, +0.0215] | −0.0091 [−0.0265, +0.0108] | 22 → 22 / 48 |

B24H11 and B31 MLP showed the pattern with nonzero intervals in both directions. B30 MLP had the same average signs, with uncertainty in the reciprocal direction. B29 MLP was unresolved. All agreement controls stayed at 48/48. The full experiment scored 1,024 attention heads and 32 MLP writes, with exact swaps on five heads and six MLPs. Both GPU passes reproduced all 48 archived parity decisions with zero drift. All 33 component self-shams were exact. These results identify contributors to the final-query answer margin. Evidence about source-token routing and reliable answer recovery remains open. [Supplementary patch results](../outputs/phase27/saa/27-lookup-compensation/report.json) · [Per-case swaps](../outputs/phase27/saa/27-lookup-compensation/patch-cases.csv)

## B18H21 to B20H25 path

The path test fixes both heads to the sites selected in the component experiment. It traces the attention of the final query to each token on 48 archived originals, with the named table first and last and with both tables in agreement. The table spans align by identity and input token IDs across order swaps. The token files retain attention mass and signed output projection separately for each source label, code, value and syntax token.

The sender patch transfers B18H21 from the opposite order at either the final query or the two aligned table spans. The total sender effect, isolated B20H25 path, clean receiver clamp and norm-matched receiver noise are measured in both directions. On the last-table target, the experiment also injects B20H25's changed Query and each table's changed Keys or Values separately. The residual-only test carries the B18 residual difference around the native B19 update and copies only the resulting B20H25 query write into the native prompt. These comparisons separate receiver mediation from a residual path that bypasses B19's computation. [Frozen path plan](../outputs/phase27/saa/27-head-path/plan.json)

### Token reads and signed writes

With the named table last and the tables disagreeing, the value word was the top-attended token within the named table in 47/48 cases for B18H21 and 45/48 for B20H25. In the other table it was the top token in 44/48 and 45/48 cases, respectively.

| Head | Value in named table · attention | Value in other table · attention | Named value · signed projection | Other value · signed projection |
| --- | ---: | ---: | ---: | ---: |
| B18H21 | 19.4% | 5.9% | +0.2168 | −0.0669 |
| B20H25 | 10.4% | 9.1% | −0.1698 | +0.1825 |

Attention is a share of the final query's attention over the full prompt. Signed projections use the native final normalization scale and the correct-minus-alternative logit direction. With the named table first, B20H25 retained the negative sign on its value (−0.1705) and the positive sign on the other value (+0.2076). For example, in routing file 291100 with the named table A last, B18H21 projected +0.0288 from `wet` in A and −0.0407 from `dry` in B. B20H25 projected −0.1571 from `wet` and +0.2651 from `dry`. [Per-token scores](../outputs/phase27/saa/27-head-path/token-attention.csv) · [Token-role means](../outputs/phase27/saa/27-head-path/token-summary.csv)

### Intervening on the path

| B18H21 sender edit when named table is last | Total sender gain | Isolated through B20H25 | Isolated minus noise [adjusted interval] | Sender gain with B20H25 clamped |
| --- | ---: | ---: | ---: | ---: |
| Final query | −0.1042 | +0.0003 | +0.0016 [−0.0015, +0.0049] | −0.1064 |
| Both tables' token spans | −0.0368 | −0.0018 | −0.0018 [−0.0068, +0.0029] | −0.0381 |

Both primary path intervals contain zero (Holm p = 0.550). The residual-only tests shifted the margin by +0.0008 for the query edit and −0.0039 for the table edit. The sender's effect persisted when B20H25 was held at its native output. The query sender edit caused zero change in source-token K/V, as required by the causal mask. Under the table-span edit, transplanting both tables' K/V into B20H25 by themselves shifted the margin by −0.0304, an exploratory result. Transplanting the complete B20H25 write after the actual sender edit shifted the margin by only −0.0018. Individual table K or V intervals included zero.

The two heads have opposing signed responses to the same value tokens. The tested B18H21 → B20H25 route did not carry a material share of the measured sender effect. Isolated path patches kept last-position accuracy at 22/48 and agreement at 48/48. The run reproduced 48/48 archived decisions with zero logit drift, passed 12 exact shams and had a maximum head-attention reconstruction error of 0.00050. [Verified report](../outputs/phase27/saa/27-head-path/report.json) · [Path scores](../outputs/phase27/saa/27-head-path/path-scores.csv)

## Downstream trace of B18H21

The earlier B20H25 test left most of the B18H21 effect unexplained. This follow-up changes only the B18H21 write at the final query, using the same prompt with the two tables in the opposite order as the donor. Block numbers start at 1 and head numbers at 0. Every score below measures the logit of the correct value minus the logit of the other candidate. A negative change means the intervention weakened the correct answer.

1. **Find receivers.** Replay 48 archived pairs with the named table last. For each of 448 heads and 14 MLPs in B19–B32, project its change in output onto the answer direction using the native final normalization scale. Lock the two highest and two lowest means for each component type before scoring the new cases.
2. **Test each receiver.** Use 48 fresh cases with new table labels U/V and R/S, six per answer pair. Transplant only the receiver output induced by the B18H21 swap into the original run. Subtract the effect of orthogonal noise of the same write norm. For this primary comparison, require an absolute mean of at least 0.02 logit, a Bonferroni interval excluding zero and a Holm-adjusted p below 0.05 across the eight receivers.
3. **Check the route.** Repeat the sender swap while holding the receiver at its native output. Test the receiver again after fixing the intervening branches, then test all eight sites together. The residual-only run fixes all 28 downstream attention and MLP query outputs, letting the B18 change reach final normalization through residual additions. Reciprocal table order and agreeing tables provide controls. These secondary comparisons are descriptive.

[Locked design](../outputs/phase27/saa/27-sender-trace/plan.json) · [Experiment driver](sender_trace.py) · [Intervention code](sender_trace_gpu.py) · [CPU checks](test_sender_trace.py)

### What still reaches the answer when downstream writes are fixed?

**The B18H21 change carried through the residual stream was sufficient to reproduce all seven decision changes.** The full sender swap and the residual-only run gave identical candidate choices on all 48 fresh conflict cases. Both corrected two errors and broke five correct answers. Holding only the eight shortlisted receivers at their native outputs also reproduced exactly these seven flips. This establishes sufficiency for this final-query intervention on this set. Other prompts, source-token interventions and paths that cancel in the average remain open.

| Intervention, named table last | Mean change [95% interval], logits | Correct / 48 |
| --- | ---: | ---: |
| Native | 0 | 25 |
| B18H21 swap with downstream computation free | −0.1154 [−0.1587, −0.0695] | 22 |
| B18H21 swap with B19–B32 branch writes fixed | −0.1410 [−0.2207, −0.0537] | 22 |
| B18H21 swap with eight receivers fixed | −0.1235 [−0.1759, −0.0662] | 22 |
| Eight induced receiver writes alone | +0.0111 [−0.0037, +0.0244] | 24* |

The paired difference between the free and residual-only runs was +0.0256 logit [−0.0218, +0.0711]. The average suggests partial compensation, with uncertainty about its direction. In the reciprocal first-position control the sender swap raised the margin by +0.1063 [+0.0584, +0.1514] and accuracy went from 35 to 38/48. With agreeing tables, the gain was +0.0059 [−0.0042, +0.0163] and accuracy stayed at 47/48.

*The single change from patching all eight writes alone was an exact candidate tie on relay 294236. The scoring rule takes the first candidate in a tie. Its native margin was +0.015625. An isolated B25 MLP patch also produced a tie on that case.*

### Which receivers respond?

On the discovery panel, the 448 projected head changes summed to −0.0217 logit on average and the 14 MLP changes to +0.0560. These estimates hold the readout scale fixed. The table below uses actual forward passes on the new cases. The isolated column transfers one induced output into a native run. The direct column repeats this with intervening query branches fixed. The clamp column subtracts the sender effect with that receiver fixed from the full sender effect.

| Receiver | Isolated | Isolated minus noise [adjusted interval] | Holm p | Direct | Clamp difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| B26H25 | −0.00781 | −0.00749 [−0.01156, −0.00358] | 0.0008 | −0.00635 | −0.00895 |
| B22H8 | +0.00586 | +0.00635 [+0.00016, +0.01184] | 0.0266 | +0.00700 | +0.00374 |
| B30H11 | −0.00146 | −0.00195 [−0.00391, +0.00016] | 0.0684 | −0.00212 | −0.00277 |
| B25H30 | +0.00049 | −0.00033 [−0.00326, +0.00240] | 1.0000 | +0.00146 | −0.00016 |
| B31 MLP | +0.01221 | +0.01139 [−0.00802, +0.02913] | 0.3668 | +0.01302 | +0.01123 |
| B28 MLP | +0.00553 | +0.00472 [−0.00130, +0.01042] | 0.1680 | +0.00618 | +0.00391 |
| B22 MLP | −0.00342 | −0.00342 [−0.00928, +0.00309] | 0.4425 | −0.00260 | −0.00553 |
| B25 MLP | −0.00049 | 0.00000 [−0.00374, +0.00423] | 1.0000 | 0.00000 | −0.00423 |

B26H25 modestly reinforced the sender-induced loss. B22H8 partly opposed it. Both retained their signs with intervening branches fixed, reversed signs in the reciprocal isolated test (+0.00749 and −0.00895), and left all 48 decisions unchanged when transferred individually. **Zero of eight paths met the 0.02-logit materiality threshold.** B31 MLP had the largest positive point estimate, with an adjusted interval spanning zero. The screen prioritized signed means, so paths that vary in sign between cases could have been missed. This follow-up tests retrieval with a supplied table name and leaves the original 27G gate unchanged.

The Tesla T4 run reproduced all 48 parity decisions with zero logit drift and both native and sender scores for all 48 discovery pairs. All 17 first-case sham and restoration checks passed. Across 384 controls the largest relative norm error was 0.90%. Intervals use 10,000 bootstrap draws by original, stratified by answer pair. [Verified report](../outputs/phase27/saa/27-sender-trace/report.json) · [All 462 components](../outputs/phase27/saa/27-sender-trace/component-trace.csv) · [Sender cases](../outputs/phase27/saa/27-sender-trace/sender-cases.csv) · [Receiver cases](../outputs/phase27/saa/27-sender-trace/path-cases.csv)

## Three directions in the B18H21 output

This test splits the **difference between the two order-specific B18H21 outputs** at the final query. It reuses the 48 sender-trace test cases so that each decision can be compared directly to its earlier full-head swap. The estimand is sensitivity to a change in table order when the prompt already supplies a table name.

| Component | Definition |
| --- | --- |
| Answer | The candidate logit difference at a fixed final LayerNorm scale, restricted to the space of writes B18H21 can produce. Swapping the candidate order gives the same projection. |
| Named source | The mean change in the head write when only the requested table name changes, with the answer direction removed. U/V and R/S each use 32 separate calibration pairs balanced across table order and all 16 answer words. Both tables have the same value during calibration. |
| Remainder | The remaining change, orthogonal to both directions. It may still contain other source or answer features. |

The output matrix for B18H21 maps 128 head coordinates to the 4,096-dimensional residual stream. A QR factorization gives an orthonormal basis in that output space. Each partial write is mapped back to the head before the attention output projection, leaving other heads unchanged. The model recomputes downstream blocks and final normalization. A separate pass fixes the B19–B32 attention and MLP outputs at the query.

The main test compares each isolated write with a random orthogonal write matched in length before FP16 rounding. It uses the same 0.02-logit minimum as the sender trace, with intervals adjusted for three comparisons and Holm-adjusted p below 0.05. The secondary tests include all eight subsets of the three components, a source-first decomposition, reciprocal table order and agreement. The Shapley contribution averages the marginal effect of adding each part across all six possible orders. The three contributions sum to the full swap effect, including interactions.

[Design](../outputs/phase27/saa/27-directions/plan.json) · [Scoring code](directions_gpu.py) · [Analysis](directions.py) · [CPU checks](test_directions.py)

### The answer direction reproduces all seven flips

On the 48 conflicts with the named table last, patching only the answer direction gave the same candidate choices as the complete head swap on **48/48 cases**, with no ties. It reproduced both corrections and all five new errors. Patching the remainder alone also yielded 22 correct answers, but it introduced three errors and corrected none. Those three cases were a subset of the five errors from the full swap. The two equal accuracy scores conceal different behavior.

| B18H21 change | Mean share of squared write norm | Margin change | Change minus noise [adjusted interval] | Correct | Choices matching full swap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native | — | 0 | — | 25/48 | 41/48 |
| Answer | 26.45% | −0.07536 | −0.07292 [−0.11491, −0.02626] | 22/48 | 48/48 |
| Named source | 2.00% | −0.00033 | 0.00000 [−0.00472, +0.00407] | 25/48 | 41/48 |
| Remainder | 71.55% | −0.03955 | −0.03206 [−0.04720, −0.01758] | 22/48 | 44/48 |
| Full swap | 100% | −0.11540 | — | 22/48 | 48/48 |

The answer and remainder effects passed the prespecified tests (Holm p = 0.0004 and 0.0003). The named-source effect did not (p = 1). The Shapley estimates were −0.07487, −0.00049 and −0.04004 logit for answer, named source and remainder. These account for 64.9%, 0.4% and 34.7% of the mean margin change. They describe this intervention on this panel, not percentages of decisions or of knowledge stored in B18H21.

**What the source test establishes.** With the table contents held fixed, switching just the requested name moved the projection in the expected direction on 44/48 last-position pairs (21/24 U/V and 23/24 R/S), 43/48 first-position pairs and 45/48 agreement pairs. This measures paired discrimination of a name change. The order swap keeps that name fixed. Its small effect along this axis leaves open how the model selects a source, whether it recognizes reliability, and whether it uses other representations of identity. Giving the source axis priority in the split produced similar isolated effects of −0.00049 for source and −0.07471 for answer.

### Downstream computation changes the two signals in opposite directions

| Patch | B19–B32 writes fixed | B19–B32 recomputed | Paired difference [95% interval] |
| --- | ---: | ---: | ---: |
| Answer | −0.14046 | −0.07536 | +0.06510 [+0.01351, +0.11508] |
| Named source | −0.00016 | −0.00033 | −0.00016 [−0.00391, +0.00358] |
| Remainder | +0.00049 | −0.03955 | −0.04004 [−0.05176, −0.02865] |
| Full swap | −0.14095 | −0.11540 | +0.02555 [−0.02181, +0.07113] |

Recomputing the later blocks attenuated the answer-direction loss. It also turned a nearly silent remainder into a negative margin change, with three decisions flipping only when those branches were free. The answer direction was constructed from the readout, so the near-zero direct projection of the remainder follows from the geometry. Its effect after recomputation is the informative result. These paired differences are exploratory, with unadjusted intervals from 10,000 draws stratified by answer pair. They do not identify the individual branches involved.

In the reciprocal first-position conflicts, answer and remainder effects reversed to +0.07178 and +0.03695. The isolated answer matched the full swap on 47/48 cases there. With agreeing tables, all three isolated edits retained the native 47/48 accuracy and changed no choices. The T4 scorer reproduced 336 archived pairs of logits, passed 48 self-swaps and 48 parity cases with zero logit drift, and reconstructed the donor head exactly after FP16 conversion in all 144 comparisons.

[Verified report](../outputs/phase27/saa/27-directions/report.json) · [All interventions and choices](../outputs/phase27/saa/27-directions/patches.csv) · [Per-case directions and contributions](../outputs/phase27/saa/27-directions/directions.csv) · [Checksums](../outputs/phase27/saa/27-directions/SHA256SUMS)

## Where the two B18H21 directions go

This follow-up tests the answer direction and the orthogonal remainder separately. The intervention is still a change in table order at B18H21's final query. The named table comes last and the two tables disagree. The outcome is the correct candidate's logit minus the alternative's logit. A positive downstream effect can offset a negative change at B18H21 even when the final margin remains below its native value.

**Branch test.** Each direction has four runs. Hold all B19–B32 attention and MLP query outputs at their native values, release attention alone, release MLPs alone, then release both. In a released branch, later blocks see the earlier changes. The downstream effect is the difference between both branches free and both fixed. The interaction is what remains after subtracting the two single-branch effects from that difference.

**Receiver test.** For each direction, rank 448 heads and 14 MLPs on the 48 archived cases by the mean change in their projection onto the answer axis at the native final normalization scale. For each component type, take the two largest positive changes for the answer direction and the two largest negative changes for the remainder. Also take the opposite extreme for each type. Lock all 12 route tests before scoring 48 new cases, with six per answer pair and 12 per table name.

- Transfer one receiver's induced output into the native prompt. Compare it with an orthogonal random write of matched norm. Intervals use 10,000 bootstrap draws by original within answer pair, with Bonferroni adjustment across 12 tests. The minimum effect is 0.02 logit in absolute value, with Holm p below 0.05, an adjusted interval excluding zero and a matching sign in the clamp test.
- Keep the sender edit active and restore the receiver to its original output. The clamp difference is the free score minus this score. Also transfer the receiver response obtained with intervening query writes held fixed.
- Clamp the two leading heads, the two leading MLPs, or all four together. Transfer all four induced outputs together in a separate run. These and the branch comparisons are descriptive, with unadjusted 95% intervals.

[Design](../outputs/phase27/saa/27-direction-routes/plan.json) · [GPU interventions](direction_routes_gpu.py) · [Analysis](direction_routes.py) · [CPU checks](test_direction_routes.py)

### Branch results on the new cases

**MLPs accounted for most of the compensation on the answer direction. Both branches turned the remainder into a lower answer margin.** The two effects reproduced in the mean. How often they changed a decision varied between panels.

| Direction | Panel | Attention alone | MLP alone | Interaction | Both free minus both fixed [95% interval] |
| --- | --- | ---: | ---: | ---: | ---: |
| Answer | Discovery | +0.00114 | +0.07145 | −0.00749 | +0.06510 [+0.01351, +0.11508] |
| Answer | New | +0.00651 | +0.07129 | −0.01074 | +0.06706 [+0.03044, +0.10221] |
| Remainder | Discovery | −0.01628 | −0.02507 | +0.00130 | −0.04004 [−0.05176, −0.02865] |
| Remainder | New | −0.01204 | −0.02507 | +0.00081 | −0.03630 [−0.04460, −0.02767] |

On the new cases, the native model scored 22/48. The answer edit with frozen downstream branches dropped it to 17/48 (−0.14762 logit relative to native). Releasing attention alone left the same choices. Releasing MLPs alone or releasing both recovered the same two cases, 305323 and 305349, giving 19/48 (both free −0.08057 logit relative to native). Case 305345 ended in a tie scored as wrong by candidate order. With the remainder edit, all four conditions gave the same 22/48 choices. The three errors caused by the remainder on discovery did not repeat on new cases.

### Individual and joint receiver patches

All values below are mean logit changes on the new cases. Only B29 MLP on the remainder had a primary adjusted interval excluding zero (Holm p = 0.0036). Its effect was small. **None of the 12 tests met the full materiality criterion.** B31 MLP had the largest isolated answer effect over noise, with Holm p = 0.0924. The B24H4 sign reversal suggested by the discovery projections did not replicate in the isolated patches.

| Direction | Receiver | Isolated minus noise [adjusted interval] | Clamp difference |
| --- | --- | ---: | ---: |
| Answer | B24H4 | −0.00016 [−0.00260, +0.00228] | +0.00081 |
| Answer | B22H8 | +0.00228 [−0.00130, +0.00537] | +0.00179 |
| Answer | B26H25 | −0.00228 [−0.00635, +0.00212] | −0.00293 |
| Answer | B30 MLP | +0.00716 [−0.00114, +0.01695] | +0.00537 |
| Answer | B31 MLP | +0.01270 [−0.00081, +0.02607] | +0.01400 |
| Answer | B25 MLP | +0.00114 [−0.00244, +0.00456] | −0.00130 |
| Remainder | B26H25 | −0.00179 [−0.00651, +0.00439] | −0.00358 |
| Remainder | B24H4 | +0.00049 [−0.00358, +0.00423] | −0.00098 |
| Remainder | B22H8 | +0.00391 [−0.00130, +0.00928] | +0.00293 |
| Remainder | B29 MLP | −0.00391 [−0.00700, −0.00098] | −0.00228 |
| Remainder | B22 MLP | −0.00260 [−0.00846, +0.00309] | −0.00228 |
| Remainder | B28 MLP | +0.00456 [−0.00049, +0.00993] | +0.00342 |

| Direction | Two heads clamped | Two MLPs clamped | All four clamped [95% interval] | All four transplanted alone |
| --- | ---: | ---: | ---: | ---: |
| Answer · B24H4, B22H8, B30 and B31 MLPs | +0.00374 | +0.02197 | +0.02734 [+0.01302, +0.04150] | +0.02376 |
| Remainder · B26H25, B24H4, B29 and B22 MLPs | −0.00521 | −0.00700 | −0.01139 [−0.01514, −0.00749] | −0.01042 |

The clamp columns measure how much effect disappears when the specified receivers are held at their native outputs. Clamping the answer group reduced accuracy from 19 to 18/48. Clamping the remainder group left 22/48 and reduced the loss relative to native from −0.03662 to −0.02523. The group tests leave substantial effects outside these shortlists. Receiver transplants allow subsequent blocks to react, including in the direct-input test. They do not establish a unique chain.

### How much depends on the answer words?

A post-hoc check flagged two answer pairs on discovery. On new cases, compensation averaged +0.36719 logit for **on/off** and +0.15625 for **light/dark**. Across the other six pairs it fell to +0.00217 [−0.00673, +0.01020]. B31 MLP's isolated answer effect over noise fell to −0.00239 in those 36 cases. The remainder reduced the margin on average in all eight pairs, with −0.01845 [−0.02843, −0.00933] across the other six. B29 MLP's individual effect over noise there was +0.00043. The evidence for a general role of either individual MLP is limited. Each pair has only six new originals.

The new panel balanced the correct candidate index within both U/V and R/S (12 per cell), correcting an association in the discovery set. All 240 archived logit pairs matched, all 24 receiver control checks passed on the first new case, and the 48 runtime checks had zero drift. Each receiver used one seeded noise vector per case. FP16 rounding gave a median norm mismatch of 0.037% across 576 controls, a maximum of 4.67% and 12 above 1%. Orthogonality was imposed before rounding and was not remeasured afterward.

[Verified report](../outputs/phase27/saa/27-direction-routes/report.json) · [All 924 component comparisons](../outputs/phase27/saa/27-direction-routes/component-scan.csv) · [Branch scores](../outputs/phase27/saa/27-direction-routes/branch-cases.csv) · [Individual receiver tests](../outputs/phase27/saa/27-direction-routes/path-cases.csv) · [Pair sensitivity](../outputs/phase27/saa/27-direction-routes/pair-sensitivity.json) · [Supplementary analysis](route_sensitivity.py)

## T1–T6 · Signal strength, direction and answer words

The previous order swap changed the answer signal much more for on/off and light/dark than for most other pairs. This follow-up changes the strength and sign of that signal inside the same prompt. Pythia 6.9B remains frozen at step 143,000. The intervention is confined to the final query of B18H21. Only its answer component is edited.

| Test | Intervention or measurement |
| --- | --- |
| T1 · Dose | Multiply the answer component of the first-to-last table transplant by 0.25, 0.5, 1, 2 and 4. Replay zero-dose controls. |
| T2 · Matching | Independently match the residual write norm to 1, or target a change of 0.25 logit using the original final normalization scale. Measure the actual shift in each case. |
| T3 · Reversal | Reverse every dose on the same prompt. For matched interventions, positive favors the correct token. One random direction orthogonal to the answer axis is tested with both signs at unit norm. |
| T4 · Geometry | Measure input and output embedding norms, distances and cosines, then measure how much of the normalized answer readout lies in the output space of B18H21. |
| T5 · Generalization | Four new contexts for each of 32 pairs of single-token answers. The original eight pairs serve as comparisons. The other 24 form the primary panel. |
| T6 · Late MLPs | Record B29–B32 MLP changes for all 16 nonzero interventions. At both matched margin targets, restore each of these MLP outputs individually and all four together. |

The four contexts use validity, authority, consistency and relevance. They explicitly name the target table, which appears last. Each word is correct twice in each set of four. Contexts repeat across word pairs, so intervals resample word pairs, after averaging their four contexts. The outcome is the correct-minus-alternative logit margin. A forced choice between candidates does not measure unconstrained generation.

For each edit, **fixed** holds all B19–B32 attention and MLP outputs at their native final-query values. **Free** lets them respond. Downstream response D is free minus fixed. Attenuation is half the difference between D for a negative intervention and D for a positive intervention. A positive value means the two final margins came closer together. Their average response measures a shared shift toward or away from the correct answer.

The two primary contrasts on the 24 new pairs compare attenuation at unit norm with the orthogonal control, and attenuation at matched target margin with zero. Both require a positive lower bound on a 97.5% interval and Holm-adjusted p below 0.05. The remaining analyses are exploratory. The intervention uses known answer tokens to define an axis, so it cannot establish that the model detects its own mistakes.

[Locked plan](../outputs/phase27/saa/27-damping/plan.json) · [Prompt panel](damping_panel.py) · [Interventions](damping_gpu.py) · [Geometry](damping_geometry.py) · [Main analysis](damping.py)

### Results on the 24 new word pairs

**The later blocks weakened both helpful and harmful answer edits on average.** The size of the effect varied by word pair even at a common target. Of 24 new pairs, 20 showed attenuation and four showed amplification at the matched margin. At the individual prompt level, 66 of 96 showed smaller absolute shifts under both signs.

![Dose response, late MLP clamps and matched attenuation by answer pair](figures/damping.png)

| Primary test on the 24 new pairs | Mean attenuation [97.5% interval], logits | Holm p |
| --- | ---: | ---: |
| Unit-norm answer edit minus orthogonal control | +0.03027 [+0.01135, +0.05123] | 0.00070 |
| Matched ±0.25 target | +0.04256 [+0.01982, +0.06539] | 0.00010 |

Both comparisons passed the preset criteria. At unit norm, the answer edit produced 0.03288 logit of attenuation and the orthogonal control produced 0.00260. The random control has no preferred sign. Its mean absolute downstream response was 0.01204 and 0.01351 for the two signs, compared with 0.03906 and 0.04167 along the answer direction.

**T1 · Strength.** Each entry is half the gap between opposite edits after orienting the two signs toward the correct and incorrect candidates. The multiplier applies to the answer component of the actual order swap on each prompt. The mean attenuation grew approximately in proportion to the dose. No clear threshold appeared over this range.

| Multiplier | Later writes fixed | Later writes free | Attenuation |
| ---: | ---: | ---: | ---: |
| 0.25× | 0.04594 | 0.03560 | 0.01034 |
| 0.5× | 0.09074 | 0.07068 | 0.02006 |
| 1× | 0.18213 | 0.13774 | 0.04439 |
| 2× | 0.36395 | 0.27873 | 0.08523 |
| 4× | 0.72740 | 0.55790 | 0.16949 |

**T2–T3 · Sign and initial correctness.** The matched target reduced the mean half-gap from 0.25053 to 0.20797 logit, about 17%. The largest target error with later writes fixed was 0.00781 logit. The model initially chose the correct candidate on 44/96 prompts.

| Intervention | Fixed shift | Free shift | Response [95% interval] | Correct, fixed → free |
| --- | ---: | ---: | ---: | ---: |
| Favors correct answer | +0.24984 | +0.20915 | −0.04069 [−0.06160, −0.01994] | 50 → 49 / 96 |
| Favors alternative | −0.25122 | −0.20679 | +0.04443 [+0.02466, +0.06437] | 32 → 34 / 96 |

For the positive edit, one fixed and two free scores tied and used the first candidate. Neither sign crossed zero in the change from native after recomputation. The shared shift toward the correct answer was +0.00187 [−0.00085, +0.00496]. Within each pair, initially wrong prompts showed 0.00505 more attenuation on average than initially correct prompts [−0.00396, +0.01359]. All 24 pairs had both kinds of prompt. This exploratory comparison cannot resolve a difference by initial correctness. An effect on signal strength alone does not demonstrate error detection.

**T4–T5 · Differences between words.** With the same ±0.25 target, attenuation was +0.15625 for on/off and +0.11328 for light/dark among the original pairs. New examples included black/white (+0.13281), up/down (+0.13086) and safe/dangerous (−0.04492). Negative values indicate amplification. Across the 24 new pairs the fraction of the normalized readout direction inside B18H21's output space correlated with matched attenuation (Spearman ρ = 0.833). This exploratory association uses the same readout geometry as the intervention. It cannot by itself explain the source of the differences or establish a token-frequency effect.

**T6 · Late MLPs.** The table shows how much attenuation disappeared when the specified MLP outputs were restored to native during both matched edits. Positive values indicate that the MLPs contributed to attenuation on average. The intervals are descriptive.

| Query output fixed | Attenuation lost [95% interval], logits |
| --- | ---: |
| B29 MLP | +0.00228 [+0.00049, +0.00399] |
| B30 MLP | +0.00907 [+0.00411, +0.01530] |
| B31 MLP | +0.01318 [+0.00781, +0.01900] |
| B32 MLP | −0.00130 [−0.00513, +0.00260] |
| All four | +0.02519 [+0.01412, +0.03678] |

The joint clamp removed about 59% of mean attenuation, leaving +0.01737 logit. B31 had the largest individual estimate, followed by B30. Interactions prevent assigning unique additive shares to each block. The experiment covers one frozen checkpoint, four synthetic contexts per pair, an explicitly named table and an intervention at the final query. It leaves generalization to natural questions and other checkpoints open.

The T4 GPU run completed 2,048 nonzero prompt interventions, reproduced all 144 archived candidate-logit pairs and 48 parity choices with zero drift, and passed all 256 zero-dose checks. The supplementary sign and correctness analyses use the same frozen scores.

[Verified report](../outputs/phase27/saa/27-damping/report.json) · [All interventions](../outputs/phase27/saa/27-damping/dose-cases.csv) · [Full-panel means](../outputs/phase27/saa/27-damping/dose-summary.csv) · [Word pairs](../outputs/phase27/saa/27-damping/pair-summary.csv) · [Geometry](../outputs/phase27/saa/27-damping/geometry-correlations.csv) · [Sign and correctness checks](../outputs/phase27/saa/27-damping/dose-checks.json) · [Reproduce checks](damping_checks.py) · [Reproduce figure](damping_plot.py)

## Neurons behind B31 attenuation

The [B31 neuron study](B31-neurons.md) measured all 16,384 post-GELU units at the final query, then tested fixed groups on 224 new prompts. On all 32 familiar word pairs, clamping the 64 neurons selected for that pair removed more attenuation than clamping a different pair's 64. The mean effects were +0.02106 and +0.00180 logit respectively. A shared top 64 also exceeded random and activation-matched controls on 24 previously unused pairs (+0.00317 logit vs +0.00004 and −0.00004). All three primary comparisons passed their adjusted tests.

The pair-specific sets shared only 2.33 of 64 neurons on average. The strongest individual clamp among the eight tested was neuron 3700, with +0.00061 logit on fresh words. No individual clamp changed a candidate decision. The pair-specific clamps produced two strict decision reversals in 256 signed choices, one helpful and one harmful, plus two flips to ties. The evidence favors a distributed response with a strong dependence on the answer words. [Figure](figures/b31-neurons.png) · [Neuron IDs by pair](../outputs/phase27/saa/27-b31-neurons/pair-neurons.csv) · [Full scan](../outputs/phase27/saa/27-b31-neurons/neuron-scan.csv)

## Semantic cues and answer-vector geometry

The [controlled follow-up](Semantics-geometry.md) crossed 64 sentences with relevant and unrelated answer directions. On real vocabulary logits, restoring the B31 MLP removed 0.01330 logit more attenuation in the relevant context [0.01031, 0.01619]. For two virtual readouts, the context effect at B31 was +0.01617 logit and changing alignment with B18H21 from 0.22 to 0.50 gave -0.00679. Changing just one cue token within the same sentence left the ordering uncertain at B31. The wider context comparison also changes wording and answer plausibility.

Projection fraction alone did poorly on new table words. Its rank correlation with estimated attenuation fell from 0.868 on 32 familiar pairs to 0.266 on 24 disjoint pairs. A linear fit missed by 0.05476 logit RMS versus 0.04365 for the training mean. These are separate tests of context sensitivity and a single geometric predictor. [Figure](figures/semantic-axis.png) · [Case results](../outputs/phase27/saa/27-semantics-geometry/axis-cases.csv)

## Do the same B31 neurons behave differently across uses of a word?

The [same-token follow-up](B31-senses.md) kept each answer pair and readout direction fixed. We scanned all 16,384 neurons on 64 sentences, locked groups of 32 per use, then tested 64 new sentences. At matched initial score the group selected for the relevant use removed +0.00533 logit more attenuation than the other group [0.00354, 0.00764]. This advantage was positive for 15/16 pairs and tied for one. At matched edit length it was +0.00232 [0.00122, 0.00354]. Only 9/16 pairs showed separate preference in both directions in the primary test.

Neuron 9046 showed opposite mean effects for physical temperature and audience reception on hot/cold at both doses. Only two validation prompts support each use. The matching group changed no edited choices in 256 comparisons. These interventions support sensitivity to context with the same answer tokens. Wording, topic and meaning still vary together. [Chart](figures/b31-senses.png) · [Individual neuron scores](../outputs/phase27/saa/27-senses/single-neurons.csv)

## Tracing neuron 9046 on 128 new hot/cold sentences

The [expanded study](Neuron-9046.md) supersedes the four-sentence pilot for this neuron. Temperature prompts showed mean attenuation of +0.01093 logit. Social prompts averaged +0.00067 with an interval crossing zero. **The contextual difference replicated, while a consistent average reversal did not.** The input change to 9046 had the same sign in every sentence. After GELU, 37/64 matched physical/social comparisons had opposite response signs. Evaluating the recorded edits with a shared input midpoint removed all 37 differences in sign.

The discovery screen covered 960 heads and 30 MLPs. B22H20, B17H13 and B21H23 together reduced the held-out gap through 9046 by about 36%. No single head passed both corrected tests. In a separate baseline exchange on the same sentences, each candidate transferred the sign on the same one of 40 opportunities. The joint swap did so on six. [GELU figure](figures/n9046-gelu.png) · [Head screen and transfers](figures/n9046-trace.png) · [Examples](../outputs/phase27/saa/27-9046-controls/transitions.csv)
