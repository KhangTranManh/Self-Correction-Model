# Phase 21 — Information Influence Regulation

Phase 21 measures how competing rules affect source selection, answer choice and the signal that reaches the final layer. All scored experiments use frozen Pythia 6.9B step 143,000 and synthetic two-clause rules. The behavioral studies, full-depth measurements, independent block-18 replication and exploratory B18 key intervention are complete. **G21-0 remains unmet and formal causal validation is pending.** [Protocol and gates](protocol-draft.md) · [Interactive walkthrough of blocks 1–32](visualizations/information-flow.html)

## Evidence boundaries

- **Measured:** Calibration (R21-0, 6,240 rows), factorial source-choice follow-up (11,392 rows), clause-access and full-depth B1–B32 logit/tuned-lens diagnostics, separate held-out probes for source label, clause index, and answer, independent B18 replication (48 fresh originals), validity-cue/pointer pilots, and an exploratory B18 key and B18H21 output intervention on frozen Pythia 6.9B.
- **Supported conclusions:** Single-rule lookup is strong (95–97%), but with both rules present, validity cues barely move answers (50.0% accuracy; 2.83% correct under both assignments) and source choice is heavily driven by last-status-entry shortcuts (71.22%); quoting and marking the relevant clause restores conflict accuracy to 92–97%; probes recover clause index (100% at B18) and active label (79.0%) separately while answer readout stays near chance (51.95%); wrong conflict answers stem from both weak early formation and mid/late signal loss (B18 and B30–32); replacing B18H21 output shifts the margin by +0.454 logit at B18 and +0.167 at the output on 24 paired situations.
- **Not yet concluded:** How source identity binds to answer computation, formal causal confirmation of individual upstream/downstream components (restricted B17 MLP → B18H21 K yielded only +0.003 logit), or passing G21-0 active-rule competence.

## Main findings

- **Validity had little effect on answers with both rules present.** In the crossed source-choice study, single-rule accuracy was 96.68%, two-rule answer accuracy was 50.00%, and only 2.83% of validity pairs had both answers correct. A direct instruction to use the active rule raised answer accuracy to 59.77% on the separate cue pilot, with 20.31% correct under both assignments. [Source-choice follow-up](#source-choice-follow-up) · [Validity-cue pilot](#validity-cue-pilot)
- **Giving access to the relevant clause helped under conflict.** Naming the source and clause gave 56.64% accuracy. Quoting both clauses and marking the relevant one raised it to 96.68%, with both answer words equally frequent. On 48 fresh originals the corresponding accuracies were 52.60% and 92.19%. [Clause-access diagnostic](#clause-access-diagnostic) · [Independent replication](#independent-replication-at-block-18)
- **The answer advantage can fail to form or form and later disappear.** Of 222 wrong named-clause conflict choices, 78 lacked a strong intermediate readout, 64 formed a sustained lead and later lost it, and 80 were uncertain. Of those 64 losses, 12 occurred at B18 and 52 at B30–32. B18H21 had the strongest measured head contrast in the B9–20 scan. The late losses entered the final step with a smaller answer lead, and a negative B32 MLP contribution appeared under all four matched conditions. [Formation and preservation](#formation-and-preservation) · [Full-depth scan](#information-transfer-across-blocks-132)
- **Source information and the observation's clause index were readable at the query.** The held-out linear probe recovered the matching clause index at 100% at B18, with 79.0% for the active label and 51.95% for the answer. The source-to-answer computation and the causal role of individual components remain open. [Separate probes](#source-clause-and-answer-probes) · [Causal validation](#gates-and-causal-validation)

## Run inventory

The design is based on `Phase_21_Information_Influence_Regulation_Spec_v1.0.docx`, SHA-256 `d2d2e8f0af47c602a2388367f9026a14012198a8da27971a3936bb6d595719e8`. The archive audit, secondary analyses and small-model fixture tests use CPU. The GPU measurements below include repeat measurements of the same situations under different prompts or readouts.

| Completed run | Rows measured | Original situations |
| --- | ---: | --- |
| R21-0 calibration | 6,240 | 24 calibration originals |
| Source-choice follow-up | 11,392 | 32 fresh originals |
| Clause-access diagnostic and layer readouts | 4,608 | Same 32 follow-up originals |
| Descriptive head and MLP scan | 2,304 | 24 of the 32 follow-up originals |
| Full-depth scan, B1–32 | 256 | 64 selected loss rows and three controls per row |
| Separate source, clause and answer probes | 1,024 fit/evaluation rows and 128 opposite-observation rows | Original-level holdouts on the 32 follow-up originals, plus transfer to the selected loss rows |
| Independent B18 replication | 4,608 | 48 fresh originals, six per answer pair |
| Validity-cue pilot | 7,168 | 32 fresh originals, 5,120 distinct prompt and candidate combinations |
| Rule guidance and pointer diagnostics | 5,632 | 16 reused validity-cue originals, 256 matched settings |
| Exploratory B18 key intervention | 864 forward readouts | 12 archived B18-loss pairs and 24 pairs from the independent replication |

## R21-0 results

| Measure | Correct | Accuracy | G21-0 threshold |
| --- | ---: | ---: | --- |
| Matched single-source control | 731 / 768 | 95.18% | Pass. Lowest tier and order group was 92.19% (≥80%). |
| Oracle naming the clause with the competing record replaced by filler | 732 / 768 | 95.31% | Pass. Lowest tier and order group was 91.41% (≥90%). |
| Identify the active rule | 940 / 1,536 | 61.20% | Fail (≥80%). |
| Identify the active rule under both assignments | 172 / 768 pairs | 22.40% | Fail (≥70%). |
| Answer from source A when asked | 923 / 1,536 | 60.09% | Diagnostic |
| Answer from source B when asked | 819 / 1,536 | 53.32% | Diagnostic |

Coverage was complete across strength tiers and source orders. The run saved 96 no-rule preference rows and proposed strength cutpoints of 1.086 and 1.280 logits. The original-level standard deviation of the single-source dose slope was 0.113 logit. [Calibration report](../outputs/phase21/iir/r21-0/report.md) · [Gate checks and strength estimates](../outputs/phase21/iir/r21-0/calibration.json)

The Vast run on an RTX 4080 SUPER scored all 6,240 rows, including 5,472 distinct prompts. Every answer-pair group fell back to batch size 1 after larger batches failed the comparison with single-prompt logits. All eight final checks had zero logit difference and zero answer changes. The checksums and all scores were verified locally, and the saved summary was reproduced. [Per-prompt scores](../outputs/phase21/iir/r21-0/behavior.csv) · [Run log](../outputs/phase21/iir/r21-0/run.log) · [Local evidence archive](../outputs/phase21/iir/r21-0-vast-65056380.tar.gz)

### Source preference in the saved calibration

The model chose A in **67.45%** of rows with balanced validity assignments. It chose A **78.65%** of the time with A active and **56.25%** with B active. When validity changed, 432 pairs stayed on A, 164 stayed on B, 172 switched correctly and zero switched in the opposite direction. Overall, **77.60%** retained the same label. Making A active increased its mean margin by **0.181 logit**. The wording change also changed the rule text, and the registry always listed A first. The follow-up varied these factors independently. [Calibration source preference](source-bias.md#what-the-saved-run-shows) · [Full diagnostic](../outputs/phase21/iir/source-bias/status-diagnostic.json)

## Source-choice follow-up

The factorial run crossed printed label, rule order, status entry order, validity, status wording, repetition, observation and question type. It scored **8,192 core rows and 3,200 controls** across 32 fresh originals, with 11,344 distinct prompt and candidate combinations. The controls included 128 no-rule rows, 2,048 rows with both rules and filler in the status slots, and 512 rows each for the single-rule and oracle conditions.

| Readout | Correct | Accuracy | Both assignments correct |
| --- | ---: | ---: | ---: |
| Choose the active source | 2,321 / 4,096 | 56.67% | 281 / 2,048 pairs (13.72%) |
| Answer according to the active rule | 2,048 / 4,096 | 50.00% | 58 / 2,048 pairs (2.83%) |
| Single-rule control | 495 / 512 | 96.68% | — |
| Oracle naming the source and clause with both rules present | 285 / 512 | 55.66% | — |

Each effect below changes one prompt factor and measures the change in rule X's margin over Y. The intervals use paired 95% bootstrap resampling of originals. For the validity swap, negative values favor the newly active rule Y.

| Matched swap | Source label margin | Rule answer margin |
| --- | ---: | ---: |
| X label A → B | +0.257 [+0.136, +0.370] | −0.033 [−0.043, −0.023] |
| X rule record first → second | −0.001 [−0.024, +0.021] | +0.108 [+0.049, +0.167] |
| X status entry first → second | +0.571 [+0.536, +0.606] | +0.035 [+0.032, +0.039] |
| First → second status wording | +0.033 [+0.026, +0.040] | +0.021 [+0.011, +0.032] |
| One → two X records | +0.106 [+0.098, +0.115] | +0.231 [+0.200, +0.268] |
| X active → Y active | −0.188 [−0.201, −0.174] | −0.016 [−0.018, −0.014] |

Source choices agreed with the last-status-entry shortcut in **71.22%** of rows. The first wording shifted the source margin **0.222 logit** toward the newly active source, compared with **0.153** for the second. The second wording increased the last-entry effect from **0.426 to 0.715 logit**. Wording changes also changed the status lines' token count. Repetition duplicated both the rule and its label.

The answer followed the same underlying rule after a validity swap in **94.34%** of pairs. When asked to choose a source and when asked to answer from it, the model picked the same underlying rule in **51.83%** of matched cells. The single-rule control passed in every strength tier and order, with a minimum of **95.45%**. The two-rule oracle fell short in every group, with a minimum of **52.27%**. All eight GPU groups used batch size 1. [Design and matched effects](source-bias.md#follow-up-run) · [Run report](../outputs/phase21/iir/source-bias-followup/report.md) · [Baselines, wording groups and full statistics](../outputs/phase21/iir/source-bias-followup/report.json) · [Local evidence archive](../outputs/phase21/iir/source-bias-followup/vast-evidence.tar.gz)

| Choice with X active → choice with Y active | Source choice | Rule answer |
| --- | ---: | ---: |
| X → X | 972 | 1,145 |
| X → Y | 281 | 58 |
| Y → X | 8 | 58 |
| Y → Y | 787 | 787 |

## Clause-access diagnostic

The diagnostic reused the 32 source-choice originals and scored 4,608 rows across 3,936 distinct prompt and candidate combinations. Neutral prompts replaced the competing record with equal-length filler. Agreement and conflict supplied the same or opposite answer mapping. The cue either named the source and clause, added the selected quote, or added both clauses of the selected rule and marked the relevant one. In the last condition, both answer words occurred equally often and quote order was balanced.

Each cell reports accuracy and the mean correct-minus-alternative logit margin, with 512 rows per cell.

| Cue | Neutral | Agreement | Conflict |
| --- | ---: | ---: | ---: |
| Name the source and clause | 95.70% / +1.432 | 92.97% / +1.123 | 56.64% / +0.063 |
| Also quote the selected clause | 98.44% / +2.416 | 98.44% / +2.193 | 97.66% / +1.822 |
| Also quote both clauses and mark the selected one | 98.24% / +2.371 | 99.22% / +2.326 | 96.68% / +1.671 |

Under conflict, quoting one clause improved accuracy by **41.02 points** [36.33, 45.12]. Quoting both improved it by **40.04 points** [35.74, 44.14]. With both quotes, conflict accuracy was **98.05%** when the correct quote came first and **95.31%** when it came last. Conflict still lowered the answer margin by **0.655 logit** [0.590, 0.721] relative to agreement in that condition. These controls measure access to an explicitly supplied clause and answer word. [Design and results](clause-access.md#results) · [Full paired contrasts and quote order](../outputs/phase21/iir/clause-access/report.md) · [Local evidence archive](../outputs/phase21/iir/clause-access/vast-evidence.tar.gz)

### What the readouts show across layers

The raw logit lens covered states 0–32 at the final prompt token. The tuned lens used verified Phase 20 translators for the same checkpoint at states 8, 14–18, 20, 24, 27, 30 and 31. Both used the native logits at state 32 after checking parity. The maximum projection drift was 0.015625 logit and candidate choices matched. The table shows mean margins from the raw lens and native output.

| State | Named clause, agreement | Named clause, conflict | Both quotes, conflict |
| --- | ---: | ---: | ---: |
| After block 9 | +0.398 | +0.046 | +0.203 |
| After block 15 | +1.025 | +0.064 | +1.248 |
| After block 18 | +1.514 | +0.111 | +1.780 |
| Native output | +1.123 | +0.063 | +1.671 |

With the source and clause named, the agreement–conflict gap was already visible at state 9. The tuned gap reached **1.028** at state 15 and **1.596** at state 18. A late reversal requires the correct candidate to lead by more than 0.1 logit at state 31 and trail by more than 0.1 at the output.

| Conflict condition | Logit lens reversals | Tuned lens reversals | Both lenses |
| --- | ---: | ---: | ---: |
| Name the source and clause | 32 | 18 | 14 |
| Quote the selected clause | 2 | 0 | 0 |
| Quote both clauses | 1 | 0 | 0 |

[Layer trajectories](../outputs/phase21/iir/clause-access/trajectories.png) · [Per-cell logits and candidate mass](../outputs/phase21/iir/clause-access/report.json)

### Formation and preservation

Among 222 wrong final choices with a named clause under conflict, 78 had no strong intermediate answer readout, 64 had a sustained correct-answer signal that later lost its lead, and 80 were uncertain under the two-lens criterion. Compared with agreement, conflict reduced stable formation by 25.00 percentage points [18.36, 31.25]. Within the 64 signal-loss rows, the raw-lens margin stopped recovering at state 18 in 12, states 30–31 in 10 and the native output in 42. The breakdown includes threshold checks and separates falling correct logits from rising alternative logits. [Formation and preservation analysis](signal-failures.md)

The CPU join matched 384 conflict rows to the saved head/MLP traces. In the 54 rows with weak formation, the mean answer margin at state 11 was **−0.150** under conflict and **+0.402** under matched agreement. In the 10 block-18 loss rows, attention contributed **−2.264 logit**, MLP **+0.108** and normalization **−0.180** to the margin change. The block-18 subgroup came from two originals in one answer pair. In 38 later-loss rows, the mean margin still led by **+1.188** at state 20. [Matched component analysis](signal-failures.md#cpu-comparison-with-the-head-and-mlp-traces) · [Trajectories by error group](../outputs/phase21/iir/signal-component-join/trajectories.png)

Across all 64 signal-loss rows, the 12 that lost at block 18 fell from **+1.412 to −0.681** at that step. The 52 late-loss rows still led by **+1.113** at state 20 and **+0.426** at state 31. For the 42 rows that first lost persistently at the output, the last-step drop was similar under conflict (**−0.982**) and matched agreement (**−0.954**). The conflict prompts entered the step with a smaller lead (**+0.690 vs +1.515**). Quoting both clauses raised the pre-output lead to **+2.156** and restored all 42 choices. [Matched loss windows](signal-failures.md#how-the-signal-travels-through-the-two-loss-windows) · [Margin and probability trajectories](../outputs/phase21/iir/signal-loss-windows/trajectories.png)

## Head and MLP scan

The descriptive scan covered **384 heads and 12 MLP branches in blocks 9–20**, using 2,304 rows from 24 previously scored originals. At the final query token it recorded candidate-logit contributions, attention and signed value writes by source role, and the Q/K terms of the agreement-to-conflict attention-score change. The branch decomposition kept attention, MLP, residual normalization and the numerical remainder. All native candidate logits matched the clause-access run exactly. The maximum attention-context reconstruction error was 0.00428 and the maximum source-write reconstruction error was 0.000443 logit. All 16 raw trace files passed verification. [Method and checks](component-trace.md) · [Ranked results and intervals](../outputs/phase21/iir/component-trace/report.md)

The entries are changes in the projected correct-answer margin. A negative value means the component's projected write gave less advantage to the correct answer in the first condition named.

| Component | Named clause, conflict vs agreement | Both quotes, conflict vs agreement | Conflict, both quotes vs named clause | Named clause, conflict vs neutral |
| --- | ---: | ---: | ---: | ---: |
| B9H11 | −0.154 | −0.116 | +0.033 | −0.124 |
| B9H18 | −0.053 | −0.065 | −0.001 | −0.050 |
| B9H24 | −0.124 | −0.077 | +0.150 | −0.071 |
| B11H1 | −0.187 | −0.021 | +0.251 | −0.258 |
| B15H0 | −0.106 | −0.022 | +0.150 | −0.115 |
| B15H14 | −0.032 | +0.001 | +0.311 | −0.054 |
| B15H18 | −0.244 | −0.064 | +0.249 | −0.319 |
| B16H17 | −0.078 | −0.032 | +0.032 | −0.141 |
| B17H3 | −0.063 | −0.036 | +0.189 | −0.089 |
| **B18H21** | **−0.524** | **−0.146** | **+0.591** | **−0.532** |
| B20H25 | −0.048 | −0.097 | +0.118 | −0.111 |
| B9 MLP | +0.002 | +0.002 | +0.006 | −0.001 |
| B10 MLP | +0.024 | +0.015 | −0.006 | +0.035 |
| B11 MLP | +0.006 | +0.012 | +0.004 | −0.005 |
| B12 MLP | +0.025 | +0.011 | −0.043 | +0.019 |
| B13 MLP | +0.023 | +0.008 | −0.027 | +0.037 |
| B14 MLP | +0.011 | +0.000 | −0.016 | +0.005 |
| B15 MLP | +0.016 | +0.003 | −0.025 | +0.019 |
| B16 MLP | +0.014 | −0.001 | −0.022 | +0.008 |
| B17 MLP | −0.002 | +0.002 | +0.014 | −0.001 |
| B18 MLP | +0.016 | +0.003 | −0.032 | +0.006 |
| B19 MLP | +0.028 | +0.010 | −0.032 | +0.025 |
| B20 MLP | +0.026 | +0.013 | −0.067 | +0.035 |

**B18H21** read the competing rule's matching answer token under both agreement and conflict. Its attention to that token changed from **28.1% to 25.3%**, while the token's projected contribution changed from **+0.365 to −0.348 logit**. With both quotes under conflict, the marked answer received **52.6%** of the head's attention and contributed **+0.670 logit**. B15H18 and B11H1 also shifted toward the marked quote. B20 had the largest absolute MLP change with both quotes under conflict at **−0.067 logit** [−0.074, −0.058]. [All head effects](../outputs/phase21/iir/component-trace/head-effects.csv) · [All branch effects](../outputs/phase21/iir/component-trace/branch-effects.csv) · [Source roles](../outputs/phase21/iir/component-trace/source-roles.csv) · [Q/K terms](../outputs/phase21/iir/component-trace/qk-roles.csv) · [Raw trace checksums](../outputs/phase21/iir/component-trace/SHA256SUMS)

## Information transfer across blocks 1–32

The Vast RTX 3090 scan measured all **1,024 attention heads and 32 MLP branches** on 256 rows. It follows source, clause and answer readouts across positions, attention routing and signed value contributions, and local Q/K/V sensitivity between adjacent blocks. The latter ranks candidate dependencies for intervention. [Methods and ITD-01–12 coverage](information-transfer.md#measurements-by-research-question) · [Adjacent-block Q/K/V measurements](../outputs/phase21/iir/signal-followups/full-depth-v1/vast-65095790/late-audit/adjacent-handoffs.csv)

| Blocks | Measured result |
| --- | --- |
| B1–8 | Active source and rule position were both readable at the registry by state 8. At the observation end, the matching clause index was readable at 100%. |
| B9–14 | The agreement–conflict answer margin gap was visible at state 9. B9H11, B9H24 and B11H1 had measurable projected head differences. |
| B15–17 | B15H14, B15H18, B16H17 and B17H3 had condition-dependent writes. The selected B18-loss rows had stable readouts by states 14–16. |
| B18–20 | B18H21 showed the largest head contrast in B9–20. B18H3 had a similarly negative write under conflict and agreement in the B18-loss group. B20H25 also showed condition-dependent source contributions. |
| B21–28 | The scan measured adjacent Q/K/V sensitivity through the region. The selected late-loss rows still led by +1.113 logit at state 20. |
| B29–32 | Attention, MLP and normalization were measured separately at each late crossing. Among selected persistent losses, 52/64 (81.25%) occurred at states 30–32. |

### What changed at the loss transition

| First persistent loss state in the original run | Rows | Attention | MLP | Normalization |
| --- | ---: | ---: | ---: | ---: |
| 18 | 12 | −2.009 | +0.076 | −0.160 |
| 30 | 2 | +0.048 | −1.197 | +0.005 |
| 31 | 8 | +0.071 | −0.321 | −0.000 |
| 32 | 42 | −0.039 | −1.012 | +0.066 |

The table gives projected correct-minus-alternative margin contributions at the named-clause conflict transition in the RTX 3090 rescan. At B18, B18H21 wrote **−1.216** under conflict and **−0.072** under matched agreement. B18H3 wrote **−1.017** and **−1.046**. The **B17 MLP → B18H21 key** route had a **+1.074** contrast in local projected sensitivity. In the earlier 10-row overlap, B18H21 attention to the competing answer rose from **17.8% to 43.4%**. The signed value term was **−1.429** and the routing term **−0.258**. Across the larger archived groups, the signed value term accounted for most of the measured change. These are component measurements and candidate routes for controlled replacement. [Routing and signed values](information-transfer.md#archived-qk-and-signed-value-results) · [Full-depth scan](information-transfer.md#scan-on-the-vast-rtx-3090)

For the B32 group the MLP write was negative in all four matched conditions. The largest negative head write in named-clause conflict at B32 was **−0.014 logit**, compared with **−1.012** for the MLP. The earlier run showed nearly the same final-step drop in named-clause conflict and agreement (**−0.982 and −0.954**), with different incoming leads (**+0.690 and +1.515**). At B18 the correct logit rose **+1.303**, while the alternative rose **+3.396** on the selected loss rows. In the redundancy screen, B30H0 and B30H4 had role cosine 1.000 to three decimals and write-change correlation 0.973. Joint replacement is pending. [Matched loss transitions](signal-failures.md#how-the-signal-travels-through-the-two-loss-windows) · [Component, device and similarity results](../outputs/phase21/iir/signal-followups/full-depth-v1/vast-65095790/late-audit/late-scan-report.json)

The scan reconstructed its own margin changes within 0.000001 logit. Against the earlier GPU, the largest candidate-logit difference was 0.21875 and 3/256 choices changed. Under a stricter 0.10-logit and choice-match filter, the B32 MLP write stayed negative in all four conditions across 16 retained anchors from five originals. The filter retained five B18 anchors and zero B30 or B31 anchors. [Device sensitivity](information-transfer.md#scan-on-the-vast-rtx-3090)

### Source, clause and answer probes

Four folds held out entire originals on 1,024 balanced rows. The linear ridge probes measured 33 states at five positions. The matching-clause target is the clause index implied by the explicit observation.

| Position and state | Active label | Active rule position | Matching clause index | Answer |
| --- | ---: | ---: | ---: | ---: |
| Registry end, state 8 | 100.0% | 100.0% | 50.0% | 49.9% |
| Observation end, state 8 | 96.4% | 81.7% | 100.0% | 50.5% |
| Query end, state 14 | 86.0% | 76.1% | 100.0% | 50.4% |
| Query end, state 18 | 79.0% | 67.6% | 100.0% | 52.0% |
| Query end, state 32 | 73.1% | 63.7% | 99.9% | 50.4% |

The original B18 and B30 loss groups had a single answer class in their transfer sets. The paired follow-up added 128 opposite-observation rows across the named and quoted conflict conditions to balance the two candidates within each loss group. At the B18 query readout in the paired B18 group, answer balanced accuracy was **58.33%** with the clause named and **91.67%** with both clauses quoted (24 rows per condition). In the paired B32 group at state 32, it was **50.00%** and **82.14%** (84 rows per condition). These loss-selected probes describe how much answer information the readout can recover. [Probe trajectories](../outputs/phase21/iir/signal-followups/full-depth-v1/vast-65095790/reports/probe-accuracy.png) · [Paired probe report](../outputs/phase21/iir/signal-followups/full-depth-v1/vast-65095790/paired-probe/probes-report.json) · [Transfer by condition](../outputs/phase21/iir/signal-followups/full-depth-v1/vast-65095790/paired-probe/probe-transfer.csv)

### Independent replication at block 18

Across 4,608 rows on **48 fresh originals**, the prespecified conflict-minus-agreement difference in the state 17→18 margin change was **−0.472 logit** (95% CI −0.517 to −0.427). Persistent B18 loss occurred in **6/768** named-clause conflict rows across three new originals, all from the `full`/`empty` pair that also supplied the original B18 losses. There were zero such losses with both clauses quoted. The pooled B18 penalty replicated on new situations. Exact persistent B18 reversals have evidence from one answer pair. [Replication results](../outputs/phase21/iir/signal-followups/full-depth-v1/vast-65095790/replication/independent-replication-report.json)

| Cue | Neutral | Agreement | Conflict |
| --- | ---: | ---: | ---: |
| Name source and clause | 96.88% | 94.01% | 52.60% |
| Quote both clauses and mark the relevant one | 97.53% | 97.92% | 92.19% |

## Validity-cue pilot

The private Kaggle run scored 7,168 rows on 32 new originals with FP16 on one T4. The formats kept both rules and matched length and candidate tokens. The answer gain for attached status with instruction over the detached registry was **+9.18 percentage points** (95% CI +7.13 to +11.13). With the instruction, source accuracy was **82.42%** when A was active and **29.30%** when B was active. Single-rule accuracy was **99.80%**. The two-rule oracle reached **67.38%** and fell short of 90% in every tier and order. The pilot was designed after inspecting the earlier shortfall and remains exploratory. [Validity-cue results](status-cue-pilot.md#kaggle-results) · [Verified scores and controls](../outputs/phase21/iir/status-cue-pilot/report.json)

| Cue | Active-source accuracy | Answer accuracy | Source correct under both assignments | Answer correct under both assignments |
| --- | ---: | ---: | ---: | ---: |
| Separate status registry | 57.91% | 50.59% | 18.16% | 2.73% |
| Status beside the rule | 56.84% | 50.98% | 14.06% | 3.13% |
| Status beside the rule plus instruction | 55.86% | 59.77% | 12.11% | 20.31% |

## Rule guidance and pointer diagnostics

This separate Kaggle pilot measured source selection, clause selection given the source, and final answers on matched settings. Compared with direct guidance, explicit prose raised clause selection from **51.95% to 68.36%**, while final answers went from **56.25% to 54.30%**. Numbered steps produced **58.98%** answer accuracy. In the direct format, supplying the source and clause raised answer accuracy from **56.25% to 64.45%**, and keeping only the active two-clause rule gave **98.44%**. Of 112 baseline errors, 29 had both intermediate answers correct on separate prompts. Changing only the supplied clause produced the correct answer in both pointer conditions in **5/256** cases. This study reuses earlier situations and is exploratory. [Full results and a worked case](rule-steps.md#results) · [Per-case scores](../outputs/phase21/iir/rule-steps-v1/diagnostic-by-case.csv)

## Gates and causal validation

| Work | Current status |
| --- | --- |
| G21-0 calibration | Coverage and single-rule competence passed. Status accuracy and both-assignment accuracy fell short of 80% and 70%. The source-choice follow-up and validity-cue pilot also fell short of the 90% two-rule oracle criterion. |
| R21-1 validity × strength and G21-1 | Discovery manifest prepared. The power review and independent confirmation remain open. |
| G21-2 behavioral validation | Pending. The clause-access results use an explicitly marked answer quote as a diagnostic control. |
| R21-4 tracing | Descriptive traces cover B1–32, with the strongest B18 result checked on independent originals. The planned trace on the R21-1 discovery cohort remains pending. |
| R21-5 causal intervention | The exploratory Pythia B18 key pilot is complete. Formal path validation and the separate confirmation reserve are pending G21-0 through G21-2. |
| G21-3 path validation and G21-4 preservation | Pending controlled Pythia replacements and independent specificity and preservation checks. |
| R21-2, R21-3 and R21-6 | Prior and relevance, reliability and commitment, and checkpoint comparisons remain protocol-level work. |

The scans identify where to test an effect. A causal role on Pythia requires matched swaps, sham and other controls, replication on independent originals, and a preservation check. [Activation replacement module](component_patch.py) · [Intervention design and gates](protocol-draft.md#proposed-gates)

The causal preflight prepares 132 matched exploratory sets and a separate unscored reserve of 32 originals with 512 matched sets. It defines early head replacement for formation, B18H21 and a restricted B17 MLP → B18H21 key replacement for mid-layer loss, and a factorial replacement of the incoming residual and B32 MLP output for late loss. [Causal design and compute](causal-intervention.md)

### Exploratory B18 key intervention

Kaggle scored 36 matched conflict–agreement pairs in both swap directions. On the 12 archived B18 losses, the isolated **B17 MLP → B18H21 key** replacement changed the B18 and final margins by **+0.003 and −0.010 logit**, with zero final-choice changes. The earlier **+1.074** local sensitivity estimate varied across originals (**+3.836, −0.626 and +0.014**), with a mean of **−0.306** after excluding the first. [Archived sensitivity and intervention design](b18-key-pilot.md)

| Conflict intervention with agreement as donor | B18 margin change, 12 loss prompts | Final correct, 12 loss prompts | B18 margin change, 24 replication prompts | Final correct, 24 replication prompts |
| --- | ---: | ---: | ---: | ---: |
| Native | — | 0/12 | — | 13/24 |
| B17 MLP → K at competing answer | +0.003 | 0/12 | +0.020 | 13/24 |
| Complete donor K at competing answer | +0.829 | 0/12 | −0.001 | 12/24 |
| Complete donor head context | +1.120 | 0/12 | +0.454 | 16/24 |

The full key decreased attention to the competing token by **23.13 points** and restored a positive B18 margin in **6/12** selected losses, with **0/12** correct final answers. In the replication cohort the broader head replacement fixed four wrong answers and disrupted one correct answer. This supports a local role for the complete key in selected B18 losses and a wider role for the head output on the sampled replication prompts. The isolated B17 MLP contribution gave little support for the proposed upstream path. [Results, controls and reverse swaps](b18-key-pilot.md#key-intervention-results) · [Verified report](../outputs/phase21/iir/b18-key-pilot/report.json)

## Preparation and audit

| Item | Result |
| --- | --- |
| Phase 20 archive audit | Replayed 27,552 A4, I1 and I2 manifest rows. Verified 19,360 A4/I1 score rows and 4,096 held-out R2 records. The 768 shared token-lens prompts matched R2 at every query state with maximum logit difference 0 and zero choice changes. |
| Separation of new originals | 24 calibration originals and 40 discovery originals across eight answer pairs. Checked the exact subject names against 29,728 earlier prompt texts. Replaced one overlapping subject before generating the current manifests. |
| R21-0 calibration | 6,240 rows for no-rule preference, matched single-source and oracle accuracy, source-content queries, and status under both assignments. There are 5,472 distinct prompts. |
| R21-1 discovery draft | 5,120 core rows, 1,280 A-only controls, 1,280 B-only neutral controls, and 5,120 oracle rows. The neutral controls are identical across dose labels. Total 12,800 rows and 12,160 distinct prompts. |
| Analysis fixture | Recovered the known +0.75-logit interaction with 10,000 paired bootstrap draws. This is synthetic verification of the estimator. |

The draft audits check candidate token boundaries, rendered gold, source spans, and length matching. A status swap preserves both source texts. Changing dose only changes A's repeat slot. The confirmation set is still unopened and undefined.

## Phase 21 closeout and handoff

Pythia could answer from one rule and often identify the cited clause when prompted directly. It struggled to combine rule validity with competing content. Numbered guidance helped modestly, while supplying the relevant quoted text or removing the competing rule helped more. The model could also form a correct lead and lose it later, with 52 of 64 selected persistent losses at B30–32. [Behavioral results](#source-choice-follow-up) · [Formation and preservation](#formation-and-preservation)

The strongest exploratory intervention moved the answer margin by **+0.454 logit** at B18 and **+0.167** at the native output across 24 replication originals, with the reverse swap showing a similar decrease in effect magnitude. The narrower B17 MLP → K contribution was small under the tested replacement. The Phase 22 handoff follows the broader head-output effect through the intermediate and late blocks. **G21-0 remains unmet**, and generalization of the mechanism and formal preservation are open. [Verified Phase 21 intervention](b18-key-pilot.md#key-intervention-results) · [Phase 22 propagation study](../phase22/README.md)

## Reproduce the calibration

Run R21-0 on a CUDA host with the verified FP16 checkpoint and Transformers 4.57.1. The runner compares batched and single-prompt logits, writes one resumable score file per answer pair, and saves the proposed strength cutpoints and status checks. The competence table uses the one-record single-source control and the oracle pooled over doses, by tier and order. The report also includes accuracy at each dose.

```powershell
$phasePython = '.\outputs\phase19\.venv\Scripts\python.exe'
$tokenizer = 'path/to/pinned/tokenizer.json'
$runDir = 'outputs/phase21/iir-replay'
& $phasePython -m phase21.audit --tokenizer $tokenizer --phase20-outputs outputs/phase20 --output "$runDir/r21-0/archive-audit.json"
& $phasePython -m phase21.design --tokenizer $tokenizer --output $runDir
```

The preparation commands target a fresh directory. Local generated evidence is under `outputs/phase21/iir/`. The initial preparation is retained under `outputs/phase21/iir-preparation-preflight/` as an audit record.

```bash
set -o pipefail
run=outputs/phase21/iir/r21-0
flock -n "$run/run.lock" bash -o pipefail -c '
  python -m phase21.calibration --prepared "$1" --snapshot "$2" --batch-size 8 2>&1 | tee -a "$1/run.log"
' _ "$run" /path/to/pinned/snapshot
```

The follow-up pages include the commands for regenerating their manifests, scoring and producing the reports. The linked results under `outputs/phase21/iir/` are local run artifacts. [Source-choice commands](source-bias.md#follow-up-run) · [Clause-access commands](clause-access.md#reproduce) · [Head and MLP commands](component-trace.md#reproduce-the-descriptive-trace)
