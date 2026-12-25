# Phase 25 | Source-Conditional Information Gating

Phase 25 examines how a frozen Pythia 6.9B checkpoint at step 143,000 uses a source selector when two tables are visible. The protocol follows `Phase_25_Source_Conditional_Information_Gating_Spec_v1.0.docx` dated 20 December 2026, SHA-256 `2919a63709ef12f2855d0f8e88806633a2dee53ad85c11f3801308b9c909163e`.

Parallel block-profiling track: [Phase 25B-FP (B27–B32 Block Functional Profiling)](fp/README.md).

## Evidence boundaries

- **Measured:** Integrity replay (R25-0), selector calibration and recovery (R25-1, 48 calibration + 96 discovery originals), all-depth S0–S32 source-influence tracing and 384-head scan (R25-2), cue×remap and early-circuit interventions (R25-3), independent confirmation on fresh originals (R25-4), transfer and selective preservation on feedback and three-table tasks (R25-5), and companion B27–B32 functional profiling (FP4, 96 fresh conflict originals) on frozen Pythia 6.9B.
- **Supported conclusions:** Repeating the selector at the query recovers 100% table selection and isolated lookup, yet an ignored visible table still exerts 84.3% of the selected table's logit influence on conflicts; B18H21 and its final-query slice pass independent causal confirmation for S9 cue-driven source-priority changes (0.080 and 0.071 logit removed, surviving matched noise and alternate prompts); B27–B32 exhibit distinct gain/damping profiles (B28/B30 attention and B32 branches amplify; B29/B31 MLPs damp).
- **Not yet concluded:** Safe deployment or transfer under misleading cues or three sources (the B18H21 intervention gained +4.46 pp on feedback targets with 10 fixes, but caused 8 new errors on misleading cues and left three-table accuracy flat at 44.64%), causal confirmation of the B20 MLP discovery screen, or strong late-block selector/adjacent-edge interactions (largest FP4 values 0.0358 and 0.0186, below their 0.10 and 0.02 criteria).

## Main results

- On two-table lookup, the model selected the right source and scored 100% when looking it up in isolation. With an irrelevant table still present, changing that table shifted the candidate scores by 84.3% as much as changing the selected table on conflict cases. [Selector recovery](#r25-1-selector-recovery)
- A cue intervention at S9 revealed a dependency on B18H21. On the independent panel, clamping the head removed 0.080 logit of source-priority change at the final output. Clamping the final query slice removed 0.071 logit. Both effects survived matched-noise controls and the alternate prompt. The later B20 MLP result has discovery-screen evidence. [Independent receiver effects](#independent-receiver-effects)
- The B18H21 intervention raised feedback-target accuracy from 68.75% to 73.21%, with 10 corrections and no target errors introduced. Its aggregate feedback control loss stayed within the 2-point bound. All eight control errors were on misleading cues, where accuracy fell from 45.54% to 41.96%. Three-table target accuracy stayed at 44.64%. [Selective intervention and preservation](#selective-intervention-and-preservation)
- The companion FP4 study confirmed distinct effects across B27–B32. B28 and B30 attention increased the influence of both sources. B29 and B31 MLPs reduced it, and both B32 branches increased it. The largest selector interaction was 0.0358 logit in B32 MLP, below the 0.10-logit criterion. The largest tested adjacent interaction was 0.0186, below the 0.02-logit criterion. [FP4 profiles](fp/README.md#confirmed-b2732-functional-profiles-fp4-96-fresh-conflict-originals--192-sides)

## Handoff to Phase 26

The two-table results establish a local causal dependency on B18H21 and its final-query computation. The three-table and misleading-cue results set limits on how far the intervention transfers. Phase 26 tests whether the direction of a change in hidden state can predict the size and sign of its final effect. It starts from locked replays and separates local sensitivity, finite patch effects, and actual answer changes. [Phase 26 plan](../phase26/README.md)

## Starting evidence

| Phase 24 measurement | Consequence for Phase 25 |
| --- | --- |
| Selection and isolated lookup each reached 192/192. Naming the correct table with both visible gave 102/192. | The behavioral comparison needs a same-format control. |
| The ignored remap changed 106/192 choices. At S27 the selected and ignored effects were +3.16054 and +2.98830 logit. | Both source influences were already strong before the last five blocks. The trace needs S0–S32. |
| The explicit selector label was decodable at the query through B32. Swapping only the cue changed one of 96 choices. | Label decodability and causal use of the selected content are separate endpoints. |
| Matched B31 clamps changed selected and ignored margins by +0.04415 and +0.04557 logit. G24-4 fell below criterion. | B30–32, B18H21 and the fixed B31 neuron group provide inherited controls. |

[Phase 24 closeout](../phase24/README.md#phase-24-closeout)

## Run order and gates

| Run | Work | Gate before the next claim |
| --- | --- | --- |
| **R25-0** | Check the checkpoint, tokenizer, P0 binding archive, all-depth self-sham and restoration, and factorial orientation. | Candidate logit drift ≤0.02, choice parity, exact restoration, CPU closure ≤10⁻⁶. |
| **R25-1 · 25A** | Calibrate on 48 new originals. Use an independent 96-original discovery cohort. Compare two visible tables to matched filler and missing-key controls. Retain cue-only, single-table, oracle-router, no-selector and no-rule conditions. | Selector and isolated lookup ≥80% per stratum. Same-format retention gap ≥15 pp, ignored/selected ratio ≥0.75 and ignored effect CI above zero. |
| **R25-2 · 25B** | Measure source, key/value, cue and query at S0–S32. Prioritize B9–20, the first sustained ignored effect, first source difference, peak gap and late attenuation. Freeze at most four landmarks. | Qualify candidates on the discovery panel. Archive null layers and separate lens from native S32. |
| **R25-3 · 25C/D** | Cross cue transfer with source remap on matched prompts. Test candidate branches, Q/K/V and restricted routes after the cue interaction is located. | G25-2 requires an oriented cue×remap effect ≥0.10 logit, corrected CI excluding zero, matched noise, reverse and restoration. |
| **R25-4** | Confirm locked contrasts on a reserve of at least 192 fresh originals. Review power first and extend the reserve if needed. | G25-3 requires a circuit effect ≥0.02 logit at native S32 beyond matched controls, with corrected CI excluding zero and both directions. |
| **R25-5 · 25E** | Test independent wording and labels, three sources and a separately calibrated feedback task. Score selective intervention and preservation only after mechanistic confirmation. | G25-4 requires independent wording and at least one qualified new task. G25-5 requires target gain lower bound >0 and non-target lower bound ≥−2 pp. |

## Locked outcomes

For physical source X or Y, define (m_j) as its remapped-answer logit minus its original-answer logit. Its content effect (E_j) is the difference between its remapped and base settings, averaged over the other source's settings. Report selected and ignored effects separately. (D) is selected minus ignored, (C) is the selector swap at fixed content, (J) is the interaction between the two remaps, and (I_j) compares the same physical source when selected and ignored.

Keep all variants within each original for the stratified paired bootstrap with 10,000 draws. Use Holm on the locked primary families. Calculate ratios only when the denominator is away from zero. Readout probes test identity, content and source–value relation. Cue×remap interventions test use of that information.

<!-- phase25-run:start -->
## Run status

| Run | Status |
| --- | --- |
| [Integrity](https://www.kaggle.com/code/khangkxcp/phase-25-r25-0-integrity) | Verified |
| [Calibration](https://www.kaggle.com/code/khangkxcp/phase-25-a-calibration) | Verified |
| Discovery | Gate closed |
| [Selector_recovery](https://www.kaggle.com/code/khangkxcp/phase-25-selector-recovery) | Verified |
| [Trace](https://www.kaggle.com/code/khangkxcp/phase-25-r25-2-source-trace) | Verified |
| [Cue_content](https://www.kaggle.com/code/khangkxcp/phase-25-r25-3-cue-content) | Verified |
| [Circuit](https://www.kaggle.com/code/khangkxcp/phase-25-r25-3-circuit) | Verified |
| [Circuit_early](https://www.kaggle.com/code/khangkxcp/phase-25-r25-3-early-circuit) | Verified |
| [Confirmation](https://www.kaggle.com/code/khangkxcp/phase-25-r25-4-circuit-confirmation) | Verified |
| [Transfer](https://www.kaggle.com/code/khangkxcp/phase-25-r25-5-transfer) | Verified |
| [Preservation](https://www.kaggle.com/code/khangkxcp/phase-25-r25-5-preservation) | Verified |

R25-0 reproduced all 768 archived prompts. Maximum candidate logit drift was 0.00000, with 0 choice changes and 192 exact GPU shams. [Integrity report](../outputs/phase25/scig/r25-0/report.json)

Calibration fell below criterion. Minimum accuracy across arms and strata was select 33.3%, isolated 83.3%, filler 83.3%. [Report](../outputs/phase25/scig/r25-1/calibration/report.json)
<!-- phase25-run:end -->

The original calibration isolated the shortfall to the selector prompt. Isolated lookup scored 95/96, while table selection scored 69/96. Selection scored 45/48 for X and 24/48 for Y, and 29/48 with the cue before the tables versus 40/48 with the cue after them. The lowest selector cell scored 2/6. The original package stopped at calibration under its locked criterion. The independent recovery run below used the reserved discovery roster after its own calibration passed.

<!-- phase25-selector:start -->
## R25-1 selector recovery

The original failed calibration remains frozen. The new 48-original panel compares a direct question, an explicit table question, a repeated cue, the combined explicit question with repetition, and paired Yes/No questions with and without repetition. It tests isolated and retained-table lookups with model and oracle routing. For Yes/No, both questions must yield exactly one Yes. The locked selection rule opens the separate 96-original roster only if the selector and isolated lookup reach 80% in every stratum and active-label cell.

**Run status.** verified. [GPU run](https://www.kaggle.com/code/khangkxcp/phase-25-selector-recovery) · [Frozen plan](../outputs/phase25/scig/r25-1/selector-recovery/plan.json)

| Method | Selector accuracy | Lowest cell | Isolated routed lookup | Retained routed lookup |
| --- | ---: | ---: | ---: | ---: |
| baseline | 71.88% | 33.33% | 89.58% | 77.08% |
| question | 82.29% | 66.67% | 94.79% | 75.00% |
| repeat | 100.00% | 100.00% | 100.00% | 77.08% |
| question repeat | 100.00% | 100.00% | 100.00% | 77.08% |
| yesno | 25.00% | 0.00% | 25.00% | 18.75% |
| yesno repeat | 58.33% | 16.67% | 58.33% | 43.75% |

The locked procedure chose **repeat**. Its calibration passed. The oracle-routed isolated lookup scored 100.00%, and the oracle-routed retained lookup scored 77.08%.
The J/K label control for baseline scored 53.12% with a minimum cell of 16.67%.
The J/K label control for repeat scored 100.00% with a minimum cell of 100.00%.

Discovery G25-1 passed on 96 separate originals. The conflict filler-minus-retained gap was +44.79 pp. The ignored-to-selected effect ratio was 0.843.

[Recovery report](../outputs/phase25/scig/r25-1/selector-recovery/report.json) · [Matched calibration cases](../outputs/phase25/scig/r25-1/selector-recovery/calibration-cases.csv)
<!-- phase25-selector:end -->

**R25-1 recovery passed G25-1.** Repeating the selector at the query reached 96/96 on fresh calibration and 192/192 on the reserved discovery cohort. The J/K check also reached 96/96 on calibration. Changing the question alone reached 79/96, with a lowest cell of 4/6. Paired Yes/No scored 24/96, with 72 abstentions. Adding repetition raised the paired result to 56/96, with 40 abstentions.

With the repeated selector on discovery, routing the model's choice into the isolated lookup reached 192/192. Retaining both tables and naming the chosen one gave 136/192, the same as oracle naming. The repeated-cue combined prompt reached 148/192 overall. On conflict originals, replacing the ignored content with same-format filler improved accuracy by +44.79 percentage points [40.62, 47.92]. The selected remap effect was +3.77051 logit and the ignored remap effect was +3.17912, a ratio of 0.843. R25-2 can trace this frozen repeated-cue discovery roster. The confirmation reserve remains independent.

<!-- phase25-trace:start -->
## R25-2 | All-depth source influence

Trace the 96 passed discovery originals and all 768 repeated-cue factorial prompts without changing their content. Native S32 stays separate from raw and common-scale logit lenses. The run covers seven token positions and 384 attention heads in B9–20. Probe folds hold out entire originals.

**Run status.** verified. [GPU run](https://www.kaggle.com/code/khangkxcp/phase-25-r25-2-source-trace)

| Landmark | Boundary |
| --- | ---: |
| first ignored | S9 |
| first D | S10 |
| peak D | S18 |
| late loss | S31 |

[Trajectory atlas](../outputs/phase25/scig/r25-2/influence-atlas.png) · [Source effects](../outputs/phase25/scig/r25-2/influence_by_state.csv) · [32-layer probes](../outputs/phase25/scig/r25-2/binding_probes.csv) · [Head scan](../outputs/phase25/scig/r25-2/all_heads.csv)
<!-- phase25-trace:end -->

The all-depth trace reproduced the 768 archived candidate readouts exactly. In the raw lens across all 96 discovery originals, ignored influence first sustained the 0.10-logit landmark criterion at S9 (+0.57978 logit). The selected-minus-ignored difference first sustained it at S10 (+0.10151) and peaked at S18 (+1.17179). The strongest late raw-lens reduction in selected-source influence was at S31. Under the fixed scale, the selected-minus-ignored difference instead reached +1.34808 at S32. The mid-layer rise is visible in both readouts. The late reduction depends on the readout scale.

B18H21 had the largest fixed-scale conditional head write among the 384 scanned heads (+0.52960). Its query attention mass on table X averaged 48.40% when X was selected and 30.77% when it was ignored. For table Y the corresponding means were 55.83% and 35.53%. The scan ranks a candidate for intervention.

The held-out query decoder recovered the table cue at 99.87% at S32, while the selected-value decoder reached 73.44%. Both values are decoding metrics. The native S32 source effects across all originals were +3.46352 logit for the selected table and +2.53591 for the ignored table. The earlier R25-1 ratio used conflict originals only.

<!-- phase25-cue:start -->
## R25-3 | Cue × content intervention

On a locked 48-original discovery screen, swap residual values from the opposite selector while keeping both tables fixed. Recompute each of the four content remaps. Patch both cue token positions or only the final query. The positive control transfers the full opposite state. The pre-cue position, noise and restoration are controls. A separate value-token patch estimates content transfer for each role while holding the cue fixed.

**Run status.** verified. [GPU run](https://www.kaggle.com/code/khangkxcp/phase-25-r25-3-cue-content)

| Boundary and patch | Selector × remap | Beyond noise | G25-2 |
| --- | ---: | ---: | --- |
| S10/cue | +0.27201 [+0.17523, +0.36338] | +0.18905 [+0.12231, +0.25028] | Passed |
| S10/query | +0.13676 [+0.07001, +0.21375] | +0.13900 [+0.07267, +0.21604] | Passed |
| S9/cue | +0.26139 [+0.15949, +0.35953] | +0.25911 [+0.16218, +0.35897] | Passed |
| S9/query | +0.12512 [+0.06047, +0.19705] | +0.12480 [+0.06224, +0.19587] | Passed |
| S18/cue | -0.00024 [-0.01335, +0.01164] | +0.05196 [-0.00307, +0.11212] | Below criterion |
| S18/query | +0.52026 [+0.33787, +0.69565] | +0.51628 [+0.33799, +0.68961] | Passed |
| S31/cue | -0.00008 [-0.00024, +0.00000] | +0.00134 [-0.00264, +0.00509] | Below criterion |
| S31/query | +0.51298 [+0.31931, +0.70533] | +0.50769 [+0.31869, +0.69790] | Passed |

[Full report](../outputs/phase25/scig/r25-3/cue-content/report.json) · [Cue/content cells](../outputs/phase25/scig/r25-3/cue-content/cue_content_cells.csv)
<!-- phase25-cue:end -->

G25-2 passed in both selector directions. Swapping the cue at S9 changed the selector × remap effect by +0.26139 logit and +0.25911 beyond matched noise. By S18 the cue-token patch gave −0.00024, while a final-query patch at the same boundary gave +0.52026. At S31 the query patch gave +0.51298. The later query transfers show that the downstream computation can carry the conditional influence. The early cue transfer specifically tests the emergence of that influence.

At S9, the cue swap decreased the formerly selected source effect by 0.21777 logit and increased the formerly ignored source effect by 0.30501. With the cue held fixed, replacing just the remapped value token at S9 changed its own answer margin by +4.66146 logit for the selected table and +3.87305 for the ignored table. The value-token result shows that both sources can supply content at this boundary.

Two receiver screens separate these questions. The strongest passing transfer (S18/query) tests the later receiving circuit. The earliest passing cue-token transfer (S9/cue) tests the upstream path to ranked downstream heads. The confirmation protocol gives priority to a qualifying early-cue receiver, with the later screen available if the early comparison falls below criterion.

<!-- phase25-circuit:start -->
### Receiver circuit screen

The passing selector transfer is the sender. A receiving branch, head, Q/K/V slice, or inherited late MLP group is held to its recipient-native value while recomputing the rest of the path. Source-remap slopes measure how much selector gating is removed. Matched-norm noise, reverse orientations and exact shams are recorded separately.

**Run status.** verified. [GPU run](https://www.kaggle.com/code/khangkxcp/phase-25-r25-3-circuit)

| Receiver | Gating removed | Beyond noise | Screen |
| --- | ---: | ---: | --- |
| B20/attention | -0.00163 [-0.01074, +0.00672] | -0.00395 [-0.01435, +0.00542] | Below criterion |
| B20/mlp | +0.02893 [+0.01721, +0.03952] | +0.02873 [+0.01636, +0.03911] | Passed |
| B20/head | -0.00366 [-0.01166, +0.00440] | -0.00533 [-0.01534, +0.00440] | Below criterion |
| B20/Q | -0.00631 [-0.01454, +0.00148] | -0.00867 [-0.01742, -0.00036] | Below criterion |
| B20/K | +0.00000 [+0.00000, +0.00000] | +0.00000 [+0.00000, +0.00000] | Below criterion |
| B20/V | +0.00000 [+0.00000, +0.00000] | +0.00000 [+0.00000, +0.00000] | Below criterion |
| B31/attention | +0.00110 [-0.00171, +0.00391] | +0.00151 [-0.00139, +0.00444] | Below criterion |
| B31/mlp | -0.01436 [-0.02276, -0.00557] | -0.01493 [-0.02389, -0.00606] | Below criterion |
| B31/neurons | +0.00004 [-0.00175, +0.00187] | -0.00138 [-0.00350, +0.00065] | Below criterion |

[Full report](../outputs/phase25/scig/r25-3/circuit/report.json) · [Receiver cells](../outputs/phase25/scig/r25-3/circuit/causal_cells.csv)
<!-- phase25-circuit:end -->

For the S18/query sender, the B20 MLP clamp removed +0.02893 logit of the conditional effect [0.01721, 0.03952] and gave +0.02873 beyond noise. It was the only receiver operation to pass this screen. The B31 MLP clamp gave an opposing −0.01436 logit. The zeros for B20 K and V at earlier source tokens are expected under the causal mask for this final-query-only sender. Their values do not resolve source-side routing. [Later receiver screen](../outputs/phase25/scig/r25-3/circuit/report.json)

<!-- phase25-early-circuit:start -->
### Early cue-to-receiver screen

The passing selector transfer is the sender. A receiving branch, head, Q/K/V slice, or inherited late MLP group is held to its recipient-native value while recomputing the rest of the path. Source-remap slopes measure how much selector gating is removed. Matched-norm noise, reverse orientations and exact shams are recorded separately.

**Run status.** verified. [GPU run](https://www.kaggle.com/code/khangkxcp/phase-25-r25-3-early-circuit)

| Receiver | Gating removed | Beyond noise | Screen |
| --- | ---: | ---: | --- |
| B18/attention | +0.08223 [+0.05798, +0.10780] | +0.08272 [+0.06014, +0.10650] | Passed |
| B18/mlp | +0.00419 [-0.00102, +0.00879] | +0.00720 [+0.00214, +0.01225] | Below criterion |
| B18/head | +0.10421 [+0.07467, +0.13527] | +0.10555 [+0.07524, +0.13702] | Passed |
| B18/Q | +0.09900 [+0.07256, +0.12370] | +0.09570 [+0.06842, +0.12012] | Passed |
| B18/K | +0.01465 [-0.00205, +0.03566] | +0.01750 [+0.00090, +0.03940] | Below criterion |
| B18/V | -0.00431 [-0.01027, +0.00065] | -0.00138 [-0.00643, +0.00301] | Below criterion |
| B11/head | +0.00244 [-0.00146, +0.00651] | +0.00273 [-0.00176, +0.00728] | Below criterion |

[Full report](../outputs/phase25/scig/r25-3/early-circuit/report.json) · [Receiver cells](../outputs/phase25/scig/r25-3/early-circuit/causal_cells.csv)
<!-- phase25-early-circuit:end -->

With the S9/cue sender, the B18H21 clamp removed +0.10421 logit of selector × remap gating [0.07467, 0.13527]. The head's query-only clamp removed +0.09900 [0.07256, 0.12370]. B18 attention as a branch removed +0.08223. The corresponding K, V, B18 MLP and B11H1 screens fell below criterion. These interventions make B18H21 and its Q slice eligible for independent confirmation. The power review extended the untouched 192-original reserve to 256 originals for the conflict-only primary comparisons. [Early receiver screen](../outputs/phase25/scig/r25-3/early-circuit/report.json)

<!-- phase25-confirm:start -->
## R25-4 | Independent circuit confirmation

The held-out roster retains the locked boundary, route and receiver interventions. The alternate condition changes X/Y to J/K and changes the lookup wording. Original-level competence, both causal directions and matched noise contribute to the confirmation gate.

**Run status.** verified. [GPU run](https://www.kaggle.com/code/khangkxcp/phase-25-r25-4-circuit-confirmation)

G25-3 passed on 256 fresh originals. [Independent report](../outputs/phase25/scig/r25-4/report.json)
<!-- phase25-confirm:end -->

<!-- phase25-confirmation-effects:start -->
### Independent receiver effects

The primary comparison uses 128 conflict originals from the 256-original panel.
Effects are in logit units. Both native S32 intervals are adjusted for the locked comparisons.
The B18 readout uses the final output lens at an intermediate state.

| Receiver | Native S32 clamp effect | Native clamp minus noise | Local B18 readout | G25-3 |
| --- | ---: | ---: | ---: | --- |
| B18/head | +0.08027 [+0.06684, +0.09410] | +0.08109 [+0.06791, +0.09454] | +0.19458 [+0.16920, +0.22068] | Passed |
| B18/Q | +0.07076 [+0.06094, +0.08059] | +0.07278 [+0.06281, +0.08276] | +0.17447 [+0.15679, +0.19217] | Passed |

| Receiver | X/Y prompt at S32 | J/K prompt with changed wording at S32 |
| --- | ---: | ---: |
| B18/head | +0.11465 [+0.10007, +0.12894] | +0.04588 [+0.03645, +0.05516] |
| B18/Q | +0.09167 [+0.08118, +0.10169] | +0.04985 [+0.04126, +0.05830] |

| Competence control | X/Y wording, lowest cell | J/K wording, lowest cell |
| --- | ---: | ---: |
| isolated | 100.0% | 100.0% |
| select | 100.0% | 100.0% |

Candidate-choice changes below are descriptive counts over paired conflict variants. The original answer is the answer under the cue before transfer.

| Receiver | Variants | Clamp changes choice | Matched noise changes choice | Clamp toward / away from original answer |
| --- | ---: | ---: | ---: | ---: |
| B18/head | 1024 | 21 | 3 | 20 / 0 |
| B18/Q | 1024 | 18 | 8 | 14 / 0 |

[Role, wording and adjusted p-values](../outputs/phase25/scig/r25-4/report.json) · [Native receiver cells](../outputs/phase25/scig/r25-4/causal_cells.csv) · [Local readout cells](../outputs/phase25/scig/r25-4/local-cells.csv) · [Paired choices](../outputs/phase25/scig/receiver-choices.csv)
<!-- phase25-confirmation-effects:end -->

[Receiver comparisons against matched controls](../outputs/phase25/scig/receiver-atlas.png) · [Source-to-receiver evidence map](../outputs/phase25/scig/pathway_graph.json)

<!-- phase25-transfer:start -->
## R25-5 | Transfer to new families

Three-table lookup and proposal-versus-evidence feedback use separate 48-original calibration panels. Check selection and isolated lookup before using either family for preservation. The calibration leaves the checkpoint and receiver interventions fixed.

**Run status.** verified. [GPU run](https://www.kaggle.com/code/khangkxcp/phase-25-r25-5-transfer)

| Family | Lowest selector cell | Lowest isolated cell | Selected effect | Ignored effect | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| three tables | 100.0% | 100.0% | +2.22580 | +1.74013 | Passed |
| feedback | 100.0% | 100.0% | +6.64840 | +4.36389 | Passed |

[Full transfer calibration](../outputs/phase25/scig/r25-5/transfer/report.json)
<!-- phase25-transfer:end -->

With all sources present, answer accuracy was **41.67%** for three tables [36.81%, 46.53%] and **62.50%** for proposal versus verified evidence [57.29%, 67.71%]. Both families had 100% source-selection and isolated-lookup competence in every cell. Changing the ignored source still moved its own answer margin by 78.2% and 65.6% of the selected-source effect, respectively. G25-4 qualifies these formats for the preservation test.

<!-- phase25-preserve:start -->
### Selective intervention and preservation

The policy uses only the declared source label and the model's candidate gap. It extrapolates the confirmed receiver component away from its opposite-cue value. Compare native scoring, retry, external routing and the patch. Preservation includes agreement, misleading selectors, single sources, neutral controls and unrelated addition.

**Run status.** verified. [GPU run](https://www.kaggle.com/code/khangkxcp/phase-25-r25-5-preservation)

| Family and scope | Gain | Lower bound | Helpful / harmful |
| --- | ---: | ---: | ---: |
| three tables, target | +0.00 pp | -1.79 pp | 2/2 |
| three tables, non target | +0.00 pp | -0.36 pp | 2/2 |
| feedback, target | +4.46 pp | +1.79 pp | 10/0 |
| feedback, non target | -0.71 pp | -1.34 pp | 0/8 |

| Family and control | Native | Patch | Triggered | Helpful / harmful |
| --- | ---: | ---: | ---: | ---: |
| three tables, target | 44.6% | 44.6% | 21.9% | 2/2 |
| three tables, agreement | 99.1% | 99.1% | 1.8% | 0/0 |
| three tables, misleading | 28.1% | 28.1% | 17.4% | 2/2 |
| three tables, single | 100.0% | 100.0% | 0.0% | 0/0 |
| three tables, neutral | 35.7% | 35.7% | 0.0% | 0/0 |
| three tables, unrelated | 100.0% | 100.0% | 0.0% | 0/0 |
| feedback, target | 68.8% | 73.2% | 11.2% | 10/0 |
| feedback, agreement | 100.0% | 100.0% | 0.0% | 0/0 |
| feedback, misleading | 45.5% | 42.0% | 6.2% | 0/8 |
| feedback, single | 100.0% | 100.0% | 0.0% | 0/0 |
| feedback, neutral | 50.4% | 50.4% | 0.0% | 0/0 |
| feedback, unrelated | 100.0% | 100.0% | 0.0% | 0/0 |

[Full preservation report](../outputs/phase25/scig/r25-5/preservation/report.json)
<!-- phase25-preserve:end -->

G25-5 passed for feedback under the predeclared aggregate control bound and fell below criterion for three tables because target accuracy did not improve. The feedback gain applies to this synthetic task and trigger. The misleading-cue subgroup lost 3.57 percentage points. External routing reached 100% on the target set in both families. [Paired case data](../outputs/phase25/scig/r25-5/preservation/preservation.csv)

Kaggle v1 flushed all 2,688 score rows before an undefined variable interrupted the runtime metadata write. The downloaded scores passed the original roster, arm, trigger, and inactive-parity checks. The recovery manifest records the frozen package, Kaggle log, and checkpoint provenance. The exact device name was unavailable from the failed metadata write. [Recovery metadata](../outputs/phase25/scig/r25-5/preservation/raw/runtime.json) · [Run log](../outputs/phase25/scig/r25-5/preservation/run.log)

## Preparation

The R25-4 preflight found 48 registry seeds shared by the provisional confirmation roster and the selector-recovery calibration. Those cases were replaced before GPU submission. The locked 256-original panel retains 208 cases and adds 48 replacements with the same design balance. Registry IDs and prompt hashes are disjoint from the earlier calibration, recovery and discovery cohorts. [Roster audit and intervention lock](../outputs/phase25/scig/r25-4/decision_log.md)

The R25-0 package locks 768 archived prompts for technical replay. The local CPU fixture verified the residual sum and 96 attention, MLP and residual shams across B1–32, and checked both orientations of the factorial. The GPU package includes two individually checked all-depth sentinels.

R25-1 preparation freezes 48 calibration, 96 discovery and 192 provisional confirmation originals. The 26 prompts for each original retain the physical source, selector position, independent mappings, candidate continuations and source/cue/query token spans. In the matched filler and missing-key controls, the irrelevant table still occupies its original position. The confirmation roster remains unscored until the power review and candidate lock.

Run `python -m phase25.prepare` from the repository root with the Phase 19 virtual environment and Phase 24 archives available. The private Kaggle packages are under `outputs/phase25/scig/r25-0/kaggle/` and `outputs/phase25/scig/r25-1/calibration/kaggle/`. Place each GPU output in its matching `raw/` folder, then run `python -m phase25.report integrity` or `python -m phase25.report calibration`. The `python -m phase25.prepare discovery` entry point checks both prerequisites before packaging the discovery cohort. No Phase 25 GPU measurements are reported at preparation.
