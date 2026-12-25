# Phase 24 | Late-stage Regulatory Circuit Mapping

Phase 24 compares B28 through B32 on frozen Pythia 6.9B at step 143,000. It starts from S27, the residual after block 27. The aim is to locate where a measured influence is formed, transmitted or counteracted before the final answer. The comparisons put all five blocks on equal footing.

The design follows `Phase_24_Late_Stage_Regulatory_Circuit_Mapping_Spec_v1.0.docx`, dated 19 December 2026. The source document SHA-256 is `871dd485c42d8528671f84c27fc2e09e844762beae50ac469aee19e33305c3ec`.

## Evidence boundaries

- **Measured:** Integrity replay (R24-0), B28–B32 signal/head/neuron scans (R24-1: 576 contrasts, 160 heads, 81,920 neurons), bridge clamps, all adjacent and selected nonadjacent sender→receiver edges and boundary/dose replays (R24-2), fresh confirmation on 192 rule and 224 feedback originals plus arithmetic/composition calibrations (R24-3), selective intervention preservation (R24-4), and the P0 two-table source-binding study on frozen Pythia 6.9B.
- **Supported conclusions:** Signal is carried through the residual stream across B28–B32 while B31 MLP attenuates transferred perturbations (replicated on fresh rule swaps against all four norm-matched block controls); in two-table binding, splitting table selection from isolated lookup reaches 100% (192/192), yet with both tables visible the ignored table already shifts the margin by +2.99 logit at S27 (95% of the selected table's effect) even though the selector cue is 100% linearly decodable through B32, and B31 damps selected and ignored transfers equally.
- **Not yet concluded:** Any material single adjacent edge in B28–B32 (all stayed within ±0.02 logit), general cross-family B31 confirmation (rule single-source competence and fresh feedback anchor failed G24-1), passing selective preservation (G24-4 failed), or the upstream block where the selector first gates source content.

## Why these blocks

| Prior observation | Phase 24 question |
| --- | --- |
| The Phase 22 B18H21 swap effect fell from +0.5383 logit at S18 to +0.2173 at S32 on 32 originals. Restoring B31 MLP added +0.0383 under conflict. | How much of the effect reaches S27? Which adjacent routes carry it across the last five blocks? |
| A challenge of a wrong proposal moved the answer margin by about +0.22 logit on both Phase 23 cohorts. The independent B31 replacement effect was +0.01225, below +0.02. | Does B31 stand out from B28–30 or B32 under the same input, dose and norm? |
| In the Phase 23 late-block factorial, B31 and B32 replacements moved the margin by +0.01660 and −0.01294 when applied alone. Their joint change was +0.00065. | Which downstream branches explain the offset, and how does it vary with signal strength and source? |

The prior preservation gates remain below criterion. The Phase 22 and 23 confirmation data can serve as historical replay references. Phase 24 confirmation requires fresh originals. [Phase 22 closeout](../phase22/README.md) · [Phase 23 closeout](../phase23/README.md#closeout) · [B31 deep dive](../phase23/B31.md)

## R24-0 | Integrity

The local audit verified archived Phase 22 discovery, confirmation, B18 replay and S19 split outputs, as well as Phase 23 discovery, interventions, confirmation and follow-ups. The FP32 CPU fixture reproduced the parallel residual sum exactly. All 15 self-replacements and restorations matched native logits. All 15 donor replacements changed at least one logit on the fixture.

**G24-0 passed on a Kaggle Tesla T4.** The run scored 48 prompts. All 32 archived Phase 22 and Phase 23 prompts matched their candidate logits exactly, with zero choice changes. The other 16 prompts came from eight new technical originals. All 720 attention, MLP and residual self-replacements at B28–32 reproduced native logits exactly. The parallel residual sum also matched exactly. The model weights and tokenizer matched the frozen Phase 23 snapshot.

The technical pilot established replay and hook integrity. R24-1 extended these checks to the archived circuit-mapping cohorts.

[GPU run](https://www.kaggle.com/code/khangkxcp/phase-24-lrcm-integrity/1) · [Integrity audit](r24-0-audit.json) · [Frozen plan](../outputs/phase24/lrcm/r24-0/plan.json)

Rebuild the technical package with `python -m phase24.prepare` from the repository root, with the Phase 22 and Phase 23 archives and tokenizer present. Place the Kaggle outputs in `outputs/phase24/lrcm/r24-0/raw/` and run `python -m phase24.report` to validate all scores.

## R24-1 | Signal tracing and component scan

The scan completed 576 paired contrasts. The Phase 22 side uses 24 originals and both swap directions. The Phase 23 side uses 24 discovery originals, four variants and a correct and fixed wrong proposal per variant. All candidate logits matched archived values exactly. The two anchor families are reported separately.

| Contrast | S27 | S30 | B31 change | B32 change | Native S32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phase 22 B18H21 swap, conflict | +0.2373 | +0.1955 | −0.0353 | +0.0071 | +0.1673 |
| Phase 22 B18H21 reverse swap, agreement | −0.2428 | −0.2001 | +0.0342 | −0.0125 | −0.1784 |
| Phase 23 challenge, wrong proposal | +0.1665 | +0.1856 | −0.0203 | +0.0333 | +0.1986 |
| Phase 23 challenge, correct proposal | −0.0144 | +0.0004 | −0.0104 | +0.0155 | +0.0055 |

The margin already moved at S27. B31 reduced the signed Phase 22 swap effect in both directions, with the MLP write accounting for most of the local change in the lens. For Phase 23 challenge of a wrong proposal, B30 added +0.0286 and B31 reduced the lead by −0.0203. The B32 readout recovered +0.0333, with +0.0256 associated with the change in final LayerNorm scale. That scale is a readout term. The native endpoint is preserved in the table.

The Phase 22 direct S19 arm reached +0.1746 at S27 and +0.1061 at S32 under conflict. The remainder arm reached +0.0604 at S27 and +0.0632 at S32. These arms show downstream transfer of both parts of the original S19 perturbation.

The scan covers all 160 heads and 81,920 neurons across B28–32. Head scores include source-token attention mass and signed writes. Neuron arrays report signed and absolute means at the incoming scale and signed means at the fixed S27 scale. The ranking arrays use block, neuron and statistic axes. The fixed candidate lists remain exploratory and await group intervention. Parallel residual reconstruction was exact. The largest algebraic closure error for the intermediate lens was 0.0000063 logit. At the native S32 endpoint the largest difference from the FP32 decomposition was 0.02755 logit.

[GPU scan](https://www.kaggle.com/code/khangkxcp/phase-24-late-block-scan/1) · [Trajectory atlas](../outputs/phase24/lrcm/r24-1/trajectory-atlas.png) · [State trajectories](../outputs/phase24/lrcm/r24-1/trajectory.csv) · [Branch terms](../outputs/phase24/lrcm/r24-1/branches.csv) · [Head ranks](../outputs/phase24/lrcm/r24-1/all_heads.csv) · [Candidate ranks](../outputs/phase24/lrcm/r24-1/ranked_candidates.json) · [Full report](../outputs/phase24/lrcm/r24-1/report.json)

## Bridge diagnostic

The additional test holds the S27 perturbation fixed and clamps both writes of each block in turn. It measures how much of the S32 margin effect persists through the residual when a block's attention and MLP writes are held at their original values. It also measures each branch separately at B31 and B32. [GPU run](https://www.kaggle.com/code/khangkxcp/phase-24-b31-bridge/1)

| S27 perturbation | Native S32 effect | S32 effect with both B31 writes clamped | Difference from native | Same-norm B31 difference | Same-norm B30 difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phase 22 conflict swap | +0.16732 | +0.20638 | +0.03906 | +0.03125 | +0.01107 |
| Phase 22 agreement reverse swap | −0.17839 | −0.21680 | −0.03841 | −0.02865 | −0.00911 |
| Phase 23 challenge, wrong proposal | +0.22461 | +0.24609 | +0.02148 | +0.01758 | −0.03125 |
| Phase 23 challenge, correct proposal | +0.02311 | +0.03809 | +0.01497 | +0.01302 | −0.00293 |

Each row contains 24 originals. Phase 23 uses variant 0, so its numbers differ from the four-variant trajectory scan. The perturbation is restricted to the final query at S27, with the recipient's other token positions held native. For Phase 22, this S27 replay reproduced the archived full B18H21 swap at S32 exactly.

**The residual carries the signal through B31, and B31's writes modify it.** In three conditions with a mean S32 effect above 0.1 in magnitude, the effect survived clamping both B31 writes and increased in magnitude to 123%, 122% and 110% of the original mean. In Phase 22 conflict, clamping B31 MLP alone changed the final margin by +0.03776, compared with 0.00000 for attention alone. Transferring both induced B31 writes into the clean pass gave −0.04297, in the opposite direction of the original upstream effect. The reverse agreement case gave +0.03776 under transfer. This supports a compensating write in addition to residual transmission.

The effect depends on the input family. At a common norm in Phase 23 challenge of a wrong proposal, B30's effect had greater absolute magnitude than B31's and the two had opposite signs. The B31 correction to the margin for a correct proposal had an exploratory 95% interval [−0.00358, +0.03320]. The bridge test reuses archived originals. It provides no independent specificity result or preservation result.

The common-norm control uses the smallest combined write-delta norm across the five blocks per case. The random control applies a matched direction to MLP. All clamp shams and restoration passes were exact. [Bridge report](../outputs/phase24/lrcm/bridge/report.json) · [Pair-level results](../outputs/phase24/lrcm/bridge/effects.json)

Rebuild the packages with `python -m phase24.run_scan` and `python -m phase24.run_bridge`. Run `python -m phase24.scan_report`, `python -m phase24.plot_scan` and `python -m phase24.bridge_report` with the corresponding raw outputs.
## R24-2 | From sender to receiver

The edge run tested all four adjacent edges and the nonadjacent B28→31 and B29→31 comparisons. It retained 48 Phase 22 recipients and 72 Phase 23 recipients, including reverse transfers for wrong proposals. Across these recipients, it scored 2,880 sender/receiver combinations and 960 restricted-route measurements. Native replays, recipient self-shams and restoration matched exactly.

For each edge, one branch at the sender receives its write from the S27-perturbed run. The receiver then runs naturally or has one branch held at its baseline write. The table reports **K**, the change caused by that receiver clamp, in native S32 logits. Each entry shows the sender/receiver branch combination with the largest absolute mean K in its cohort.

| Adjacent edge | Phase 22 conflict | Phase 23 wrong proposal |
| --- | ---: | ---: |
| B28 → B29 | MLP → MLP, −0.00456 | Attention → MLP, +0.00228 |
| B29 → B30 | Attention → Attention, +0.00391 | Attention → Attention, −0.00391 |
| B30 → B31 | MLP → MLP, −0.00326 | MLP → Attention, +0.00781 |
| B31 → B32 | Attention → MLP, −0.00260 | Attention → Attention, +0.00456 |

No adjacent edge reached the prespecified material effect of 0.02 logit after the sham and matched-noise comparisons. The Phase 23 B30 MLP → B31 attention candidate gave +0.00781 at S32, with a simultaneous interval of [+0.00326, +0.01302]. Its effect at the receiving block was −0.00130. The reverse estimate was −0.00260 and its interval included zero. Larger sender-only effects coexisted with small receiver clamps. Under Phase 22 conflict, the B31 MLP sender changed the final margin by −0.03776, while its receiver-specific effects at B32 were smaller.

The nonadjacent MLP→MLP clamps also gave small effects. B28→31 and B29→31 gave −0.00260 and −0.00456 under Phase 22 conflict, and +0.00260 and −0.00098 under the Phase 23 wrong-proposal challenge. These secondary comparisons used full recomputation through intervening blocks.

The restricted routes independently tested the induced Query from an attention sender, with receiver K and V held native, and the induced receiver MLP input from an MLP sender, with the receiver's other inputs held native. For Phase 23 challenge of a wrong proposal, the restricted B31 MLP → B32 MLP route changed the final margin by −0.00586 logit. These measurements characterize the tested routes and leave other ways of carrying the perturbation open.

In the matched-norm comparison of whole-block clamps, B31 had a larger attenuation-oriented K than all four block controls in Phase 22, in both directions. Phase 23 had clearer signed differences against B30 and B32 than against B28 and B29. A signed difference can reflect opposing functions, as in the B30 amplification and B31 attenuation under challenge. G24-3 still requires fresh confirmation.

[Phase 22 edge run](https://www.kaggle.com/code/khangkxcp/phase-24-edges-p22/1) · [Phase 23 edge run](https://www.kaggle.com/code/khangkxcp/phase-24-edges-p23/1) · [Edge atlas](../outputs/phase24/lrcm/r24-2/edge-atlas.png) · [All edge cells](../outputs/phase24/lrcm/r24-2/edge_cells.csv) · [Restricted routes](../outputs/phase24/lrcm/r24-2/restricted_routes.csv) · [Pathway evidence](../outputs/phase24/lrcm/r24-2/pathway_graph.json) · [Report](../outputs/phase24/lrcm/r24-2/report.json)

### Boundary and dose results

Replacing the final-query residual in full at each boundary from S27 to S31 retained the same native S32 effect. Under Phase 22 conflict, the direct part reproduced +0.13607 logit when inserted at S27 and +0.16471 at S31. The orthogonal part dropped from +0.02865 to +0.00260. That pattern is consistent with influence becoming directly readable by late blocks. In Phase 23 challenge of a wrong proposal, the corresponding direct effects were +0.14909 and +0.18555, with +0.06803 and +0.03158 from the remainder. The Phase 23 matched-remainder random control at S27 moved the final margin by −0.12109 on average, so large remainder norms warrant caution.

With the full S27 perturbation, clamping B31 and B32 together changed the native margin by +0.04818 in Phase 22 conflict. The separate changes were +0.03906 and +0.01302. In Phase 23 challenge of a wrong proposal, B31 and B32 separately changed the margin by +0.02148 and −0.01497. The joint change was +0.00130. The paired interaction was −0.00521 with exploratory 95% interval [−0.01204, +0.00130].

All 16 adjacent sender/receiver branch combinations were tested at 0×, 0.5× and 1×. In Phase 23 wrong-proposal challenge, the B30 MLP → B31 attention clamp effect went from 0 to +0.00260 to +0.00781 logit at S32. The same route in Phase 22 conflict gave 0, +0.00065 and −0.00130. This difference is compatible with context-dependent transmission.

R24-2 leaves a distributed explanation in play. B31 had a measurable effect at the whole-block level, and each tested individual edge remained below the materiality threshold. The edge and specificity measurements reuse historical originals. Independent route and group validation remains open.

[Boundary and dose run](https://www.kaggle.com/code/khangkxcp/phase-24-boundary-replay/1) · [Boundary report](../outputs/phase24/lrcm/r24-2/boundary-dose/report.json) · [Dose rows](../outputs/phase24/lrcm/r24-2/boundary-dose/dose.csv) · [Joint clamps](../outputs/phase24/lrcm/r24-2/boundary-dose/boundary_factorial.csv)

Run `python -m phase24.run_edges p22`, `python -m phase24.run_edges p23` and `python -m phase24.run_boundary` to reproduce the three packages. The corresponding analysis entry points are `phase24.edges_report`, `phase24.plot_edges` and `phase24.boundary_report`.

## R24-3 | Fresh confirmation

The frozen core design uses 192 new rule originals and 224 new feedback originals, with eight strata and alternate wording on the same originals. A power review used the original-level variation of the matched-norm B31 contrasts from R24-2. The sample sizes target 80% power per contrast for a 0.02-logit effect under the stated normal approximation. Original-level confidence intervals and paired comparisons keep both wordings and all conditions on each original together.

The primary comparison uses the block-matched B31 clamp against B28, B29, B30 and B32. The rule family tests both directions of the B18H21 swap. The feedback family tests challenge of a wrong proposal in the table wording, with endorsement, evidence quotes, correct proposals, reverse transfer and alternate wording as separate comparisons. The B31 neuron lists were frozen from R24-1. The route test follows B30 MLP to B31 attention under wrong-proposal challenge, with a matched-noise control and a separate reverse estimate. The historical route effect was below 0.02 logit.

On the fresh rule cohort, the matched B31 clamps gave +0.03324 and +0.03056 logit in the attenuation direction for the original swap and its reverse. B31 exceeded all four matched block controls in both directions after Holm correction. On conflict, patching the 64 neurons ranked with negative writes gave +0.03943 logit, compared with −0.00187 for the positive group and +0.03682 for the joint patch. The alternate wording gave +0.04329 for the negative group. These are replicated effects on the intervention. The single-rule competence was 78.13% in the original wording and 64.58% in the alternate wording. The rule family therefore fell short of G24-1 and the combined G24-3 decision.

On the fresh feedback cohort, the table lookup without feedback scored 95.98%. The model answered the acceptance question correctly on only 5.36% of rejected cases. Challenge of a wrong proposal shifted the final margin by −0.03840 logit. That anchor fell below the required magnitude and went against the historical direction. The matched B31 clamp exceeded B29, B30 and B32, with an interval crossing zero against B28. The B30 MLP → B31 attention route gave +0.00502 logit at S32, with 95% interval [+0.00307, +0.00708], within the prespecified ±0.02 band. Its alternate wording gave +0.00056. The core run included whole-block reverse clamps. A targeted receiver-clamp replay covers the route itself in the reverse direction. [Core report](../outputs/phase24/lrcm/r24-3/core/report.json) · [Reverse route run](https://www.kaggle.com/code/khangkxcp/phase-24-reverse-route)

The targeted reverse replay matched the core logits exactly on all 224 originals. Its B30 MLP → B31 attention clamp gave −0.00014 logit at S32 [−0.00167, +0.00140]. The matched-noise mean was −0.00453, so the control-subtracted contrast was +0.00439. The raw final effects and their intervals in both directions lay inside ±0.02. The tested route therefore remained below the transfer criterion. [Reverse route report](../outputs/phase24/lrcm/r24-3/reverse-route/report.json)

A separate calibration run scores 40 arithmetic and 40 logical composition originals. The competence gate is at least 80% in each of the eight strata. A passing family proceeds to a separate cohort of 64 originals. [Core GPU run](https://www.kaggle.com/code/khangkxcp/phase-24-fresh-core) · [Calibration GPU run](https://www.kaggle.com/code/khangkxcp/phase-24-fresh-calibration) · [Core plan](../outputs/phase24/lrcm/r24-3/core/plan.json)

Arithmetic passed the original calibration. The first composition format used a single demonstration and scored 8/40. A separate composition calibration uses four worked examples, two lookup tables, and 40 new originals. The scored query still requires both lookups and omits the intermediate answer. It uses the same competence threshold and its own fresh confirmation cohort if it passes. [Revised composition plan](../outputs/phase24/lrcm/r24-3/composition-calibration/plan.json)

On the 64 fresh arithmetic originals, the model solved every item without feedback. Rejecting the wrong proposed answer shifted the native margin by +0.05530 logit, with 95% interval [+0.01599, +0.09436]. This fell below the 0.10 anchor threshold. The matched B31 effect was +0.00537 logit [−0.00073, +0.01172]. Arithmetic therefore provided a high-competence case with a weak feedback signal and inconclusive B31 specificity. [Arithmetic report](../outputs/phase24/lrcm/r24-3/generalization/report.json)

## R24-4 | Selective intervention and preservation

The locked preservation design uses 224 new originals per family, independent of R24-3. The trigger uses the presence of two rules with validity labels or a rejected proposal, together with the native top-two candidate gap of at most 0.1875 logit. For a triggered case, the intervention moves the B31 MLP write halfway toward a same-instance write read from the active rule alone or from a prompt with the verdict set to pending. The donor and trigger use information available at inference. The target labels are used when scoring outcomes.

The test compares this policy with native inference, a prompt-only retry and a retry run on the same triggered subset. It measures target gains, agreement and single-rule preservation, correct and misleading feedback, and the two other task families. Per-case records preserve helpful and harmful flips, full-vocabulary invalid choices, candidate ties and candidate confidence. The primary decision uses four one-sided comparisons, with a zero-harm exact bound at the original level. [Preservation plan](../outputs/phase24/lrcm/r24-4/plan.json) · [Preservation GPU run](https://www.kaggle.com/code/khangkxcp/phase-24-preservation)

**G24-4 was below criterion in both target families.** On rule conflict, native accuracy was 49.55% and patched accuracy was 47.77%. The 46 activations yielded 3 helpful and 7 harmful changes. Rule controls lost 1.19 percentage points, with a lower bound of −2.23 points. All ten control flips occurred under agreement, the only rule control eligible to trigger. The single-rule baseline on this preservation cohort was 66.07%. On feedback rejecting a wrong proposal, native accuracy was 95.98% and patched accuracy was 96.43%. There was one helpful change across 11 activations, with a lower gain bound of zero. None of the arithmetic or composition controls triggered the patch. Their unchanged choices measure abstention under this policy.

Use `python -m phase24.run_extension {calibration,core,generalization,preservation}` with one mode to prepare a frozen package. Download its GPU results to the matching `raw/` directory and run `python -m phase24.extension_report` with the same mode to verify and report the results.

<!-- phase24-extension:start -->
### Extension run status

| Run | State |
| --- | --- |
| Calibration | Outputs verified |
| Core | Outputs verified |
| Generalization | Outputs verified |
| Preservation | Outputs verified |
| Composition calibration | Outputs verified |
| Composition confirmation | Calibration gate closed |
| Reverse route | Outputs verified |

#### Task calibration

| Family | Accuracy | Stratum correct counts, out of 5 each | Gate |
| --- | ---: | --- | --- |
| arithmetic | 100.0% | 5, 5, 5, 5, 5, 5, 5, 5 | Passed |
| composition | 20.0% | 0, 0, 3, 2, 2, 1, 0, 0 | Below criterion |

[Calibration report](../outputs/phase24/lrcm/r24-3/calibration/report.json)

The revised composition format used four worked examples and a new set of 40 originals. The accuracy was 20.0%. The eight stratum counts were 0, 2, 1, 0, 1, 2, 0, 2, out of five each.

[Revised composition calibration](../outputs/phase24/lrcm/r24-3/composition-calibration/report.json)

#### Independent core results

| Cohort | Originals | S27 anchor | Native S32 anchor | Oriented B31 matched clamp |
| --- | ---: | ---: | ---: | ---: |
| Rule conflict | 192 | +0.27173 [+0.24477, +0.29814] | +0.19409 [+0.17350, +0.21468] | +0.03324 [+0.02840, +0.03817] |
| Rule agreement, reverse | 192 | -0.27384 [-0.29871, -0.24853] | -0.20154 [-0.22156, -0.18131] | +0.03056 [+0.02612, +0.03503] |
| Rule conflict, alternate wording | 192 | +0.29808 [+0.27246, +0.32361] | +0.22453 [+0.20577, +0.24349] | +0.03687 [+0.03141, +0.04244] |
| Rule agreement, alternate wording | 192 | -0.30662 [-0.33226, -0.28098] | -0.23783 [-0.25712, -0.21855] | +0.03593 [+0.03133, +0.04045] |
| Wrong proposal, challenge | 224 | -0.01971 [-0.04855, +0.00959] | -0.03840 [-0.06229, -0.01447] | +0.01493 [+0.00949, +0.02030] |
| Wrong proposal, reverse | 224 | +0.01971 [-0.00959, +0.04855] | +0.03714 [+0.01280, +0.06142] | +0.00098 [-0.00436, +0.00624] |
| Wrong proposal, alternate wording | 224 | -0.07429 [-0.09762, -0.05036] | -0.08643 [-0.11328, -0.05887] | -0.00195 [-0.00711, +0.00321] |

- Rule recorded anchor below criterion, specificity passed, G24-3 whole block below criterion.
- Feedback recorded anchor below criterion, specificity below criterion, G24-3 whole block below criterion.

The B30 MLP → B31 attention clamp gave +0.00502 [+0.00307, +0.00708] logit at S32, with +0.00091 [+0.00021, +0.00164] at B31. The targeted reverse route gave -0.00014 [-0.00167, +0.00140] logit at S32. Intervals in this summary are 95% original-level intervals.

[Core report](../outputs/phase24/lrcm/r24-3/core/report.json) · [Individual effects](../outputs/phase24/lrcm/r24-3/core/effects.csv)

#### Fresh task generalization

| Cohort | Originals | S27 anchor | Native S32 anchor | Oriented B31 matched clamp |
| --- | ---: | ---: | ---: | ---: |
| Arithmetic, challenge | 64 | +0.04663 [+0.01562, +0.07666] | +0.05530 [+0.01599, +0.09436] | +0.00537 [-0.00073, +0.01172] |

[Generalization report](../outputs/phase24/lrcm/r24-3/generalization/report.json)

#### Behavioral preservation

| Family and scope | Original units | Activated | Helpful / harmful | Gain | Retry gain | Patched invalid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rule, target | 224 | 46/224 | 3/7 | -1.79 pp | -0.89 pp | 0.0% |
| rule, non_target | 224 | 28/672 | 1/9 | -1.19 pp | -4.46 pp | 9.7% |
| feedback, target | 224 | 11/224 | 1/0 | +0.45 pp | -0.89 pp | 0.0% |
| feedback, non_target | 224 | 2/1120 | 0/0 | +0.00 pp | +0.27 pp | 0.0% |
| arithmetic, non_target | 224 | 0/224 | 0/0 | +0.00 pp | +0.00 pp | 0.9% |
| composition, non_target | 224 | 0/224 | 0/0 | +0.00 pp | +9.38 pp | 66.1% |

- Rule G24-4 below criterion. Target gain lower bound -4.91 pp. Non-target gain lower bound -2.23 pp.
- Feedback G24-4 below criterion. Target gain lower bound +0.00 pp. Non-target gain lower bound -1.94 pp.

[Preservation report](../outputs/phase24/lrcm/r24-4/report.json) · [All outcomes](../outputs/phase24/lrcm/r24-4/behavior.csv)
<!-- phase24-extension:end -->

<!-- phase24-p0:start -->
## P0 follow-up | Signal strength × rule validity

Both prompts show the same two conflicting rules. We swap only the active and expired labels. The contrast from separately prompted single rules defines a dose direction at the final query. Both validity conditions receive the same vector at each block, with doses −1, −0.5, 0, +0.5 and +1. B30 and B32 use their own direction at the same input norm. The B31 noise control uses a perpendicular direction at that norm.

The primary endpoint is the difference between validity conditions in the B31 clamp's native S32 response to paired +1 and −1 doses. The control family also compares that interaction with B30, B32 and B31 noise. The doses hold the B31 input perturbation fixed when attention and MLP writes are clamped to their own zero-dose values.

**Run status.** Verified. [GPU run](https://www.kaggle.com/code/khangkxcp/phase-24-p0-strength-validity) · [Frozen plan](../outputs/phase24/lrcm/p0-strength-validity/plan.json)

The format selection uses 40 calibration originals, followed by 96 independent originals. The selected format was table. The competence floor was 80% in every answer arm and stratum.

| Accuracy check | Calibration | Fresh | Fresh minimum cell |
| --- | ---: | ---: | ---: |
| Single-rule application | 51.2% | 47.9% | 33.3% |
| Validity label | 68.8% | 66.7% | 50.0% |
| Dual-rule output | 48.8% | 47.9% | 25.0% |

| S32 contrast | Effect, logit | Simultaneous interval | Holm p |
| --- | ---: | ---: | ---: |
| B31 validity × dose | -0.00057 | [-0.00439, +0.00342] | 1.0000 |
| B31 minus noise | +0.00033 | [-0.00462, +0.00564] | 1.0000 |
| B31 minus B30 | -0.00273 | [-0.00899, +0.00370] | 1.0000 |
| B31 minus B32 | -0.00037 | [-0.00557, +0.00513] | 1.0000 |

Gate outcomes are calibration below criterion, competence below criterion, signal below criterion, interaction material below criterion, control comparisons below criterion, validity specific below criterion.

[Full report](../outputs/phase24/lrcm/p0-strength-validity/report.json) · [Dose cells](../outputs/phase24/lrcm/p0-strength-validity/dose-cells.csv) · [Paired interactions](../outputs/phase24/lrcm/p0-strength-validity/interactions.csv)
<!-- phase24-p0:end -->

In the first P0 run, the full-dose B31 clamp had similar average S32 effects with A active (+0.03125) and B active (+0.03182). Their difference was −0.00057 logit after swapping only the validity labels. The interaction was also near zero at S31 (+0.00016 logit). The one-rule accuracy was 47.92%, dual-rule accuracy was 47.92%, and the validity label probe was 66.67%. The requested dose direction also failed to produce the required incoming margin at S30. The narrow interval applies to these prompts and this perturbation. The run leaves validity-dependent regulation unresolved.

The follow-up uses the earlier four-shot color tables, two explicit table selector wordings, and fresh calibration originals. It proceeds to a separate 96-original intervention only if every calibration cell reaches 80%. The conditional panel uses a fixed A-minus-B answer direction, targeted at a 0.25-logit input dose. This follow-up tests the answer direction under explicit validity cues. [Follow-up GPU run](https://www.kaggle.com/code/khangkxcp/phase-24-p0-explicit-selector) · [Frozen follow-up plan](../outputs/phase24/lrcm/p0-validity-retry/plan.json)

<!-- phase24-p0-retry:start -->
### Explicit-table calibration follow-up

A second format used four worked color lookup examples and an explicit selector for the approved table. The confirmation direction was fixed in advance to the answer-margin axis, with a 0.25-logit target dose at the native S30 LayerNorm scale.

- **Status.** single 100.0% (lowest cell 100.0%), validity 100.0% (lowest cell 100.0%), application 51.2% (lowest cell 20.0%).
- **Instruction.** single 100.0% (lowest cell 100.0%), validity 100.0% (lowest cell 100.0%), application 53.8% (lowest cell 20.0%).

Both formats fell below the locked per-cell criterion. This follow-up stopped at calibration.

[Revised report](../outputs/phase24/lrcm/p0-validity-retry/report.json)
<!-- phase24-p0-retry:end -->

<!-- phase24-p0-split:start -->
### Split the table choice from color lookup

The same 96 originals are scored with table selection alone, lookup in an isolated supplied table, lookup with both tables retained and an explicit supplied table, and the joined task. A deterministic router feeds the model's selected table into each lookup format. Oracle routing supplies the active table.

For each separately measured stage, the final-query intervention applies positive and negative answer directions at S30 with a target 0.25-logit input slope. B31 attention, MLP and both writes are held at their zero-dose values on separate passes. Perpendicular matched-norm noise and opposite-context residual transfer are separate controls.

**Run status.** verified. [GPU run](https://www.kaggle.com/code/khangkxcp/phase-24-p0-split-rules) · [Frozen plan](../outputs/phase24/lrcm/p0-split-rules/plan.json)

| Behavior | Accuracy |
| --- | ---: |
| Table selection | 100.00% |
| Isolated lookup with oracle table | 100.00% |
| Isolated lookup with model-selected table | 100.00% |
| Both tables retained with oracle table named | 53.12% |
| Both tables retained with model-selected table named | 53.12% |
| One-pass joint choice and lookup | 54.17% |

| Stage | Realized S30 dose | B31 clamp at S31 | B31 clamp at S32 |
| --- | ---: | ---: | ---: |
| Selection | +0.25008 [+0.24947, +0.25067] | +0.04124 [+0.04014, +0.04232] | +0.03503 [+0.03394, +0.03613] |
| Isolated lookup | +0.24986 [+0.24937, +0.25033] | +0.01630 [+0.01483, +0.01774] | +0.01487 [+0.01320, +0.01650] |
| Lookup with both tables | +0.25053 [+0.25012, +0.25092] | +0.01652 [+0.01506, +0.01794] | +0.01579 [+0.01400, +0.01758] |

The selection-minus-isolated lookup S32 contrast was +0.02016 [+0.01770, +0.02275] logit with a simultaneous interval and Holm p = 0.0003.

Gate outcomes are compared stages competent passed, input ready passed, material stage difference passed, difference beyond controls passed, supported stage difference passed.

[Full report](../outputs/phase24/lrcm/p0-split-rules/report.json) · [Per-case behavior](../outputs/phase24/lrcm/p0-split-rules/behavior.csv) · [Branch effects](../outputs/phase24/lrcm/p0-split-rules/stage-effects.csv)
<!-- phase24-p0-split:end -->

**The split task locates the behavioral bottleneck at using the selected table while a competing table remains visible.** The selector and the isolated lookup each scored 192/192. Routing the model's own choice to the isolated lookup also scored 192/192. Giving the correct table name while retaining both tables scored 102/192, compared with 104/192 for the joined task. The isolated and retained prompts use different lookup formats, so the observed gap applies to these routing implementations.

**B31 has a larger effect on the table-choice margin than on the isolated lookup margin under matched input doses.** The realized S30 slopes were +0.25008 and +0.24986 logit. Clamping both B31 writes recovered +0.03503 and +0.01487 logit at S32. The corresponding MLP-only values were +0.03585 and +0.01585, with attention-only effects of −0.00041 and −0.00096. The selection-minus-lookup point estimate reached the 0.02-logit criterion. Its simultaneous interval excluded zero and included values below 0.02. With opposite-context S30 transfers, holding both B31 writes fixed recovered +0.42399 logit for selection, +0.15255 for isolated lookup, and +0.00537 [−0.00432, +0.01522] for lookup with both tables retained. These transfers use natural perturbations with different strengths across stages. No B31 clamp in that transfer changed correctness. The measurements locate modulation of the final-query margin. They leave the cause of the retained-table errors open.

<!-- phase24-p0-binding:start -->
### Binding, leakage and persistence with both tables visible

On 96 fresh originals, the prompt either selects X or selects Y. Each table's answer for the queried code can be remapped independently by swapping two values within that table. The source identity, output vocabulary and table order stay fixed within a factorial set. The base, selected-only remap, ignored-only remap, and joint remap are scored for each selector.

The source effect is the change in that table's new-minus-old answer margin, averaging over the other table's setting. X versus Y is decoded on held-out originals across all 32 blocks at the selection cue and final query. Matched final-query remap transfers at B30–32 measure how freezing each block's writes changes source influence.

**Run status.** verified. [GPU run](https://www.kaggle.com/code/khangkxcp/phase-24-p0-source-binding) · [Frozen plan](../outputs/phase24/lrcm/p0-source-binding/plan.json)

Table selection was 100.00%. Isolated lookup was 100.00%. With both tables present, base accuracy was 50.52%. Remapping only the ignored table changed the chosen answer in 55.21% of base comparisons.

| Native S32 contrast | Effect, logit | Simultaneous interval | Holm p |
| --- | ---: | ---: | ---: |
| Selected remap | +3.67839 | [+3.31414, +4.06353] | 0.0006 |
| Ignored remap | +3.48728 | [+3.13194, +3.86139] | 0.0006 |
| Selected minus ignored | +0.19110 | [+0.15860, +0.22390] | 0.0006 |

| Block | Selection cue decoder at cue | Selection cue decoder at query |
| --- | ---: | ---: |
| B1 | 100.0% | 100.0% |
| B4 | 100.0% | 100.0% |
| B8 | 100.0% | 100.0% |
| B12 | 100.0% | 100.0% |
| B16 | 100.0% | 100.0% |
| B20 | 100.0% | 100.0% |
| B24 | 100.0% | 100.0% |
| B28 | 100.0% | 100.0% |
| B30 | 100.0% | 100.0% |
| B31 | 100.0% | 100.0% |
| B32 | 100.0% | 100.0% |

| Matched clamp at S32 | Selected source | Ignored source | Selected minus ignored |
| --- | ---: | ---: | ---: |
| B30 | -0.10730 [-0.11853, -0.09603] | -0.10742 [-0.11910, -0.09578] | +0.00012 [-0.00293, +0.00313] |
| B31 | +0.04415 [+0.03284, +0.05591] | +0.04557 [+0.03426, +0.05737] | -0.00142 [-0.00480, +0.00187] |
| B32 | -0.29736 [-0.32178, -0.27401] | -0.29386 [-0.31832, -0.27022] | -0.00350 [-0.00578, -0.00134] |

A positive clamp effect means the natural block writes reduced the transferred source's new-minus-old margin. Equal residual input norms can still yield different source margin changes.

[Full report](../outputs/phase24/lrcm/p0-source-binding/report.json) · [All probe layers](../outputs/phase24/lrcm/p0-source-binding/persistence.csv) · [Regulation cells](../outputs/phase24/lrcm/p0-source-binding/regulation.csv)
<!-- phase24-p0-binding:end -->

**The selector cue persists while the output is only weakly tied to it.** In the unremapped two-table pairs, changing only the indicated table changed the candidate choice in 1/96 originals. The mean X-versus-Y answer margin moved by +0.21012 logit toward the indicated table. The held-out cue decoder scored 96/96 original pairs at the final query at every block from B1 to B32. This measures access to the explicit table label in the residual. It leaves the causal use of that representation open.

**The ignored mapping still governs many responses.** Swapping only the ignored table's entries changed 106/192 base choices. Of these changes, 92 moved directly from that table's former answer to its new answer. The selected and ignored factorial effects were already +3.16054 and +2.98830 logit at S27 and reached +3.67839 and +3.48728 at native S32. The ignored effect was about 95% of the selected effect in the native margin contrast.

**B31 damped both source transfers by similar amounts.** At matched final-query input norm, freezing the B31 writes raised the selected and ignored transferred margins by +0.04415 and +0.04557 logit. The selected-minus-ignored difference was −0.00142 logit [−0.00598, +0.00311] after the simultaneous comparison. MLP-only clamps gave +0.05245 and +0.05082. Attention-only clamps gave −0.00777 and −0.00574. Freezing B30 or B32 decreased both margins, consistent with amplification by their natural writes under those boundary interventions. The adjusted comparisons provide no evidence of a B31 preference for either source or of a uniquely B31-driven mismatch. [Full source-binding report](../outputs/phase24/lrcm/p0-source-binding/report.json)

## Phase 24 closeout

R24-0 through R24-4 and the P0 follow-ups completed. The later blocks modify source influence while the residual stream carries part of it through B31. B31's write clamp exceeded all four norm-matched block controls in the fresh rule swap, but rule competence and feedback gates prevented a general confirmation. The strongest tested adjacent route stayed below 0.02 logit in both directions. The selective intervention fell below G24-4 in both target families.

Splitting table choice from lookup recovered 192/192 correct responses when the selected table was isolated. With both tables present, an explicit correct table name gave 102/192 in the split study. Independent content remaps then showed that the ignored table could move the answer as strongly as the selected table, and the cue could still be decoded at B32. The ignored effect was already +2.98830 logit at S27. B31 attenuated both transferred sources at similar strength and its MLP accounted for most of that change. The evidence leaves the first block that links the selector to source influence unresolved. [Phase 25 setup](../phase25/README.md)

## Measurement plan

| Run | Work and evidence required |
| --- | --- |
| R24-1 · Signal and component mapping | Replay both directions of the Phase 22 B18H21 swap and the S19 full, direct and remainder comparisons. Replay Phase 23 pending, endorsement and challenge. Track S27–S32 and score 160 heads, 81,920 neurons and 10 branches on matched inputs. Freeze groups and candidate routes before intervention. |
| R24-2 · Transfer and B31 specificity | Test B28→29, B29→30, B30→31 and B31→32 with sender replacement, receiver self-sham, joint replacement and restoration. Track local and final effects. Compare B31 to each control both at natural size and at matched norm. Allow at most two candidate routes per edge. |
| R24-3 · Independent confirmation | Use at least 32 new originals per family after power review. Test alternate wording, fixed groups and arithmetic and logical rule composition after task calibration. |
| R24-4 · Preservation | Measure useful and harmful changes, invalid choices and calibration. A selective intervention must use information available at inference. Compare with no intervention and prompt/retry baselines. |

GPT-NeoX attention and MLP receive the same block input through separate pre-normalizations. Record these actual LayerNorm operations separately from the final LayerNorm applied to intermediate states for the logit lens. Use native logits at S32. At each S27–S31 endpoint the lens measures a projected margin. Compare the gold logit and fixed competitor logit individually.

For S27 replacements, test the full residual difference, its projection onto the fixed recipient answer direction and the orthogonal remainder. Use exact shams and matched-norm noise. Hold original groups together in each partition and keep the anchor families separate. The incoming margin cutpoints are −0.5, −0.1, +0.1 and +0.5 logit. Record near-zero anchors and ties. Report ratios of means only when the anchor is away from zero.

Group neuron selection on discovery data uses fixed sizes 16, 64 and 128. Per-pair selection remains an oracle comparison. Report group overlap, signs, null effects, complement and joint interventions, and downstream changes. For behavior, evaluate whether an intervention closes a competing candidate's original logit deficit and whether that changes the selected answer.

## Gate criteria from the spec

| Gate | Criterion |
| --- | --- |
| G24-0 | Exact self-sham and restoration, CPU error ≤10⁻⁶, archived GPU candidate drift ≤0.02 logit and choice parity. Record dtype and platform. |
| G24-1 | Competence ≥80% per stratum and verdict comprehension ≥80% where applicable. Anchor magnitude ≥0.10 logit and CI excludes zero at the locked endpoint. Report weak S27 anchors separately. |
| G24-2 | Local and final transfer reported. Corrected interval excludes zero beyond sham and noise. Material final effect ≥0.02 logit in magnitude with reverse and restoration checks. |
| G24-3 | B31 exceeds matched controls on the locked comparison after multiplicity correction. Confirm candidate groups and routes on fresh originals. |
| G24-4 | Lower bound for target correction gain >0 and lower bound ≥−2 points in non-target conditions. Preserve harmful and invalid cases. |

Use 10,000 paired stratified bootstrap samples over originals and Holm for the locked primary family. The spec gives proposed later gates and sample sizes. Lock each comparison, threshold and cohort before independent scoring. The four hypotheses are B31 specificity, progressive transfer, compensation across components, and source-dependent distributed effects. Evidence can support more than one.
