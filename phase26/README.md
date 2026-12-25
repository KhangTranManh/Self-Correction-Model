# Phase 26 | Predicting Information Influence

Phase 26 follows sections 10–11 of `IIR_Framework_Phase_19-26_Research_Synthesis.docx` dated 24 December 2026 (SHA-256 `918663d1f4bfb3839c5e8b67bbbacfea42c82188b28f8b0f05ef9d62458f9a6`). The first checkpoint is frozen Pythia 6.9B step 143,000. [Phase 25 results](../phase25/README.md#main-results)

For a change Δh at residual boundary S, predict the shift in the native S32 margin between a fixed correct answer and competitor by taking the dot product of Δh with the gradient of that margin. Record the perturbation norm, gradient norm and their signed cosine separately. Carry the whole token-state change through each subsequent block. A prediction crosses the two-candidate decision boundary when the original margin plus its predicted shift becomes positive.

**Progress.** Phase 26 is closed on frozen Pythia 6.9B step 143,000. The independent prediction gate passed in 26F. The controller fell below the target-gain and misleading-cue criteria in 26G.

## Evidence boundaries

- **Measured:** Integrity and CPU derivative checks (26A), output-margin VJP sensitivity (26B), blockwise JVP vs. exact replay propagation from S19 (26C), signed dose sweeps (26D), independent logit-shift prediction on 64 fresh originals (26E–F), inference-only controller preservation on 224 fresh originals / 1,344 cases (26G), and source-trust evaluation under misleading instructions on 64 new originals / 128 cases per arm (26H) on frozen Pythia 6.9B.
- **Supported conclusions:** First-order gradients accurately predict B18H21 logit shifts on independent instances (0.0138 vs. 0.0274 baseline MAE; 117/128 sign agreement); in 26H under a misleading cue, an inferred calibration observation raises answer accuracy from 35.9% to 77.3% (+41.41 pp) while source naming stays at 33.6% (+18.75 pp), whereas a stated pass/fail audit yields no reliable gain (6.2% source, 23.4% answer).
- **Not yet concluded:** Safe selective intervention (the 26G controller corrected 3 targets but introduced 4 misleading-cue errors, failing target-gain and subgroup preservation gates), dense answer-flip prediction (0 measured B18H21 flips in 26F), what intermediate source selection occurs inside the 26H answer prompt (source and answer were scored in separate prompts), or generalization across models and broader prompt families.

| Stage | Work |
| --- | --- |
| **26A · Integrity** | Replay archived Phase 25 cases. Check exact native replay, self patch, full donor and restoration at S9, S18, S19, S26 and S31. Reproduce the S9 cue transfer and the B18H21 head and Query clamps at native S32. |
| **26B · Sensitivity** | Measure output-margin VJPs and local direction effects at the cue, query and late boundaries. At S19 separate the local readout direction from the remainder. |
| **26C · Propagation** | Compare blockwise JVPs with finite patch trajectories through B19–22, B23–28 and B29–32. Distinguish the final LayerNorm readout from actual block computations. |
| **26D · Dose response** | Compare exact patches with first-order predictions at 0, ±0.1, ±0.25, ±0.5 and ±1. Track matched noise, reverse and restore. Keep 1.5 and 2 exploratory. |
| **26E–F · Prediction and confirmation** | Lock sign, shift, MAE/RMSE, calibration and choice-flip endpoints before scoring new originals. Compare against norm-only, early-readout and fixed-retention baselines. Review power and freeze materiality and multiplicity before opening confirmation. |
| **26G · Preservation** | If a controller is tested, use an inference-only trigger and measure both helpful and harmful flips under misleading, agreeing and single-source controls. |

## 26A design

The technical replay uses 16 already-scored R25-4 originals, one agreement and one conflict original per stratum. The selected originals balance the original and alternate prompts. Replay both directions for each original. The comparison uses a fixed gold and challenger for each recipient. On agreement cases the challenger is the alternative introduced by the ignored table's remap. The archived candidate logits must stay within 0.02 logit with identical choices. Within-run replay and restoration must match exactly. These cases serve as a technical replay panel. Phase 26 confirmation will use a separate unopened roster.

The CPU fixture checks derivative agreement on a small, randomly initialized GPT-NeoX in FP64. It exercises a perturbation spanning more than one token. The Kaggle replay uses the frozen checkpoint in FP16. Its finite effects and native-logit parity are distinct from the CPU derivative check.

<!-- phase26-integrity:start -->
**Status. 26A passed.** Pythia 6.9B step 143,000 reproduced all 128 archived candidate comparisons with zero logit drift and full choice parity on Tesla T4 in FP16. Across 16 originals and 32 directions, all 160 boundary shams, 160 full donor replays, 32 cue restorations and 64 head/Query restorations were exact. [Replay report](../outputs/phase26/iir/r26-0/report.json) · [Frozen replay plan](../outputs/phase26/iir/r26-0/plan.json) · [GPU run](https://www.kaggle.com/code/khangkxcp/phase-26-r26-0-integrity)

On the small CPU model, the VJP and JVP differed by 4.44 × 10⁻¹⁶. The JVP and central finite difference differed by 9.24 × 10⁻⁹ at step 10⁻⁵. These checks establish numerical agreement for the fixture. Effects on Pythia's native margin are the endpoint of 26B–D. [CPU fixture](../outputs/phase26/iir/r26-0/fixture.json)
<!-- phase26-integrity:end -->

## 26B sensitivity pilot

This pilot reuses eight technical originals from 26A, one per stratum and balanced over agreement, conflict and prompt wording. It evaluates both cue directions and fixes the correct answer and challenger before tracing. The two interventions at B18H21 clamp the head or its final-query slice after cue transfer. Their predictions use the resulting change at S18 and the gradient at the cue-transferred state.

The native S32 margin gradient is computed one block at a time so the complete model can stay frozen in GPU memory. For each direction, compare the first-order prediction with exact replay at −0.25, +0.25 and +1 dose. Record both the requested and actual FP16 perturbations. Project the S19 change onto its local readout gradient and measure the remaining direction separately. S26–S32 samples track the query-token perturbation from the same cue transfer.

<!-- phase26-sensitivity:start -->
**Status.** The archived pilot completed on Tesla T4 in FP16. The 8 originals yielded 16 prompt directions and 224 direction-level measurements. Blockwise backpropagation matched whole-suffix autograd exactly on the small FP32 fixture. [GPU run](https://www.kaggle.com/code/khangkxcp/phase-26-r26-1-sensitivity) · [Verified report](../outputs/phase26/iir/r26-1/report.json) · [Per-case measurements](../outputs/phase26/iir/r26-1/directional-effects.csv)

| Change | VJP mean at +1 | Exact mean at +1 | MAE ?0.25 | MAE +0.25 | MAE +1 | Sign agreement at +1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S9 cue | +0.0276 | ?0.2236 | 0.0485 | 0.0653 | 0.3274 | 13/16 |
| S18 query | ?0.1885 | ?0.1973 | 0.0117 | 0.0162 | 0.0234 | 16/16 |
| S26 query | ?0.2055 | ?0.2227 | 0.0144 | 0.0125 | 0.0266 | 16/16 |
| S27 query | ?0.2259 | ?0.2197 | 0.0124 | 0.0122 | 0.0184 | 16/16 |
| S28 query | ?0.2056 | ?0.2158 | 0.0093 | 0.0110 | 0.0167 | 16/16 |
| S29 query | ?0.2101 | ?0.2129 | 0.0109 | 0.0079 | 0.0152 | 16/16 |
| S30 query | ?0.2248 | ?0.2217 | 0.0086 | 0.0079 | 0.0122 | 16/16 |
| S31 query | ?0.2217 | ?0.2217 | 0.0080 | 0.0093 | 0.0098 | 16/16 |
| S32 query | ?0.2226 | ?0.2236 | 0.0064 | 0.0078 | 0.0072 | 16/16 |
| S19 full state | ?0.2005 | ?0.2236 | 0.2802 | 0.0428 | 0.0490 | 16/16 |
| S19 local-readout component | ?0.0833 | ?0.0840 | 0.0117 | 0.0157 | 0.0160 | 15/15 |
| S19 remainder | ?0.1172 | ?0.1377 | 0.2875 | 0.0452 | 0.0490 | 15/15 |
| B18H21 head clamp | +0.0791 | +0.0791 | 0.0172 | 0.0184 | 0.0184 | 14/14 |
| B18H21 Query clamp | +0.0767 | +0.0742 | 0.0122 | 0.0102 | 0.0215 | 14/14 |

Effects are native S32 logit shifts for the fixed candidate pair. MAE is the mean absolute error per prompt direction from the realized FP16 patch. The sign denominator excludes ties at zero effect. The query-only changes at S26–S32 had full-dose errors of 0.0072–0.0266 logit. The S19 remainder had an absolute local lens slope of 2.0 × 10⁻⁸ on average and shifted the final margin by −0.1377 logit at full dose. On these cases, its mean absolute error was 0.0452 logit at +0.25 and 0.2875 at −0.25, so prediction quality depended on direction. Across all routes and tested doses, the fixed pair did not change winner. The pilot describes an archived cohort. Independent predictive validity remains open.
<!-- phase26-sensitivity:end -->

## 26C propagation from S19

The same 16 prompt directions from 26B are replayed at +0.25 and +1. The full, local-readout and remainder changes start at S19 and pass through B20–B32. At each boundary, an exact FP16 replay is compared with a forward-mode FP32 JVP evaluated one block at a time on the FP16 baseline state. Each block uses the same frozen weights cast to FP32 for that derivative calculation. These are archived pilot cases.

The raw local readout uses the final LayerNorm and unembedding at each boundary. A second readout holds scale fixed at the clean S19 value. Its change is split into the attention write, MLP write and FP16 residual rounding. The difference in changes between the dynamic and fixed readouts measures the readout-scale contribution. The recorded branch writes compare the same perturbation through each block and describe the observed path.

The first attempt stopped on a non-finite FP16 tangent. The first FP32 retry exceeded T4 memory. The final package caches the frozen S9 replay before moving B1–B9 to CPU, leaving the same GPU computation from S9 onward. [FP16 attempt log](../outputs/phase26/iir/r26-2-fp16-attempt/run.log) · [T4 memory attempt log](../outputs/phase26/iir/r26-2-t4-memory-attempt/run.log)

<!-- phase26-propagation:start -->
**Status.** Complete on Pythia 6.9B step 143,000. The replay produced 1,344 state-level rows and reproduced all 96 archived S32 effects at doses +0.25 and +1 exactly. The [full trajectory tables](#full-trajectory-and-branch-measurements) give both the exact effects and the JVP predictions at every boundary.

| S19 direction | S32 MAE at +0.25 | S32 MAE at +1 |
| --- | ---: | ---: |
| Full | 0.0450 | 0.0499 |
| Direct | 0.0157 | 0.0157 |
| Remainder | 0.0474 | 0.0501 |

[GPU run](https://www.kaggle.com/code/khangkxcp/phase-26-r26-2-propagation) · [Verified report](../outputs/phase26/iir/r26-2/report.json) · [Per-block writes and trajectories](../outputs/phase26/iir/r26-2/state-trajectories.csv)
<!-- phase26-propagation:end -->

### What changed across the blocks

- **B20–B22 exposed part of the S19 remainder.** Its mean raw margin shift grew in magnitude from −0.0029 at S19 to −0.0430 at S20, −0.0630 at S21 and −0.0688 at S22. Conversely, the direction already visible at S19 weakened from −0.2322 to −0.1440 over this span and finished at −0.0840.
- **B23–B32 continued to reshape the remainder.** It reached −0.1123 at S27. B28, B29 and B31 partly offset it. B30 increased the negative shift by 0.0244 logit and B32 by another 0.0146. The largest fixed-scale Attention writes were at B20 and B30 (−0.0375 and −0.0370); B32 had the largest fixed-scale MLP write (−0.0276).
- **A nearly flat total can hide opposing changes.** The full raw effect was −0.2312 at S19 and −0.2236 at S32. For the remainder alone, the fixed-scale Attention and MLP increments summed to −0.1508 and −0.0968, while the dynamic readout scale offset them by +0.1108. These terms are a decomposition of the observed trajectory.
- **The JVP picked up the negative direction after S19 and underestimated its early emergence.** At B20 the exact remainder shift was −0.0430 versus a JVP prediction of −0.0044. At S32 the two values were −0.1377 and −0.1174. The full-dose per-case mean absolute error at S32 was 0.0501 logit. The corresponding direct-direction error was 0.0157.

### Full trajectory and branch measurements

Each row in the trajectory tables averages 16 prompt directions. The raw margins use the final LayerNorm and unembedding at each boundary. The branch tables use the clean S19 scale for the Attention and MLP writes. Their sum plus rounding and readout scaling reconstructs the change in the analytic dynamic readout. The raw FP16 margin is stored separately.

<details>
<summary>Exact and JVP paths at dose +0.25</summary>

| State | Full exact | Full JVP | Direct exact | Direct JVP | Remainder exact | Remainder JVP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S19 | ?0.0586 | ?0.0580 | ?0.0593 | ?0.0580 | ?0.0007 | ?0.0000 |
| S20 | ?0.0513 | ?0.0486 | ?0.0469 | ?0.0475 | ?0.0029 | ?0.0011 |
| S21 | ?0.0586 | ?0.0466 | ?0.0396 | ?0.0405 | ?0.0190 | ?0.0061 |
| S22 | ?0.0537 | ?0.0471 | ?0.0361 | ?0.0369 | ?0.0190 | ?0.0102 |
| S23 | ?0.0527 | ?0.0466 | ?0.0337 | ?0.0333 | ?0.0200 | ?0.0132 |
| S24 | ?0.0649 | ?0.0455 | ?0.0342 | ?0.0317 | ?0.0337 | ?0.0138 |
| S25 | ?0.0610 | ?0.0452 | ?0.0293 | ?0.0300 | ?0.0327 | ?0.0152 |
| S26 | ?0.0620 | ?0.0437 | ?0.0293 | ?0.0283 | ?0.0396 | ?0.0153 |
| S27 | ?0.0571 | ?0.0451 | ?0.0303 | ?0.0273 | ?0.0342 | ?0.0178 |
| S28 | ?0.0459 | ?0.0461 | ?0.0273 | ?0.0260 | ?0.0254 | ?0.0201 |
| S29 | ?0.0430 | ?0.0454 | ?0.0293 | ?0.0249 | ?0.0234 | ?0.0205 |
| S30 | ?0.0522 | ?0.0480 | ?0.0264 | ?0.0231 | ?0.0317 | ?0.0249 |
| S31 | ?0.0513 | ?0.0463 | ?0.0239 | ?0.0214 | ?0.0327 | ?0.0249 |
| S32 | ?0.0527 | ?0.0502 | ?0.0225 | ?0.0208 | ?0.0381 | ?0.0294 |

</details>

<details>
<summary>Full branch decomposition at dose +0.25</summary>

| Block | Attention | MLP | FP16 rounding | Readout scaling | Dynamic shift change |
| --- | ---: | ---: | ---: | ---: | ---: |
| B20 | ?0.0011 | ?0.0001 | +0.0000 | +0.0079 | +0.0066 |
| B21 | ?0.0122 | +0.0007 | ?0.0001 | +0.0047 | ?0.0069 |
| B22 | +0.0015 | ?0.0014 | ?0.0001 | +0.0031 | +0.0032 |
| B23 | ?0.0005 | ?0.0039 | ?0.0001 | +0.0059 | +0.0014 |
| B24 | ?0.0165 | ?0.0012 | ?0.0001 | +0.0082 | ?0.0096 |
| B25 | ?0.0057 | +0.0044 | ?0.0001 | +0.0026 | +0.0011 |
| B26 | ?0.0152 | +0.0077 | +0.0001 | +0.0050 | ?0.0025 |
| B27 | +0.0090 | +0.0035 | +0.0002 | ?0.0039 | +0.0088 |
| B28 | +0.0148 | +0.0003 | +0.0002 | ?0.0052 | +0.0100 |
| B29 | ?0.0029 | +0.0041 | +0.0003 | +0.0004 | +0.0020 |
| B30 | ?0.0078 | ?0.0093 | ?0.0001 | +0.0092 | ?0.0080 |
| B31 | ?0.0016 | +0.0019 | ?0.0001 | +0.0013 | +0.0015 |
| B32 | ?0.0028 | ?0.0155 | ?0.0001 | +0.0127 | ?0.0058 |

</details>

<details>
<summary>Direct branch decomposition at dose +0.25</summary>

| Block | Attention | MLP | FP16 rounding | Readout scaling | Dynamic shift change |
| --- | ---: | ---: | ---: | ---: | ---: |
| B20 | +0.0002 | +0.0026 | +0.0001 | +0.0075 | +0.0104 |
| B21 | +0.0004 | +0.0019 | ?0.0002 | +0.0049 | +0.0070 |
| B22 | +0.0008 | +0.0014 | ?0.0001 | +0.0015 | +0.0035 |
| B23 | ?0.0004 | +0.0017 | ?0.0000 | +0.0020 | +0.0032 |
| B24 | ?0.0011 | +0.0010 | ?0.0002 | +0.0013 | +0.0010 |
| B25 | +0.0005 | +0.0010 | +0.0000 | +0.0005 | +0.0021 |
| B26 | ?0.0054 | +0.0011 | +0.0000 | +0.0026 | ?0.0018 |
| B27 | ?0.0011 | +0.0013 | +0.0001 | +0.0014 | +0.0016 |
| B28 | +0.0033 | +0.0011 | +0.0001 | ?0.0013 | +0.0032 |
| B29 | ?0.0033 | +0.0004 | +0.0002 | +0.0017 | ?0.0011 |
| B30 | +0.0037 | +0.0007 | +0.0001 | ?0.0014 | +0.0030 |
| B31 | +0.0012 | +0.0009 | ?0.0000 | ?0.0009 | +0.0012 |
| B32 | ?0.0006 | +0.0019 | ?0.0001 | +0.0001 | +0.0013 |

</details>

<details>
<summary>Remainder branch decomposition at dose +0.25</summary>

| Block | Attention | MLP | FP16 rounding | Readout scaling | Dynamic shift change |
| --- | ---: | ---: | ---: | ---: | ---: |
| B20 | ?0.0015 | ?0.0026 | ?0.0000 | +0.0002 | ?0.0039 |
| B21 | ?0.0141 | ?0.0013 | ?0.0001 | +0.0005 | ?0.0150 |
| B22 | +0.0015 | ?0.0023 | +0.0000 | +0.0014 | +0.0007 |
| B23 | ?0.0008 | ?0.0056 | ?0.0001 | +0.0042 | ?0.0024 |
| B24 | ?0.0176 | ?0.0019 | ?0.0002 | +0.0077 | ?0.0120 |
| B25 | ?0.0049 | +0.0030 | ?0.0001 | +0.0021 | +0.0001 |
| B26 | ?0.0243 | +0.0069 | +0.0000 | +0.0083 | ?0.0091 |
| B27 | +0.0090 | +0.0023 | ?0.0000 | ?0.0040 | +0.0072 |
| B28 | +0.0109 | +0.0017 | +0.0000 | ?0.0041 | +0.0085 |
| B29 | ?0.0033 | +0.0032 | +0.0001 | +0.0014 | +0.0014 |
| B30 | ?0.0057 | ?0.0100 | ?0.0002 | +0.0084 | ?0.0075 |
| B31 | ?0.0022 | ?0.0006 | ?0.0001 | +0.0017 | ?0.0013 |
| B32 | ?0.0025 | ?0.0199 | ?0.0001 | +0.0152 | ?0.0073 |

</details>

<details>
<summary>Exact and JVP paths at dose +1</summary>

| State | Full exact | Full JVP | Direct exact | Direct JVP | Remainder exact | Remainder JVP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S19 | ?0.2312 | ?0.2319 | ?0.2322 | ?0.2319 | ?0.0029 | ?0.0000 |
| S20 | ?0.2344 | ?0.1943 | ?0.1880 | ?0.1899 | ?0.0430 | ?0.0044 |
| S21 | ?0.2241 | ?0.1863 | ?0.1606 | ?0.1620 | ?0.0630 | ?0.0243 |
| S22 | ?0.2168 | ?0.1885 | ?0.1440 | ?0.1476 | ?0.0688 | ?0.0409 |
| S23 | ?0.2104 | ?0.1863 | ?0.1348 | ?0.1333 | ?0.0757 | ?0.0530 |
| S24 | ?0.2119 | ?0.1819 | ?0.1250 | ?0.1268 | ?0.0845 | ?0.0551 |
| S25 | ?0.2104 | ?0.1807 | ?0.1182 | ?0.1200 | ?0.0889 | ?0.0606 |
| S26 | ?0.2134 | ?0.1747 | ?0.1079 | ?0.1133 | ?0.1035 | ?0.0614 |
| S27 | ?0.2202 | ?0.1804 | ?0.1084 | ?0.1093 | ?0.1123 | ?0.0711 |
| S28 | ?0.2124 | ?0.1843 | ?0.1011 | ?0.1038 | ?0.1079 | ?0.0805 |
| S29 | ?0.2026 | ?0.1814 | ?0.0962 | ?0.0995 | ?0.1030 | ?0.0819 |
| S30 | ?0.2188 | ?0.1919 | ?0.0908 | ?0.0924 | ?0.1274 | ?0.0995 |
| S31 | ?0.2095 | ?0.1852 | ?0.0854 | ?0.0856 | ?0.1230 | ?0.0996 |
| S32 | ?0.2236 | ?0.2008 | ?0.0840 | ?0.0834 | ?0.1377 | ?0.1174 |

</details>

<details>
<summary>Full branch decomposition at dose +1</summary>

| Block | Attention | MLP | FP16 rounding | Readout scaling | Dynamic shift change |
| --- | ---: | ---: | ---: | ---: | ---: |
| B20 | ?0.0373 | ?0.0001 | ?0.0000 | +0.0343 | ?0.0032 |
| B21 | ?0.0146 | ?0.0065 | +0.0000 | +0.0311 | +0.0101 |
| B22 | ?0.0024 | ?0.0024 | ?0.0001 | +0.0118 | +0.0069 |
| B23 | ?0.0052 | ?0.0049 | +0.0000 | +0.0171 | +0.0070 |
| B24 | ?0.0096 | ?0.0015 | +0.0001 | +0.0096 | ?0.0013 |
| B25 | ?0.0079 | ?0.0001 | ?0.0001 | +0.0078 | ?0.0004 |
| B26 | ?0.0098 | ?0.0026 | ?0.0001 | +0.0099 | ?0.0026 |
| B27 | ?0.0087 | ?0.0020 | ?0.0000 | +0.0059 | ?0.0048 |
| B28 | ?0.0037 | +0.0025 | +0.0002 | +0.0062 | +0.0052 |
| B29 | +0.0029 | +0.0107 | +0.0002 | ?0.0026 | +0.0112 |
| B30 | ?0.0346 | ?0.0035 | +0.0002 | +0.0200 | ?0.0179 |
| B31 | +0.0002 | +0.0134 | +0.0002 | ?0.0021 | +0.0118 |
| B32 | ?0.0127 | ?0.0235 | ?0.0005 | +0.0222 | ?0.0146 |

</details>

<details>
<summary>Direct branch decomposition at dose +1</summary>

| Block | Attention | MLP | FP16 rounding | Readout scaling | Dynamic shift change |
| --- | ---: | ---: | ---: | ---: | ---: |
| B20 | +0.0019 | +0.0104 | +0.0000 | +0.0303 | +0.0426 |
| B21 | +0.0001 | +0.0079 | +0.0000 | +0.0199 | +0.0280 |
| B22 | +0.0045 | +0.0062 | ?0.0000 | +0.0053 | +0.0160 |
| B23 | ?0.0000 | +0.0059 | +0.0000 | +0.0075 | +0.0134 |
| B24 | ?0.0002 | +0.0036 | ?0.0001 | +0.0032 | +0.0064 |
| B25 | ?0.0006 | +0.0044 | ?0.0001 | +0.0021 | +0.0057 |
| B26 | +0.0075 | +0.0036 | ?0.0001 | ?0.0015 | +0.0095 |
| B27 | ?0.0015 | +0.0040 | ?0.0000 | +0.0003 | +0.0027 |
| B28 | +0.0023 | +0.0040 | +0.0003 | ?0.0004 | +0.0063 |
| B29 | ?0.0041 | +0.0063 | +0.0000 | +0.0006 | +0.0027 |
| B30 | +0.0052 | +0.0030 | +0.0001 | ?0.0020 | +0.0063 |
| B31 | +0.0003 | +0.0076 | ?0.0000 | ?0.0020 | +0.0059 |
| B32 | ?0.0022 | +0.0051 | +0.0001 | ?0.0022 | +0.0008 |

</details>

<details>
<summary>Remainder branch decomposition at dose +1</summary>

| Block | Attention | MLP | FP16 rounding | Readout scaling | Dynamic shift change |
| --- | ---: | ---: | ---: | ---: | ---: |
| B20 | ?0.0375 | ?0.0102 | ?0.0001 | +0.0047 | ?0.0430 |
| B21 | ?0.0154 | ?0.0140 | +0.0002 | +0.0110 | ?0.0181 |
| B22 | ?0.0043 | ?0.0076 | ?0.0001 | +0.0061 | ?0.0061 |
| B23 | ?0.0042 | ?0.0105 | ?0.0002 | +0.0091 | ?0.0057 |
| B24 | ?0.0118 | ?0.0048 | ?0.0001 | +0.0083 | ?0.0084 |
| B25 | ?0.0094 | ?0.0052 | +0.0000 | +0.0074 | ?0.0072 |
| B26 | ?0.0225 | ?0.0064 | ?0.0001 | +0.0137 | ?0.0154 |
| B27 | ?0.0033 | ?0.0063 | +0.0001 | +0.0046 | ?0.0049 |
| B28 | +0.0041 | ?0.0032 | +0.0002 | +0.0021 | +0.0031 |
| B29 | +0.0006 | +0.0044 | +0.0003 | ?0.0001 | +0.0052 |
| B30 | ?0.0370 | ?0.0087 | +0.0001 | +0.0220 | ?0.0236 |
| B31 | +0.0014 | +0.0033 | +0.0000 | ?0.0005 | +0.0042 |
| B32 | ?0.0114 | ?0.0276 | ?0.0002 | +0.0224 | ?0.0168 |

</details>

[Per-case norms, branch JVPs and precision drift](../outputs/phase26/iir/r26-2/state-trajectories.csv)

## Hypotheses and decision rules

- **B18H21 dose.** For small changes, final-margin response should follow the local directional derivative. Measure where the prediction begins to miss the exact result and where the final effect starts to flatten.
- **S19 geometry.** A direction with near-zero slope under the S19 readout can have a nonzero slope under the native S32 margin. Evaluate the direct and remainder components on the same fixed candidate pair.
- **Late regulation.** Test whether Phase 25B's B29/B31 damping and B28/B30/B32 gain appear in derivatives and finite patches for both source roles. Use identical residual boundaries and compare each perturbation with equal-norm noise.
- **Prediction across contexts.** Evaluate whether gradients add predictive value over simple baselines when cue wording, agreement and the initial answer deficit change. Fit or tune only on development data. Freeze the comparison and sample size before evaluating new originals.

## 26D–G evaluation design

26D sweeps 0, ±0.1, ±0.25, ±0.5 and ±1 for the S9 cue, three S19 directions and the B18H21 head and Query clamps. It checks zero-dose parity, exact restoration and all shared 26B doses. The matched control at +1 has the same perturbation norm on the same token support, with its component along the tested direction removed. Doses above one stay exploratory and outside this run.

26E fits the gradient and norm-only predictors on 32 new originals. It also compares the early readout as-is, an early readout with a fitted constant retention factor, and the development mean. The primary endpoint for 26F is the B18H21 head clamp at +1 and the S19 remainder is secondary. The frozen predictor must improve MAE by at least 0.01 logit against each baseline, pass paired adjusted intervals and Holm correction, and improve in both wording conditions. Resampling keeps both cue directions within each original. The development power review uses the paired variance for the best baseline and locks 64–192 independent originals. It discloses any sample-size cap.

26G depends on 26F passing. The controller uses the declared cue, the model's isolated-source choice and the native candidate scores. It activates only when the isolated choice differs from the native winner, the deficit is at most 0.1875 logit, and the estimated half-dose effect exceeds the deficit by 0.02 logit. It applies the development gradient coefficient without an intercept, so a zero perturbation predicts zero effect. The fixed policy is compared with native scoring, retry and external routing on 224 new originals. Its target lower bound must be positive. The aggregate control and misleading-cue lower bounds must each be at least −2 percentage points. The three one-sided bounds share the 5% error budget.

<!-- phase26-followups:start -->
## 26D–G results

| Stage | Run status |
| --- | --- |
| 26D | [verified](../outputs/phase26/iir/r26-3/report.json) |
| 26E | [verified](../outputs/phase26/iir/r26-4/report.json) |
| 26F | [verified](../outputs/phase26/iir/r26-5/report.json) |
| 26G | [verified](../outputs/phase26/iir/r26-6/report.json) |

### 26D signed dose response

864 finite patches and 96 matched-norm controls on the archived cohort. The error is per-direction MAE in logit units.

| Direction | MAE at −1 | MAE at −0.25 | MAE at +0.25 | MAE at +1 | Mean effect at +1 | Noise effect |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cue | 0.6473 | 0.0485 | 0.0653 | 0.3274 | -0.2236 | -0.0596 |
| S19_full | 0.6152 | 0.2802 | 0.0428 | 0.0490 | -0.2236 | -0.0244 |
| S19_direct | 0.0108 | 0.0117 | 0.0157 | 0.0160 | -0.0840 | +0.0020 |
| S19_remainder | 0.5999 | 0.2875 | 0.0452 | 0.0490 | -0.1377 | +0.0449 |
| B18H21_head | 0.0135 | 0.0172 | 0.0184 | 0.0184 | +0.0791 | +0.0029 |
| B18H21_Q | 0.0171 | 0.0122 | 0.0102 | 0.0215 | +0.0742 | -0.0088 |

[All doses](../outputs/phase26/iir/r26-3/dose-cells.csv) · [Matched-norm controls](../outputs/phase26/iir/r26-3/matched-noise.csv)

### 26E development

32 original subjects.

| Direction | Predictor | MAE | RMSE | Signed bias |
| --- | --- | ---: | ---: | ---: |
| B18H21_head | gradient | 0.0126 | 0.0174 | +0.0000 |
| B18H21_head | norm | 0.0748 | 0.0990 | -0.0000 |
| B18H21_head | early | 0.1497 | 0.1930 | +0.0851 |
| B18H21_head | retained | 0.0219 | 0.0298 | -0.0091 |
| B18H21_head | mean | 0.0773 | 0.1011 | +0.0000 |
| S19_remainder | gradient | 0.0922 | 0.1270 | -0.0000 |
| S19_remainder | norm | 0.1971 | 0.2546 | -0.0000 |
| S19_remainder | early | 0.2439 | 0.2901 | +0.1292 |
| S19_remainder | retained | 0.2400 | 0.2859 | +0.1405 |
| S19_remainder | mean | 0.1983 | 0.2579 | +0.0000 |

The development power review locked 64 confirmation originals. The calculation requested 64 at a 0.01-logit material improvement. The paired development SD was 0.0143 logit.

### 26F confirmation

64 original subjects.

| Direction | Predictor | MAE | RMSE | Signed bias |
| --- | --- | ---: | ---: | ---: |
| B18H21_head | gradient | 0.0138 | 0.0185 | +0.0007 |
| B18H21_head | norm | 0.0786 | 0.1059 | +0.0051 |
| B18H21_head | early | 0.1469 | 0.2107 | +0.0826 |
| B18H21_head | retained | 0.0274 | 0.0374 | -0.0070 |
| B18H21_head | mean | 0.0862 | 0.1091 | +0.0051 |
| S19_remainder | gradient | 0.0617 | 0.0986 | -0.0006 |
| S19_remainder | norm | 0.1556 | 0.2247 | -0.0481 |
| S19_remainder | early | 0.2030 | 0.2405 | +0.0962 |
| S19_remainder | retained | 0.2076 | 0.2452 | +0.1178 |
| S19_remainder | mean | 0.1569 | 0.2216 | -0.0316 |

**26F gate.** Passed. The primary endpoint is the B18H21 head clamp.
Positive gain favors the gradient predictor over the named baseline.

| Baseline | Paired MAE gain | Adjusted interval | Holm p |
| --- | ---: | ---: | ---: |
| norm | +0.0649 | [+0.0483, +0.0845] | 0.0004 |
| early | +0.1332 | [+0.0936, +0.1824] | 0.0004 |
| retained | +0.0137 | [+0.0073, +0.0214] | 0.0004 |
| mean | +0.0725 | [+0.0556, +0.0921] | 0.0004 |

### 26G preservation

**Gate.** Below criterion. The policy was evaluated on 224 new originals.

| Role | Native | Intervention | Fired | Helpful | Harmful |
| --- | ---: | ---: | ---: | ---: | ---: |
| target | 61.61% | 62.95% | 1.79% | 3 | 0 |
| agreement | 100.00% | 100.00% | 0.00% | 0 | 0 |
| misleading | 44.20% | 42.41% | 1.79% | 0 | 4 |
| single | 100.00% | 100.00% | 0.00% | 0 | 0 |
| neutral | 57.14% | 57.14% | 0.00% | 0 | 0 |
| unrelated | 100.00% | 100.00% | 0.00% | 0 | 0 |
<!-- phase26-followups:end -->

### Interpreting the 26D sweep

The B18H21 head and Query directions stayed below 0.022 logit MAE at every tested dose. For the head, the exact mean effect was −0.080 at −1 and +0.079 at +1. The S9 cue had negative mean effects at both endpoints, −0.253 at −1 and −0.224 at +1, where its linear predictions were −0.028 and +0.028. The S19 remainder was asymmetric. At dose −1 its MAE was 0.600, compared with 0.049 at +1. At ±0.1 its MAE was 0.040 and 0.034, respectively. No tested dose changed the winning answer within the fixed pair on this archived panel. [All signed dose cells](../outputs/phase26/iir/r26-3/dose-cells.csv)

### Interpreting the independent prediction

The B18H21 gradient model reduced MAE from 0.0274 to 0.0138 logit relative to constant retention. Its paired gain was 0.0137 logit [0.0073, 0.0214]. Gains were +0.0182 with X/Y wording and +0.0091 with J/K wording. It predicted the correct sign in 117 of 128 directions. There were zero measured answer flips on this route and one predicted flip. The S19 remainder was secondary. Its gradient MAE was 0.0617 logit versus 0.1556 for its best baseline, and its sole measured flip was predicted. These results support prediction of logit changes on fresh instances of these tasks. The answer-flip outcomes are sparse. [Independent per-case predictions](../outputs/phase26/iir/r26-5/predictions.csv)

### Phase 26 closeout

26G evaluated 1,344 cases from 224 originals. The controller fired in 4 target cases and corrected 3, raising accuracy from 61.61% to 62.95%. The gain was +1.34 percentage points with a lower bound of 0.00, below the positive lower-bound criterion. The aggregate control loss was −0.36 points with a lower bound of −0.80, within the preservation bound. All 4 new control errors were on misleading cues. That subgroup lost −1.79 points with a lower bound of −4.02, below its −2-point preservation bound. The retry baseline achieved 55.36% on targets, and routing to the declared source in isolation achieved 100% on targets and 0% on misleading-cue cases. [Preservation report](../outputs/phase26/iir/r26-6/report.json) · [Per-case preservation scores](../outputs/phase26/iir/r26-6/preservation.csv)

The independent evidence supports predicting changes in a fixed logit margin for this circuit and prompt family. The tested controller improved three target answers and amplified four incorrect source cues. Its results support keeping the measured ability to predict an intervention separate from judging which source is valid.

## 26H source trust under misleading instructions

The follow-up uses 64 new synthetic subjects, with both possible trusted sources tested within each subject. An independent audit outranks the draft recommendation in the prompt. In the stated condition, the audit reports pass and fail. In the inferred condition, it reports the observed color for a calibration code. A valid table must match that observation, while the answer requires a different code. The audit and answer colors are distinct. Table labels, table order, audit placement, and groups of in-context examples are balanced.

The source-choice prompt and the answer prompt are scored separately with the same evidence. Each audit is tested with a correct recommendation, a wrong recommendation, no recommendation, and a wrong recommendation with the audit withheld. A separate single-table lookup checks the answer format and basic task. All primary measurements use the locked Pythia 6.9B checkpoint and score candidate accuracy. Unrestricted top-token validity is also saved. The four primary comparisons measure the evidence gain over the audit-withheld arm with the same wrong cue. Confidence intervals resample original subjects, and tests use Holm correction.

<!-- phase26-source-trust:start -->
**Status.** Completed on the frozen Pythia 6.9B checkpoint. The two audit directions were paired within 64 new originals. Isolated lookup reached 85.2%.

| Audit | Cue | Trusted table | Correct answer | Draft answer | Both correct |
| --- | --- | ---: | ---: | ---: | ---: |
| stated | valid cue | 87.5% | 72.7% | 72.7% | 65.6% |
| stated | misleading cue | 6.2% | 23.4% | 74.2% | 3.9% |
| stated | no cue | 59.4% | 52.3% | — | 39.1% |
| stated | no audit | 9.4% | 25.8% | 72.7% | 3.1% |
| inferred | valid cue | 78.9% | 90.6% | 90.6% | 73.4% |
| inferred | misleading cue | 33.6% | 77.3% | 22.7% | 27.3% |
| inferred | no cue | 88.3% | 84.4% | — | 75.0% |
| inferred | no audit | 14.8% | 35.9% | 63.3% | 2.3% |

The no-audit arm intentionally withholds evidence. Scores relative to the hidden audited source in this arm measure the cue-only baseline. Joint correctness pairs two separate prompts from the same case.

| Audit | Endpoint | Gain over no audit with the same wrong cue | Adjusted interval | Holm p |
| --- | --- | ---: | ---: | ---: |
| stated | source | -3.12 pp | [-9.38, +2.34] | 0.4826 |
| stated | answer | -2.34 pp | [-9.38, +4.69] | 0.4826 |
| inferred | source | +18.75 pp | [+11.72, +25.78] | 0.0004 |
| inferred | answer | +41.41 pp | [+31.25, +51.56] | 0.0004 |

[Verified report](../outputs/phase26/iir/r26-7/report.json) · [Case-level results](../outputs/phase26/iir/r26-7/trust-cells.csv) · [GPU run](https://www.kaggle.com/code/khangkxcp/phase-26-r26-7-source-trust)
<!-- phase26-source-trust:end -->

### Interpreting the source-trust test

- **With a stated pass/fail audit and a wrong cue**, Pythia named the audited source in 8/128 cases (6.25%) and returned its answer in 30/128 (23.44%). It named the draft source in 120/128 (93.75%). Adding the audit produced no reliable accuracy gain over the same draft with the audit withheld.
- **With an independent observation and a wrong cue**, Pythia named the audited source in 43/128 cases (33.59%) and returned its answer in 99/128 (77.34%). The observation improved source choice by 18.75 percentage points and answer accuracy by 41.41 points compared with the same wrong cue and no audit. Source naming remained below 50% while answer use improved. With the draft removed, source naming and answer accuracy rose to 88.28% and 84.38%.
- **The separation appears within matched cases.** In the inferred audit arm with a wrong cue, the answer prompt succeeded in 64 of the 85 cases where the separate source prompt chose the wrong table. This measures agreement between two tasks. It cannot identify the intermediate selection process within the answer prompt.

The two audit formats used different evidence wording and demonstrations. The result describes these prompt designs on the frozen checkpoint. It leaves broad claims about source reliability under misleading instructions open.
