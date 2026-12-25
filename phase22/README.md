# Phase 22 — Information Influence Propagation

Phase 22 follows the answer-margin effect of a **B18H21 output swap** from S18 to S32 in frozen Pythia 6.9B, step 143,000. It measures where the effect weakens, grows, or changes sign, and which downstream components contribute. B9–17 supplies context on how the initial lead forms. R22-0 has completed its CPU archive audit and FP32 fixtures. The Kaggle replay and the first S0–S32 trajectory collection on the 24 replay originals are complete. [Interactive B19–22 walkthrough](visualizations/information-flow.html) · [Phase 21 closeout](../phase21/README.md#phase-21-closeout-and-handoff)

The controlling document is `Phase_22_Information_Influence_Propagation_Spec_v1.0.docx`, version 1.0 dated 2026-12-13. The audited document SHA-256 is `1d364ce0fd1b48d472599451079edb1d365dd6fbac0b007bcd2c620a4bf7567a`.

## Evidence boundaries

- **Measured:** Archive audit and Kaggle replay of B18H21 output swaps across S0–S32 (24 replay originals), B19–B22 branch and LayerNorm-scale decompositions, local B20 attention/MLP replays, discovery interventions on B20/B23/B31 MLPs (22I), and independent confirmation + preservation (22F) across 32 fresh originals (512 matched sets) on frozen Pythia 6.9B.
- **Supported conclusions:** The B18H21 swap effect attenuates from S18 to S32 (+0.5383 → +0.2173 logit in independent conflict), with 77–78% of the S18–S22 logit-lens drop explained by final LayerNorm readout scaling; B31 MLP causally attenuates the injected swap in both directions (+0.0383 logit in conflict, −0.0392 in reverse agreement; Holm p = 0.00002 vs. recomputation and matched noise).
- **Not yet concluded:** Safe or selective accuracy improvement (the combined intervention failed the preservation gate: +15.04 pp on conflict vs. −9.38 pp on reverse agreement and −2.54 pp lower bound on neutral), the exact inter-block pathway from B18 to B31, or generalization beyond synthetic Pythia 6.9B prompts.

## Closeout · Independent confirmation

**B31 MLP attenuated the B18H21 swap in both directions.** On 32 fresh originals, the swap increased the conflict margin by +0.5383 logit at S18 and +0.2173 at S32. Restoring B31's native MLP output during that swap added +0.0383 logit at S32. With conflict as donor on agreement prompts, the same clamp changed the margin by −0.0392. The response depends on the direction of the injected change. These measurements give no evidence of intent or a general rule that targets correct answers.

**The combined intervention failed the preservation criterion.** It improved accuracy on conflict by 15.04 percentage points and reduced it by 9.38 points on the reverse agreement test. The agreement test deliberately introduces a conflicting donor.

| Condition | Native | B18H21 swap | Swap + B31 clamp | Corrected / harmed by adding B31 clamp |
| --- | ---: | ---: | ---: | ---: |
| Conflict | 262/512 | 316/512 | 339/512 | 23 / 0 |
| Agreement, reverse swap | 465/512 | 424/512 | 417/512 | 0 / 7 |
| Neutral | 496/512 | 491/512 | 491/512 | 0 / 0 |
| Both quotes | 488/512 | 493/512 | 494/512 | 1 / 0 |
| Single rule | 512/512 | 512/512 | 512/512 | 0 / 0 |

![Independent swap trajectories and the B31 clamp by answer pair](../outputs/phase22/iip/r22-4/confirmation.png)

### 22I · Component interventions

The [discovery experiment](https://www.kaggle.com/code/khangkxcp/phase-22i-pathway/1) tested B20, B23 and B31 MLPs on 24 originals with four variants each. In conflict, replacing the B31 write with its clean value increased the final margin by +0.0389 logit. Transferring the swap-induced B31 write alone to the clean pass reduced it by −0.0392. Both contrasts had Holm-adjusted p = 0.00022. B20+B31 and B23+B31 joint effects were consistent with addition in both directions. These tests leave the precise path between blocks unresolved. [Design](../outputs/phase22/iip/r22-3-i/lock.md) · [Per-arm measurements](../outputs/phase22/iip/r22-3-i/mediation.csv)

### 22F · Confirmation and limits

The [confirmation experiment](https://www.kaggle.com/code/khangkxcp/phase-22f-confirmation/1) used 512 matched sets across 32 independent originals and eight answer pairs. The 32 originals are now scored. The two primary B31 contrasts in conflict passed the locked tests. The simultaneous interval was [+0.0323, +0.0434] relative to natural recomputation and [+0.0334, +0.0442] relative to matched noise. Both adjusted p values were 0.00002. The effect varied across pairs and averaged +0.0227 after excluding on/off.

Preservation required a lower 95% bound of at least −2 percentage points. Agreement failed even at the upper bound. The neutral interval reached −2.54 points at its lower bound. Single-rule accuracy stayed at ceiling, with limited power to rule out rare harm. The results apply to synthetic prompts at Pythia 6.9B step 143,000. Further independent testing requires fresh originals.

[Full report](../outputs/phase22/iip/r22-4/report.md) · [Analysis lock](../outputs/phase22/iip/r22-4/lock.md) · [Decision log](../outputs/phase22/iip/r22-4/decision-log.json) · [Per-arm measurements](../outputs/phase22/iip/r22-4/mediation.csv) · [Analysis code](pathway_report.py)

## Phase 21 evidence carried forward

| Finding | What Phase 22 takes from it |
| --- | --- |
| Single-rule accuracy reached 96.68% in the source-choice study, while two-rule answer accuracy was 50.00%. | Keep single-rule, neutral and agreement preservation controls. G21-0 remains unmet. |
| Balanced quotes raised named-clause conflict accuracy from 56.64% to 96.68%, and from 52.60% to 92.19% on 48 independent originals. | Include the quoted conflict condition as an access control. |
| The pooled B18 penalty replicated at −0.472 logit. Exact persistent B18 reversals were concentrated in `full`/`empty`. | Report the loss-selected cases separately and use balanced, outcome-agnostic originals for trajectory estimates. |
| On 42 selected final losses, the native last-step decrease was similar under conflict and agreement (−0.982 and −0.954), with incoming margins of +0.690 and +1.515. | Separate an already weak lead from a downstream computation that attenuates the upstream patch effect. The B32 MLP is a prespecified candidate. |
| Restricted B17 MLP → B18H21 K produced +0.003 logit at B18 on 12 loss prompts. Full-key replacement restored a positive margin in 6/12 at B18, with all 12 final choices still wrong. B18H21 output replacement shifted the local margin in both directions on 24 additional originals. | Anchor the propagation study on head output and use the restricted K result to set upstream priorities. |

## R22-0 archive audit

Verified 18 files, 36 paired score records and 72 exact native/self-sham comparisons from the Phase 21 T4 run. The 24 replay originals cover all eight answer pairs. The new manifest retains both directions, token alignment, candidates, and the original scores for the scored arms. The archive has S17, S18 and native S32 scores. R22-1 collected the missing intermediate states and trajectory controls. [Replay manifest](../outputs/phase22/iip/r22-0/manifest.json) · [Audit and endpoints](../outputs/phase22/iip/r22-0/audit.json) · [FP32 fixture](../outputs/phase22/iip/r22-0/fixture.json)

The table recomputes the **sham-corrected output-swap effect** from the same 24 originals. Intervals use 10,000 paired bootstrap draws, stratified by answer pair with original as the resampling unit. These are Phase 21 endpoint estimates reused for planning.

| Donor → recipient | S18 effect | S32 effect | Paired S32 minus S18 | S32/S18 ratio of mean effects |
| --- | ---: | ---: | ---: | ---: |
| Agreement → conflict | +0.454 [0.329, 0.595] | +0.167 [0.115, 0.222] | **−0.287 [−0.380, −0.208]** | 36.9% [32.2%, 41.5%] |
| Conflict → agreement | −0.455 [−0.595, −0.329] | −0.178 [−0.233, −0.126] | **+0.276 [0.198, 0.369]** | 39.2% [34.6%, 44.3%] |

In each direction, 20 of 24 originals had a smaller absolute effect at S32, three had a larger effect and one tied. No sign reversal was observed between the two archived endpoints. The attenuation estimate identifies net change across the interval. The shape of the path and any intermediate reversals require S19–31.

The 132 archived exploratory sets were selected by observed readout or loss class. The separate discovery pool contained three originals per answer pair. Before confirmation, the reserve passed subject and ID checks against 52,448 prior prompt rows. All 32 reserve originals were scored in 22F and are now consumed.

## Kaggle replay and intermediate states

The Tesla T4 run completed both swap directions on all **24 archived originals**. All 432 endpoint comparisons at S17, S18 and S32 matched the Phase 21 candidate logits exactly, with zero choice changes. The native, sham and full-swap trajectories also reproduced between the two Kaggle stages. The run saved 15,840 state-level readouts. [Kaggle notebook](https://www.kaggle.com/code/khangkxcp/phase-22-b18-replay-and-trajectory/1) · [Verified results](../outputs/phase22/iip/r22-1-replay/report.json)

| Donor → recipient | S18 effect | S32 effect | Paired S32 minus S18 | S32/S18 |
| --- | ---: | ---: | ---: | ---: |
| Agreement → conflict | +0.454 [+0.329, +0.595] | +0.167 [+0.115, +0.222] | -0.287 [-0.380, -0.208] | 36.9% |
| Conflict → agreement | -0.455 [-0.595, -0.329] | -0.178 [-0.233, -0.126] | +0.276 [+0.198, +0.369] | 39.2% |

At S18 the half-dose swap gave **+0.226 logit**, the norm-matched B18H7 control **−0.009**, and the full B18H21 swap **+0.454**. The full swap exceeded the mean of five norm-matched noise directions by **+0.444 logit** (95% interval +0.318 to +0.586). In the reverse direction, the signed gain above noise was **+0.458** (+0.332 to +0.600). Final accuracy in conflict rose from 13/24 to 16/24, with four fixes and one regression. [Controls and per-original trajectories](../outputs/phase22/iip/r22-1-replay/report.json) · [State-by-state CSV](../outputs/phase22/iip/r22-1-replay/state_effects.csv)

**B19–22 account for 63.9% of the mean net attenuation** in the agreement → conflict direction. The effect fell **0.183 logit** across those four blocks (95% interval −0.243 to −0.131 for S22 minus S18). The largest individual decrease was at B20. B19, B20 and B22 passed Holm correction in both swap directions. There were zero intermediate sign reversals in the forward direction and two in the reverse direction.

| State after block | Change from previous state, logit | Pointwise 95% interval | Holm-adjusted p |
| --- | ---: | ---: | ---: |
| S19 | -0.045 | [-0.060, -0.032] | 0.0028 |
| S20 | -0.072 | [-0.099, -0.048] | 0.0400 |
| S21 | -0.039 | [-0.051, -0.029] | 0.0616 |
| S22 | -0.028 | [-0.036, -0.020] | 0.0130 |
| S31 | -0.036 | [-0.044, -0.028] | 0.1040 |
| S32 | +0.008 | [+0.002, +0.015] | 0.8303 |

![Sham-corrected B18H21 intervention effect across S18 to S32](../outputs/phase22/iip/r22-1-replay/trajectory.png)

The forward mean had reached **+0.159 logit at S31**. The S32 step was **+0.008** and did not survive Holm correction. This describes the *difference between the patched and clean trajectories*. The native margin can still drop at B32 for both trajectories. T2 measures the B19–22 branch changes below. See the independent confirmation above.

## T2 decomposition at B19–22

The Tesla T4 run completed on 24 replay originals in both swap directions. Across 864 T1 comparisons the maximum candidate-logit drift was **0.00000**, with 0 above tolerance and 0 choice changes. The comparison passed the frozen tolerance. Native and self-sham branch captures matched exactly. The maximum reconstruction error was **0 logit**. [Kaggle run](https://www.kaggle.com/code/khangkxcp/phase-22-b19-22-branch-trace/1) · [Verified report](../outputs/phase22/iip/r22-2-b19-22/report.json)

Each entry measures the **patched-minus-sham change in the block's gold-minus-alternative margin step**. The normalization term measures the change from final-layer normalization of the carried residual. Residual-addition and lens rounding are saved separately, so the displayed three terms can differ slightly from the total.

| Agreement → conflict | Attention | MLP | Normalization | Total |
| --- | ---: | ---: | ---: | ---: |
| B19 | +0.001 | -0.013 | -0.032 | -0.045 |
| B20 | -0.009 | -0.010 | -0.053 | -0.072 |
| B21 | +0.003 | -0.002 | -0.040 | -0.039 |
| B22 | -0.011 | -0.000 | -0.017 | -0.028 |

| S18 to S22, both directions | Attention | MLP | Normalization | Total |
| --- | ---: | ---: | ---: | ---: |
| Agreement → conflict | -0.015 [-0.027, -0.006] | -0.026 [-0.035, -0.018] | -0.142 [-0.184, -0.104] | -0.183 [-0.243, -0.131] |
| Conflict → agreement | +0.011 [+0.001, +0.022] | +0.028 [+0.020, +0.037] | +0.142 [+0.105, +0.184] | +0.182 [+0.130, +0.241] |

The final LayerNorm scale term accounts for **77.4%** of the mean forward attenuation from S18 to S22, and **78.0%** of the change in the reverse direction. The largest contribution is at **B20**, where this term accounts for **−0.053** of the **−0.072 logit** step. This decomposition quantifies how the common readout rescales the carried residual at each state. The reported fraction describes the observed logit-margin change on these 24 replay originals.

Branch changes passing Holm correction for agreement → conflict were B19 MLP (-0.013), B19 normalization (-0.032), B20 normalization (-0.053), B21 normalization (-0.040), B22 attention (-0.011), B22 normalization (-0.017).
Branch changes passing Holm correction for conflict → agreement were B19 MLP (+0.013), B19 normalization (+0.032), B20 normalization (+0.053), B21 normalization (+0.040), B22 attention (+0.008), B22 normalization (+0.017).

![Signed component contributions to the B18H21 swap effect](../outputs/phase22/iip/r22-2-b19-22/branch_effects.png)

The branch differences describe how the effect changes after the upstream swap. The local B20 replacement below tests the normalization term on the same originals. The downstream and confirmation runs followed this analysis. [Per-original branch terms](../outputs/phase22/iip/r22-2-b19-22/branch_effects.csv) · [Raw residual and branch writes](../outputs/phase22/iip/r22-2-b19-22/scores/)

## B20 attention and MLP replacements

Replayed the B20 query position from the saved T2 activations on 24 originals in both directions. Pythia adds the MLP output and attention output before adding the incoming residual in FP16. Reconstructing that sum matched every element of all **144** archived S20 residuals. With S19 fixed, the local factorial then used the clean or upstream-patched write from each branch. This measures the immediate S20 effect. Later blocks were outside the replay. [Replay code](b20_scale_patch.py) · [Verified report](../outputs/phase22/iip/r22-3-b20-local/report.json) · [All 384 local replacement cells](../outputs/phase22/iip/r22-3-b20-local/b20_scale_cells.csv)

### Which branch changes the scale between conditions?

The common readout's denominator `sigma = sqrt(var(residual) + eps)` grew by **15.029%** across B20 with the clean input and **15.036%** after agreement → conflict B18H21 patching. The table keeps the upstream-patched S19 residual fixed and replaces either B20 write with the clean receiver's write. The last column is the normalization contribution relative to the original clean run.

| B20 write on upstream-patched S19 | S19 to S20 growth in sigma | Normalization contribution to the margin difference |
| --- | ---: | ---: |
| Natural outputs after B18H21 patch | 15.036% | −0.053189 logit |
| Replace attention with its clean output | 15.029% | −0.053084 logit |
| Replace MLP with its clean output | 15.036% | −0.053145 logit |
| Replace both with their clean outputs | 15.033% | −0.053172 logit |

The clamp effects on scale growth and on the normalization term did not pass Holm correction across the two directions. The normalization difference remained almost intact with both branches clamped. An exact midpoint split of the term assigned **−0.053052 logit** to the changed incoming answer projection multiplied by the shared scale step, and **−0.000137** to the difference in the scale step itself. The reverse swap showed **+0.052926** and **+0.000235**, respectively. B20's common scale growth therefore reduces the measured influence of the different signals it receives, even when both B20 writes come from the clean run. [Both directions, intervals and clamp tests](../outputs/phase22/iip/r22-3-b20-local/report.json)

### Which branch contributes to the common scale increase?

As a separate local diagnostic, setting one write to zero left the other write and S19 intact. In the clean conflict condition, sigma grew by **15.03%** with both writes, **8.90%** with attention set to zero, and **6.38%** with the MLP set to zero. Removing the MLP reduced scale growth **2.52 percentage points** more than removing attention (paired 95% interval **2.40 to 2.64**). The upstream-patched conflict and agreement inputs showed the same ordering. Both branches contribute to the common scale increase in this local intervention, with the MLP contributing more under this zero-write comparison. [Per-original zero-write outcomes](../outputs/phase22/iip/r22-3-b20-local/b20_zero_write.csv)

## Isolating the answer signal at S19

This intervention takes the change caused by the B18H21 swap at the final query token after B19. It splits that change along the final readout direction for the two candidate answers and into the orthogonal remainder. Each component is inserted into the recipient's S19 state before B20. The replay uses the same 24 originals and both swap directions. Controls cover an exact self-swap, the full S19 replacement, five norm-matched orthogonal noise directions, and an answer-direction patch with the native S19 mean and variance held fixed. [Collector](s19_signal.py) · [Frozen run manifest](../outputs/phase22/iip/r22-3-s19/manifest.json)

The archive replay holds the original B20 attention and MLP writes fixed. It reproduces the native B20 sum in FP16 and measures the immediate readout contrast. The answer component is about **17% of the change's L2 norm** and accounts for about **99.8% of the signed margin effect** at S20 with the writes fixed. The near-complete S19 readout effect is expected because the split uses that readout direction. [Per-original archive replay](../outputs/phase22/iip/r22-3-s19/local_projection.json)

| Recipient ← donor | Replacement | Mean S19 effect | Mean S20 effect with fixed writes |
| --- | --- | ---: | ---: |
| Conflict ← agreement | Full change | +0.4101 | +0.3569 |
| Conflict ← agreement | Answer direction | +0.4092 | +0.3562 |
| Conflict ← agreement | Orthogonal remainder | +0.0007 | +0.0006 |
| Agreement ← conflict | Full change | −0.4105 | −0.3575 |
| Agreement ← conflict | Answer direction | −0.4097 | −0.3568 |
| Agreement ← conflict | Orthogonal remainder | −0.0010 | −0.0008 |

### What reaches the final answer after recomputing B20–32?

**The answer-direction patch and the full S19 patch selected the same candidate in all 48 comparisons** across 24 originals and two directions. In conflict, both corrected four errors and introduced one, moving accuracy from 13/24 to 16/24. In agreement, both preserved all choices at 22/24 correct.

The orthogonal remainder had little direct effect at S19. Its mean effect on the conflict margin grew to +0.017 at S22, +0.041 at S24 and +0.063 at S32. In reverse it reached −0.020, −0.041 and −0.072. Later blocks therefore made part of this change visible in the answer scores. On its own, the remainder increased the mean conflict margin while causing one additional error. The split measures what passes through S19 and leaves the origin of the signal open.

<!-- s19-gpu-start -->
Kaggle replay completed on 24 paired originals. The exact self-sham reproduced every native candidate logit, and the full S19 replacement reproduced the upstream head swap at S19–32. Effects are gold-minus-alternative margin changes relative to the recipient's sham. Intervals are paired 95% bootstrap intervals across originals stratified by answer pair.

| Recipient ← donor | Replacement | Mean S19 effect | Mean S20 effect | S32 effect [95% CI] | S32 correct |
| --- | --- | ---: | ---: | ---: | ---: |
| Conflict ← agreement | Native | +0.000 | +0.000 | +0.000 [+0.000, +0.000] | 13/24 |
| Conflict ← agreement | Full S19 | +0.409 | +0.338 | +0.167 [+0.115, +0.222] | 16/24 |
| Conflict ← agreement | Answer direction | +0.409 | +0.332 | +0.106 [+0.068, +0.147] | 16/24 |
| Conflict ← agreement | Orthogonal remainder | -0.000 | +0.007 | +0.063 [+0.049, +0.077] | 12/24 |
| Conflict ← agreement | Answer direction at fixed scale | +0.409 | +0.332 | +0.106 [+0.067, +0.148] | 16/24 |
| Conflict ← agreement | Mean of five matched noise patches | — | — | -0.001 [-0.004, +0.003] | — |
| Agreement ← conflict | Native | +0.000 | +0.000 | +0.000 [+0.000, +0.000] | 22/24 |
| Agreement ← conflict | Full S19 | -0.411 | -0.341 | -0.178 [-0.233, -0.126] | 22/24 |
| Agreement ← conflict | Answer direction | -0.410 | -0.333 | -0.105 [-0.148, -0.066] | 22/24 |
| Agreement ← conflict | Orthogonal remainder | -0.003 | -0.009 | -0.072 [-0.090, -0.055] | 22/24 |
| Agreement ← conflict | Answer direction at fixed scale | -0.410 | -0.333 | -0.108 [-0.150, -0.068] | 22/24 |
| Agreement ← conflict | Mean of five matched noise patches | — | — | +0.001 [-0.004, +0.006] | — |

With conflict as recipient, the answer-direction patch reproduced **63.4%** of the mean full S32 effect, with a 95% ratio interval of 56.8% to 68.8%. The answer-direction effect relative to matched noise, signed in the swap direction, was +0.107 [+0.068, +0.148] logit. The full effect minus the sum of the two separate patches was -0.002 [-0.008, +0.004] logit.

With agreement as recipient, the answer-direction patch reproduced **59.1%** of the mean full S32 effect, with a 95% ratio interval of 50.8% to 65.0%. The answer-direction effect relative to matched noise, signed in the swap direction, was +0.107 [+0.067, +0.150] logit. The full effect minus the sum of the two separate patches was -0.001 [-0.008, +0.007] logit.

Against T1, the maximum drift across 1,440 arm-by-state comparisons was 0.0000 logit, with 0 above 0.02 and 0 candidate-choice differences. These estimates describe the reused replay originals. The later independent test targeted B31. [Verified report](../outputs/phase22/iip/r22-3-s19/report.json) · [All per-original state effects](../outputs/phase22/iip/r22-3-s19/s19_state_effects.csv)
<!-- s19-gpu-end -->

## Does the model suppress the correct answer?

The strongest evidence so far is for **attenuation of a perturbation**. The same process weakens a helpful swap in conflict and a harmful swap in agreement. A smaller effect can arise when the residual grows and the final LayerNorm used by the lens rescales it. This readout is applied for measurement at intermediate states. The model does not apply its final LayerNorm after every block during inference.

The table separates the two candidate logits. Each entry is the mean full S19 patch minus the exact self-sham, in logits. S19 uses the intermediate lens and S32 uses the model output.

| Recipient | State | Correct token | Alternative token | Correct minus alternative |
| --- | --- | ---: | ---: | ---: |
| Conflict | S19 | +0.227 | −0.182 | +0.409 |
| Conflict | S32 | +0.089 | −0.078 | +0.167 |
| Agreement | S19 | −0.225 | +0.186 | −0.411 |
| Agreement | S32 | −0.094 | +0.085 | −0.178 |

On **20/24 conflict originals**, the absolute patch effect on the margin was smaller at S32 than at S19. In **6 of those 20**, the patched correct-answer margin itself increased. The corresponding agreement counts were 19/24 and 7/19. These descriptive counts compare the two endpoints only. A smaller patch effect alone cannot establish that a block actively penalized the correct answer. [Per-original logits and margins](../outputs/phase22/iip/r22-3-s19/s19_state_effects.csv)

### Step-by-step mechanism tests

The 24 replay originals informed the hypotheses. We selected components on a separate 24 discovery originals and locked the B31 confirmation analysis before scoring 32 new originals. All variants of an original stay together during resampling.

| Part | Question and intervention | Evidence to record | Status |
| --- | --- | --- | --- |
| 22A · Readout | Does the patch fade while the answer improves? Compare native, self-sham and full S19 logits by original. | Separate correct and alternative scores, raw margin, patch effect and choice changes. | Replay endpoints above complete |
| 22B · B19–22 scale | How much loss comes from a common scale change? Compare the ordinary lens with a shared sham denominator at each state. Separately replace B20 attention and MLP writes with their sham values, singly and together, and recompute through S32. | Raw projection, residual scale, fixed-scale margin and native S32 effect. A readout-only change establishes scale sensitivity. A downstream effect requires a forward pass. | Local and downstream B20 tests complete |
| 22C · B23–28 conversion | Which components make the S19 remainder visible? Record every head and MLP write under full, answer-only, remainder-only and sham patches. Compare with orthogonal noise matched to the **remainder's** norm. | Rank signed changes in each candidate projection. Replace selected writes with sham values and test whether the remainder's S32 effect shrinks in both directions. | Discovery scan and selected clamps complete |
| 22D · B29–32 competition | Does a component lower the correct score, raise the alternative, or weaken either incoming preference? Swap candidate identities and rule validity with position held fixed. Cross clean/patched B32 input with clean/patched MLP output. | Record separate logits, candidate probability mass, changes in margin and flips. Compare helpful and harmful swaps at matched initial effect size. | Crossed writes, matched S19 checks, T3 and S31 bins complete |
| 22E · Causal check | For each selected component, replace its output with the matched control, then restore the original write in a separate pass. Include exact sham, matched random writes and a matched component. | Require a reproducible S32 rescue on removal and loss of that rescue on restoration. Test native prompts too, to detect effects specific to the injected patch. | B23 and B32 discovery controls complete. B31 independently tested |
| 22F · Independent confirmation | Freeze sites, positions, contrasts, expected signs and the test family after discovery. Review power before using the reserve. | Apply G22-3 and G22-4 below. Report corrected intervals, helpful and harmful switches, and results on single-rule, neutral and agreement controls. | Completed on all 512 sets |

**Interpretation rule.** If the effect tracks whichever token was boosted, describe it as damping of the incoming preference. If the alternative rises while the correct score is stable, describe competition. Use “selective suppression of the correct token” only if a component consistently lowers that token's score relative to matched controls as correctness changes across token identities, removal and restoration reproduce the effect, and independent confirmation passes. Even then, the experiment identifies a computation. It cannot establish intent or explain which training examples produced it.

The five existing random S19 patches match the answer component's norm. Part 22C used separate controls matched to the larger remainder. The B23–28 window was chosen after inspecting the replay trajectory, so the observed rise there is exploratory.

### 22C and 22D discovery run

The [private Kaggle run](https://www.kaggle.com/code/khangkxcp/phase-22-cd-discovery/1) uses frozen Pythia 6.9B at step 143,000. Its 24 discovery originals each have four mapping × source-validity combinations and two swap directions. The 192 recipient prompts represent 24 independent originals. Within a conflict pair, switching validity changes the registry and clause pointer while preserving both rule texts in place. Within agreement, both sources give the same answer and the selected mapping is matched to the conflict recipient. [Frozen inputs](../outputs/phase22/iip/r22-3-cd/manifest.json) · [Collector and selection rule](discovery.py)

- **22C** captures the 192 heads and six MLPs in B23–28. Five random S19 patches per recipient match the orthogonal remainder's norm before FP16 rounding. The base variant ranks components by the absolute mean signed change in correct-minus-alternative projection, scaled by the sham input standard deviation and oriented by swap direction. The two highest-ranked heads and one MLP are each replaced with their sham output on the remainder pass across all variants. Selection and testing share originals, so this is exploratory.
- **22D** captures another 128 heads and four MLPs at B29–32. At the final query it crosses the incoming B32 residual and B32 MLP write from the sham and full S19 passes. Attention follows the incoming residual. Both diagonal cells must reproduce the original endpoint logits exactly. The raw records keep both candidate scores, their combined probability mass and the full trajectory from S19 to S32.

### 22C/D results on discovery originals

All eight scan shards and eight clamp shards passed verification. Full S19 replacement raised conflict accuracy from **48/96 to 63/96** (15 fixes, zero harms). In agreement it changed 88/96 to 87/96. The answer direction alone yielded 58/96 and the remainder alone 54/96 in conflict. These two counts include two ties and one tie respectively, resolved by candidate order. [Verified scores](../outputs/phase22/iip/r22-3-cd/report.json) · [Paired analysis](../outputs/phase22/iip/r22-3-cd/paired-analysis.json) · [Analysis code](discovery_report.py)

| Contrast in S32 logits | Conflict mean [95% interval] | Agreement mean [95% interval] | Holm p, conflict / agreement |
| --- | ---: | ---: | ---: |
| Remainder above matched noise | +0.05977 [+0.04889, +0.07096] | +0.07007 [+0.05618, +0.08384] | 0.00012 / 0.00012 |
| Reduction from B23 MLP clamp | +0.00814 [+0.00570, +0.01058] | +0.01091 [+0.00700, +0.01481] | 0.00050 / 0.00063 |
| Reduction from B28H2 clamp | 0.00000 [−0.00114, +0.00114] | +0.00033 [−0.00179, +0.00244] | 1.00 / 1.00 |
| Reduction from B28H23 clamp | +0.00146 [+0.00016, +0.00293] | +0.00065 [−0.00098, +0.00244] | 1.00 / 1.00 |
| B32 MLP damping at patched input | +0.00684 [+0.00391, +0.00993] | +0.00667 [+0.00374, +0.00944] | 0.529 / 1.00 |

Positive reductions mean less influence in the swap direction. **B23 MLP** replacement reduced the mean remainder effect by 13.3% and 15.5% across the two directions. The effect had the same sign in all four mapping × validity cells in each direction. The two B28 heads had small individual clamp effects.

**B32 depends strongly on the answer pair.** Holding the patched input fixed, switching the MLP from sham to patched changed the conflict margin by −0.00684 logit (correct −0.00146, alternative +0.00537). It changed one conflict choice and zero agreement choices. With the on/off pair excluded in a post-hoc sensitivity check, the signed changes fell from −0.00684 to −0.00149 in conflict and from +0.00667 to −0.00019 in agreement. Both B32 input × MLP interaction tests had adjusted p = 1.00. These results leave general damping and selective suppression unresolved.

A post-hoc check paired opposite-sign S19 swaps on the same variant with absolute effects within 0.02 logit. The 77 matches across 24 originals showed mean B32 damping of +0.00760 and +0.00635 after averaging matches within original. Removing on/off left 67 matches across 21 originals and reduced the estimates to +0.00124 and +0.00112. The dependence on that pair remains visible even at similar starting strengths.

The analysis averages four variants within each original. Intervals use 10,000 bootstrap samples stratified by answer pair, keeping each pair's weight fixed. The two-sided tests use 100,000 original-level sign flips with Holm adjustment across 12 exploratory contrasts including the two interactions. Pair-specific effects can yield narrow conditional intervals even when the sign-flip test is inconclusive. The correction covers the reported test family only. Component selection used these same originals.

### 22B and 22E follow-up

The [Kaggle follow-up](https://www.kaggle.com/code/khangkxcp/phase-22-be-restoration/1) reuses the 96 discovery variants in both directions. B20 attention and MLP outputs are replaced separately and jointly on full S19 passes. B23 is tested on the remainder and B32 on the full change. Each MLP test includes a separate restoration pass, a norm-matched adjacent MLP (B24 or B31), three matched random changes, and a native-prompt test using the opposite answer mapping as donor. Restoration checks that the hook can recover the exact original output. The 32 confirmation originals were used only in 22F. [Collector](restoration.py) · [Frozen inputs](../outputs/phase22/iip/r22-3-be/manifest.json)

#### Downstream and restoration results

All **576** sham, full and remainder endpoint comparisons against 22C/D matched exactly. All **768** restoration passes recovered both original logits. These are technical repeatability checks on the same 24 originals. Each entry below is a signed S32 margin change relative to the corresponding unmodified intervention. Intervals use the same paired bootstrap as 22C/D. Holm adjustment covers 32 follow-up contrasts. [Verified GPU report](../outputs/phase22/iip/r22-3-be/report.json) · [Paired tests and sensitivity](../outputs/phase22/iip/r22-3-be/paired-analysis.json) · [Analysis](restoration_report.py)

| Replace with the sham write | Conflict change [95% interval] | Agreement change [95% interval] | Holm p, conflict / agreement |
| --- | ---: | ---: | ---: |
| B20 attention on full S19 | +0.00993 [+0.00488, +0.01530] | −0.00521 [−0.00863, −0.00179] | 0.0418 / 0.558 |
| B20 MLP on full S19 | +0.00667 [+0.00309, +0.01042] | −0.00537 [−0.00846, −0.00212] | 0.146 / 0.758 |
| Both B20 writes on full S19 | +0.01839 [+0.01270, +0.02409] | −0.01318 [−0.01790, −0.00814] | 0.00032 / 0.0436 |
| B23 MLP on remainder | −0.00814 [−0.01058, −0.00570] | +0.01090 [+0.00700, +0.01481] | 0.00120 / 0.00161 |
| B32 MLP on full S19 | +0.00684 [+0.00391, +0.00993] | −0.00667 [−0.00944, −0.00374] | 0.859 / 1.00 |

**B20.** Replacing both writes strengthened the full swap from +0.19792 to +0.21631 in conflict and from −0.20443 to −0.21761 in agreement. The joint intervention fixed two conflict choices and harmed one, moving 63/96 to 64/96. Agreement stayed at 87/96. Both interaction tests had adjusted p = 1.00. The combined response to the incoming change attenuates the swap in both directions on this sample. These interventions change the entire writes, so several downstream mechanisms could contribute.

**B23.** The remainder clamp differed from random changes in both directions (adjusted p = 0.00075 and 0.00032). Differences from the norm-matched B24 control were inconclusive (0.764 and 0.758). On native prompts, transferring the B23 MLP write from the opposite mapping changed the agreement margin by −0.08822 and the conflict margin by +0.00130. This donor changes rule content. The native comparison tests sensitivity to that content, with no upstream swap.

**B32.** The B32 clamp again showed weak evidence for general damping. An exploratory B31 control produced changes of +0.06152 and −0.05973. The control rescales the B31 change to the B32 replacement norm. A natural-size B31 clamp and dose comparison are needed before attributing that magnitude to B31 under normal operation. The later 22G/H study tested natural doses.

## Study sequence

| Run | Design and output |
| --- | --- |
| R22-0 | CPU audit, FP32 fixtures and the 24-case GPU replay passed. Archive comparisons allow at most 0.02 logit drift with identical candidate choices. Separate failed device parity by runtime. |
| R22-1 | S0–S32 trajectories completed on the 24 replay originals. Clean, exact sham, half dose, full head-output swap and reverse, five norm-matched random directions and a matched head control are saved with candidate logits, probability mass, residual norms and choices. The separate discovery pool was used for the S19 follow-up in 22C/D. |
| R22-2 | Completed the focused replay decomposition and common-cohort B19-32 decomposition with ranked terms. |
| R22-3 | Completed S19 isolation, B20 downstream replacement, the B32 factorial and the three-block 22I study. |
| R22-4 | Completed all 512 matched sets and preservation controls. See the decision log above. |

For the raw logit lens, `m_l` is the receiver's gold-minus-alternative margin. `E_l` is patched minus clean, `C_l` subtracts the same-position sham effect, and `A_l = C_l - C_(l-1)`. The primary attenuation comparison is `D = C_32 - C_18`. Retention is the ratio of means when the S18 anchor is stable and separated from zero. The tuned lens is a sensitivity check at previously calibrated states. The B19–32 branch comparison uses attention and MLP writes plus the change in final-normalization scale, with a saved reconstruction remainder. Per-block and component inferences use the spec's Holm correction.

The first trajectory run uses the 24 archived replay originals as its own exploratory stratum. Replay compares native, exact self-sham and full swap at S17, S18 and S32 against saved Phase 21 logits. The subsequent collection checks that those three arms reproduce on the same GPU before analyzing intermediate states. It measures five fixed noise directions and a prespecified B18H7 comparison, matched to the B18H21 swap's residual-write norm through the attention output projection. Step contrasts use paired sign permutations across originals and Holm correction over the 28 S19–S32 steps in both directions. The outcome-agnostic discovery pool and independent confirmation reserve are separate inputs. [Collector](trajectory.py) · [Trajectory analysis](trajectory_report.py)

The focused T2 run follows the same 24 replay originals and captures B19–22 on native, exact self-sham and full-swap passes in both directions. It joins candidate logits at S18–22 and S32 to T1 before interpreting the branch changes. The three primary terms are attention, MLP and final-normalization scale. Residual-addition and lens rounding are tracked separately. Holm correction covers 24 branch tests across the four blocks and two directions. [T2 collector](branch_trace.py) · [Decomposition and analysis](branch_report.py)

### 22G/H common-cohort run

The [private Kaggle job](https://www.kaggle.com/code/khangkxcp/phase-22-gh-propagation/1) uses the same 24 discovery originals, four mapping and validity variants each, in both swap directions. The [manifest](../outputs/phase22/iip/r22-3-gh/manifest.json) freezes B19–32 and S31 cutpoints of -1, 0 and +1 logit before scoring. The confirmation reserve remains separate.

- **22G** reconstructs each block's residual addition, separates attention, MLP, scale and rounding terms, and compares raw and locked tuned readouts at S18, S20, S24, S27, S30 and S31. Ranking uses the absolute mean signed change after aligning swap directions. The normalization term is a readout quantity. Only writable components can be selected for intervention.
- **22H** measures B30, B31 and B32 MLP replacements at 0%, 50% and 100% of each block's own change toward its clean write. M00 is native, M01 is the clean self-clamp, M10 recomputes after the B18H21 swap and M11 clamps the patched pass to the clean write. The B32 interaction is (M11 - M10) - (M01 - M00). Bins use the native S31 margin. All four variants stay together during original-level resampling.
- **22I** locked the MLP outputs at B20, B23 and B31. The 22F analysis was locked independently using B31 as the primary candidate from 22G/H.

[GPU collector](propagation.py) · [Local analysis and CSV export](propagation_report.py)

### 22G/H results

All 96 discovery variants matched the archived native and full-swap endpoints exactly in both directions. Maximum reconstruction error was 7.46 × 10⁻¹⁴. B20, B21 and B19 had the three largest scale terms. B31 MLP had the largest absolute oriented change among attention and MLP branches in B19–31 (−0.03467 logit). From S18 to S31, the forward swap effect fell from +0.514 to +0.183 with the raw lens and from +0.577 to +0.206 with the locked tuned lens. [Ranking](../outputs/phase22/iip/r22-3-gh/ranking.json) · [Analysis](../outputs/phase22/iip/r22-3-gh/analysis.json)

Changes below are S32 correct-minus-alternative margin differences relative to the upstream swap with natural MLP computation. Each dose moves from the patched write toward that block's own clean write.

| MLP | Conflict half / full | Agreement half / full | Full-dose Holm p, conflict / agreement |
| --- | ---: | ---: | ---: |
| B30 | +0.00863 / +0.01660 | −0.00798 / −0.01725 | 0.134 / 0.056 |
| B31 | +0.01904 / +0.03890 | −0.01953 / −0.03874 | 0.00054 / 0.00054 |
| B32 | +0.00423 / +0.00684 | −0.00342 / −0.00667 | 1.00 / 1.00 |

The B31 full-dose change had the same sign within each direction across all eight answer pairs. Excluding on/off reduced the means to +0.0182 and −0.0193. The full clamp fixed two conflict choices and harmed one (63/96 to 64/96). It harmed one agreement choice (87/96 to 86/96). The margin response is clearer than the accuracy change. The results support attenuation of the swap on these 24 originals. See the independent results above. [Factorial cells](../outputs/phase22/iip/r22-3-gh/factorial.csv) · [Branch decomposition](../outputs/phase22/iip/r22-3-gh/branch_effects.csv)

### Decision criteria

| Gate | Criterion and current evidence |
| --- | --- |
| G22-0 integrity | FP32 hook and decomposition errors ≤1e-6. GPU archive replay must meet 0.02 logit drift and candidate-choice parity. CPU checks passed. The Kaggle archive replay passed. |
| G22-1 anchor | Passed. S18 increased by 0.5383 logit in conflict, exceeded matched noise and reversed sign in agreement. |
| G22-2 attenuation | Passed. S32 minus S18 was -0.3211 logit, 95% interval [-0.3533, -0.2873]. |
| G22-3 mechanism | Passed for B31 MLP on the independent conflict prompts. Both simultaneous intervals were above zero. |
| G22-4 preservation | Failed. Agreement accuracy fell 9.38 pp under the reverse stress test, 95% interval [-13.87, -5.07]. The tolerance was -2 pp. |

Phase 22 uses synthetic neutral reasoning and a frozen checkpoint with temporary forward-pass interventions. G21-0 remains unmet, and the Phase 21 validity and causal confirmation decisions are tracked in its closeout. [Phase 21 protocol](../phase21/protocol-draft.md#proposed-gates)

## Reproduce the CPU work

```powershell
$phasePython = './outputs/phase19/.venv/Scripts/python.exe'
& $phasePython -m phase22.audit --spec 'E:\Download\Phase_22_Information_Influence_Propagation_Spec_v1.0.docx'
& $phasePython -m phase22.fixture
```
