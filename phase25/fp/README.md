# Phase 25B-FP | Block Functional Profiling (B27–B32)

Parallel standalone track following `Phase_25B_Block_Functional_Profiling_B27-B32_Spec_v1.0.docx` (20 December 2026, SHA-256 `589369ad4da931203620ae64f07eba1441f73ccb670efdcdb754d9497beee7e7`) on frozen **Pythia 6.9B (step 143,000)**.

This track builds an individual functional profile for each block **B27, B28, B29, B30, B31, B32** (*Input/Receive → Read/Routing → Transform → Regulate → Transmit/Output*) across information types **I1–I7**, separating denotation (**E1**) from causal utilization (**E2/E3**) and separating readout lens from native `S32`. It runs in parallel with [Phase 25 SCIG](../README.md) under namespace `25B-FP` (`outputs/phase25/block-functional-profile/fp-{0..4}/`).

<!-- phase25b-fp:start -->
## Run status

| Run | Kaggle Kernel | Gate | Outcome |
| --- | --- | --- | --- |
| **FP0** | [phase-25b-fp0-integrity](https://www.kaggle.com/code/khangkxcp/phase-25b-fp0-integrity) | **G25B-0** | **Passed** (`max_drift=0.0`, `0` choice changes, `36/36` exact B27–B32 shams, `5/5` edges active) |
| **FP1** (initial) | [phase-25b-fp1-trace-calibration](https://www.kaggle.com/code/khangkxcp/phase-25b-fp1-trace-calibration) | **G25B-1** | Archived (`select=86/96`, `isolated=96/96`, `filler=94/96`; `Y_select` missed 10/48 on `('Y','X')`) |
| **FP1-repeat** | [phase-25b-fp1-repeat](https://www.kaggle.com/code/khangkxcp/phase-25b-fp1-repeat) | **G25B-1** | **Passed** (`select=96/96`, `isolated=96/96`, `filler=96/96`, `same_format_gap=+47.92 pp`) |
| **FP2** | [phase-25b-fp2-branch-scan](https://www.kaggle.com/code/khangkxcp/phase-25b-fp2-branch-scan) | **G25B-2** | **Passed** (`selector_heldout=100%`, `order=100%`, `crosslabel_JK=77.1–83.3%` vs `~50%` control) |
| **FP3** | [phase-25b-fp3-causal-profile](https://www.kaggle.com/code/khangkxcp/phase-25b-fp3-causal-profile) | **G25B-3** | **Passed** (all 6 blocks `B27–B32` qualified at **E2**, 48 fresh conflict discovery originals) |
| **FP4** | [phase-25b-fp4-confirmation](https://www.kaggle.com/code/khangkxcp/phase-25b-fp4-confirmation) | **G25B-4** | **Passed** (all 6 blocks `B27–B32` independently confirmed on 192 fresh originals, 96 conflict = 192 sides) |
<!-- phase25b-fp:end -->

## Confirmed B27–B32 Functional Profiles (FP4, 96 fresh conflict originals = 192 sides)

All effects below are paired bootstrap means (10,000 stratified draws, Holm-adjusted) in native `S32` logit units (`p_holm = 0.0017` unless noted). Positive `clamp` means the natural write attenuated the remap; negative `clamp` means the natural write amplified it.

| Block | Dominant Causal Branch | Selected (tx / clamp) | Ignored (tx / clamp) | Functional Profile (task-specific, confirmed FP4) |
| --- | --- | --- | --- | --- |
| **B27** | **MLP amplifier** | MLP `+0.0771 / -0.0763`; Attn `+0.0016` (`p=0.90`) | MLP `+0.0670 / -0.0661`; Attn `+0.0027` (`p=0.35`) | Mild MLP amplification of the two source signals already at `+3.57 / +3.17` by `S26`. Attention effects were below criterion. |
| **B28** | **Attention amplifier** + **MLP attenuator** | Attn `+0.2415 / -0.2425`; MLP `-0.0317 / +0.0323` | Attn `+0.2145 / -0.2144`; MLP `-0.0256 / +0.0254` | **Push-pull bimodal block**: strong Attention amplification opposed by mild MLP damping. |
| **B29** | **MLP attenuator** (Attn `+0.011`) | MLP `-0.0718 / +0.0748`; Attn `+0.0113 / -0.0132` | MLP `-0.0601 / +0.0620`; Attn `+0.0088 / -0.0091` | **MLP attenuation/damping** of both sources (stronger twin of B31). |
| **B30** | **Attention amplifier** | Attn `+0.1788 / -0.1777`; MLP `+0.0120` (`p=0.20`) | Attn `+0.1612 / -0.1601`; MLP `+0.0149` (`p=0.066`) | Attention amplified both sources. MLP effects were below criterion. |
| **B31** | **MLP attenuator** (Attn `+0.006`) | MLP `-0.0564 / +0.0551`; Attn `+0.0059 / -0.0057` | MLP `-0.0452 / +0.0441`; Attn `+0.0046 / -0.0050` | **MLP attenuation/damping** of both sources, replicating Phase 23–24 B31 damping. |
| **B32** | **Dual-branch amplifier** (MLP + Attn) | MLP `+0.3216 / -0.3184`; Attn `+0.1327 / -0.1324` | MLP `+0.2896 / -0.2826`; Attn `+0.1166 / -0.1168` | **Strong late dual-branch amplification** (confirmed on fixed-scale lens in FP1 to be genuine B32 computation, not merely final LN scaling). |

### Key Structural Findings
1. **Selector interactions stayed below criterion.** The FP2 selector probe scored 100% on held-out cases and 77.1–83.3% across labels (`X/Y → J/K`) at `S26–S32`. The largest causal selector interaction was 0.0358 logit at B32 MLP, below the 0.10-logit criterion.
2. **The measured adjacent interactions were small.** The largest were B29 MLP → B30 MLP (`K = -0.0186`, CI `[-0.0227, -0.0145]`), B31 MLP → B32 MLP (`K = -0.0116`), and B30 attention → B31 MLP (`K = +0.0103`). All point estimates stayed below the 0.02-logit materiality threshold. The results are consistent with information being carried in the residual stream and adjusted by several branches. The experiment tested adjacent branches, leaving nonadjacent paths and nonlinear interactions open.

## Final Artifacts
- Confirmed 6 block profiles: `outputs/phase25/block-functional-profile/fp-4/block_{27..32}_profile.json` and [block_profiles.json](../../outputs/phase25/block-functional-profile/fp-4/block_profiles.json)
- Confirmed pathway graph & Atlas: [pathway_graph.json](../../outputs/phase25/block-functional-profile/fp-4/pathway_graph.json), [atlas.html](../../outputs/phase25/block-functional-profile/fp-4/atlas.html)
- Verified reports & checksums: `outputs/phase25/block-functional-profile/fp-{0,1,1-repeat,2,3,4}/{report.json,SHA256SUMS}`
