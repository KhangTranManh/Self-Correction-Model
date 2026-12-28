# Phase 28 | Closing the Open Mechanistic and Generalization Gaps

**Status.** Phase 28 is **closed** (Stages 28A–28F verified with SHA-256 checksums, 12/12 unit tests passing, committed at `2784eef`). Open follow-up on conditional two-part control moves to [Phase 29](../phase29/README.md).

Phase 28 systematically tests the four open questions left after [Phase 26](../phase26/README.md) and [Phase 27](../phase27/README.md):

1. **GELU-trough mechanism scope (28A–28B):** Is sign reversal around the GELU minimum (`x ≈ −0.752`) specific to a handful of units like B31 neuron 9046 on `hot/cold`, or a general mechanism driving context-sensitive attenuation across all 16,384 neurons of **B31** and **B30 MLP**?
2. **Upstream context budget (28C):** B17H13, B22H20, and B21H23 accounted for ~36% of the held-out attenuation gap (54% of the pre-GELU input gap) in neuron 9046. Is the remaining ~64% carried by a sparse set of additional heads/MLPs (direct or mediated), or distributed broadly across dozens of components?
3. **Source–content binding inside the answer forward pass (28D → conditional 28E):** In [Phase 26H](../phase26/README.md#26h-source-trust-under-misleading-instructions), an inferred calibration observation raised answer accuracy under a misleading cue from **35.9% → 77.3%** (+41.4 pp) even while separate source naming stayed at **33.6%**. Where inside the answer forward pass does the inferred observation override the misleading draft, and does a safe, decision-flipping intervention point exist (28E opens only if 28D passes its locked gate)?
4. **Cross-architecture and free-generation generalization (28F):** Do symmetric late-MLP damping and activation-trough sign flips replicate outside GPT-NeoX/GELU on **Qwen2.5-7B** (SwiGLU/SiLU, whose non-monotonic dip has a minimum near `x ≈ −1.278`), and do measured effects carry over to **unconstrained greedy generation**?

## Evidence boundaries (Phase 28 closeout)

- **Measured:** Six verified stages (**28A–28F**) spanning CPU census of all 16,384 B31 units on Phase 27 archives (28A); full pre- and post-GELU capture and causal group clamps across **B31 and B30 MLPs** on 16 polysemous word pairs (28B); cumulative `top-k` (`k = 1..128`) direct vs. live-mediated upstream context budgets into B31 on 128 `hot/cold` sentences (28C); internal linear probes, blockwise patching, and sparse 1,024-head/32-MLP causal patching inside the Phase 26H answer forward pass on 48 fresh subjects / 96 paired cases (28D); inference-only self-scaling and frozen B12 probe-routing controllers across 6 preservation arms on 48 brand-new subjects / 96 cases (28E); and cross-architecture + unconstrained free-generation transfer on **`Qwen/Qwen2.5-3B`** (`bfloat16`, SwiGLU/SiLU, 36 layers, Tesla T4 fallback after Colab HTTP 503 on L4) covering 24 damping pairs, 16 polysemous pairs, and 64 Phase 26H trust cases (28F).
- **Supported conclusions:**
  - **The GELU-trough mechanism is layer-wide in Pythia B31 and B30, not unique to neuron 9046—yet single-unit high-amplitude flips are rare (28A–28B):** Neuron 9046 on `hot/cold` ranks #1 of 262,144 `(pair, unit)` cells as an individual sign-reversing unit (only 1 cell exceeds `5e-4` logit on both senses). Collectively, however, true GELU-dip units (`Δz` same sign, post-GELU opposite sign) make up **54.0%** (B31) and **55.8%** (B30) of opposite-sign cells; sharing pre-GELU midpoints eliminates **99.995%–99.997%** of same-pre sign flips; GELU slope shift accounts for **72.2%** (B31) and **77.3%** (B30) of locked top-64 local sense advantage; and clamping the locked 32-unit `GELU-dip` group yields a **bidirectional causal sign reversal** (`own > 0` attenuating, `other < 0` amplifying, both 95% CIs excluding zero) in **both** B31 and B30 (though with `0/128` decision flips).
  - **Upstream context into B31 is a compact-distributed shared ensemble (~8–32 components) acting mainly via direct residual addition with downstream damping (28C):** Top-8 B1–B30 components (0.8%) already recover **95.2%** of neuron 9046's pre-GELU gap and **78.1%** of its attenuation gap; `top16`–`top128` overshoot (>146–236%) and transfer **24 → 40/40** donor signs because native residuals contain large opposing cancellation (`rand-k` controls are negative, −18% to −26%). Direct residual transfer is **1.4×–1.8× larger** than live mediated transfer, and the same 9046-ranked components recover **49–88%** of the context gap across 7 other B31 GELU-dip neurons.
  - **Phase 26H's inferred-audit override is driven by a 100%-accurate B12 trusted-position state and a sparse 4–8-head readout circuit (28D):** Inside the answer prompt, a linear probe decodes audited table position at **100.0% (48/48 on 28D; 96/96 zero-shot on 28E)** from **B12 to B32**—even when the separate source-naming prompt is fooled (33/33)—whereas it stays at **50.0%** on `no_audit` and `stated` pass/fail audits and is pulled to the misleading draft (**78.1%**) inside the separate source prompt (`inf_mis_src`). Query-token patching jumps from **4.7% at B8 → 100.7% at B14** (37/48 flips), and just **4 locked heads** (**B18H21, B15H23, B15H0, B21H23**) carry **62.1%** of the +2.65 logit override (**20 fixes / 0 broken**), rising to **71.9%** for **top-8 heads** (**24 fixes / 0 broken**, `+1.953` logit over orthogonal noise, p < 0.0001) and **77.6%** for `top8h+4m` (**29 fixes / 0 broken**).
  - **Symmetric downstream damping and sense-selective late MLP responses generalize across architectures to Qwen2.5-3B, while activation-trough share and source/answer dissociation direction are architecture-dependent (28F):** On `Qwen/Qwen2.5-3B`, ±0.25 residual edits at layer 21 are attenuated symmetrically by **+0.2415 logit** across **24/24** word pairs (`+0.313` over orthogonal control, p < 0.0001; late MLPs B33–B36 account for +0.0260, p = 0.0031), and B35 locked top-32 sense clamping generalizes (`+0.00830`, p = 0.0097). However, in SwiGLU (`SiLU(gate) * up`), `up`-branch sign flips carry **19.1%** of differential magnitude vs. only **3.5%** for `true_silu_dip` (`dip` alone p = 0.152 vs. zero; +0.0103, p = 0.0499 vs. random). On 4-shot Phase 26H prompts with **100% valid unconstrained greedy generation**, Qwen2.5-3B reverses Pythia's gap: source naming reaches **87.5%** while answer accuracy is **54.7% forced-choice / 56.2% free-gen** (up from 1.6% `no_audit`).
- **What failed / cannot yet be concluded:**
  - **No tested inference-only controller passed the safe preservation gate (28E):** All four inference-only interventions (`top4_15`, `top8_15`, `top4_20`, unconditional `probe_route`) failed the locked gate on 96 fresh cases (`top8_15` preserved controls within `−1.0 pp` and gave exploratory `+7.3 pp` lifts on `sta_mis` and `iso_trusted`, but only `+2.1 pp`, p = 0.50 on `inf_mis`; `top4_15/20` hurt `noa_mis` by `−4.2 pp`; unconditional `probe_route` broke `noa_mis` by `−35.4 pp`).
  - **28F hardware & scale boundary:** Stage 28F ran on `Qwen/Qwen2.5-3B` (`bfloat16`, Tesla T4) rather than `Qwen/Qwen2.5-7B` due to Colab HTTP 503 on L4; 7B/14B+ scaling and cross-GPU FP16 exact-logit drift (`0.3516` max raw delta between L4 and T4 in 28E despite 48/48 choice parity) remain explicitly documented boundaries.
  - **Zero-shot free generation vs. forced choice:** On zero-shot F1 table lookups in Qwen2.5-3B, unconstrained first-word validity was only **41.7%** (31.2% gold vs. 56.2% forced-choice), confirming that few-shot format anchoring remains essential for free-generation alignment.

## Staged plan and gates

| Stage | Target | Compute | Primary measurements | Gate / Stop rule |
| --- | --- | --- | --- | --- |
| **28A** | Post-GELU sign-flip census across all 16,384 B31 neurons | CPU (archived `27-senses` and `27-b31-neurons`) | Fraction of `(pair, neuron)` cells flipping post-GELU sign across senses; share of B31 sense-differential local contribution; cross-split replication; negative-trough (`a_native < 0`) vs positive-branch (`a_native > 0`) separation. | Quantifies candidate prevalence and locks 28B hypothesis & power before any GPU run. |
| **28B** | Pre- and post-GELU decomposition across B31 and B30 | GPU (Pythia 6.9B step 143k) | Exact `pre_gelu` + `post_gelu` for all 16,384 units in B31 & B30 on 16 polysemous word pairs; counterfactual midpoint vs step-size decomposition; causal group clamps (`sign-flipping` vs `monotone` magnitude-matched vs random). | Bootstrap over 16 word pairs, Holm p < 0.05; distinguishes layer-wide GELU mechanism from isolated units. |
| **28C** | Upstream budget for GELU-trough neurons | GPU (Pythia 6.9B step 143k) | Cumulative `top-k` (`k = 1, 3, 8, 16, 32, 64`) input-gap and sign-transfer curves on neuron 9046 + locked representative 28B units; direct residual vs mediated multi-block transfer. | Matched same-block / write-norm controls; distinguishes sparse upstream circuit from distributed context state. |
| **28D** | Opening the Phase 26H answer forward pass | GPU (Pythia 6.9B step 143k) | Fresh 26H cohort + parity replay; block/component patching between `no_audit` and `inferred_audit` under misleading cues inside the answer prompt; internal trusted-source linear probes (B1–B32); targeted B18H21/B20H25/B31 tests. | Identifies causal switch explaining a material share of the +41 pp gain with real decision flips above norm-matched noise. |
| **28E** | Conditional safe intervention / controller | GPU (Pythia 6.9B step 143k) | Opens **only** if 28D passes gate. Evaluates inference-only intervention on target, misleading, agreement, single-source, and neutral controls (26G protocol). | Must show positive target gain with 95% CI > 0 and zero subgroup preservation violations; otherwise close gate. |
| **28F** | Cross-architecture & free-generation transfer | GPU (**Qwen2.5-7B**, SiLU/SwiGLU) | Compact symmetric late-MLP damping (T1–T6 analog) + 16 polysemous pairs (`pre_act`/`post_act` in late MLPs) with both forced-choice logits and unconstrained greedy generation. | Tests cross-family replication of late-MLP damping, SiLU-trough sign flips, and generation-level choice impact. |

## Integrity conventions (G28-0)

- Every Pythia 6.9B GPU stage reproduces the frozen 48-case parity panel with `0.00000` candidate-logit drift and passes exact self-shams and whole-layer equivalence checks.
- Discovery and validation sets never share prompt hashes; masks, neuron sets, and component shortlists are locked before scoring validation prompts.
- All results—including null, reversed, or non-replicating effects—are archived with SHA-256 checksums and reported verbatim.

<!-- phase28-28a:start -->
## Stage 28A · Post-GELU sign-flip census across all 16,384 B31 neurons (CPU)

Verified parent archives: `27-senses` (`cb1c6f7f...`, 16 polysemous pairs × 16,384 units = 262,144 cells; 0 within-pair output-projection sign flips) and `27-b31-neurons` (`5e599d09...`, 56 word pairs × 4 lookup contexts).

### 1. Prevalence and magnitude cutoff on `27-senses` (validation, margin dose)

| Threshold `τ` (`min(|s_A|, |s_B|) > τ`) | Opposite-sign cells | % of both-nonzero | Share of `∑|s_A − s_B|` | Any pole `a_native < 0` | All poles `a_native > 0` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0` (strict) | 112,153 | 43.12% | 54.48% | 109,583 | 2,570 |
| `1e-4` logit | 63 | 5.80% | 0.88% | 28 | 35 |
| `5e-4` logit | 1 | 2.70% | 0.14% | 1 | 0 |
| `1e-3` logit | 1 | 6.67% | 0.14% | 1 | 0 |

Cross-split directional replication (`discovery → validation_margin`): at `τ = 0`, **34,838 / 112,797 (30.89%)** kept the same opposite-sign orientation vs **17,788 (15.77%)** reversed (59,291 became same-sign; 880 zero). Across all 34,838 replicating cells, **neuron 9046 on `hot/cold`** ranked **#1 by `min(|s_A|, |s_B|)`** (`0.001173` logit) and **#1 by `|s_A − s_B|`** (`0.005855` logit); second place by `min(|s_A|, |s_B|)` was `strong/weak` neuron 7073 (`0.000224` logit, ~5× smaller).

### 2. Decomposition of the locked Phase 27 top-64 sense-selective local advantage

| Category (on validation) | Margin-dose slots (of 1,024) | Margin-dose contrib (share) | Unit-dose slots (of 1,024) | Unit-dose contrib (share) |
| --- | ---: | ---: | ---: | ---: |
| `same_sign` (magnitude modulation) | 596 (58.2%) | +0.00321 (57.2%) | 567 (55.4%) | +0.00184 (58.4%) |
| `opposite_neg_trough` (`a_native < 0` in ≥1 pole) | 391 (38.2%) | +0.00216 (38.4%) | 408 (39.8%) | +0.00119 (37.9%) |
| `opposite_pos_branch` (`a_native > 0` in all 4 poles) | 35 (3.4%) | +0.00023 (4.1%) | 44 (4.3%) | +0.00011 (3.6%) |
| `one_zero` / `both_zero` | 2 (0.2%) | +0.00001 (0.2%) | 5 (0.5%) | +0.00000 (0.1%) |
| **Total locked local advantage** | **1,024 (100%)** | **+0.00561 (100%)** | **1,024 (100%)** | **+0.00314 (100%)** |

### 3. Positive-branch vs. negative-region split on `27-b31-neurons` (56 lookup pairs)

| Cohort | Within-pair sign-flip rate (4 contexts) | Slots at `a_native < 0` | Net B31 attenuation from `a_native > 0` | Net B31 attenuation from `a_native < 0` | Opposing amplification from `a_native < 0` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Discovery (32 pairs) | 61.54% | 87.49% | 93.6% | 6.4% | 54.1% |
| Same words, new templates (32 pairs) | 57.81% | 87.71% | 91.4% | 8.6% | 54.8% |
| Fresh words (24 pairs) | 55.82% | 87.85% | 91.9% | 8.1% | 55.1% |

**Implication for 28B:** Post-GELU sign flips are **not** just neuron 9046—collectively `opposite_neg_trough` units account for **~38%** of B31's sense-selective local advantage—yet high-amplitude single-unit reversals are rare (9046 is #1 by a 5× margin), and **57%** of the advantage comes from `same_sign` modulation plus **4%** from positive-branch sign flips (`a_native > 0`) that must arise upstream of GELU. Stage 28B will measure exact `pre_gelu` inputs across all 16,384 neurons in both **B31 and B30** to separate true GELU-trough flips from pre-GELU input flips and test both groups causally.

- [Audit script](audit_28a.py) · [Unit tests](test_28a.py) · [Verified report](../outputs/phase28/28a/report.json) · [By-pair table](../outputs/phase28/28a/senses-by-pair.csv) · [Top 50 replicated sign-flippers](../outputs/phase28/28a/replicated-candidates.csv) · [Checksums](../outputs/phase28/28a/SHA256SUMS)
<!-- phase28-28a:end -->

<!-- phase28-28b:start -->
## Stage 28B · Layer-wide pre/post-GELU scope across B31 and B30 (Pythia 6.9B, Tesla T4)

**Integrity (G28-0):** 48/48 parity choices with `0.00000` logit drift; **128/128** bit-for-bit parity with archived `27-senses` native, free, and B31 whole-MLP logits; 512/512 exact self-replays; 8/8 exact whole-MLP equivalences across B30 and B31; 100.0% FP64 GELU sign agreement above `1e-4`.

![Stage 28B slope decomposition and causal clamps](figures/phase28b-gelu-scope.png)

### 1. Full-layer taxonomy and exact counterfactuals (validation, 16 pairs × 16,384 units)

| Layer | Opposite post-GELU cells | True GELU-dip (`Δz` same sign) | Pre-GELU input flip (`Δz` opp sign) | Shared-midpoint flips left (of same-pre) | Locked top-64 local advantage: GELU slope / pre-GELU input / LN scale |
| --- | ---: | ---: | ---: | ---: | --- |
| **B31 MLP** | 112,153 | 60,605 (54.0%) | 49,536 (44.2%) | 5 / 106,818 (**99.995%** removed) | **+0.00561**: **+0.00405 (72.2%)** / +0.00161 (28.8%) / −0.00006 (−1.0%) |
| **B30 MLP** | 112,944 | 63,008 (55.8%) | 47,808 (42.3%) | 3 / 110,600 (**99.997%** removed) | **+0.00418**: **+0.00323 (77.3%)** / +0.00101 (24.2%) / −0.00006 (−1.5%) |

Across all 524,288 matched pole-unit pairs without any neuron selection, GELU slope shift aligned with **55.5%** (B31) and **58.0%** (B30) of total signed differential magnitude, vs **44.6%** (B31) and **42.2%** (B30) for pre-GELU input shift.

### 2. Causal 32-neuron group clamps on held-out validation (logits, 16-pair bootstrap 95% CI)

| Layer & Pool | Own-sense clamp | Other-sense clamp | Advantage (`own − other`) | Contrast vs. random (Holm p) | Decision flips |
| --- | ---: | ---: | ---: | ---: | ---: |
| **B31** · All top-32 | +0.00687 | +0.00154 | +0.00533 [+0.00354, +0.00764] | — | 0/128 |
| **B31** · Same-sign top-32 | +0.00587 | +0.00186 | +0.00401 [+0.00250, +0.00592] | +0.00421 (p = 0.00055) | 0/128 |
| **B31** · **GELU-dip top-32** | **+0.00221** [+0.00148, +0.00299] | **−0.00121** [−0.00238, −0.00020] | **+0.00342** [+0.00238, +0.00461] (16/16 > 0) | **+0.00362** (p = 0.00024) | 0/128 |
| **B31** · Same-sign matched | +0.00185 | −0.00043 | +0.00227 [+0.00125, +0.00330] | `dip − match`: **+0.00114** (p = 0.0469) | 0/128 |
| **B31** · Pre-flip top-32 | +0.00032 | −0.00116 | +0.00148 [+0.00101, +0.00200] | +0.00168 (p = 0.00061) | 0/128 |
| **B31** · Random-32 | −0.00049 | −0.00029 | −0.00020 [−0.00046, +0.00008] | — | 0/128 |
| **B30** · All top-32 | +0.00392 | +0.00047 | +0.00345 [+0.00174, +0.00513] | — | 0/128 |
| **B30** · Same-sign top-32 | +0.00291 | +0.00034 | +0.00258 [+0.00069, +0.00446] | +0.00252 (p = 0.0469) | 0/128 |
| **B30** · **GELU-dip top-32** | **+0.00134** [+0.00046, +0.00223] | **−0.00143** [−0.00232, −0.00064] | **+0.00278** [+0.00195, +0.00363] (14/16 > 0, 0 < 0) | **+0.00272** (p = 0.00043) | 0/128 |
| **B30** · Same-sign matched | +0.00128 | −0.00140 | +0.00269 [+0.00131, +0.00406] | `dip − match`: +0.00009 (p = 0.920) | 0/128 |
| **B30** · Pre-flip top-32 | +0.00018 | −0.00114 | +0.00133 [+0.00053, +0.00214] | +0.00127 (p = 0.0454) | 0/128 |
| **B30** · Random-32 | −0.00018 | −0.00024 | +0.00006 [−0.00037, +0.00049] | — | 0/128 |

**Key conclusion (28B):** The GELU-trough mechanism is **not** isolated to neuron 9046—it operates layer-wide across both **B31 and B30 MLPs**, explaining **72–77%** of locked top-64 local sense selectivity. Moreover, while neuron 9046 alone failed to replicate an average output reversal, the locked 32-unit `GELU-dip` group shows a **reproducible bidirectional causal sign reversal** (attenuating own sense, amplifying other sense, both 95% CIs excluding zero) in **both** B31 and B30. However, same-sign modulation and pre-GELU input flips are also causally active, B30 shows no advantage of `dip` over magnitude-matched `same_match` (p = 0.92), and **zero of 128 edited choices flipped** in any clamp.

- [Driver](gelu_scope.py) · [GPU scorer](gelu_scope_gpu.py) · [Analysis](gelu_scope_report.py) · [Tests](test_28b.py) · [Report](../outputs/phase28/28b/report.json) · [Validation clamps](../outputs/phase28/28b/validation-clamps.csv) · [Checksums](../outputs/phase28/28b/SHA256SUMS)
<!-- phase28-28b:end -->

<!-- phase28-28c:start -->
## Stage 28C · Upstream context budget into B31 (Pythia 6.9B, Tesla T4)

**Integrity (G28-0):** 48/48 parity choices with `0.00000` drift; **128/128** bit-for-bit parity with archived `27-9046-trace` native and signed-arm logits; exact self-swap verification. All component sets (`top-k`, `heads-k`, `all_mlps`, and same-block low-score `rand-k`) and the 7 extra `hot/cold` GELU-dip units (`5330, 15456, 10093, 9412, 1857, 404, 3119`) were locked strictly on the 16 discovery scenarios before scoring the 16 validation scenarios (baseline `z_gap = 1.5655`, `clamp_gap = 0.01210` logit, 40 sign-flip opportunities).

![Stage 28C cumulative upstream budget curve](figures/phase28c-upstream-budget.png)

| Locked set (size `k`) | Live `z_gap` recovered | Direct residual `z_gap` | Live clamp-gap recovered | Sign transfers (live / direct) | Shared `z_gap` on 7 other B31 units |
| --- | ---: | ---: | ---: | ---: | ---: |
| `top1` (B22H20) | 18.2% | 25.4% | 7.1% | 1 / 1 of 40 | 10.5% |
| `top3` (B22H20, B24 MLP, B21H23) | 56.2% | 76.9% | 30.1% | 10 / 9 of 40 | 24.7% |
| `top8` (0.8% of B1–B30) | **95.2%** | **148.8%** | **78.1%** | **13 / 20 of 40** | **49.4%** |
| `top16` (1.6% of B1–B30) | **146.7%** | 227.6% | **154.4%** | **24 / 32 of 40** | **87.9%** |
| `top32` | 209.5% | 317.8% | 216.0% | **35 / 36 of 40** | 140.4% |
| `top64` | 228.9% | 379.3% | 210.8% | **39 / 36 of 40** | 168.6% |
| `top128` | 235.7% | 421.0% | 217.7% | **40 / 36 of 40** | 184.2% |
| `heads3` / `heads16` / `heads64` | 36.0% / 132.2% / 209.7% | 66.1% / 205.9% / 319.9% | 17.4% / 131.1% / 220.8% | 5 / 20 / 39 of 40 | 18.8% / 78.1% / 164.1% |
| `all_mlps` (all 30 MLPs) | −16.6% | −46.1% | +60.4% | 10 / 8 of 40 | 48.0% |
| `rand3` / `rand16` / `rand64` (same-block) | −21.1% / −25.8% / −18.1% | −18.7% / −31.3% / −42.1% | −15.8% / −16.7% / −9.5% | 1 / 3 / 3 of 40 | 1.7% / 7.2% / 6.3% |

**Key conclusions (28C):**
- **Compact-distributed ensemble with opposing cancellation, not a single sender:** Top-8 components (led by B22H20, B24 MLP, B21H23, B30 MLP, B14H10, B17H13, B21H13, B27H11) already recover **95.2%** of the input gap and **78.1%** of the attenuation gap; `top16`–`top64` overshoot to **>146–229%** (transferring **24 → 39/40** signs, and **40/40** at `top128`) because the native residual stream contains substantial opposing components (`rand-k` controls are consistently negative at −18% to −26%).
- **Direct residual transmission with downstream damping:** Across every `top-k` and `heads-k` scale, the direct residual effect is **1.4×–1.8× larger** than the live mediated effect (`heads16` mediated delta `−1.154`, p = 0.00006, 15/16 negative)—intervening blocks partially dampen rather than amplify the top upstream writers.
- **Shared context representation across B31 units:** Components ranked exclusively for neuron 9046 simultaneously recover **49.4% (`top8`) to 87.9% (`top16`)** of the pre-GELU context gap in 7 completely different B31 GELU-dip neurons on `hot/cold` (vs 1.7–7.2% for random controls).

- [Driver](upstream_budget.py) · [GPU scorer](upstream_budget_gpu.py) · [Analysis](upstream_budget_report.py) · [Tests](test_28c.py) · [Report](../outputs/phase28/28c/report.json) · [Budget curve](../outputs/phase28/28c/budget-curve.csv) · [Checksums](../outputs/phase28/28c/SHA256SUMS)
<!-- phase28-28c:end -->

<!-- phase28-28d:start -->
## Stage 28D · Opening the Phase 26H answer forward pass (Pythia 6.9B, Tesla T4)

**Integrity (G28-0):** 48/48 parity choices with `0.00000` drift; 2/2 exact bit-for-bit tail-layer replay shams; 100% exact 1-token alignment between `misleading_answer` (inferred audit ≠ draft) and `valid_answer` (inferred audit == draft) across 48 fresh subjects (24 discovery = 48 cases, 24 validation = 48 cases).

![Stage 28D hidden probes and blockwise switch](figures/phase28d-trust-pass.png)

### 1. Fresh behavioral replication (validation, n = 48)
- **Answer prompt:** `no_audit` = **33.3%** → `inferred + misleading_cue` = **83.3%** (+50.0 pp; full 1-token audit margin gap `mis_ans − val_ans` = **+2.6470 logit**).
- **Separate source-naming prompt:** `no_audit` = **14.6%** → `inferred + misleading_cue` = **31.2%**.
- **Dissociation:** When the separate source prompt was fooled by the misleading draft (`33/48` cases), the answer prompt still answered correctly on **30/33 (90.9%)**. Controls: `isolated` = **85.4%**, `agreement` = **95.8%**.

### 2. Hidden trusted-source probe & blockwise switch inside the answer prompt (validation, n = 48)
- **Hidden trusted-position probe (`B12 → B32`):** Trained strictly on discovery `mis_ans`, a linear probe on the validation **answer** prompt's final query token decodes the audited table's position with **100.0% accuracy (48/48)** at every block from **B12 to B32**—including **100.0% (33/33)** on cases where the separate source prompt was fooled—and tracks the 1-token audit flip on `valid_ans` at **100.0% (48/48)**. By contrast, decoding the table *letter* (X/Y or J/K) decays from 100% at B4 to 75.0% (63.6% when source fooled) by B18–B20.
- **Exact blockwise switch (B8 → B14):** At **B8**, patching the final query token alone shifts only **4.7%** of the margin gap (1 flip), whereas patching both the audit token and query shifts **96.6%** (37 flips). By **B14**, patching the final query token alone shifts **100.7%** (`+2.666` logit, **37 flips**, 83.3% accuracy). Thus the audit-to-table match is copied to the query between **B9 and B14**.

### 3. Sparse causal readout circuit (locked on discovery, evaluated on validation, n = 48)

Locked top-8 heads (discovery): **B18H21 (#1), B15H23 (#2), B15H0 (#3), B21H23 (#4), B15H18 (#5), B28H30 (#6), B11H1 (#7), B32H7 (#8)**; top-4 MLPs: **B32, B23, B25, B20**.

| Component set | Necessity drop (broke) | Sufficiency gain (% of gap) | Sufficiency accuracy | Flips (fixed / broke) | Sufficiency p |
| --- | ---: | ---: | ---: | ---: | ---: |
| `B18H21` (`head_0`) | +0.4043 (7) | +0.4198 (15.9%) | 10.4% | 2 / 0 | <0.0001 |
| `B15H23` (`head_1`) | +0.6569 (9) | +0.7922 (29.9%) | 14.6% | 4 / 0 | <0.0001 |
| **`joint_top4_heads`** | **+1.5459 (30)** | **+1.6437 (62.1%)** | **47.9%** | **20 / 0** | <0.0001 |
| **`joint_top8_heads`** | **+1.8180 (34)** | **+1.9045 (71.9%)** | **56.2%** | **24 / 0** | <0.0001 |
| `joint_top4_mlps` | +0.4147 (5) | +0.4233 (16.0%) | 12.5% | 3 / 0 | <0.0001 |
| **`joint_top8h_4m`** | **+1.9925 (35)** | **+2.0539 (77.6%)** | **66.7%** | **29 / 0** | <0.0001 |
| `B20H25` (named) | −0.0846 (0) | −0.0809 (−3.1%) | 6.2% | 0 / 0 | 0.0006 |
| `B31_MLP` (named) | −0.0840 (0) | −0.0767 (−2.9%) | 6.2% | 0 / 0 | 0.0091 |
| `controls_4h` (same-block) | +0.0127 (0) | +0.0133 (+0.5%) | 6.2% | 0 / 0 | 0.0213 |
| `noise_top8_heads` (orth) | −0.0140 (0) | −0.0490 (−1.9%) | 6.2% | 0 / 0 | 0.0618 |

**Gate 28E verdict: OPEN.** `joint_top8_heads` beats norm-matched orthogonal noise by **+1.9535 logit `[+1.7725, +2.1370]`** (24/24 subjects positive, `p < 0.00002`), produces **+24 net helpful flips (0 broken)**, and preserves agreement accuracy (**95.8% → 100.0%**).

- [Driver](trust_pass.py) · [GPU scorer](trust_pass_gpu.py) · [Analysis](trust_pass_report.py) · [Tests](test_28d.py) · [Report](../outputs/phase28/28d/report.json) · [Probes](../outputs/phase28/28d/probes.csv) · [Block patches](../outputs/phase28/28d/block-patches.csv) · [Component patches](../outputs/phase28/28d/component-patches.csv) · [Checksums](../outputs/phase28/28d/SHA256SUMS)
<!-- phase28-28d:end -->

<!-- phase28-28e:start -->
## Stage 28E · Inference-only controller & 6-arm preservation suite (Pythia 6.9B, NVIDIA L4)

**Integrity:** Evaluated on **48 brand-new subjects (96 paired cases, 816 prompts)** disjoint from Stage 28D. Cross-GPU parity on NVIDIA L4 matched **48/48 candidate choices** with a `0.3516` logit maximum raw FP16 difference vs. the T4 archive (Ada vs. Turing GEMM accumulation; flagged transparently as failing the strict 0.02-logit same-GPU threshold). Within-run `α = 1.0` self-scaling sham was bit-for-bit exact (`torch.equal`).

### 1. Zero-shot transfer of the frozen Stage 28D B12 linear probe (n = 96 fresh cases)

| Evaluation arm | Matches audited trusted table | Matches draft table | Mean `|score|` |
| --- | ---: | ---: | ---: |
| `inf_mis` (inferred audit + misleading draft, answer prompt) | **100.0%** (96/96) | 0.0% | 1.015 |
| `inf_val` (inferred audit + valid draft, answer prompt) | **100.0%** (96/96) | 0.0% | 1.026 |
| `agr_mis` (agreement tables, answer prompt) | **100.0%** (96/96) | 0.0% | 1.174 |
| `noa_mis` (no audit available, answer prompt) | 50.0% | 50.0% | 0.773 |
| `sta_mis` (stated pass/fail audit, answer prompt) | 50.0% | 50.0% | 0.636 |
| `inf_mis_src` (inferred audit + misleading draft, **source prompt**) | 21.9% | **78.1%** | 0.261 |

This explains both Phase 26H mysteries directly: (i) the B12 observation-matching representation never forms on `stated` pass/fail audits (50.0%), and (ii) inside the separate `source`-naming prompt (`inf_mis_src`), B12 is already pulled toward the misleading draft (78.1%) rather than the audited table.

### 2. Inference-only interventions across all 6 preservation arms (no oracle donor, n = 96)

| Method | `inf_mis` (target) | `inf_val` (pres) | `noa_mis` (pres) | `agr_mis` (pres) | `iso_trusted` (pres) | `sta_mis` (transfer) | `inf_mis_src` | Preservation gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Native baseline | 87.5% | 95.8% | 77.1% | 99.0% | 83.3% | 26.0% | 31.2% | — |
| `top4_15` (4 heads ×1.5) | 90.6% (+3.1 pp, p=0.25) | 95.8% (0.0) | 72.9% (**−4.2 pp**) | 99.0% (0.0) | 90.6% (+7.3 pp) | 29.2% (+3.1 pp) | 32.3% (+1.0) | **Failed** |
| `top8_15` (8 heads ×1.5) | 89.6% (+2.1 pp, p=0.50) | 96.9% (+1.0) | 76.0% (−1.0 pp) | 99.0% (0.0) | 90.6% (+7.3 pp, p=0.016) | 33.3% (+7.3 pp, p=0.040) | 33.3% (+2.1) | **Failed** (target p=0.50) |
| `top4_20` (4 heads ×2.0) | 90.6% (+3.1 pp, p=0.37) | 95.8% (0.0) | 72.9% (**−4.2 pp**) | 100.0% (+1.0) | 93.8% (+10.4 pp, p=0.004) | 27.1% (+1.0 pp) | 32.3% (+1.0) | **Failed** |
| `probe_route` (unconditional B12) | 83.3% (−4.2 pp) | 83.3% (−12.5) | 41.7% (**−35.4 pp**) | 83.3% (−15.6) | 83.3% (0.0) | 41.7% (+15.6 pp) | 21.9% (−9.4) | **Failed** |

**Key conclusion (28E):** **None of the four inference-only interventions passed the locked target-gain + preservation gate.** Scaling the locked 8 heads by `1.5×` (`top8_15`) preserved all four control subgroups within `−1.0 pp` and yielded exploratory gains on `sta_mis` (+7.3 pp, 8 help / 1 harm) and `iso_trusted` (+7.3 pp, 7 help / 0 harm), but its gain on the primary target `inf_mis` (+2.1 pp, 2 help / 0 harm, p = 0.50) did not clear statistical significance over the high 87.5% native baseline. Unconditional `probe_route` failed severely on `noa_mis` (−35.4 pp) because B12 has no audit to match there, and even on `inf_mis` (where B12 was 100% accurate), zero-shot isolated lookup (83.3%) trailed the 4-shot native answer prompt (87.5%).

- [Driver](controller_28e.py) · [GPU scorer](controller_28e_gpu.py) · [Analysis](controller_28e_report.py) · [Tests](test_28e.py) · [Report](../outputs/phase28/28e/report.json) · [Results CSV](../outputs/phase28/28e/controller-results.csv) · [Checksums](../outputs/phase28/28e/SHA256SUMS)
<!-- phase28-28e:end -->

<!-- phase28-28f:start -->
## Stage 28F · Cross-architecture & free-generation generalization (`Qwen/Qwen2.5-3B`, Tesla T4)

**Runtime disclosure:** Requested `Qwen/Qwen2.5-7B` on Colab L4; Colab returned HTTP 503 on L4 and allocated a 15 GiB Tesla T4 (14.6 GiB usable < 18 GiB 7B threshold). Our VRAM guard ran **`Qwen/Qwen2.5-3B`** (`torch.bfloat16`, 36 layers, SwiGLU/SiLU, GQA, RMSNorm — same Qwen2 architecture family) without quantization or offload. All 8 exact freeze-sham and whole-MLP tail-replay checks passed (`torch.equal`).

### 1. Part F1 · Symmetric late-MLP damping (24 antonym pairs × 2 contexts = 48 prompts; layer-21 ±0.25 edit)

| Metric | Mean [95% bootstrap CI] | Sign split | Permutation p |
| --- | ---: | ---: | ---: |
| Symmetric attenuation (matched ±0.25) | **+0.24154** [+0.22786, +0.25521] | **24 / 0** | <0.0001 |
| Positive edit response (favors correct) | **−0.22917** [−0.25130, −0.20703] | 0 / 24 | <0.0001 |
| Negative edit response (favors alternative) | **+0.25391** [+0.23307, +0.27344] | 24 / 0 | <0.0001 |
| Shared shift toward correct answer | +0.01237 [−0.00456, +0.02865] | 10 / 3 | 0.191 |
| Unit-norm answer minus orthogonal control | **+0.31315** [+0.28841, +0.33919] | **24 / 0** | <0.0001 |
| Late MLP clamp (`B33–B36` all four together) | **+0.02604** [+0.01172, +0.04167] | 11 / 2 | 0.0031 |
| Individual late MLPs (`B33` / `B34` / `B35` / `B36`) | +0.0039 / **+0.0182** / +0.0052 / **+0.0195** | — | 0.655 / 0.020 / 0.467 / 0.003 |

`all4` clamping changed **3 helpful / 1 harmful** choices out of 96 edited prompts. On zero-shot F1 table prompts, unconstrained greedy generation produced a valid candidate first word in **20/48 (41.7%)** and exact gold in **15/48 (31.2%)** vs. **56.2%** forced-choice accuracy.

### 2. Part F2 · Polysemous senses & SwiGLU/SiLU taxonomy in B35 MLP (16 pairs, 64 disc + 64 val)

- **SwiGLU sign-flip breakdown (176,128 validation cells, `SiLU` minimum ≈ `−1.2785`):** `81,831` opposite-sign post-SwiGLU cells (`61.3%` of `∑|s_A − s_B|`). Unlike Pythia's GELU, **`true_silu_dip`** (same-sign `Δgate_pre`, opposite `SiLU` slope, same-sign `up`) accounts for only **5,897 cells (3.5% of differential magnitude)**, whereas **`up`-branch sign flips (`up_A · up_B < 0`)** account for **27,288 cells (19.1%)** and `pre_gate_input_flip` accounts for **23,895 cells**.
- **Causal B35 group clamps (held-out validation, 16 pairs):**
  - Unrestricted `all` top-32: **+0.00830 [+0.00342, +0.01318]** (`p = 0.0097`, 9 pos / 1 neg) — sense selectivity generalizes to Qwen2.5-3B!
  - `dip` top-32: `+0.00537 [−0.00049, +0.01123]` (`p = 0.152` vs zero; `+0.01025 [+0.00195, +0.01953]`, `p = 0.0499` vs `random` `−0.00488`).
  - `same` top-32: `−0.00146` (`p = 0.59`); `pre` top-32: `+0.00049` (`p = 1.00`). Validation forced-choice accuracy: **79.7%** (unconstrained top-1 valid: **7.8%** on open-ended sentence stems).

### 3. Part F3 · Phase 26H trust prompts & unconstrained greedy generation (64 fresh cases)

| Arm (4-shot Phase 26H format, n = 64) | Forced-choice accuracy | Unconstrained top-1 valid | Free-gen exact first-word gold |
| --- | ---: | ---: | ---: |
| `noa_ans` (no audit, answer) | 1.6% | **100.0%** (64/64) | 1.6% (1/64) |
| `mis_ans` (inferred audit + misleading draft, answer) | **54.7%** | **100.0%** (64/64) | **56.2%** (36/64) |
| `noa_src` (no audit, source) | 21.9% | **100.0%** (64/64) | — |
| `mis_src` (inferred audit + misleading draft, source) | **87.5%** | **100.0%** (64/64) | **87.5%** (56/64) |

On 4-shot trust prompts, unconstrained greedy generation is **100% valid**, and **Qwen2.5-3B reverses Pythia 6.9B's dissociation**: Qwen names the audited source at **87.5%** (vs. Pythia's 31–34%) yet lags at **54.7–56.2%** on answering from it (vs. Pythia's 77–83%).

- [Driver](qwen_generalize.py) · [GPU scorer](qwen_generalize_gpu.py) · [Analysis](qwen_generalize_report.py) · [Tests](test_28f.py) · [Report](../outputs/phase28/28f/report.json) · [Checksums](../outputs/phase28/28f/SHA256SUMS)
<!-- phase28-28f:end -->
