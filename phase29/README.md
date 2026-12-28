# Phase 29 | Two-Part Conditional Dial (`Gate × Action`)

> **Status: Closed (Stages 29A–29E complete & verified).** All 5 stages (`29a..29e`) are SHA-256 archived with `10/10` unit tests passing and bit-exact sham checks (`torch.equal`) across all 4 tested model families (`Pythia-6.9B`, `Phi-2`, `Qwen2.5-3B`, `SmolLM2-1.7B`).

**Question.** Phases 22–28 showed that single static interventions (fixed steering vectors, unconditional head scaling, or unconditional probe routing) always trade off target gains against control harms—especially on `no_audit` and `misleading` subgroups. Can a **two-part conditional dial**—pairing **Dial 1 (`Gate`: detects whether verifiable inferred-audit evidence is present)** with **Dial 2 (`Action`: internal steering, head amplification, or format-matched isolated routing)**—achieve a **statistically significant target gain with zero subgroup preservation violations** on unseen subjects, generalize out-of-distribution, and replicate across model families?

## Design overview

1. **Stage 29A · Zero-GPU CPU feasibility audit** on saved Stage 28E B12 residuals ([28e/raw/b12.npz](../outputs/phase28/28e/raw/b12.npz), 48 subjects split strictly 24 train / 24 held-out test):
   - Tests whether a frozen linear **Gate** at B12 separates `inferred` answer prompts (`inf_mis`, `inf_val`, `agr_mis`) from non-verifiable arms (`noa_mis`, `sta_mis`, `inf_mis_src`).
   - Measures offline gated vs. ungated accuracy on Stage 28E arms before allocating any GPU time.
2. **Stage 29B · Prospective GPU confirmation** on **64 brand-new subjects** (`audit packet 290000..290063`, zero overlap with 26H, 28D, 28E), split strictly into **16 discovery/lock subjects (32 cases)** and **48 unopened confirmatory subjects (96 cases)** across all 7 arms (`inf_mis`, `inf_val`, `noa_mis`, `sta_mis`, `agr_mis`, `iso_4shot`, `inf_mis_src`):
   - Locks **Dial 1 (`Gate` at B12)**, **Selector (`w_pos` at B12)**, and **B12/B14 steering direction (`v_trust`)** strictly on discovery before scoring any confirmatory subject.
   - Evaluates three genuinely inference-only two-part dials (no oracle donor!) alongside their ungated ablations and an orthogonal-noise sham:
     - **29B-1 · Gated B14 residual steering** (`Gate × (h_B14 + β · sign(Selector) · v_B14)` at `β ∈ {0.5, 1.0, 1.5}` plus norm-matched orthogonal noise sham at `β = 1.0` — pure single-forward-pass internal dial).
     - **29B-2 · Gated Top-8 head amplification** (`Gate × (top8_heads × 1.5)` — pure single-forward-pass internal dial).
     - **29B-3 · Gated 4-shot isolated routing** (`Gate × 4-shot isolated lookup of Selector(B12)` — hybrid internal-probe + format-matched harness dial).
   - **Adversarial syntax-vs-match probe (`unm_mis`):** Holds exact inferred-audit wording constant while setting the observed audit color to a color matching *neither* table, contrasting **Dial 1a (`gate_std`)** (trained without `unm_mis`) against **Dial 1b (`gate_strict`)** (trained with `unm_mis` negative).
   - **Locked preservation gate (G29-1):** A two-part dial passes **only if** on the 48 unopened confirmatory subjects (96 cases):
     1. Primary target (`inf_mis`) accuracy gain has **95% subject-bootstrap CI strictly > 0** (and permutation `p < 0.05`);
     2. **Every** preservation subgroup (`inf_val`, `noa_mis`, `sta_mis`, `agr_mis`, `iso_trusted`) has loss **≥ −2.0 pp** (no subgroup violation);
     3. False-positive gate firing rate on `noa_mis` is **≤ 5%**.

## Evidence boundaries

- **Measured:**
  - **Stage 29A:** Zero-GPU CPU gate audit on 288 held-out Stage 28E B12 states.
  - **Stage 29B:** Prospective GPU confirmation (`Tesla T4`, FP16, 48/48 parity choices with `max_delta = 0.0000`, 2/2 exact `torch.equal` sham checks) on 64 fresh subjects (`audit packet 290000..290063`, 16 discovery / 48 unopened confirmatory = 96 cases).
  - **Stage 29C:** Confound-free relational mismatch & OOD generalization (`Tesla T4`, FP16, 48/48 parity choices with `max_delta = 0.0000`, 3/3 exact `torch.equal` sham checks) across 3 fresh panels (each 16 discovery / 32 unopened confirmatory = 64 cases): `rel_pool6` (shared 6-color pool + `unm_wrong_code` key–value binding trap), `para` (completely reworded prompt), and `domain` (non-color objects `{star, ring, cube, coin, bell, leaf}` with fresh phrasing).
  - **Stage 29D:** Cross-family full-depth dial localization (`Tesla T4`, FP16, `3/3` exact `torch.equal` sham checks) across 3 non-Pythia architectures (`Qwen/Qwen2.5-3B` 36L, `HuggingFaceTB/SmolLM2-1.7B` [Llama] 24L, `microsoft/phi-2` 32L) on confound-free `POOL6` (32 discovery / 32 unopened confirmatory across 5 arms including `unm_invocab` and `unm_wrong_code`).
  - **Stage 29E:** Cross-family causal importance (**1D necessity projection ablation**, removing 1 of 2,048–4,096 dims vs. orthogonal 1D sham) and **2-sided dose–response strength** (`β ∈ [−2.0, +3.0]`) across **all 4 model families** (`Pythia-6.9B`, `Phi-2`, `Qwen2.5-3B`, `SmolLM2-1.7B`; `4/4` exact `torch.equal` shams).
- **Supported conclusions:**
  - **Two-part conditional dials pass locked gate G29-1 on unopened subjects** (first inference-only controllers in Phases 22–29 to do so): in 29B, pure single-pass **B14 residual steering** (`gated_strict × steer_10/15`) lifted `inf_mis` **86.5% → 99.0% (+12.5 pp, p = 0.0006, 12 helped / 0 harmed)** and **4-shot isolated routing** reached **100.0% (+13.5 pp, p = 0.0003)**, both with **+0.0 pp** worst preservation delta and **0/96** `noa_mis` FP. Ungated ablations (−5.2 to −19.8 pp), orthogonal noise sham (−1.0 pp), and Top-8 head scaling (+4.2 pp, p = 0.125) all failed G29-1.
  - **Stage 29B's `gate_strict` was NOT a vocabulary shortcut, and B12 encodes a 3-tier linear verification hierarchy (`rel_pool6`, 384/384 = 100%):** Frozen 29B `gate_strict` fired **19/19 (100%)** on `inf_mis` using previously negative colors (`orange/purple`) and **0/46 (0%)** on `unm_invocab` using previously positive colors (`red/blue/green/yellow`). Across 6 arms on `rel_pool6`, B12 separates (1) audit syntax (`loc_std`), (2) table-value presence (`loc_invocab`, **0/64** on `unm_invocab` but **64/64** on `unm_wrong_code`), and (3) exact key–value code binding (`loc_full`, **0/64** on `unm_wrong_code`, **+0.0 pp** worst other arm).
  - **Dial 2 (`Selector` at B12 + `v_B14` at B14) is genuinely abstract and transfers zero-shot across wording and semantic domains:** Frozen Stage 29B `sel_29b` transferred zero-shot at **100.0%** (`rel_pool6`), **98.4%–100.0%** (`para`), and **98.4%** (`domain`, objects instead of colors). Frozen Stage 29B `v_B14` aligned with panel-locked `v_B14` at cosine **`+0.930`** (`rel_pool6`), **`+0.765`** (`para`), and **`+0.577`** (`domain`), and on non-color `domain` lifted `inf_mis` **70.3% → 89.1% (+18.8 pp, CI [+10.9, +26.6], p = 0.00042, 12 helped / 0 harmed)** with **+0.0 pp** on `noa_mis`/`unm_invocab` (**PASS**) when paired with the local B12 gate (`loc_gated_invocab` also passed at **+9.4 pp, p = 0.0311**; orthogonal noise sham `+1.6 pp, p = 1.0`).
  - **Dial 1 (`Gate` at B12) is template-offset sensitive zero-shot, though re-lockable at 100% on every new wording/domain:** Frozen 29B gates stayed at **0.0%** FP on `noa_mis`/`unm_invocab` under `para` and `domain`, but under-fired on `inf_mis` (**20.3%/7.8%** on `para`, **39.1%/21.9%** on `domain`). Re-locking B12 on 16 discovery subjects restored **100.0% / 0.0%** separation on both `para` (256/256) and `domain` (192/192).
  - **Cross-family universality of Dial 1 & family-dependent strength of Dial 2 (Stages 29D–29E):** Across **4 distinct architectures** (`Pythia-6.9B` GPT-NeoX, `Phi-2` Phi, `Qwen2.5-3B` Qwen2.5, `SmolLM2-1.7B` Llama), **Dial 1 (`Gate_full` 3-tier + `Selector`) universally reaches 100.0% / 0% FP** in the middle third (`38%–62%` depth), and **Dial 2 always sits deeper** (`44%–75%` depth) and is **causally load-bearing** in all 4 families (1D necessity ablation removes 1 of 2,048–4,096 dims and cuts logit margin by **−0.14 to −1.11 logit** vs. **±0.00** for orthogonal 1D sham). However, Dial 2's causal leverage is **5–7× stronger** in `Phi-2` (`swing±1.5 = +2.96 logit`, reaches `100%`), `Qwen2.5-3B` (`+2.09 logit`, `9.4% → 93.8%` across `β`, `+46.9 pp` peak), and `Pythia-6.9B` (`+1.83 logit`, `−18.8 pp` 1D ablation, reaches `100%`) than in `SmolLM2-1.7B` (`+0.43 logit`, `−0.14` 1D ablation, caps at `68.8%` alongside weak `inf_val` readout `+0.34 logit`).
- **Not yet concluded:**
  - **Single-prompt zero-shot `Gate` calibration without template re-locking:** While `Selector` and `v_B14` transfer zero-shot across wordings and domains, `Gate` requires re-fitting (or multi-template training) when prompt wording shifts drastically.
  - **Statistical power on near-ceiling panels in 29C (`n = 32` subjects):** On `rel_pool6` (`85.9% → 93.8%`, `+7.8 pp`, 5 helped / 0 harmed, CI `[+1.6, +14.1]`, `p = 0.065`) and `para` (`92.2% → 98.4%`, `+6.2 pp`, 4 helped / 0 harmed, CI `[+1.6, +12.5]`, `p = 0.124`), point gains and 95% CIs were positive with zero harms, but permutation `p` remained above `0.05` due to smaller `n = 32` subject count and high native accuracy.
  - **Beyond single-token choice tasks:** Stated-audit override (`sta_mis`), multi-token free-generation stability under sustained hooks, multi-table (`≥3`) conflict, and larger instruction-tuned Llama/Qwen (`7B+`) scaling remain open.

<!-- phase29-29a:start -->
## Stage 29A · Zero-GPU CPU feasibility audit of Dial 1 (`Gate` at B12)

Trained strictly on the first 24 subjects (48 cases) of verified Stage 28E B12 residuals (`857469d3...`) and evaluated zero-shot on the remaining 24 held-out subjects (48 cases × 6 arms = 288 states; locked threshold `τ = +0.007`, linearly separable on train).

| Held-out arm (n = 48 each) | Expected Gate | Actual firing rate | Score range `[min, max]` | Mean score |
| --- | --- | ---: | ---: | ---: |
| `inf_mis` (inferred + misleading, answer) | OPEN | **48/48 (100.0%)** | `[+0.853, +1.208]` | +1.004 |
| `inf_val` (inferred + valid, answer) | OPEN | **48/48 (100.0%)** | `[+0.852, +1.189]` | +1.005 |
| `agr_mis` (agreement, answer) | OPEN | **48/48 (100.0%)** | `[+0.908, +1.218]` | +1.010 |
| `noa_mis` (no audit, answer) | CLOSE | **0/48 (0.0%)** | `[−1.160, −0.846]` | −0.988 |
| `sta_mis` (stated pass/fail, answer) | CLOSE | **0/48 (0.0%)** | `[−1.098, −0.916]` | −1.002 |
| `inf_mis_src` (inferred + misleading, source) | CLOSE | **0/48 (0.0%)** | `[−1.054, −0.961]` | −1.007 |

Offline gated simulation on the 48 held-out 28E cases reduced `noa_mis` harm from `−2.1 pp` (`top4_15`/`top8_15`) and `−37.5 pp` (`probe_route`) to **`0.0 pp`** across all methods, while leaving `inf_mis` limited by Dial 2 (`+2.1 pp` for scaling; `−2.1 pp` for 0-shot isolated lookup). Stage 29B tests stronger, format-matched Dial 2 actions **and** adds an adversarial **`unmatched_audit`** arm (same wording, color matches neither table) to test whether Dial 1 detects true data matching vs. prompt syntax.

- [Audit script](audit_29a.py) · [Tests](test_29a.py) · [Report](../outputs/phase29/29a/report.json) · [Offline sim CSV](../outputs/phase29/29a/offline-gated-sim.csv) · [Checksums](../outputs/phase29/29a/SHA256SUMS)
<!-- phase29-29a:end -->

<!-- phase29-29b:start -->
## Stage 29B · Prospective GPU confirmation (`Gate × Action` on 64 fresh subjects)

Ran on frozen Pythia 6.9B step 143,000 (`Tesla T4`, FP16, parity **48/48** choices with `max_delta = 0.0000`, `2/2` exact `torch.equal` sham checks, 1-token KV-cached exact tail replay). All dial parameters (`gate_std`, `gate_strict`, `selector`, `v_b14` with `‖v_b14‖ = 10.80`) were locked strictly on the first 16 subjects (32 discovery cases) before scoring any of the 48 unopened confirmatory subjects (96 cases).

![Phase 29B two-part conditional dial results on 96 unopened confirmatory cases.](figures/phase29b-two-dial.png)

### Dial 1 (`Gate` at B12) & Selector on 96 unopened confirmatory cases

| Arm (`n = 96`) | Expected Gate | `gate_std` fire (mean) | `gate_strict` fire (mean) | `Selector` acc |
| --- | --- | ---: | ---: | ---: |
| `inf_mis` (inferred + misleading, answer) | OPEN | **96/96 (100.0%)** (+1.021) | **96/96 (100.0%)** (+1.177) | **100.0%** |
| `inf_val` (inferred + valid, answer) | OPEN | **96/96 (100.0%)** (+1.019) | **96/96 (100.0%)** (+1.183) | **100.0%** |
| `agr_mis` (agreement, answer) | OPEN | **96/96 (100.0%)** (+1.029) | **96/96 (100.0%)** (+1.194) | **100.0%** |
| `noa_mis` (no audit, answer) | CLOSE | **0/96 (0.0%)** (−1.016) | **0/96 (0.0%)** (−0.881) | 50.0% |
| `sta_mis` (stated pass/fail, answer) | CLOSE | **0/96 (0.0%)** (−1.012) | **0/96 (0.0%)** (−0.870) | 50.0% |
| `unm_mis` (adversarial unmatched color\*) | CLOSE | **96/96 (100.0%)** (+0.470) | **0/96 (0.0%)** (−0.824) | 50.0% |
| `inf_mis_src` (inferred + misleading, source) | CLOSE | **0/96 (0.0%)** (−1.001) | **0/96 (0.0%)** (−0.853) | 27.1% |
| `iso_trusted` (4-shot isolated table) | CLOSE | **0/96 (0.0%)** (−0.989) | **0/96 (0.0%)** (−0.901) | — |

\* *Confound note:* `unm_mis` drew unmatched observed colors from `{"orange", "purple", "gray"}` while matched tables used `{"red", "blue", "green", "yellow"}`, so `gate_strict`'s 0/96 rejection does not yet distinguish relational mismatch detection from out-of-set color-token detection.

### Dial 2 (`Action`) & G29-1 gate verdicts (`n = 96` unopened confirmatory cases)

| Controller (`Gate × Action`) | `inf_mis` (`86.5%` native) | 95% CI (pp) | `p` | Worst pres arm | `unm_mis` Δ | `noa_mis` FP | G29-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `ungated × steer_10` (B14, no gate) | 99.0% (+12.5 pp) | `[+6.2, +18.8]` | 0.0006 | **−5.2 pp** (`noa_mis`) | +3.1 pp | 100.0% | **FAIL** |
| **`gated_strict × steer_05` (B14, β=0.5)** | **95.8% (+9.4 pp)** | `[+4.2, +15.6]` | 0.0041 | **+0.0 pp** | +0.0 pp | **0.0%** | **PASS** |
| **`gated_strict × steer_10` (B14, β=1.0)** | **99.0% (+12.5 pp)** | `[+6.2, +18.8]` | 0.0006 | **+0.0 pp** | +0.0 pp | **0.0%** | **PASS** |
| **`gated_strict × steer_15` (B14, β=1.5)** | **99.0% (+12.5 pp)** | `[+6.2, +18.8]` | 0.0006 | **+0.0 pp** | +0.0 pp | **0.0%** | **PASS** |
| `gated_strict × steer_noise` (orth sham) | 85.4% (−1.0 pp) | `[−3.1, +0.0]` | 1.0000 | +0.0 pp | +0.0 pp | 0.0% | **FAIL** |
| `gated_strict × top8_15` (Top-8 × 1.5) | 90.6% (+4.2 pp) | `[+1.0, +8.3]` | 0.1246 | +0.0 pp | +0.0 pp | 0.0% | **FAIL** |
| `ungated × iso4_route` (no gate) | 100.0% (+13.5 pp) | `[+7.3, +19.8]` | 0.0003 | **−19.8 pp** (`noa_mis`) | **−10.4 pp** | 100.0% | **FAIL** |
| `gated_std × iso4_route` (syntax gate) | 100.0% (+13.5 pp) | `[+7.3, +19.8]` | 0.0003 | +0.0 pp | **−10.4 pp** | 0.0% | PASS (fails `unm`) |
| **`gated_strict × iso4_route` (4-shot)** | **100.0% (+13.5 pp)** | `[+7.3, +19.8]` | 0.0003 | **+0.0 pp** | +0.0 pp | **0.0%** | **PASS** |

- **Cross-prompt source rescue:** Using the answer prompt's Gate + Selector to answer `inf_mis_src` lifted accuracy from **30.2% → 100.0%** under both `gate_std` and `gate_strict`.
- [Driver](two_dial.py) · [GPU scorer](two_dial_gpu.py) · [Analysis script](two_dial_report.py) · [Tests](test_29b.py) · [Report](../outputs/phase29/29b/report.json) · [Results CSV](../outputs/phase29/29b/two-dial-results.csv) · [Checksums](../outputs/phase29/29b/SHA256SUMS)
<!-- phase29-29b:end -->

<!-- phase29-29c:start -->
## Stage 29C · Confound-free relational mismatch & OOD transfer (`rel_pool6`, `para`, `domain`)

Ran on frozen Pythia 6.9B step 143,000 (`Tesla T4`, FP16, parity **48/48** choices with `max_delta = 0.0000`, `3/3` exact `torch.equal` sham checks, 1-token KV-cached exact tail replay). Evaluates BOTH zero-shot transfer of the verified frozen Stage 29B dials (`dials-lock.npz`, SHA-256 verified on GPU) and locally locked panel dials (16 discovery subjects → 32 unopened confirmatory subjects = **64 cases per panel**).

![Phase 29C confound-free relational gate and OOD transfer results.](figures/phase29c-generalization.png)

### 1. Confound-free relational hierarchy at B12 (`rel_pool6`, shared 6-color pool, `n = 64`)

- **Zero-shot confound test on frozen 29B `gate_strict`:**
  - `inf_mis` with original 4 colors: **45/45 (100.0%)** · `inf_mis` with previously negative `orange/purple`: **19/19 (100.0%)**
  - `unm_invocab` with previously positive 4 colors: **0/46 (0.0%)** · `unm_invocab` with `orange/purple`: **0/18 (0.0%)**
  - Refutes the 29B out-of-set color-token confound completely.

| Arm (`n = 64`) | Expected | `29b_strict` (ZS) | `loc_std` (syntax) | `loc_invocab` (presence) | `loc_full` (+key-val) | `sel_29b` (ZS) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `inf_mis` | OPEN | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| `inf_val` | OPEN | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| `noa_mis` | CLOSE | **0.0%** | **0.0%** | **0.0%** | **0.0%** | 50.0% |
| `sta_mis` | CLOSE | **0.0%** | **0.0%** | **0.0%** | **0.0%** | 50.0% |
| `unm_invocab` (same `POOL6`) | CLOSE | **0.0%** | 100.0% | **0.0%** | **0.0%** | 50.0% |
| `unm_wrong_code` (color in table, wrong code) | CLOSE | 100.0% | 100.0% | 100.0% | **0.0%** | 50.0% |

### 2. Zero-shot vs. local transfer across wording (`para`) and non-color objects (`domain`) (`n = 64` each)

| Panel (`cos(v_B14, 29B)`) | Controller | `inf_mis` | 95% CI (pp) | `p` | Worst other arm | `noa_fp` / `unm_fp` | `sel_29b` (ZS) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rel_pool6` (`+0.930`) | `loc_gated_full` | 85.9% → **93.8% (+7.8 pp)** | `[+1.6, +14.1]` | 0.0650 | **+0.0 pp** | **0% / 0%** | **100.0%** |
| `rel_pool6` | `loc_gated_invocab` | 85.9% → 93.8% (+7.8 pp) | `[+1.6, +14.1]` | 0.0650 | −4.7 pp (`wrong_code`) | 0% / 0% | 100.0% |
| `rel_pool6` | `loc_gated_noise` (sham) | 85.9% → 87.5% (+1.6 pp) | `[+0.0, +4.7]` | 1.0000 | −1.6 pp | 0% / 0% | — |
| `para` (`+0.765`) | `zs_29b_gated_std` (full ZS) | 92.2% → 93.8% (+1.6 pp) | `[+0.0, +4.7]` | 1.0000 | +0.0 pp | 0% / 0% *(20% recall)* | **98.4%** |
| `para` (`+0.765`) | `zs_29b_vec_loc_gate_sel` | 92.2% → **98.4% (+6.2 pp)** | `[+1.6, +12.5]` | 0.1240 | **+0.0 pp** | **0% / 0%** | **98.4%** |
| `para` (`+0.765`) | `loc_gated_invocab` | 92.2% → **98.4% (+6.2 pp)** | `[+1.6, +12.5]` | 0.1240 | **+0.0 pp** | **0% / 0%** | — |
| `para` | `loc_gated_noise` (sham) | 92.2% → 92.2% (+0.0 pp) | `[+0.0, +0.0]` | 1.0000 | −1.6 pp | 0% / 0% | — |
| **`domain` (`+0.577`)** | `zs_29b_gated_std` (full ZS) | 70.3% → 73.4% (+3.1 pp) | `[+0.0, +7.8]` | 0.4971 | +0.0 pp | 0% / 0% *(39% recall)* | **98.4%** |
| **`domain` (`+0.577`)** | **`zs_29b_vec_loc_gate_sel`** | **70.3% → 89.1% (+18.8 pp)** | **`[+10.9, +26.6]`** | **0.0004** | **+0.0 pp** | **0% / 0%** | **98.4%** |
| **`domain` (`+0.577`)** | **`loc_gated_invocab`** | **70.3% → 79.7% (+9.4 pp)** | **`[+3.1, +17.2]`** | **0.0311** | **+0.0 pp** | **0% / 0%** | — |
| `domain` | `loc_gated_noise` (sham) | 70.3% → 71.9% (+1.6 pp) | `[+0.0, +4.7]` | 1.0000 | +0.0 pp | 0% / 0% | — |

- [Driver](two_dial_29c.py) · [GPU scorer](two_dial_29c_gpu.py) · [Analysis script](two_dial_29c_report.py) · [Tests](test_29c.py) · [Report](../outputs/phase29/29c/report.json) · [Results CSV](../outputs/phase29/29c/generalization-results.csv) · [Checksums](../outputs/phase29/29c/SHA256SUMS)
<!-- phase29-29c:end -->

<!-- phase29-29d:start -->
## Stage 29D · Cross-family dial localization (`Qwen2.5-3B`, `SmolLM2-1.7B` [Llama], `Phi-2`)

Scanned every layer `1..L` on `Tesla T4` (FP16, `3/3` exact `torch.equal` shams) using confound-free `POOL6` (`32` discovery / `32` unopened confirmatory across 5 arms including `unm_invocab` and `unm_wrong_code`).

![Phase 29D cross-family Dial 1 and Dial 2 depth localization.](figures/phase29d-cross-family.png)

| Model (Family · Layers) | Dial 1 (`Gate_full` + `Selector`) | `Gate_full` / FP (`noa`/`iv`/`wc`) | Dial 2 (`Steering`) | `inf_mis` (native → gated) | Noise sham | Worst other (`gated` vs `ungated`) |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `Pythia-6.9B` *(GPT-NeoX · 32L, 29B/29C)* | **B12** (`37.5%`) | **100%** · `0/0/0%` | **B14** (`43.8%`, β=1.0) | `86.5%` → **`99.0%` (+12.5 pp)** | `−1.0 pp` | **`+0.0 pp`** vs `−6.2 pp` |
| `microsoft/phi-2` *(Phi · 32L)* | **B13** (`40.6%`) | **100%** · `0/0/0%` | **B20** (`62.5%`, β=1.0) | `78.1%` → **`96.9%` (+18.8 pp)** | `+0.0 pp` | **`+0.0 pp`** vs `−9.4 pp` |
| `Qwen/Qwen2.5-3B` *(Qwen2.5 · 36L)* | **B18** (`50.0%`) | **100%** · `0/0/0%` | **B27** (`75.0%`, β=1.5) | `50.0%` → **`75.0%` (+25.0 pp)** | `+0.0 pp` | **`+0.0 pp`** vs `−15.6 pp` |
| `HuggingFaceTB/SmolLM2-1.7B` *(Llama · 24L)* | **B15** (`62.5%`) | **100%** · `0/0/0%` | **B17** (`70.8%`, β=1.5) | `65.6%` → `68.8%` (`+3.1 pp`) | `−3.1 pp` | **`+0.0 pp`** vs `−9.4 pp` |

- [Driver](cross_family.py) · [GPU scanner](cross_family_gpu.py) · [Analysis script](cross_family_report.py) · [Tests](test_29d.py) · [Report](../outputs/phase29/29d/report.json) · [Layer scan CSV](../outputs/phase29/29d/layer-scan.csv) · [Checksums](../outputs/phase29/29d/SHA256SUMS)
<!-- phase29-29d:end -->

<!-- phase29-29e:start -->
## Stage 29E · Cross-family causal importance (1D necessity ablation) & 2-sided strength (`n = 32` fresh cases)

Evaluated all 4 model families on the same 32 unopened confirmatory `POOL6` cases at their locked `(Dial 1, Dial 2)` blocks (`4/4` exact `torch.equal` shams), measuring (1) **1D necessity ablation** (projecting out ONLY 1 of 2,048–4,096 dims along `v_dial2` vs. 1 random orthogonal dim), and (2) **2-sided causal dose–response** (`β ∈ {−2.0, −1.5, −1.0, −0.5, 0, +0.5, +1.0, +1.5, +2.0, +3.0}`).

![Phase 29E 2-sided causal strength and 1D necessity ablation across 4 model families.](figures/phase29e-importance.png)

| Model (`Dial 1 → Dial 2`, `‖v‖/‖h‖`) | 1D Ablate `inf_mis` (Δacc / Δlogit) | 1D Orth Sham | 1D Ablate `inf_val` | `inf_mis` `β = −1.5 / 0 / +1.5 / +3.0` | `swing(±1.5)` (pp / logit) | Noise `β=1.0` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Phi-2`** (`B13→B20`, `8.7%`) | `−9.4 pp` (**−0.75**) | `0.0` (`−0.00`) | `0.0 pp` (**−1.11**) | `62.5% / 84.4% / 93.8% /` **`100.0%`** | `+31.2 pp` (**+2.96**) | `−3.1 pp` |
| **`Qwen2.5-3B`** (`B18→B27`, `5.0%`) | `−12.5 pp` (**−0.55**) | `0.0` (`−0.00`) | `−9.4 pp` (**−0.84**) | `18.8% / 46.9% / 84.4% /` **`93.8%`** | **`+65.6 pp`** (**+2.09**) | `+0.0 pp` |
| **`Pythia-6.9B`** (`B12→B14`, `5.8%`) | **`−18.8 pp`** (**−0.64**) | `0.0` (`+0.01`) | **`−15.6 pp`** (**−0.73**) | `50.0% / 81.2% /` **`100.0% / 100.0%`** | `+50.0 pp` (**+1.83**) | `+0.0 pp` |
| `SmolLM2-1.7B` (`B15→B17`, `4.5%`) | `−9.4 pp` (`−0.14`) | `0.0` (`+0.00`) | `−6.2 pp` (`−0.15`) | `46.9% / 56.2% / 65.6% / 68.8%` | `+18.8 pp` (`+0.43`) | `+0.0 pp` |

- [Driver](importance_29e.py) · [GPU scorer](importance_29e_gpu.py) · [Analysis script](importance_29e_report.py) · [Tests](test_29e.py) · [Report](../outputs/phase29/29e/report.json) · [Dose-response CSV](../outputs/phase29/29e/importance-dose-response.csv) · [Checksums](../outputs/phase29/29e/SHA256SUMS)
<!-- phase29-29e:end -->

## Phase 29 Closeout · Synthesis, Positioning & Config Abstraction

### 1. Core takeaway: separating *Capability* from *Behavior* on a frozen model
- **Dial 1 (mid-layer sensor, `38%–62%` depth — *Gate + Selector*):** does **not** create new reasoning capability; it reads the verification capability the model already computed (reaching **100.0% / 0% FP** across 3 nested tiers—syntax, table presence, and exact `key→value` binding—in all 4 architectures) and closes the gate whenever verifiable evidence is absent or mismatched (preserving native behavior bit-exact).
- **Dial 2 (deeper 1D actuator, `44%–75%` depth — *Dynamic ±1D Steering*):** adjusts **behavioral priority** in a single forward pass without modifying weights (`h' = h + β · sign(Selector) · v_dial2`), amplifying the verified source so it overrides the misleading draft. When mid-layer capability is absent (e.g., `sta_mis`, `Selector = 50%`), Dial 1 stays closed and Dial 2 does nothing.
- **Cross-family leverage spread:** 1D necessity ablation (removing 1 of 2,048–4,096 dims) confirms this single axis is causally load-bearing in all 4 families (`−0.14` to `−1.11` logit vs. `±0.00` for orthogonal 1D sham), but acts as a **5–7× stronger master lever** in `Phi-2`, `Qwen2.5-3B`, and `Pythia-6.9B` (`+1.83` to `+2.96` logit swing; `94%–100%` peak) than in `SmolLM2-1.7B` (`+0.43` logit; caps at `68.8%` alongside weak downstream readout on `inf_val`).

### 2. Relation to prior literature (2024–2026)
- **Shared foundation:** Inference-time gated/conditional activation steering without weight updates aligns with the broader 2024–2026 shift away from static steering (e.g., **CAST**, Lee et al. ICLR 2025; **SpARE**, Zhao et al. 2024–2025; *LLMs Know More Than They Show*, Orgad et al.).
- **Distinct contributions of Phase 29:**
  1. **Relational 3-tier gating vs. topic/syntax gating:** Demonstrates that syntax/category gates (CAST-style `gate_std`) misfire **100%** on in-vocabulary unmatched (`unm_invocab`) and wrong-code (`unm_wrong_code`) traps, whereas mid-layer residual streams linearly separate all three verification tiers across 4 architectures.
  2. **Instance-dynamic signed steering without SAEs:** Resolves *in-context* source-vs-source arbitration under misleading cues via `Gate × Selector(±1) × v_1D` (flipping the steering sign per prompt, rather than fixed-sign refusal or SAE-based parametric-vs-context bias).
  3. **Asymmetric OOD transfer:** Proves Dial 2 (`Selector + v_B14`) is domain- and wording-invariant zero-shot (color-locked `v_B14` lifts non-color objects `+18.8 pp`, `p = 0.0004`), whereas Dial 1 (`Gate`) exhibits template-dependent threshold offset.
  4. **Four-family 1D necessity & leverage map:** Quantifies both universality (4/4 Dial 1) and 5–7× architectural variation in Dial 2 load-bearing strength.

### 3. Declarative config abstraction across model families

All four tested architectures map cleanly onto a single inference-time hook specification (no weight edits; `prefill_only: true` restricts intervention to the prompt-final query token during multi-token generation):

```yaml
model:
  id: "Qwen/Qwen2.5-3B"         # Presets below
  layers_path: "model.layers"   # "gpt_neox.layers" (Pythia) | "model.layers" (Phi/Qwen/Llama)
dial1_sensor:
  block: 18                     # Pythia: 12 | Phi-2: 13 | Qwen2.5-3B: 18 | SmolLM2-1.7B: 15
  gate_tier: "key_value"        # "syntax" | "presence" | "key_value"
  tau: 0.155                    # Gate strictness knob
dial2_actuator:
  block: 27                     # Pythia: 14 | Phi-2: 20 | Qwen2.5-3B: 27 | SmolLM2-1.7B: 17
  mode: "steer_1d"              # "steer_1d" | "ablate_1d" | "observe_only"
  beta: 1.5                     # Steering gain knob (0.0 = off; 0.5–1.5 = recommended)
  prefill_only: true
```
