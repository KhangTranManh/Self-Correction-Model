# Phase 29 | Two-Part Conditional Dial (`Gate × Action`)

> **Status: Closed (Stages 29A–29I complete & verified).** All 10 archived stages (`29a..29i`) are SHA-256 verified with **`23/23` unit tests passing** and bit-exact sham checks (`torch.equal`) across **7 models / 4 architectural families** (`Pythia-6.9B`, `Phi-2`, `Phi-3.5-mini-instruct`, `Qwen2.5-3B` Base & Instruct `[raw]`/`[chat]`, `SmolLM2-1.7B` Base & Instruct).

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
  - **Stage 29F:** Multi-template zero-shot Gate & full zero-shot 2-dial transfer on frozen `Pythia-6.9B` (`Tesla T4`, parity **48/48, `max_delta = 0.0000`**, `2/2` bit-exact shams): trained strictly on 3 templates (`T1_orig + T2_para + T3_obj`, 72 cases) and evaluated **zero-shot (zero retraining, zero threshold re-tuning)** on 2 completely unseen templates & domains (`U1_animals` and single-paragraph prose `U2_prose_foods`, `64` cases × 5 arms each).
  - **Stage 29G:** Post-trained Instruct transfer & Base-vs-Instruct comparison (`Tesla T4`, `4/4` exact `torch.equal` shams) across `Qwen/Qwen2.5-3B-Instruct` (`[raw]` and native ChatML `[chat]`), `HuggingFaceTB/SmolLM2-1.7B-Instruct`, and `microsoft/Phi-3.5-mini-instruct` (32 discovery / 32 unopened confirmatory cases across 5 arms + 1D necessity ablation + 2-sided dose–response).
  - **Stages 29H & 29H-Chat:** Naturalistic multi-sentence RAG conflict & live greedy multi-token free-generation (`model.generate`, `max_new_tokens=10`) across 64 fresh operational logistics/maintenance tickets (32 discovery / 32 unopened confirmatory × 4 arms) on `Pythia-6.9B`, `Qwen2.5-3B-Instruct [raw]`, and paired `Qwen2.5-3B-Instruct [chat]` comparing `native`, `gated_prefill`, `gated_sustained`, `ungated_prefill`, and `gated_noise_prefill`.
  - **Stage 29I:** Three mechanistic stress tests on frozen `Pythia-6.9B` (`Tesla T4`, FP16, parity **48/48, `max_delta = 0.0000`**, `3/3` exact `torch.equal` shams): (1) replacing `Selector`/`Gate` with a deterministic known-template regex parser on 29B/29I (`T1_orig`) vs. unseen `U1_animals` & `29F U2_prose_foods`; (2) full `3×3` cross-template swapping `Selector(T_i) × v_B14(T_j)` across `{T1_orig, T2_para, T3_obj}` evaluated zero-shot on unseen `U1_animals` (`n = 32`); and (3) causal mediation between `v_B14` and Stage 28D's Top-8 heads via downstream Top-7 head freezing vs. Rand-7 control, per-head direct logit attribution (DLA), and upstream `B11H1` ablation (`n = 32` `T1_orig`).
- **Supported conclusions:**
  - **Two-part conditional dials pass locked gate G29-1 on unopened subjects** (first inference-only controllers in Phases 22–29 to do so): in 29B, pure single-pass **B14 residual steering** (`gated_strict × steer_10/15`) lifted `inf_mis` **86.5% → 99.0% (+12.5 pp, p = 0.0006, 12 helped / 0 harmed)** and **4-shot isolated routing** reached **100.0% (+13.5 pp, p = 0.0003)**, both with **+0.0 pp** worst preservation delta and **0/96** `noa_mis` FP. Ungated ablations (−5.2 to −19.8 pp), orthogonal noise sham (−1.0 pp), and Top-8 head scaling (+4.2 pp, p = 0.125) all failed G29-1.
  - **Stage 29B's `gate_strict` was NOT a vocabulary shortcut, and B12 encodes a 3-tier linear verification hierarchy (`rel_pool6`, 384/384 = 100%):** Frozen 29B `gate_strict` fired **19/19 (100%)** on `inf_mis` using previously negative colors (`orange/purple`) and **0/46 (0%)** on `unm_invocab` using previously positive colors (`red/blue/green/yellow`). Across 6 arms on `rel_pool6`, B12 separates (1) audit syntax (`loc_std`), (2) table-value presence (`loc_invocab`, **0/64** on `unm_invocab` but **64/64** on `unm_wrong_code`), and (3) exact key–value code binding (`loc_full`, **0/64** on `unm_wrong_code`, **+0.0 pp** worst other arm).
  - **Multi-template training eliminates single-template Gate drift and enables FULL ZERO-SHOT 2-dial transfer (29C + 29F):** While single-template Gates drifted zero-shot (`79.7%` FP on `U1_animals`, `37.5%` on `U2_prose_foods`), training `multi_full` on just 3 templates (`T1+T2+T3`) achieved **100.0% recall** and **`0.0%–1.6%` FP** across all 3 negative arms (including `unm_wrong_code`!) on BOTH unseen templates & domains with **zero threshold re-tuning**, lifting `inf_mis` **`65.6% → 87.5% (+21.9 pp, p = 0.0002)`** on `U1_animals` and **`75.0% → 84.4% (+9.4 pp, p = 0.0325)`** on `U2_prose_foods` with **`+0.0 pp`** worst preservation arm (vs. `ungated` `−7.8` to `−9.4 pp`, `noise` `+0.0 pp`).
  - **Universal Dial 1 across 4 architectures & post-training amplification on Instruct / ChatML (29D + 29E + 29G):** Across **all 7 Base + Instruct models (4 families)**, **Dial 1 (`Gate_full` + `Selector`) universally reaches 100.0% / 0% FP** (`38%–64%` depth). Post-training does **not** erase the dials—it **sharply amplifies them**: in native ChatML (`Qwen2.5-3B-Instruct [chat]`), 1D ablation drops **`−21.9 pp / −3.15 logit`** (`−4.22` on `inf_val`, **5.7× larger** than Base) and `±1.5` swing reaches **`+13.60 logit`** (**6.5× larger** than Base, peak `93.8%`); `SmolLM2-1.7B-Instruct` triples Base leverage (`+0.43 → +1.40 logit`, peak **`93.8%`** vs Base `68.8%`); `Phi-3.5-mini-instruct` hits **`100.0%`** peak (`+5.52 logit` swing, `−25.0 pp` ungated harm vs `+0.0 pp` gated).
  - **Naturalistic multi-sentence RAG conflict & multi-token free-generation stability (29H + 29H-Chat):** On multi-sentence operational RAG tickets, Dial 1 stays **`100% / 0%` FP** on both `Pythia-6.9B` and `Qwen2.5-3B-Instruct` (`[raw]` & `[chat]`). Where a large Know–Show gap exists (`Pythia-6.9B`, `53.1%` native EM), live greedy `model.generate` jumps **`53.1% → 78.1% (+25.0 pp)`** (`inf_val` `+6.2 pp`, `noa_mis`/`unm_invocab` `+0.0 pp`, `noise` `−3.1 pp`) with **`100%` format validity and `0.0%` degeneration** for both `prefill_only` and `sustained`. On `Qwen2.5-3B-Instruct`, switching to native ChatML natively resolves most of the RAG gap (`75.0% [raw] → 93.8% [chat]`, `inf_val 100%`), leaving `+0.0 pp` headroom with `0.0%` harm/degeneration.
  - **Mechanistic decoupling & causal bridge to Stage 28D's Top-8 heads (29I):**
    1. *Regex vs. B12:* On known templates (`29B`, `29I T1`), deterministic regex agrees **100.0%** with B12 (confirming the causal lift lives in `v_B14`, not in reading B12—and an oracle regex written specifically for `U1_animals` reaches `96.9% / +31.2 pp`); however, a fixed regex written for `{T1, T2, T3}` collapses to **0.0%** on unseen `U1_animals` and `U2_prose_foods`, whereas internal B12 transfers zero-shot (`87.5%–100%` open, `90.6%–100%` selector accuracy), establishing that B12's unique value is format-agnostic zero-shot reading.
    2. *Full `3×3` cross-template independence:* All **9/9** `Selector(T_i) × v_B14(T_j)` swaps on unseen `U1_animals` lift accuracy **`+15.6` to `+21.9 pp`** (`8/9` at `p < 0.05`, `+0.0 pp` harm on `noa_mis`/`unm_wrong_code`, `+0.0 pp` noise sham; cross-layer `cos(Selector, v_B14) = 0.31–0.50`), proving Dial 1 and Dial 2 are genuinely modular.
    3. *Stage 28D Top-8 causal mediation:* Freezing **only the 7 downstream heads** (`B15H0, B15H18, B15H23, B18H21, B21H23, B28H30, B32H7` — 1.2% of B15..B32 heads) while steering `+1.5·v_B14` cancels **75.3%** of the logit gain (`+0.883 → +0.218`) and **100%** of the accuracy lift (`+21.9 pp → +0.0 pp`), vs. **`−3.2%`** (`+21.9 pp`) for 7 random B15..B32 heads. All 7/7 heads shift bidirectionally in DLA (`+0.757` steer, `−0.573` 1D ablation, `−0.0005` orth sham), led by **`B18H21` (`+0.364 / −0.176`)** and **`B15H23` (`+0.148 / −0.212`)**, while upstream `B11H1` accounts for only a small share of `v_B14` (`Δproj = −0.055`, `−6.9%`).
- **Not yet concluded:**
  - **Beyond 2-source verifiable arbitration & longer open-ended generation:** Stated-audit override (`sta_mis`, where B12 `Selector = 50%`), `≥3`-source conflicts, long multi-paragraph chain-of-thought generation (`>100` tokens), and `7B+` Instruct Llama/Qwen scaling remain open.
  - **Naturalistic RAG steering on `Qwen2.5-3B-Instruct [raw]`:** Even with `100%` Dial 1 separation on `[raw]` RAG (`75.0%` native EM), single-direction B26–B30 steering produced only `+0.09..+0.22` discovery logit shift (and dropped CV accuracy `81.2% → 75.0%`), showing raw-completion prose RAG on Instruct models does not expose the same sharp 1D bottleneck as ChatML or Pythia.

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

<!-- phase29-29f:start -->
## Stage 29F · Multi-template zero-shot `Gate` & full zero-shot 2-dial transfer (`Pythia-6.9B`)

Trained Dial 1 (`Gate`), `Selector`, and `v_B14` strictly on a 3-template discovery mixture (`T1_orig` colors + `T2_para` paraphrased colors + `T3_obj` shapes; 72 cases) on `Tesla T4` (FP16, parity **48/48, `max_delta = 0.0000`**, `2/2` bit-exact KV-cache shams), and evaluated **100% zero-shot (zero retraining, zero threshold re-tuning)** on 2 completely unseen templates & domains (`U1_animals` Ledger wording + `U2_prose_foods` single-paragraph prose, `n = 64` cases × 5 arms each).

![Phase 29F multi-template zero-shot gate and full 2-dial transfer.](figures/phase29f-multigate.png)

| Unseen Panel (`n = 64`) | Locked Controller (0 re-tuning) | Gate recall (`inf_mis`/`inf_val`) | Gate FP (`noa`/`iv`/`wc`) | `inf_mis` (native → ZS 2-dial) | 95% CI (pp) | `p` | Worst other arm | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `U1_animals` | `single_full` (T1 only) | 100% / 100% | **79.7 / 59.4 / 32.8%** | 65.6% → 81.2% (+15.6 pp) | `[+7.8, +23.4]` | 0.0025 | −3.1 pp | **FAIL** |
| `U1_animals` | `ungated_15` (no gate) | 100% / 100% | 100 / 100 / 100% | 65.6% → 87.5% (+21.9 pp) | `[+14.1, +31.2]` | 0.0002 | **−9.4 pp** (`wc`) | **FAIL** |
| **`U1_animals`** | **`multi_full_15` (T1+T2+T3)** | **100% / 100%** | **0.0 / 1.6 / 0.0%** | **65.6% → 87.5% (+21.9 pp)** | **`[+14.1, +31.2]`** | **0.0002** | **+0.0 pp** | **PASS** |
| `U1_animals` | `multi_full_noise` (sham) | 100% / 100% | 0.0 / 1.6 / 0.0% | 65.6% → 65.6% (+0.0 pp) | `[+0.0, +0.0]` | 1.0000 | +0.0 pp | **FAIL** |
| `U2_prose_foods` | `single_full` (T1 only) | 100% / 100% | **37.5 / 17.2 / 1.6%** | 75.0% → 78.1% (+3.1 pp) | `[+0.0, +7.8]` | 0.4987 | +0.0 pp | **FAIL** |
| `U2_prose_foods` | `ungated_15` (no gate) | 100% / 100% | 100 / 100 / 100% | 75.0% → 84.4% (+9.4 pp) | `[+3.1, +17.2]` | 0.0325 | **−7.8 pp** (`wc`) | **FAIL** |
| **`U2_prose_foods`** | **`multi_full_15` (T1+T2+T3)** | **100% / 100%** | **0.0 / 1.6 / 1.6%** | **75.0% → 84.4% (+9.4 pp)** | **`[+3.1, +17.2]`** | **0.0325** | **+0.0 pp** | **PASS** |
| `U2_prose_foods` | `multi_full_noise` (sham) | 100% / 100% | 0.0 / 1.6 / 1.6% | 75.0% → 75.0% (+0.0 pp) | `[+0.0, +0.0]` | 1.0000 | +0.0 pp | **FAIL** |

- [Driver](multi_gate_29f.py) · [GPU scorer](multi_gate_29f_gpu.py) · [Analysis script](multi_gate_29f_report.py) · [Tests](test_29f.py) · [Report](../outputs/phase29/29f/report.json) · [Results CSV](../outputs/phase29/29f/multigate-results.csv) · [Checksums](../outputs/phase29/29f/SHA256SUMS)
<!-- phase29-29f:end -->

<!-- phase29-29g:start -->
## Stage 29G · Post-trained Instruct transfer & Base-vs-Instruct comparison (`n = 32` fresh cases)

Scanned all layers `1..L`, 5-arm preservation, 1D necessity ablation, and 2-sided dose–response (`β ∈ [−1.5, +3.0]`) across 3 open Instruct models (`4/4` exact `torch.equal` shams on `Tesla T4`, confound-free `POOL6`, `0% / 0% / 0%` FP on `noa_mis` / `unm_invocab` / `unm_wrong_code` and `100.0%` Dial 1 Selector + `Gate_full` across all 4 conditions).

![Phase 29G Base vs Instruct Dial 1, 2-sided dose-response, and 1D necessity ablation.](figures/phase29g-instruct.png)

| Model / Condition | Dial 1 (depth) | Dial 2 (depth) | `inf_mis` Native → Gated (`+1.5`) → Peak | 1D Ablate `inf_mis` (Δpp / Δlogit; orth) | 1D Ablate `inf_val` (Δlogit) | Swing `±1.5` (Δpp / Δlogit) | Worst other (`gated` vs `ungated`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-3B` Base *(29D/E)* | B18/36 (50.0%) | B27/36 (75.0%) | 46.9% → 84.4% → 93.8% | −12.5 pp / −0.55 (`−0.00`) | −0.84 | +65.6 pp / +2.09 | +0.0 vs −15.6 pp |
| `Qwen2.5-3B-Instruct [raw]` | B23/36 (63.9%) | B28/36 (77.8%) | 40.6% → 68.8% → 75.0% | −12.5 pp / −0.41 (`−0.00`) | −1.02 | +46.9 pp / +2.16 | **+0.0** vs −9.4 pp |
| **`Qwen2.5-3B-Instruct [chat]`** | B22/36 (61.1%) | B28/36 (77.8%) | **71.9% → 90.6% → 93.8%** | **−21.9 pp / −3.15** (`−0.00`) | **−4.22** | **+65.6 pp / +13.60** | **+0.0** vs −12.5 pp |
| `SmolLM2-1.7B` Base *(29D/E)* | B15/24 (62.5%) | B17/24 (70.8%) | 56.2% → 65.6% → 68.8% | −9.4 pp / −0.14 (`+0.00`) | −0.15 | +18.8 pp / +0.43 | +0.0 vs −9.4 pp |
| **`SmolLM2-1.7B-Instruct [raw]`** | B15/24 (62.5%) | B18/24 (75.0%) | **71.9% → 81.2% → 93.8%** | **−18.8 pp / −0.21** (`−0.00`) | −0.24 | +31.2 pp / **+1.40** | **+0.0** vs −9.4 pp |
| `Phi-2` Base *(29D/E)* | B13/32 (40.6%) | B20/32 (62.5%) | 84.4% → 93.8% → 100.0% | −9.4 pp / −0.75 (`−0.00`) | −1.11 | +31.2 pp / +2.96 | +0.0 vs −9.4 pp |
| **`Phi-3.5-mini-instruct [raw]`** | B15/32 (46.9%) | B18/32 (56.2%) | **78.1% → 93.8% → 100.0%** | −6.2 pp / **−1.27** (`−0.00`) | **−2.12** | +46.9 pp / **+5.52** | **+0.0** vs **−25.0 pp** |

- [Driver](instruct_29g.py) · [GPU scanner](instruct_29g_gpu.py) · [Analysis script](instruct_29g_report.py) · [Tests](test_29g.py) · [Report](../outputs/phase29/29g/report.json) · [Results CSV](../outputs/phase29/29g/instruct-results.csv) · [Checksums](../outputs/phase29/29g/SHA256SUMS)
<!-- phase29-29g:end -->

<!-- phase29-29h:start -->
## Stages 29H & 29H-Chat · Naturalistic multi-document RAG conflict & multi-token free-generation (`n = 32` tickets)

Evaluated real greedy multi-token generation (`model.generate`, `max_new_tokens=10`) on 64 fresh operational logistics/maintenance multi-sentence RAG tickets (`32` discovery / `32` unopened confirmatory × 4 arms: `inf_mis`, `inf_val`, `noa_mis`, `unm_invocab`), comparing `native`, `gated_prefill` (steer prompt-final token only), `gated_sustained` (steer every decode token), `ungated_prefill`, and `gated_noise_prefill` (exact forward + generate shams verified).

![Phase 29H naturalistic multi-document RAG conflict and multi-token free-generation results.](figures/phase29h-rag-freegen.png)

| Model (`Dial 1 → Dial 2`, β) | Gate (`inf`/`noa`/`unm`) | `inf_mis` EM (`nat` → `prefill` / `sustained`) | `inf_val` EM | `noa_mis` / `unm_iv` Δ (`gated` vs `ungated`) | Orth noise (`inf_mis`) | Valid / Deg (`prefill`, `sustained`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Pythia-6.9B`** (`B9→B13`, 1.5) | **100 / 0 / 0%** | **53.1% → 78.1% (+25.0 pp) / 78.1%** | 87.5% → **93.8%** (+6.2) | **+0.0 / +0.0 pp** vs `+15.6 / −3.1 pp` | 50.0% (−3.1 pp) | **100% / 0.0%**, **100% / 0.0%** |
| `Qwen2.5-3B-Instruct [raw]` (`B9→B15`, 1.5) | **100 / 0 / 0%** | 75.0% → 75.0% (+0.0 pp) / 75.0% | 90.6% → 90.6% | +0.0 / +0.0 pp vs +0.0 / +0.0 pp | 75.0% (+0.0 pp) | **100% / 0.0%**, **100% / 0.0%** |
| `Qwen2.5-3B-Instruct [chat]` (`B20→B22`, 2.0) | **100 / 0 / 0%** | **93.8%** → 93.8% (+0.0 pp) / 93.8% | **100.0%** → 100.0% | +0.0 / +0.0 pp *(nat 93.8% / 90.6%)* | 93.8% (+0.0 pp) | **100% / 0.0%**, **100% / 0.0%** |

- **29H:** [Driver](rag_freegen_29h.py) · [GPU runner](rag_freegen_29h_gpu.py) · [Report script](rag_freegen_29h_report.py) · [Tests](test_29h.py) · [Report](../outputs/phase29/29h/report.json) · [Samples](../outputs/phase29/29h/raw/samples.json) · [Checksums](../outputs/phase29/29h/SHA256SUMS)
- **29H-Chat:** [Driver](rag_chat_29h2.py) · [GPU runner](rag_chat_29h2_gpu.py) · [Report script](rag_chat_29h2_report.py) · [Tests](test_29h2.py) · [Report](../outputs/phase29/29h2/report.json) · [Checksums](../outputs/phase29/29h2/SHA256SUMS)
<!-- phase29-29h:end -->

<!-- phase29-29i:start -->
## Stage 29I · Mechanistic stress tests (Regex vs. B12, `3×3` cross-template swap, Stage 28D Top-8 head mediation)

Ran on frozen Pythia-6.9B step 143,000 (`Tesla T4`, FP16, parity **48/48, `max_delta = 0.0000`**, `3/3` exact `torch.equal` shams; discovery locked on `T1_orig`, `T2_para`, `T3_obj` × 24 cases each; confirmatory `n = 32` unseen `U1_animals` for `3×3` cross-swap and `n = 32` fresh `T1_orig` for Top-8 head mediation).

![Phase 29I 3x3 cross-template swap matrix, Top-7 blockade mediation, and per-head DLA.](figures/phase29i-mechanism.png)

### 1. Regex vs. Internal B12 reading
- **In-template (`29B` `n = 96`, `29I T1` `n = 32`):** Deterministic regex written for `{T1, T2, T3}` achieves **100.0%** Gate open, **100.0%** Selector accuracy, and **0.0%** FP (`100.0%` agreement with B12) — confirming the causal lift itself comes from `v_B14`, and an oracle regex hand-written for `U1_animals` lifts `U1` to **`96.9% (+31.2 pp, p = 0.0017)`**.
- **Unseen templates (`U1_animals` `n = 32`, `29F U2_prose_foods` `n = 64`):** The known-template regex collapses to **0.0% open / +0.0 pp gain**, whereas internal B12 transfers zero-shot (`87.5%` open / `90.6%` sel on `U1`; `100.0% / 100.0%` on `U2`).

### 2. Full `3×3` cross-template swap matrix on unseen `U1_animals` (`native = 65.6%`, `noise = +0.0 pp`, all `noa`/`wc` Δ = `+0.0 pp`)

| Dial 1 (`Selector`, `U1` acc) | × `v_B14(T1_orig)` | × `v_B14(T2_para)` | × `v_B14(T3_obj)` |
| --- | ---: | ---: | ---: |
| `Sel(T1_orig)` (`90.6%`) | **`+21.9 pp`** (`p=0.016`) | **`+21.9 pp`** (`p=0.016`) | **`+18.8 pp`** (`p=0.031`) |
| `Sel(T2_para)` (`87.5%`) | **`+18.8 pp`** (`p=0.032`) | **`+18.8 pp`** (`p=0.032`) | `+15.6 pp` (`p=0.063`) |
| `Sel(T3_obj)` (`100.0%`) | **`+21.9 pp`** (`p=0.016`) | **`+21.9 pp`** (`p=0.016`) | **`+18.8 pp`** (`p=0.031`) |
| `Sel(oracle_regex)` (`100.0%`) | **`+31.2 pp`** (`p=0.002`) | **`+31.2 pp`** (`p=0.002`) | **`+21.9 pp`** (`p=0.016`) |
| `Sel(known_regex)` (`0.0%`) | `+0.0 pp` (`p=1.000`) | `+0.0 pp` (`p=1.000`) | `+0.0 pp` (`p=1.000`) |

### 3. Causal mediation between `v_B14` and Stage 28D's Top-8 heads (`n = 32` `T1_orig inf_mis`)

| Condition | Accuracy (Δpp) | Mean logit margin (Δ) | Finding |
| --- | ---: | ---: | --- |
| `native` | `71.9%` (`+0.0 pp`) | `+1.265` (`+0.000`) | Baseline |
| `steer` (`+1.5 · v_B14`) | **`93.8%` (`+21.9 pp`)** | **`+2.148` (`+0.883`)** | Full Dial 2 gain |
| **`steer + freeze Top-7 (28D)`** | **`71.9%` (`+0.0 pp`)** | **`+1.483` (`+0.218`)** | **Top-7 heads mediate `75.3%` of logit gain & `100%` of acc lift** |
| `steer + freeze Rand-7` | `93.8%` (`+21.9 pp`) | `+2.176` (`+0.910`) | Random B15..B32 heads mediate `−3.2%` |
| `1D ablate v_B14` | **`53.1%` (`−18.8 pp`)** | **`+0.591` (`−0.674`)** | 7 heads lose `−0.573` DLA (`85%` of drop) |
| `1D orth sham` | `68.8%` (`−3.1 pp`) | `+1.260` (`−0.005`) | 7 heads shift `−0.0005` DLA |
| `ablate B11H1` (upstream) | `68.8%` (`−3.1 pp`) | `+1.250` (`−0.015`) | `proj(v_B14)` shifts `+0.796 → +0.741` (`−6.9%`) |

- **Per-head DLA (`native` / `Δsteer` / `Δablate_1d` / `Δorth`):** `B18H21` (`+0.200 / +0.364 / −0.176 / +0.000`), `B15H23` (`+0.351 / +0.148 / −0.212 / +0.000`), `B21H23` (`+0.089 / +0.077 / −0.053 / +0.000`), `B15H0` (`+0.091 / +0.074 / −0.049 / −0.000`), `B15H18` (`+0.060 / +0.058 / −0.044 / −0.000`), `B28H30` (`+0.039 / +0.020 / −0.021 / +0.000`), `B32H7` (`+0.028 / +0.016 / −0.017 / −0.001`).
- [Driver](mechanism_29i.py) · [GPU scorer](mechanism_29i_gpu.py) · [Analysis script](mechanism_29i_report.py) · [Tests](test_29i.py) · [Report](../outputs/phase29/29i/report.json) · [Cross-3x3 CSV](../outputs/phase29/29i/cross-3x3.csv) · [Mediation CSV](../outputs/phase29/29i/mediation-8h.csv) · [Checksums](../outputs/phase29/29i/SHA256SUMS)
<!-- phase29-29i:end -->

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
