# Phase 29 | Two-Part Conditional Dial (`Gate × Action`)

**Question.** Phases 22–28 showed that single static interventions (fixed steering vectors, unconditional head scaling, or unconditional probe routing) always trade off target gains against control harms—especially on `no_audit` and `misleading` subgroups. Can a **two-part conditional dial**—pairing **Dial 1 (`Gate`: detects whether verifiable inferred-audit evidence is present)** with **Dial 2 (`Action`: internal steering, head amplification, or format-matched isolated routing)**—achieve a **statistically significant target gain with zero subgroup preservation violations** on unseen subjects?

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

- **Measured:** Stage 29A zero-GPU CPU gate audit on 288 held-out Stage 28E B12 states; Stage 29B prospective GPU confirmation (`Tesla T4`, FP16, 48/48 parity choices with `max_delta = 0.0000`, 2/2 exact `torch.equal` sham checks) on 64 fresh subjects (`audit packet 290000..290063`, 16 discovery lock / 48 unopened confirmatory = 96 cases across 8 arms + 4-shot isolated tables).
- **Supported conclusions:**
  - **Two-part conditional dials pass locked gate G29-1 on unopened subjects** (first inference-only controllers in Phases 22–29 to do so):
    - **Pure single-pass B14 steering (`gated_strict × steer_10` / `steer_15`):** lifts `inf_mis` from **86.5% → 99.0% (+12.5 pp, 95% CI [+6.2, +18.8], p = 0.0006, 12 helped / 0 harmed)** with **+0.0 pp** worst preservation delta across all 5 preservation arms and **0/96 (0.0%)** `noa_mis` gate firing (`steer_05` also passes at **+9.4 pp, p = 0.0041**).
    - **Format-matched 4-shot isolated routing (`gated_strict × iso4_route`):** lifts `inf_mis` from **86.5% → 100.0% (+13.5 pp, 95% CI [+7.3, +19.8], p = 0.0003, 13 helped / 0 harmed)** with **+0.0 pp** worst preservation delta.
    - **Both dials and the exact B14 direction are causally necessary:** Ungated ablations fail G29-1 (`noa_mis` drops **−5.2 to −6.2 pp** for B14 steering and **−19.8 pp** for `iso4_route`); norm-matched orthogonal noise at B14 fails (**−1.0 pp, p = 1.0000**); gated Top-8 head self-scaling (`top8_15`) is safe (**+0.0 pp** preservation) but too weak to clear significance (**+4.2 pp, p = 0.1246**).
    - **Cross-prompt source rescue:** Reading the answer prompt's Gate + Selector lifts `inf_mis_src` from **30.2% → 100.0%**.
- **Not yet concluded:**
  - **In-vocabulary mismatch detection on `unm_mis`:** `gate_std` (never shown `unm_mis`) fired **96/96 (100.0%)** on `unm_mis` (though its mean score dropped more than halfway from `+1.021` to `+0.470` and `selector` dropped from `100.0%` to `50.0%` chance), proving a syntax-trained gate can misfire on unmatched audits. `gate_strict` rejected `unm_mis` **0/96 (0.0%)** (`mean = −0.824`), **but** because `unm_mis` drew unmatched colors from `{"orange", "purple", "gray"}` while matched tables used `{"red", "blue", "green", "yellow"}`, `gate_strict`'s 0/96 rejection does **not** yet separate true relational mismatch detection from out-of-set color-token detection. An in-vocabulary mismatch test (sampling the unmatched color from the same 4-color pool) remains open.
  - **Generalization beyond the tested setup:** Findings are locked to frozen Pythia 6.9B step 143,000 within the 4-shot inferred-audit prompt family; stated-audit override (`sta_mis`, still `27.1%` native), free-generation, paraphrases, and cross-model transfer remain open.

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
