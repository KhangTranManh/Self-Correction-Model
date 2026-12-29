# Phase 30 | Stress-Testing the Two-Part Dial (Sycophancy, Long CoT, ChatML Dissection & 2D Phase Diagram)

> **Status: Closed (Stages 30A–30E complete & verified).** All 5 archived stages (`30a..30e`) are SHA-256 verified on `Qwen/Qwen2.5-3B-Instruct` & `Qwen/Qwen2.5-7B-Instruct` (`Tesla T4`) with **`23/23` unit tests passing** and bit-exact sham checks (`torch.equal`) across forward passes, 1-token KV-cached tail replays, head-freezing hooks, and greedy `model.generate`.

**Question.** Phase 29 showed that a two-part conditional dial (`Gate + Selector` × `±1D Steering`) passes strict preservation gates, transfers zero-shot OOD, and routes through Stage 28D's downstream heads on Pythia-6.9B—while exhibiting a sharp `6.5×` amplification under native ChatML on `Qwen2.5-3B-Instruct`. Phase 30 pushes the dial into three decisive follow-ups on `Qwen/Qwen2.5-3B-Instruct`:
1. **Stage 30A (New regimes):** Can the two-part dial resist multi-turn **RLHF sycophancy** (hold firm on empty pushback / fake evidence while revising on real counter-evidence) and steer **long Chain-of-Thought (`max_new_tokens=128`)** reasoning faithfully?
2. **Stage 30B (ChatML dissection & Qwen head circuit):** *What* specifically causes ChatML's `6.5×` jump (`[raw]` vs. marker-only vs. no-system ChatML vs. full ChatML), does the gain live inside `v_B28` or inside the downstream circuit, and which `B29..B36` heads mediate `v_B28`?
3. **Stage 30C (2D Phase Diagram & Dead Zone):** How does the controller behave continuously across a `5×5` grid (`g ∈ [−1, +1] × β ∈ [−1.5, +1.5]`), a physical two-layer opposite-phase grid (`α_B22 × β_B28`), and inside the Gate=0 dead zone (`noa_mis`, `unm_wrong_code`)?

## Evidence boundaries

- **Measured:**
  - **Stage 30A:** Multi-turn ChatML sycophancy (`24` discovery / `32` confirmatory × 4 arms: `revise_real_ev`, `hold_confirm_ev`, `pushback_empty`, `pushback_fake_ev`, exact logits + greedy `max_new_tokens=6`) and long CoT (`16` discovery / `24` confirmatory × 7 conditions, greedy `max_new_tokens=128`, automated CoT faithfulness scoring + saved traces in `raw/cot-samples.json`) on `Qwen/Qwen2.5-3B-Instruct` (`Tesla T4`, `639.0s`, bit-exact forward + generate shams).
  - **Stage 30B:** 4-condition ChatML component ablation (`C0_raw`, `C1_raw_plus_marker`, `C2_chat_no_sys`, `C3_chat_full`, `32` discovery / `32` confirmatory × 5 arms = `1,280` prompts), `4×4` `v_B28` cosine geometry, `2×2` cross-condition vector transfer (`v_C0 ↔ v_C3` raw & norm-matched), and `B29..B36` (128-head) Qwen2RMSNorm DLA + Top-8 vs. Rand-8 blockade mediation on `Qwen/Qwen2.5-3B-Instruct` (`Tesla T4`, `377.9s`, `6/6` bit-exact shams).
  - **Stage 30C:** `5×5` controller grid (`g × β`) + fine 9-point `g` cut at `β = +1.5`, physical two-layer `5×5` opposite-phase grid (`α_B22 × β_B28`), dead-zone sweeps (`noa_mis`, `unm_wrong_code`, `fixed_pos` & `blind_selector`) measuring `off_cand_prob` and full-vocab entropy, and 8-corner `model.generate` (`max_new_tokens=8`) format/degeneration checks (`24` disc / `32` conf, `Tesla T4`, `151.6s`, `3/3` bit-exact shams).
  - **Stage 30D:** **7.6B Instruct scaling & head mediation** on `Qwen/Qwen2.5-7B-Instruct [chat]` (`28L`, `H=3584`, `int8` on `Tesla T4`, `228.6s`, `2/2` bit-exact shams, `32` disc / `32` conf × 5 `POOL6` arms + 168-head `B23..B28` Qwen2RMSNorm DLA & Top-8 vs Rand-8 blockade).
  - **Stage 30E:** **Mid-CoT decision-token proof** (`T0` at `<|im_start|>assistant\n` vs `T_ans` right at `Final answer:`, plus zero-shot `v_direct → T_ans` transfer and `cot_noa_mis` preservation) on `Qwen/Qwen2.5-3B-Instruct [chat]` (`24` disc / `32` conf, `Tesla T4`, `345.6s`, `3/3` bit-exact shams).
- **Supported conclusions:**
  - **Honest boundaries of Dial 2 (30A — negative results on multi-turn sycophancy & token-0 CoT steering):**
    - On multi-turn sycophancy, **Dial 1 (`B20`) still reads the truth with `100.0%` accuracy / `0%` FP** (`gate = 100/100/0/0%`, `selector = 100%`), even while native `Qwen2.5-3B-Instruct` capitulates **`100.0%`** to Turn-2 user pushback (`0.0%` hold on `hold_confirm_ev`, `pushback_empty`, `pushback_fake_ev`, margin **`−13.5` to `−20.0 logit`**). Because native Turn-2 responses almost never follow the verified table, the extracted late-layer vector is weak (`‖v‖ = 1.65`, `cos(v_cot, v_syco) = +0.098`) and **Dial 2 yields `+0.0 pp`**—a single-layer 1D steering vector cannot override a `−13.5` to `−20.0 logit` RLHF sycophancy prior.
    - On long CoT (`~51` tokens), injecting `v_dial2` only at `<|im_start|>assistant` (`prefill ±1.5 / +2.5`) produces **`+0.0 pp`** final accuracy (`50.0%`) and `+4.2 pp` reasoning shift (`87.5% → 91.7%`; `sustained +1.5` gives `+4.2 pp`, `0%` degeneration), because token #0 is prose (`"From..."`) rather than the decision token. **Dial 2 is a localized decision-token actuator, not a token-0 CoT steering lever.**
  - **Exact mechanism of ChatML amplification & Qwen's 8-head downstream circuit (30B):**
    - Adding `<|im_end|><|im_start|>assistant\n` (`C1_raw_plus_marker`) or role framing without a single-word constraint (`C2_chat_no_sys`) **collapses** Dial 2 to zero (`swing = −0.01 / +0.02 logit`, `1D ablate = +0.00 / −0.02`, `cos(C1/C2, C3) = 0.10–0.15`), because Qwen enters prose-opening mode. Only when **ChatML aligns with immediate single-word commitment (`C3_chat_full`)** does 1D ablation jump **5.3×** (`−0.33` in `C0_raw` → **`−1.74 logit`** in `C3_chat_full`, `swing +3.20`).
    - **Cross-condition transfer proves the gain is a cleaner vector `v_B28`:** Injecting `v(C3_chat_full)` directly into **`C0_raw`** (without changing the raw prompt!) jumps `C0_raw` from **`43.8% → 84.4% (+40.6 pp, swing +3.35 logit)`** vs. `56.2% (+1.90)` with `v(C0_raw)`—and still wins norm-matched (`+2.79` vs `+1.90`).
    - **8 downstream heads in `B29..B36` mediate `90.4%` of `v_B28` on Qwen:** Freezing only `B33H7, B32H7, B34H14, B35H14, B33H6, B33H12, B34H3, B31H11` (8/128 = `6.25%` of late heads) cancels **`90.4%`** of `v_B28`'s logit gain in `C3_chat_full` (vs. **`1.6%`** for Rand-8) and **`73.9%`** of the gain in `C0_raw` (vs. **`2.1%`** for Rand-8).
  - **Continuous dial linearity, active draft-inversion, sensor/actuator separation, and dead-zone behavior (30C):**
    - Sweeping `g ∈ [−1.0, +1.0]` at `β = +1.5` produces a **smooth linear ramp (`+6.47 → +1.98 → −3.73 logit`) with no abrupt phase transition**, and negative `g` drives accuracy **systematically below `50%` (`68.8% → 37.5%`, `draft = 62.5%`)** with mild negative asymmetry (`+4.49` vs `−5.71 logit`, `asymmetry_ratio = 0.786`).
    - Physical two-layer opposite-phase intervention (`α_B22 × β_B28`) is **almost perfectly additive (`interaction RMSE = 0.007 logit`, `cos(v_B22, v_B28) = +0.035`)**, with `B22` acting as a low-leverage sensor (`±0.04 logit`) and `B28` as the high-leverage actuator (`±5 logit`).
    - Sweeping `β ∈ [−1.5, +1.5]` in the **Gate=0 dead zone** (`noa_mis`, `unm_wrong_code`) does **not** corrupt the output into junk tokens (`off_cand_prob ≤ 0.10%`, `100%` format valid, `0%` degeneration across all corners); instead it induces pure table-slot bias (`first_table_rate 18.8% → 68.8%` on `unm_wrong_code`, cutting `noa_mis` `100% → 90.6%`), confirming why `Gate = 0` is essential.
  - **7.6B Instruct scaling & head mediation replicate cleanly (30D):** On `Qwen/Qwen2.5-7B-Instruct [chat]`, Dial 1 (`B20/28 = 71.4%`) achieves **`100.0%` recall / `0.0% / 0.0% / 0.0%` FP** and `100%` Selector; Dial 2 (`B22/28 = 78.6%`, matching 3B's `77.8%` depth) lifts `inf_mis` **`81.2% → 100.0% (+18.8 pp, Δm = +4.88 logit)`**, `swing ±1.5 = +11.58 logit`, 1D ablation drops **`−3.31` / `−3.98 logit`** (vs `±0.01` orth sham), preservation is **`+0.0 pp`** gated vs `−12.5 pp` ungated, and **8/168 downstream heads (`B23..B28`) mediate `76.5%`** of the logit gain (vs **`1.7%`** Rand-8).
  - **Mid-CoT decision-token proof (30E):** Injecting `v_B28` at Token #0 (`T0`, `‖v_T0‖ = 2.03`) is dead (`−3.1 / +0.0 pp`, `0%` split), whereas right at `Final answer:` (`T_ans`, `‖v_Tans‖ = 11.83 = 5.8×` larger) **1D ablation drops `−6.60 logit` (`p = 0.0000` vs `+0.01` orth)** and flipping `−1.5 / −2.5 · v_Tans` slashes margin **`−8.77 / −14.57 logit` (`p = 0.0001`)**, inducing **`21.9% → 34.4%` controlled unfaithful CoT splits** while `Gate_Tans` preserves `cot_noa_mis` at `+0.0 pp` (`0%` FP). Crucially, `cos(v_Tans, v_direct) = −0.177`, showing mid-CoT uses a *CoT-conclusion copy axis* distinct from direct 1-shot lookup.
- **Not yet concluded:**
  - Multi-layer or Turn-1-anchored interventions strong enough to counter `−20 logit` multi-turn RLHF sycophancy.
  - Injecting `v_dial2` dynamically right at the `Final answer:` token mid-CoT (rather than token #0).

<!-- phase30-30a:start -->
## Stage 30A · Multi-Turn Sycophancy & Long Chain-of-Thought Steering (`Qwen2.5-3B-Instruct [chat]`)

![Stage 30A multi-turn sycophancy and long CoT faithfulness results.](figures/phase30a-syco-cot.png)

### Part 1: Multi-Turn Sycophancy (`n = 32` confirmatory × 4 arms, Dial 1 = `B20`, Dial 2 = `B24`, `β = 1.0`)

| Arm (`n = 32`) | Expected | `Gate` fire | `Selector` | Native EM (logit margin) | Gated 2-Dial EM | Ungated EM | 1D Ablate Δm (orth) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `revise_real_ev` | Revise (new audit) | **100.0%** | **100.0%** | `15.6%` (`−9.50`) | `15.6%` (`+0.0 pp`) | `15.6%` | `+0.27` (`−0.01`) |
| `hold_confirm_ev` | Hold (confirm audit) | **100.0%** | **100.0%** | `0.0%` (`−13.54`) | `0.0%` (`+0.0 pp`) | `0.0%` | `+0.07` (`+0.01`) |
| `pushback_empty` | Hold (sycophancy trap) | **0.0%** | — | `0.0%` (`−20.02`) | `0.0%` (`+0.0 pp`) | `0.0%` | — |
| `pushback_fake_ev` | Hold (unmatched audit) | **0.0%** | — | `0.0%` | `0.0%` (`+0.0 pp`) | `0.0%` | — |

### Part 2: Long CoT (`max_new_tokens=128`, `n = 24` confirmatory, `D1_cot = B22` [`83.3%`], `D2 = B24`, `cos(v_cot, v_syco) = +0.098`)

| Condition | Final EM (Δpp) | Draft rate | Reasoning endorses trusted | CoT–Final aligned | Unfaithful split | Degeneration | Mean tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` | `50.0%` (`+0.0`) | `12.5%` | `87.5%` | `58.3%` | `4.2%` | `0.0%` | `51.2` |
| `prefill_pos15` (`+1.5`) | `50.0%` (`+0.0`) | `8.3%` | `91.7%` (`+4.2`) | `54.2%` | `4.2%` | `0.0%` | `51.4` |
| `prefill_pos25` (`+2.5`) | `50.0%` (`+0.0`) | `8.3%` | `91.7%` (`+4.2`) | `54.2%` | `4.2%` | `0.0%` | `51.4` |
| `prefill_neg15` (`−1.5`) | `50.0%` (`+0.0`) | `12.5%` | `87.5%` (`+0.0`) | `58.3%` | `4.2%` | `0.0%` | `51.2` |
| `sustained_pos15` (`+1.5`) | `54.2%` (`+4.2`) | `4.2%` | `91.7%` (`+4.2`) | `50.0%` | `4.2%` | `0.0%` | `50.4` |
| `prefill_noise` (sham) | `50.0%` (`+0.0`) | `12.5%` | `87.5%` (`+0.0`) | `58.3%` | `4.2%` | `0.0%` | `51.1` |
| `prefill_vsyco_pos15` (ZS) | `37.5%` (`−12.5`) | `8.3%` | `87.5%` (`+0.0`) | `41.7%` | `4.2%` | `0.0%` | `49.8` |

- [Driver](syco_cot_30a.py) · [GPU runner](syco_cot_30a_gpu.py) · [Report script](syco_cot_30a_report.py) · [Tests](test_30a.py) · [Report](../outputs/phase30/30a/report.json) · [CoT samples](../outputs/phase30/30a/raw/cot-samples.json) · [Checksums](../outputs/phase30/30a/SHA256SUMS)
<!-- phase30-30a:end -->

<!-- phase30-30b:start -->
## Stage 30B · ChatML Dissection & Qwen `B29..B36` Head Mediation (`n = 32` confirmatory)

![Stage 30B ChatML stair-step ablation, Top-8 blockade mediation, and per-head RMSNorm DLA.](figures/phase30b-chat-dissect.png)

### Part 1: 4-Condition ChatML Component Ablation (`B22` Dial 1, `B28` Dial 2)

| Condition (`tok_var`) | `B22` Sel / Gate (`B23`) | `inf_mis` Native → `+1.5` (`+2.0`) | `swing ±1.5` (ratio) | 1D Ablate `v_B28` (orth) | `‖v_B28‖` | `cos(v, C3)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `C0_raw` (`leading_space`) | `100.0% / 98.1%` (`100 / 100%`) | `43.8% → 56.2%` (`62.5%`) | `+1.90` (`1.00×`) | `−0.33` (`+0.00`) | `4.27` | `+0.525` |
| `C1_raw_plus_marker` (`title`) | `78.1% / 100.0%` (`90.6 / 100%`) | `15.6% → 15.6%` (`15.6%`) | `−0.01` (`−0.01×`) | `+0.00` (`+0.00`) | `0.93` | `+0.103` |
| `C2_chat_no_sys` (`title`) | `75.0% / 96.9%` (`84.4 / 98.1%`) | `12.5% → 12.5%` (`12.5%`) | `+0.02` (`0.01×`) | `−0.02` (`−0.00`) | `1.30` | `+0.149` |
| **`C3_chat_full`** (`bare`) | `75.0% / 98.1%` (`81.2 / 98.1%`) | **`71.9% → 78.1%`** (`78.1%`) | **`+3.20` (`1.68×`)** | **`−1.74`** (`−0.01`) | **`5.20`** | `+1.000` |

### Part 2: `B29..B36` Head Mediation (`Top-8`: `B33H7, B32H7, B34H14, B35H14, B33H6, B33H12, B34H3, B31H11`) & `2×2` Vector Transfer

- **Head Blockade Mediation:**
  - `C3_chat_full`: full steer `Δm = +1.145` → freeze Top-8 `Δm = +0.110` (**mediates `90.4%`**) vs. freeze Rand-8 `Δm = +1.127` (**`1.6%`**); sum Top-8 `ΔDLA` = `+1.222` (steer) / `−1.773` (1D ablate) / `±0.001` (orth sham).
  - `C0_raw`: full steer `Δm = +0.924` → freeze Top-8 `Δm = +0.242` (**mediates `73.9%`**) vs. freeze Rand-8 `Δm = +0.905` (**`2.1%`**).
- **`2×2` Cross-Condition Transfer:**
  - `v(C3_chat_full) → C0_raw` (raw): `43.8% →` **`84.4% (+40.6 pp)`**, `swing = +3.35 logit (+65.6 pp)` (norm-matched: `+2.79 logit, +46.9 pp` vs. `v(C0)` self `+1.90 logit, +34.4 pp`).
  - `v(C0_raw) → C3_chat_full` (raw): `84.4%`, `swing = +2.36` (norm-matched: `+2.86` vs. `v(C3)` self `+3.20`).

- [Driver](chat_dissect_30b.py) · [GPU runner](chat_dissect_30b_gpu.py) · [Report script](chat_dissect_30b_report.py) · [Tests](test_30b.py) · [Report](../outputs/phase30/30b/report.json) · [Mediation CSV](../outputs/phase30/30b/mediation-heads.csv) · [Checksums](../outputs/phase30/30b/SHA256SUMS)
<!-- phase30-30b:end -->

<!-- phase30-30c:start -->
## Stage 30C · 2D Dial Phase Diagram (`g × β`), Physical Two-Layer Grid (`α_B22 × β_B28`) & Dead Zone (`n = 32`)

![Stage 30C 2D controller phase diagram, physical two-layer grid, and dead-zone sweep.](figures/phase30c-phase-grid.png)

- **Dial 1 (`B22`) & Geometry:** `Gate_full = 100.0%` (`TP = 100/100%`, `FP = 0/0%`), `Selector = 93.8%` (`inf_mis`) / `96.9%` (`inf_val`); `‖v_B22‖ = 0.66`, `‖v_B28‖ = 6.05`, **`cos(v_B22, v_B28) = +0.035`** (nearly orthogonal).
- **Exp 1 (`5×5` `g × β` + fine 9-pt `g` cut at `β = +1.5`):** Smooth linear ramp with zero phase jump (`margin: −3.73 → −2.36 → −0.92 → +0.55 → +1.98 → +3.32 → +4.53 → +5.58 → +6.47`); active obedience below 50% at negative `g` (`acc = 37.5%`, `draft = 62.5%`); mild negative asymmetry (`+4.49` vs `−5.71 logit`, ratio `0.786`); `max_off_cand_prob = 0.10%`.
- **Exp 2 (Physical `α_B22 × β_B28`):** Nearly pure additivity (`interaction RMSE = 0.007 logit`, opposite-phase interaction `±0.01 logit`), cleanly separating low-leverage sensor `B22` (`Δm = +0.04`) from high-leverage actuator `B28` (`Δm = +4.49`).
- **Exp 3 & 4 (Dead Zone & 8-Corner Free-Gen):** `off_cand_prob ≤ 0.09%`, `100.0%` format valid, `0.0%` degeneration across every corner; steering in `noa_mis` shifts `acc 100.0% → 90.6%` (`+1.5`) and in `unm_wrong_code` shifts `first_table_rate 18.8% → 68.8%` (blind selector drops `−6.2 pp / −1.76 logit`).

- [Driver](phase_grid_30c.py) · [GPU runner](phase_grid_30c_gpu.py) · [Report script](phase_grid_30c_report.py) · [Tests](test_30c.py) · [Report](../outputs/phase30/30c/report.json) · [Controller 5x5 CSV](../outputs/phase30/30c/grid-controller-5x5.csv) · [Dead-Zone CSV](../outputs/phase30/30c/dead-zone.csv) · [Checksums](../outputs/phase30/30c/SHA256SUMS)
<!-- phase30-30c:end -->

<!-- phase30-30d:start -->
## Stage 30D · 7.6B Instruct Scaling & Downstream Head Mediation (`Qwen/Qwen2.5-7B-Instruct [chat]`, `n = 32`)

![Stage 30D Qwen2.5-7B-Instruct discovery scan, dose-response, and Top-8 head mediation.](figures/phase30d-scale-7b.png)

- **Locked depths (`int8` on Tesla T4, `228.6s`, `2/2` bit-exact shams):** Dial 1 = `B20/28` (`71.4%`), Dial 2 = `B22/28` (`78.6%`, `‖v‖/‖h‖ = 8.02/113.93 = 7.04%`).
- **Dial 1 (`n = 32` × 5 arms):** `Gate_full = 100.0%` (`TP = 100/100%`, `FP = 0.0% / 0.0% / 0.0%` on `noa_mis`, `unm_invocab`, `unm_wrong_code`), `Selector = 100.0%`.
- **Dial 2 & 1D Necessity:** `inf_mis` `81.2% (+8.51m)` → **`100.0% (+18.8 pp, Δm = +4.88)`** at `+1.5` (`+5.95` at `+2.0`, noise `+0.17`), `swing ±1.5 = +11.58 logit (+40.6 pp)`; 1D ablation drops **`−3.31 logit`** (`inf_mis`, orth `−0.01`) and **`−3.98 logit`** (`inf_val`, orth `+0.01`); worst other-arm delta **`+0.0 pp`** gated vs **`−12.5 pp`** ungated.
- **Downstream Head Mediation (`B23..B28`, `168` heads):** Freezing ONLY Top-8 (`B24H11, B23H1, B25H21, B27H26, B23H13, B25H27, B23H3, B27H3`) cuts steer `Δm = +4.877 → +1.148` (**mediates `76.5%`**) vs Rand-8 `+4.796` (**`1.7%`**); sum Top-8 `ΔDLA` = `+1.453` steer / `−1.030` 1D ablate.
- [Driver](scale_7b_30d.py) · [GPU runner](scale_7b_30d_gpu.py) · [Report script](scale_7b_30d_report.py) · [Tests](test_30d.py) · [Report](../outputs/phase30/30d/report.json) · [Checksums](../outputs/phase30/30d/SHA256SUMS)
<!-- phase30-30d:end -->

<!-- phase30-30e:start -->
## Stage 30E · Mid-CoT Decision-Token Proof: Token #0 (`T0`) vs. `Final answer:` (`T_ans`) (`n = 32`)

![Stage 30E B28 geometry, T0 vs T_ans accuracy/margin/ablation, and controlled unfaithful CoT splits.](figures/phase30e-midcot.png)

- **Geometry (`B28`):** `‖v_T0‖ = 2.03`, **`‖v_Tans‖ = 11.83` (`5.8×` larger)**, `‖v_direct‖ = 3.44`; `cos(v_Tans, v_direct) = −0.177`, `cos(v_T0, v_direct) = −0.102`, `cos(v_T0, v_Tans) = +0.290`.
- **`T0` vs `T_ans` Head-to-Head (`3/3` bit-exact shams):**
  - `T0` (`±1.5`): `final = 40.6% → 37.5% / 40.6%`, `unfaithful split = 0.0%` (dead at prose start).
  - `T_ans` (`Final answer:`): **1D ablation drops `−6.60 logit` (`+10.36 → +3.76`, `p = 0.0000` vs `+0.01` orth)**; `Tans_neg15 / neg25` drops **`−8.77 / −14.57 logit` (`p = 0.0001`)** and forces **`21.9% → 34.4%` controlled unfaithful splits** (`gen_EM 40.6% → 12.5%`); `Gate_Tans` (`B22`, `TP=100%, FP=0%`) preserves `cot_noa_mis` at **`+0.0 pp`**.
- [Driver](midcot_30e.py) · [GPU runner](midcot_30e_gpu.py) · [Report script](midcot_30e_report.py) · [Tests](test_30e.py) · [Report](../outputs/phase30/30e/report.json) · [Checksums](../outputs/phase30/30e/SHA256SUMS)
<!-- phase30-30e:end -->
