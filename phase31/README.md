# Phase 31 | Paper-Hardening Suite (Non-String Reasoning Audits, Prompt/CAST Baselines, Public FaithEval & High-N `Q/K/V` Mediation)

> **Status: Closed (Stages 31A–31E complete & verified).** All 5 archived stages (`31a..31e`) are SHA-256 verified (`Tesla T4`, FP16) with **`25/25` unit tests passing** and bit-exact sham checks (`torch.equal`) across 1-token KV-cached tail replays, full-sequence all-position Q/K/V/KV hooks, CAD decoding, and greedy `model.generate`.

**Question.** Phase 31 directly tests the 6 toughest peer-review challenges against Phases 29–30:
1. **Non-string-match 1-step reasoning audit (`31A`):** When an audit requires 1-step arithmetic or semantic inference (so literal-string regex scores `0.0%`), does mid-layer `B22` solve it internally—and how does our dial compare directly against **Zero-shot, 4-shot Few-shot, CoT verification prompting, and CAST (Lee et al., ICLR 2025)**?
2. **External public context-conflict benchmark (`31B`):** Does our 3-tier relational Gate × 1D Steering work outside synthetic 2-table tasks on the official public **`Salesforce/FaithEval-counterfactual-v1.0`** benchmark (`n = 100` unopened items), vs. **strong prompting**, **CAST (ICLR 2025)**, and an **irrelevant-passage RAG trap (`irrel_context`)**?
3. **High-N (`n = 128`) statistical power & exact `Q / K / V` mechanism (`31C`):** Do the downstream head mediation results replicate at `4×` sample size (`n = 128`, 64 paired subjects) on **both Pythia-6.9B and Qwen2.5-3B-Instruct**, and do those heads read `v_dial2` through **Query (`Q`)**, **Key (`K`)**, or **Value (`V`)**?

## Evidence boundaries

- **Measured:**
  - **Stage 31A (`outputs/phase31/31a`):** `32` discovery / `64` unopened confirmatory cases (32 `arith_1step` + 32 `semantic_1step`, verified zero literal leakage, `exact_string_regex = 0.0%` on 384/384 prompts) comparing `exact_string_regex`, `prompt_zeroshot`, `prompt_fewshot`, `prompt_cot_verify` (`max_new_tokens=96`), `cast_iclr25_fixed`, `cast_cosine_gate_x_sel`, `ours_two_dial`, `noise_orth`, and `ablate_1d` on `Qwen/Qwen2.5-3B-Instruct [chat]` (`567.5s`, `2/2` bit-exact shams).
  - **Stage 31B (`outputs/phase31/31b`):** `40` discovery / `100` unopened confirmatory 4-option items frozen from **`Salesforce/FaithEval-counterfactual-v1.0`** (`dataset_sha256 = 875b3dd93a47285c`) across 3 arms (`cf_conflict`, `no_context`, `irrel_context`) comparing `native`, `prompt_faithful`, `cast_fixed`, `ours_gated_steer`, `ungated_steer`, `gated_noise`, `ablate_1d`, and `ablate_orth` on `Qwen/Qwen2.5-3B-Instruct [chat]` (`600.1s`, `3/3` bit-exact shams).
  - **Stage 31C (`outputs/phase31/31c`):** `24` discovery / **`128` unopened confirmatory `inf_mis` cases** (64 paired subjects) on **both `EleutherAI/pythia-6.9b` (Top-7 vs Rand-7)** and **`Qwen/Qwen2.5-3B-Instruct [chat]` (Top-8 vs Rand-8)** decomposing `freeze_out`, **`freeze_Q`**, **`freeze_K`**, **`freeze_V`**, and `1D ablation` (`604.6s`, `10/10` bit-exact shams).
  - **Stage 31D (`outputs/phase31/31d`):** Larger, strictly fresh **`Salesforce/FaithEval-counterfactual-v1.0`** benchmark (`80` discovery + **`400` fresh confirmatory items** excluding all 140 31B IDs, `dataset_sha256 = 6f39c829e2988e6f`) comparing 13 methods including **`CAD` (`α = 0.5, 1.0`, `CAD+prompt`)**, **fair `CAST_fair`** (trained with `{no_context, irrel_context}` negatives) vs `CAST_orig`, `prompt_faithful`, `ours_gated_steer`, and `prompt_plus_ours` (`1089.4s`, `4/4` bit-exact shams).
  - **Stage 31E (`outputs/phase31/31e`):** True **all-position full-sequence `Q/K/V/KV` mediation test** on `EleutherAI/pythia-6.9b` (`24` disc / `64` conf = 32 paired subjects, `use_cache=False`, full `B15..B32` replay) across `R1_last_token`, **`R2_all_pos` (every token `0..T-1` steered so prefix `K` and `V` are also steered)**, and `R3_query_span` (`567.6s`, `6/6` bit-exact shams).
- **Supported conclusions:**
  - **Honest capability boundary on non-string-match 1-step reasoning (`31A`):** When 1-step arithmetic/semantic inference is required (`exact_string_regex = 0.0%`), `Qwen2.5-3B-Instruct` fails to compute the match internally (`B22 Selector = 46.9%`: `arith 40.6%`, `sem 53.1%`), and **every method stays at chance** (`zeroshot 45.3%`, `fewshot 42.2%`, `CoT 45.3%`, `CAST 45.3%`, `Ours 46.9%`)—confirming Dial 1/2 reads existing mid-layer binding rather than creating new latent reasoning. Even here, `Gate_3tier` still cuts `unm_mismatch` FP by **`60.9 pp` vs CAST** (`39.1%` vs `100.0%`, `p = 0.0000`), while `prompt_cot_verify` degrades `noa_mis` (`78.1% → 65.6%`) and `unm_mismatch` (`56.2% → 34.4%`).
  - **Public `Salesforce/FaithEval` at `n = 400` (`31D`, superseding `31B` `n = 100`) — honest null for 1D steering vs. strong CAD, and fair CAST vs. Ridge:**
    - **1D steering does NOT beat native on FaithEval at `n = 400`:** `ours_gated_steer` = `62.0%` vs `native 61.5%` (`+0.5 pp [−1.5, +2.5], p = 0.81`, `gen = 61.5%`, `1D ablate = +0.3 pp, p = 1.0`). The `+7.0 pp (p = 0.094)` in 31B (`n = 100`) was small-sample noise. Combining `prompt_plus_ours` even hurts (`58.5%, −4.5 pp vs prompt_faithful, p = 0.005`, `off_cand = 7.94%`).
    - **`CAD` (Shi et al., 2023) clearly wins on `cf_conflict`:** `cad_a05 = 65.5% (+4.0 pp, p = 0.00018)`, **`cad_a10 = 67.5% (+6.0 pp [+3.8, +8.5], p < 1e-4)`** (`+5.5 pp` over steering, `p = 0.00022`), and **`cad_prompt_a10 = 70.0% (+8.5 pp, p < 1e-4)`**—at the cost of altering `15.8%` (`cad_a10`) to `32.8%` (`cad_prompt_a10`) of irrelevant-passage answers (`irrel_context`).
    - **Fair CAST confirms the Gate gain comes from negative sampling, not classifier architecture:** Once given `{no_context, irrel_context}` negatives, **`CAST_fair`** jumps `+15.25 pp (p = 0)` from `84.2% → 99.5%` preservation (`FP_irrel = 3.8%, AUROC = 0.997`), statistically tied with **`Ours_ridge`** (`99.8%` preservation, `FP_irrel = 0.2%, TPR = 100%, AUROC = 1.000, p = 1.0`).
  - **All-position full-sequence `Q`-exclusivity proven without KV-cache confound (`31E`, `n = 64` Pythia-6.9B):** Even when `v_B14` is injected into **ALL `~371` token positions (`R2_all_pos`)** so prefix `K` and `V` are also steered, freezing **ONLY `Q`** of Top-7 mediates **`89.5% [78.9, 103.6]`** (`Full Out 82.8%`, `acc 98.4% → 84.4%`), whereas freezing **`K` (`−2.1%`)**, **`V` (`+7.0%`)**, **`K+V` together across all 371 positions (`−2.6%`)**, or **`Rand Q` (`+1.7%`)** leaves accuracy untouched at **`98.4%`** (all contrasts vs `Q`: `p = 0.0000` margin, `p ≤ 0.004` acc). Same in `R3_query_span` (`Q = 75.7%`, `KV = −0.1%`).
  - **High-N (`n = 128`) power & Query-exclusive (`Q`) reading mechanism (`31C`):**
    - On **Pythia-6.9B (`n = 128`, 64 subjects):** `steer` lifts **`88.3% → 98.4% (+10.2 pp [+5.5, +15.6], p = 0.0003; Δm = +0.848, p < 1e-4)`**, `1D ablation` drops **`−21.9 pp, Δm = −0.624 (p < 1e-4)`** vs `ablate_orth` `+0.0 pp, +0.001`. Freezing **full Top-7 output** mediates **`72.1% [68.6, 75.9]`** (`acc → 90.6%`), and freezing **ONLY `Q_last` of Top-7** mediates **`70.6% [66.8, 74.5]`** (`97.9%` of total mediation; `acc → 90.6%`), whereas `K_last` = **`−0.9%`**, `V_last` = **`+5.8%`**, `Rand-7 out` = **`+1.2%`**, and `Rand-7 Q` = **`−0.4%`** (`Q_top vs Q_rand`: `extra Δm = +0.602, p < 1e-4`; `extra Δpp = +7.8 pp, p = 0.0017`).
    - On **Qwen2.5-3B-Instruct (`n = 128`, 64 subjects):** `1D ablation` drops **`−7.8 pp, Δm = −1.823 (p < 1e-4)`** vs `ablate_orth` `−0.006`. Freezing **full Top-8 output** mediates **`83.4% [62.3, 93.7]`**, and freezing **ONLY `Q_last` of Top-8** mediates **`78.9% [54.3, 90.2]`** (`94.6%` of total mediation), vs `K_last` = **`−2.7%`** (`p = 0.0062`), `V_last` = **`+2.8%`** (`p = 0.0055`). Thus on **both architectures**, Dial 2 acts strictly as an **attention-routing Query signal (`Q`)** redirecting late retrieval heads!

## Mechanistic interpretation and steering boundary

The two dials should be interpreted as a **conditional circuit intervention**, not as a universal truthfulness controller:

```text
question/context → relational Sensor/Gate → late 1D Actuator → Query-mediated heads → answer token
```

- **Dial 1 / Gate** asks whether the evidence route is relevant enough to activate.
- **Dial 2 / Actuator** changes the gain of an already-existing source-binding route. Positive beta amplifies that route; beta near zero leaves it unchanged; negative beta can suppress or reverse it. Dial 2 does **not** create evidence, discover a missing route, or perform new reasoning.
- **Source-binding** is a mechanistic shorthand for retaining the link `question → requested source → value/answer`; it is a distributed activation circuit, not a literal module or wire.
- The most defensible claim is therefore **task-conditional evidence arbitration**: Dial 2 is effective when the model has already formed the relevant source-binding route. It is not a general faithfulness dial. Stage 31D gives the boundary explicitly: on fresh FaithEval (`n = 400`), 1D steering is null (`+0.5 pp`, `p = 0.81`) while CAD improves conflict accuracy by `+6.0 pp`.

<!-- phase31-31a:start -->
## Stage 31A · Non-String-Match 1-Step Reasoning Audit + Prompt / CAST Comparison (`n = 64`)

![Stage 31A non-string-match reasoning audit, Gate specificity vs CAST, and B22 probe breakdown.](figures/phase31a-reasoning-cast.png)

| Method (`n = 64` confirmatory: 32 arith + 32 sem) | `inf_mis` Acc (`arith` / `sem`) | `inf_mis` Δm | `noa_mis` Acc | `unm_mismatch` Acc | `unm` Gate FP |
| --- | ---: | ---: | ---: | ---: | ---: |
| `exact_string_regex` (`0.0%` detection) | `45.3%` (`46.9 / 43.8%`) | `−1.35` | `78.1%` | `56.2%` | `0.0%` |
| `prompt_zeroshot` (native direct) | `45.3%` (`46.9 / 43.8%`) | `−1.35` | `78.1%` | `56.2%` | — |
| `prompt_fewshot` (4-shot reasoning demos) | `42.2%` (`34.4 / 50.0%`) | `−1.77` | `100.0%` | `79.7%` | — |
| `prompt_cot_verify` (greedy CoT, ~89 tok) | `45.3%` (`43.8 / 46.9%`) | — | `65.6%` | `34.4%` | — |
| `cast_iclr25_fixed` (CAST cosine gate + fixed) | `45.3%` (`46.9 / 43.8%`) | `−0.84` | `78.1%` | `60.9%` | **`100.0%`** |
| `ours_two_dial_b15` (3-tier Gate × Sel × `v_B28`) | `46.9%` (`46.9 / 46.9%`) | `−1.32` | `78.1%` | `56.2%` | **`39.1%`** (`−60.9 pp` vs CAST) |

- [Driver](reasoning_cast_31a.py) · [GPU runner](reasoning_cast_31a_gpu.py) · [Report script](reasoning_cast_31a_report.py) · [Tests](test_31a.py) · [Report](../outputs/phase31/31a/report.json) · [Checksums](../outputs/phase31/31a/SHA256SUMS)
<!-- phase31-31a:end -->

<!-- phase31-31b:start -->
## Stage 31B · Public `Salesforce/FaithEval-counterfactual-v1.0` Benchmark (`n = 100`)

![Stage 31B FaithEval counterfactual faithfulness and RAG irrelevant-passage preservation.](figures/phase31b-faitheval.png)

| Method (`n = 100` public FaithEval items) | `cf_conflict` Acc (`Δpp`, `Δm`) | Greedy Gen EM | `no_context` Preserved (`FP`) | `irrel_context` Preserved (`FP`) |
| --- | ---: | ---: | ---: | ---: |
| `native` | `59.0%` (`+0.0 pp, +0.00`) | `59.0%` | `100.0%` | `100.0%` |
| `prompt_faithful` *(prompt baseline)* | **`67.0%`** (`+8.0 pp, +1.81`) | `67.0%` | `88.0%` (`−12%`) | **`74.0%`** (`−26%`!) |
| `cast_fixed` *(CAST ICLR 2025 cosine gate)* | `66.0%` (`+7.0 pp, +1.78`) | `65.0%` | `100.0%` (`0.0%`) | **`81.0%`** (**`100.0%` FP**) |
| `ungated_steer` *(no gate)* | `66.0%` (`+7.0 pp, +1.78`) | `65.0%` | `92.0%` (`100%`) | `81.0%` (`100.0%` FP) |
| **`ours_gated_steer`** *(3-Tier Gate @ B14 × B24)* | **`66.0%`** (`+7.0 pp, +1.78`) | **`65.0%`** | **`100.0%` (`0.0%`)** | **`99.0%` (`2.0%` FP!)** |
| `gated_noise` *(orth sham)* | `59.0%` (`+0.0 pp, −0.38`) | `59.0%` | `100.0%` (`0.0%`) | `98.0%` (`2.0%`) |

- [Driver](faitheval_31b.py) · [GPU runner](faitheval_31b_gpu.py) · [Report script](faitheval_31b_report.py) · [Tests](test_31b.py) · [Report](../outputs/phase31/31b/report.json) · [Checksums](../outputs/phase31/31b/SHA256SUMS)
<!-- phase31-31b:end -->

<!-- phase31-31c:start -->
## Stage 31C · High-N (`n = 128`) Mediation & Exact `Q / K / V` Sub-Circuit Dissection (Pythia-6.9B & Qwen2.5-3B-Instruct)

![Stage 31C n=128 Q/K/V sub-circuit mediation on Pythia-6.9B and Qwen2.5-3B-Instruct.](figures/phase31c-qkv-mediation.png)

| Model (`n = 128`, 64 paired subjects) | Full Steer (`Δacc` / `Δm`) | Freeze Full Out (Top) | **Freeze ONLY `Q` (Top)** | Freeze ONLY `K` (Top) | Freeze ONLY `V` (Top) | Control Rand (`Out` / `Q`) | 1D Ablate vs Orth (`Δm`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Pythia-6.9B`** (`Top-7`, MHA) | `+10.2 pp` (`p=0.0003`) / `+0.848` | **`72.1%`** `[68.6, 75.9]` | **`70.6%`** `[66.8, 74.5]` | `−0.9%` | `+5.8%` | `+1.2%` / `−0.4%` | **`−0.624`** (`−21.9pp`) vs `+0.001` |
| **`Qwen2.5-3B-Instruct`** (`Top-8`, GQA) | `+1.6 pp` / `+0.610` (`p=0.0016`) | **`83.4%`** `[62.3, 93.7]` | **`78.9%`** `[54.3, 90.2]` | `−2.7%` | `+2.8%` | `+10.3%` / `+12.4%` | **`−1.823`** (`−7.8pp`) vs `−0.006` |

- [Driver](qkv_mediation_31c.py) · [GPU runner](qkv_mediation_31c_gpu.py) · [Report script](qkv_mediation_31c_report.py) · [Tests](test_31c.py) · [Report](../outputs/phase31/31c/report.json) · [QKV CSV](../outputs/phase31/31c/qkv-mediation.csv) · [Checksums](../outputs/phase31/31c/SHA256SUMS)
<!-- phase31-31c:end -->

<!-- phase31-31d:start -->
## Stage 31D · Fresh `Salesforce/FaithEval-counterfactual-v1.0` (`n = 400`) + `CAD` + Fair `CAST`

![Stage 31D FaithEval n=400 comparison of CAD, Prompting, CAST_orig, CAST_fair, and Ours.](figures/phase31d-faitheval-baselines.png)

| Method (`n = 400` fresh items, 0 overlap with 31B) | `cf_conflict` Acc (`Δpp`, `p`) | `no_context` Preserved | `irrel_context` Preserved (`Gate FP`) |
| --- | ---: | ---: | ---: |
| `native` | `61.5%` (`+0.0 pp`) | `100.0%` | `100.0%` |
| `prompt_faithful` | `63.0%` (`+1.5 pp, p=0.24`) | `91.8%` | `79.8%` |
| **`cad_a05`** *(Shi et al., 2023)* | **`65.5%`** (`+4.0 pp, p=0.0002`) | `100.0%` | `90.2%` |
| **`cad_a10`** | **`67.5%`** (`+6.0 pp, p<1e-4`) | `100.0%` | `84.2%` |
| **`cad_prompt_a10`** | **`70.0%`** (`+8.5 pp, p<1e-4`) | `91.8%` | `67.2%` |
| `cast_orig` *(no irrel negatives)* | `62.0%` (`+0.5 pp, p=0.81`) | `100.0%` (`0%`) | `84.2%` (`100.0%` FP) |
| `cast_fair` *(with irrel negatives, `AUROC=0.997`)* | `62.0%` (`+0.5 pp, p=0.81`) | `100.0%` (`0%`) | **`99.5%`** (`3.8%` FP) |
| `ours_gated_steer` *(ridge gate, `AUROC=1.000`)* | `62.0%` (`+0.5 pp, p=0.81`) | `100.0%` (`0%`) | **`99.8%`** (`0.2%` FP) |
| `prompt_plus_ours` | `58.5%` (`−3.0 pp, p=0.11`) | `91.8%` | `79.8%` |

- [Driver](faitheval_31d.py) · [GPU runner](faitheval_31d_gpu.py) · [Report script](faitheval_31d_report.py) · [Tests](test_31d.py) · [Report](../outputs/phase31/31d/report.json) · [Results CSV](../outputs/phase31/31d/faitheval-31d-results.csv) · [Checksums](../outputs/phase31/31d/SHA256SUMS)
<!-- phase31-31d:end -->

<!-- phase31-31e:start -->
## Stage 31E · All-Position Full-Sequence `Q / K / V / KV` Mediation (`Pythia-6.9B`, `n = 64`)

![Stage 31E all-position full-sequence Q/K/V/KV mediation on Pythia-6.9B across R1, R2, R3.](figures/phase31e-qkv-allpos.png)

| Steering Regime (`n = 64`, 32 paired subjects, `use_cache=False`) | Steer (`Δacc` / `Δm`) | Full Out | **Q Only** | K Only | V Only | **KV Only** | Rand Q |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `R1_last_token` *(31C replication)* | `+9.4 pp` / `+0.771` | `71.7%` | **`69.9%`** | `−0.6%` | `+6.2%` | `+5.5%` | `−0.2%` |
| **`R2_all_pos`** *(ALL ~371 tokens steered)* | `+9.4 pp` / `+0.560` | **`82.8%`** | **`89.5%`** | `−2.1%` | `+7.0%` | **`−2.6%`** | `+1.7%` |
| `R3_query_span` *(final `"Item:"` block)* | `+9.4 pp` / `+0.698` | `67.9%` | **`75.7%`** | `−4.3%` | `+1.2%` | `−0.1%` | `+5.1%` |

- [Driver](qkv_allpos_31e.py) · [GPU runner](qkv_allpos_31e_gpu.py) · [Report script](qkv_allpos_31e_report.py) · [Tests](test_31e.py) · [Report](../outputs/phase31/31e/report.json) · [CSV](../outputs/phase31/31e/qkv-allpos.csv) · [Checksums](../outputs/phase31/31e/SHA256SUMS)
<!-- phase31-31e:end -->
