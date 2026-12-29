# Phase 31 | Paper-Hardening Suite (Non-String Reasoning Audits, Prompt/CAST Baselines, Public FaithEval & High-N `Q/K/V` Mediation)

> **Status: Closed (Stages 31A–31C complete & verified).** All 3 archived stages (`31a`, `31b`, `31c`) are SHA-256 verified (`Tesla T4`, FP16) with **`15/15` unit tests passing** and bit-exact sham checks (`torch.equal`) across 1-token KV-cached tail replays, Q/K/V/output sub-circuit hooks, and greedy `model.generate`.

**Question.** Phase 31 directly tests the 6 toughest peer-review challenges against Phases 29–30:
1. **Non-string-match 1-step reasoning audit (`31A`):** When an audit requires 1-step arithmetic or semantic inference (so literal-string regex scores `0.0%`), does mid-layer `B22` solve it internally—and how does our dial compare directly against **Zero-shot, 4-shot Few-shot, CoT verification prompting, and CAST (Lee et al., ICLR 2025)**?
2. **External public context-conflict benchmark (`31B`):** Does our 3-tier relational Gate × 1D Steering work outside synthetic 2-table tasks on the official public **`Salesforce/FaithEval-counterfactual-v1.0`** benchmark (`n = 100` unopened items), vs. **strong prompting**, **CAST (ICLR 2025)**, and an **irrelevant-passage RAG trap (`irrel_context`)**?
3. **High-N (`n = 128`) statistical power & exact `Q / K / V` mechanism (`31C`):** Do the downstream head mediation results replicate at `4×` sample size (`n = 128`, 64 paired subjects) on **both Pythia-6.9B and Qwen2.5-3B-Instruct**, and do those heads read `v_dial2` through **Query (`Q`)**, **Key (`K`)**, or **Value (`V`)**?

## Evidence boundaries

- **Measured:**
  - **Stage 31A (`outputs/phase31/31a`):** `32` discovery / `64` unopened confirmatory cases (32 `arith_1step` + 32 `semantic_1step`, verified zero literal leakage, `exact_string_regex = 0.0%` on 384/384 prompts) comparing `exact_string_regex`, `prompt_zeroshot`, `prompt_fewshot`, `prompt_cot_verify` (`max_new_tokens=96`), `cast_iclr25_fixed`, `cast_cosine_gate_x_sel`, `ours_two_dial`, `noise_orth`, and `ablate_1d` on `Qwen/Qwen2.5-3B-Instruct [chat]` (`567.5s`, `2/2` bit-exact shams).
  - **Stage 31B (`outputs/phase31/31b`):** `40` discovery / `100` unopened confirmatory 4-option items frozen from **`Salesforce/FaithEval-counterfactual-v1.0`** (`dataset_sha256 = 875b3dd93a47285c`) across 3 arms (`cf_conflict`, `no_context`, `irrel_context`) comparing `native`, `prompt_faithful`, `cast_fixed`, `ours_gated_steer`, `ungated_steer`, `gated_noise`, `ablate_1d`, and `ablate_orth` on `Qwen/Qwen2.5-3B-Instruct [chat]` (`600.1s`, `3/3` bit-exact shams).
  - **Stage 31C (`outputs/phase31/31c`):** `24` discovery / **`128` unopened confirmatory `inf_mis` cases** (64 paired subjects) on **both `EleutherAI/pythia-6.9b` (Top-7 vs Rand-7)** and **`Qwen/Qwen2.5-3B-Instruct [chat]` (Top-8 vs Rand-8)** decomposing `freeze_out`, **`freeze_Q`**, **`freeze_K`**, **`freeze_V`**, and `1D ablation` (`604.6s`, `10/10` bit-exact shams).
- **Supported conclusions:**
  - **Honest capability boundary on non-string-match 1-step reasoning (`31A`):** When 1-step arithmetic/semantic inference is required (`exact_string_regex = 0.0%`), `Qwen2.5-3B-Instruct` fails to compute the match internally (`B22 Selector = 46.9%`: `arith 40.6%`, `sem 53.1%`), and **every method stays at chance** (`zeroshot 45.3%`, `fewshot 42.2%`, `CoT 45.3%`, `CAST 45.3%`, `Ours 46.9%`)—confirming Dial 1/2 reads existing mid-layer binding rather than creating new latent reasoning. Even here, `Gate_3tier` still cuts `unm_mismatch` FP by **`60.9 pp` vs CAST** (`39.1%` vs `100.0%`, `p = 0.0000`), while `prompt_cot_verify` degrades `noa_mis` (`78.1% → 65.6%`) and `unm_mismatch` (`56.2% → 34.4%`).
  - **Public `Salesforce/FaithEval` validation vs. Prompting & CAST (`31B`, `n = 100`):** On real public counterfactual QA, `prompt_faithful` (`67.0%, +8.0 pp, +1.81 logit`), `cast_fixed` (`66.0%, +7.0 pp, +1.78 logit`), and `ours_gated_steer` (`66.0%, +7.0 pp, +1.78 logit`, off-cand `0.08%`, vs `gated_noise 59.0% / −0.38 logit`) deliver comparable target faithfulness gains—**but differ dramatically on safety/preservation:**
    - `prompt_faithful` alters **`12%`** of `no_context` answers (`88%` preserved) and **`26%`** of irrelevant-passage answers (`74%` preserved).
    - `cast_fixed` (CAST ICLR 2025 cosine gate) protects `no_context` (`100%`, `0%` FP) but misfires **`100.0%` FP** on `irrel_context`, altering **`19%`** of irrelevant-passage answers (`81%` preserved).
    - **`ours_gated_steer`** (3-tier relational Gate @ `B14` × `v_faith` @ `B24`) preserves **`100.0%`** of `no_context` (`0.0%` FP) **AND `99.0%`** of `irrel_context` (**`2.0%` FP**, beating CAST by `+18 pp` and strong prompting by `+25 pp` on RAG irrelevant-passage safety!).
  - **High-N (`n = 128`) power & Query-exclusive (`Q`) reading mechanism (`31C`):**
    - On **Pythia-6.9B (`n = 128`, 64 subjects):** `steer` lifts **`88.3% → 98.4% (+10.2 pp [+5.5, +15.6], p = 0.0003; Δm = +0.848, p < 1e-4)`**; `1D ablation` drops **`−21.9 pp, Δm = −0.624 (p < 1e-4)`** vs `ablate_orth` `+0.0 pp, +0.001`. Freezing **full Top-7 output** mediates **`72.1% [68.6, 75.9]`** (`acc → 90.6%`), and freezing **ONLY `Q_last` of Top-7** mediates **`70.6% [66.8, 74.5]`** (`97.9%` of total mediation; `acc → 90.6%`), whereas `K_last` = **`−0.9%`**, `V_last` = **`+5.8%`**, `Rand-7 out` = **`+1.2%`**, and `Rand-7 Q` = **`−0.4%`** (`Q_top vs Q_rand`: `extra Δm = +0.602, p < 1e-4`; `extra Δpp = +7.8 pp, p = 0.0017`).
    - On **Qwen2.5-3B-Instruct (`n = 128`, 64 subjects):** `1D ablation` drops **`−7.8 pp, Δm = −1.823 (p < 1e-4)`** vs `ablate_orth` `−0.006`. Freezing **full Top-8 output** mediates **`83.4% [62.3, 93.7]`**, and freezing **ONLY `Q_last` of Top-8** mediates **`78.9% [54.3, 90.2]`** (`94.6%` of total mediation), vs `K_last` = **`−2.7%`** (`p = 0.0062`), `V_last` = **`+2.8%`** (`p = 0.0055`). Thus on **both architectures**, Dial 2 acts strictly as an **attention-routing Query signal (`Q`)** redirecting late retrieval heads!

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
