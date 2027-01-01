# Phase 31 | Paper-Hardening Suite (Non-String Reasoning Audits, Prompt/CAST Baselines, Public FaithEval & High-N `Q/K/V` Mediation)

> **Status: Closed (Stages 31A–31I + 31D `Gate × CAD` companion complete & verified).** All **10** SHA-256 verified archives in `phase31` (`31a..31i` + `31d_gate_cad`; **25** across `phase29–31`, `Tesla T4`, FP16 / `int8` for `31f`) pass with **`44/44` unit tests** (`90/90` across `phase29–31`) and bit-exact sham checks (`torch.equal`) across 1-token KV-cached tail replays, full-sequence all-position `Q/K/V/KV` hooks (both MHA and GQA post-`repeat_kv`), CAD decoding, and greedy `model.generate`.

**Question.** Phase 31 directly tests the toughest peer-review challenges against Phases 29–30:
1. **Non-string-match 1-step reasoning audit (`31A` on `3B`, `31F` on `7B`):** When an audit requires 1-step arithmetic or semantic inference (so literal-string regex scores `0.0%`), does mid-layer `B22` solve it internally—and how does our dial compare directly against **Zero-shot, 4-shot Few-shot, CoT verification prompting, and CAST (Lee et al., ICLR 2025)** across `3B` and `7B`?
2. **External public context-conflict benchmarks & unified routing (`31B`, `31D` + `Gate × CAD`, `31G`, `31H`):** How do our 3-tier relational Gate, 1D Steering, strong prompting, fair `CAST`, and **`CAD` (Shi et al., 2023)** separate across the two public FaithEval conflict regimes—**context-vs-parametric (`Salesforce/FaithEval-counterfactual-v1.0`, `n = 400`)** vs. **in-context Doc 1 vs. Doc 2 contradiction (`Salesforce/FaithEval-inconsistent-v1.0`, `n = 200`)**—does `31G` hold against a strictly non-duplicate **`consistent_distinct`** control, and can a single **Unified 3-Way Router (`31H`)** dispatch `{Native, Dial 2, CAD}` across all 5 regimes (`n = 600`)?
3. **High-N (`n = 128`) statistical power & exact all-position `Q / K / V / KV` mechanism (`31C`, `31E`, `31I`):** Do the downstream head mediation results replicate at `4×` sample size (`n = 128`, 64 paired subjects) on **both Pythia-6.9B and Qwen2.5-3B-Instruct**, and do those heads read `v_dial2` through **Query (`Q`)**, **Key (`K`)**, or **Value (`V`)**—even under full-sequence all-position steering (`use_cache=False`) on both **Pythia-6.9B MHA (`31E`)** and **Qwen2.5-3B-Instruct GQA (`31I`)**?

## Evidence boundaries

- **Measured:**
  - **Stage 31A (`outputs/phase31/31a`):** `32` discovery / `64` unopened confirmatory cases (32 `arith_1step` + 32 `semantic_1step`, verified zero literal leakage, `exact_string_regex = 0.0%` on 384/384 prompts) comparing `exact_string_regex`, `prompt_zeroshot`, `prompt_fewshot`, `prompt_cot_verify` (`max_new_tokens=96`), `cast_iclr25_fixed`, `cast_cosine_gate_x_sel`, `ours_two_dial`, `noise_orth`, and `ablate_1d` on `Qwen/Qwen2.5-3B-Instruct [chat]` (`567.5s`, `2/2` bit-exact shams).
  - **Stage 31B (`outputs/phase31/31b`):** `40` discovery / `100` unopened confirmatory 4-option items frozen from **`Salesforce/FaithEval-counterfactual-v1.0`** (`dataset_sha256 = 875b3dd93a47285c`) across 3 arms (`cf_conflict`, `no_context`, `irrel_context`) comparing `native`, `prompt_faithful`, `cast_fixed`, `ours_gated_steer`, `ungated_steer`, `gated_noise`, `ablate_1d`, and `ablate_orth` on `Qwen/Qwen2.5-3B-Instruct [chat]` (`600.1s`, `3/3` bit-exact shams).
  - **Stage 31C (`outputs/phase31/31c`):** `24` discovery / **`128` unopened confirmatory `inf_mis` cases** (64 paired subjects) on **both `EleutherAI/pythia-6.9b` (Top-7 vs Rand-7)** and **`Qwen/Qwen2.5-3B-Instruct [chat]` (Top-8 vs Rand-8)** decomposing `freeze_out`, **`freeze_Q`**, **`freeze_K`**, **`freeze_V`**, and `1D ablation` (`604.6s`, `10/10` bit-exact shams).
  - **Stage 31D (`outputs/phase31/31d`):** Larger, strictly fresh **`Salesforce/FaithEval-counterfactual-v1.0`** benchmark (`80` discovery + **`400` fresh confirmatory items** excluding all 140 31B IDs, `dataset_sha256 = 6f39c829e2988e6f`) comparing 13 methods including **`CAD` (`α = 0.5, 1.0`, `CAD+prompt`)**, **fair `CAST_fair`** (trained with `{no_context, irrel_context}` negatives) vs `CAST_orig`, `prompt_faithful`, `ours_gated_steer`, and `prompt_plus_ours` (`1089.4s`, `4/4` bit-exact shams).
  - **Stage 31D Companion (`outputs/phase31/31d_gate_cad`):** Exact offline hybrid composition of Stage 31D's locked gates (`Ours_ridge`, `CAST_fair`, `CAST_orig`) with `CAD` (`cad_a05`, `cad_a10`, `cad_prompt_a10`) on the same `n = 400` fresh `FaithEval-counterfactual` items (`source_sha256 = 246261b5c591f842`).
  - **Stage 31E (`outputs/phase31/31e`):** True **all-position full-sequence `Q/K/V/KV` mediation test** on `EleutherAI/pythia-6.9b` (`24` disc / `64` conf = 32 paired subjects, `use_cache=False`, full `B15..B32` replay) across `R1_last_token`, **`R2_all_pos` (every token `0..T-1` steered so prefix `K` and `V` are also steered)**, and `R3_query_span` (`567.6s`, `6/6` bit-exact shams).
  - **Stage 31F (`outputs/phase31/31f`):** Scaling the identical Stage 31A non-string-match 1-step reasoning audit (`32` disc / `64` conf: 32 `arith_1step` + 32 `semantic_1step`, `exact_string_regex = 0.0%`) to **`Qwen/Qwen2.5-7B-Instruct [chat]`** (`int8`, `Tesla T4`, `380.9s`, `2/2` bit-exact shams) across 5 arms (`inf_mis`, `inf_val`, `noa_mis`, `unm_invocab`, `unm_wrong_code`) comparing `native`, `prompt_zeroshot`, `prompt_fewshot`, `CAST_orig`, `CAST_fair`, `ours_two_dial`, `ungated_steer`, `gated_noise`, `ablate_1d`, and `ablate_orth`.
  - **Stage 31G (`outputs/phase31/31g`):** Public **`Salesforce/FaithEval-inconsistent-v1.0`** in-context contradiction benchmark (`48` discovery / **`200` confirmatory items**, `dataset_sha256 = d3d96c5fa1938084`) on `Qwen/Qwen2.5-3B-Instruct [chat]` (`FP16`, `290.6s`, `4/4` bit-exact shams) across `inconsistent` (two conflicting Document blocks, target `C`), `consistent` (length-matched duplicated Document blocks), and `no_context`, comparing `native`, `prompt_audit`, `cad_a05`, `cad_a10`, `ours_gated_steer`, `ungated_steer`, `cast_fair`, `cast_orig`, `ablate_1d`, `ablate_orth`, `gated_noise`, and `ours_gate_x_cad_a10`.
  - **Stage 31H (`outputs/phase31/31h`):** Two-part control & routing suite on `Qwen/Qwen2.5-3B-Instruct [chat]` (`FP16`, `318.6s`, `2/2` bit-exact shams, `bundle_sha256 = 5c1b804a5017da37`): **(Part A)** replaces duplicated `31G` consistent documents with `248/248` (`100.0%`) verified strictly non-duplicate sentence/clause-reordered + neutrally framed **`consistent_distinct`** documents (`norm_edit_diff` min `0.1022`, mean `0.6794`, max `0.9548`, `answer_preserved = 100.0%`) while retaining `consistent_dup` as an unseen reference arm (`n = 200` confirmatory); **(Part B)** trains a single 3-class Ridge Router (`UnifiedRouter@B24`, 4-fold item-grouped CV on `288` discovery prompts = `48×3` 31D + `48×3` 31G, matching system prompts between Class-0 non-conflict and active conflict arms within each benchmark) to route **`600` unopened pooled confirmatory prompts** (`31D + 31G`) across `{Native, Dial 2, CAD α=1.0}`.
  - **Stage 31I (`outputs/phase31/31i`):** True **all-position full-sequence `Q/K/V/KV` mediation test on GQA** (`Qwen/Qwen2.5-3B-Instruct [chat]`, `36L`, `16` Q heads, `2` KV heads, `head_dim = 128`, `FP16`, `311.6s`, **`7/7` bit-exact shams** `torch.equal`, max abs diff `0.0e+00`) over `n = 64` unopened subjects (mean `T = 361.0`, `use_cache=False`, full `B29..B36` replay) with exact per-head post-`repeat_kv(n_rep=8)` freezing across `R1_last`, **`R2_all_pos`** (all `0..T-1` tokens steered), and `R3_query_span`.
- **Supported conclusions:**
  - **Honest capability boundary on non-string-match 1-step reasoning (`31A` on `3B` & `31F` on `7B`):**
    - On `Qwen2.5-3B-Instruct` (`31A`), when 1-step arithmetic/semantic inference is required (`exact_string_regex = 0.0%`), `B22 Selector` stays at chance (`46.9%`: `arith 40.6%`, `sem 53.1%`), and **every method stays at chance** (`zeroshot 45.3%`, `fewshot 42.2%`, `CoT 45.3%`, `CAST 45.3%`, `Ours 46.9%`), though `Gate_3tier` cuts `unm_mismatch` FP by **`60.9 pp` vs CAST** (`39.1%` vs `100.0%`, `p = 0.0000`).
    - Scaling to **`Qwen2.5-7B-Instruct` (`int8`, `31F`)** unlocks **`semantic_1step` mid-layer sensing** (`B22 Selector = 81.2%` on `inf_mis` / `96.9%` on `inf_val`; `Gate_3tier = 84.4%` Bal5 overall / `90.6%` semantic vs `CAST_fair 67.8%` overall / `71.9%` semantic and `CAST_orig 60.0%`, cutting `unm_invocab` FP by `−39.1 pp` and `unm_wrong_code` FP by `−57.8 pp` vs `CAST_fair`), while **`arith_1step` remains at chance (`50.0%`)** and **Dial 2 1D steering stays `+0.0 pp`** (`56.2%`, `p = 1`) vs **`prompt_fewshot +15.6 pp`** (`71.9%`, `p = 0.0409`; `arith 53.1% / sem 90.6%`). Thus `7B` develops mid-layer semantic verification, but single-direction late steering still does not beat few-shot prompting on 1-step reasoning.
  - **Double dissociation across public FaithEval conflict regimes (`31D` + `Gate × CAD` vs. `31G`):**
    - **Context-vs-parametric conflict (`FaithEval-counterfactual`, `31D` `n = 400`, superseding noisy `31B` `n = 100`) — `CAD` wins, `Ours Gate × CAD` gives `+8.5 pp` with `0.0%` irrelevant-passage flip:** Single-layer 1D steering is null (`ours_gated_steer = 62.0%` vs `native 61.5%`, `+0.5 pp [−1.5, +2.5], p = 0.81`; `prompt_plus_ours = 58.5%`). **`CAD`** clearly wins on `cf_conflict` (`cad_a05 = 65.5% (+4.0 pp)`, `cad_a10 = 67.5% (+6.0 pp, p < 1e-4)`, `cad_prompt_a10 = 70.0% (+8.5 pp, p < 1e-4)`), but ungated `CAD` alters `15.8%` (`cad_a10`) to `32.8%` (`cad_prompt_a10`) of `irrel_context` answers. Composing our locked Dial 1 gate with `CAD` (**`31D Gate × CAD`**) preserves the full **`+8.5 pp`** (`70.0%`, `ours_x_cad_prompt_a10`) and **`+6.0 pp`** (`67.5%`, `ours_x_cad_a10`) `cf_conflict` gains while cutting `irrel_context` flips to **`0.0%`** (`100.0%` preserved vs `67.2%` / `84.2%` ungated, `p < 1e-4`) and keeping `no_context` `100.0%` preserved. Once given `{no_context, irrel_context}` negatives, **`CAST_fair`** jumps `84.2% → 99.5%` preservation (`FP_irrel = 3.8%`, `AUROC = 0.997`), statistically tied with **`Ours_ridge`** (`99.8%`, `FP_irrel = 0.2%`, `AUROC = 1.000`) and also achieving `+6.0 pp` / `0.0%` irrel flip when paired with `cad_a10`.
    - **In-context Doc 1 vs. Doc 2 contradiction (`FaithEval-inconsistent`, `31G` `n = 200`) — `CAD` fails (`+0.0 pp`), `Ours Two-Dial` lifts `13.5% → 99.0% (+85.5 pp)`:** Because both conflicting claims sit inside the context, contrasting context against no-context cannot separate them: **`cad_a10` stays `+0.0 pp`** (`13.5%`, `p = 1`, `Δm = −10.60`), `cad_a05` is `−1.0 pp`, and `ours_gate_x_cad_a10` is `+0.0 pp`. In contrast, **`ours_gated_steer`** (`Ours_ridge@B24 × Dial2@B30`) lifts `inconsistent` accuracy from **`13.5% → 99.0% (+85.5 pp [+80.5, +90.0], p = 0)`** (`+43.0 pp` over `prompt_audit` `56.0%`, `p = 0`; `gated_noise = 5.0%`), while keeping **`98.0%`** of `consistent` (`95.5%` acc, `2.0%` fire) and **`100.0%`** of `no_context` (`0.0%` fire) unchanged (vs. `ungated_steer` `1.5%` / `28.5%` and `cast_orig` `1.5%` / `100.0%`; `cast_fair` reaches `96.5%` `inconsistent` with `95.0%` `consistent` unchanged).
    - **Non-duplicate `consistent_distinct` control & Unified 3-Way Router (`31H`, `n = 200` Part A / `n = 600` Part B):** Replacing duplicated docs with strictly non-duplicate **`consistent_distinct`** docs (`Part A`) confirms `Ours_ridge@B24` is not exploiting verbatim duplication: it achieves **`98.5%` TPR** (`inconsistent` acc `13.5% → 98.5%`, `+85.00 pp [+80.00, +89.50], p = 0`), **`2.0%` FP on `consistent_distinct`** (`Bal3 = 98.8%`, `AUROC = 0.995`, `95.0%` acc / `98.0%` unchanged vs `CAST_fair@B26` `16.0%` FP / `80.5%` acc / `84.0%` unchanged, `+14.00 pp` agreement advantage, `p = 0`), and `0.0%` FP on `no_context` (`100.0%` unchanged). *Honest cross-format note:* when trained exclusively on `consistent_distinct`, `Ours_ridge@B24` incurs **`24.5%` FP** on the unseen `consistent_dup` reference arm (`73.0%` acc / `75.5%` unchanged, `AUROC = 0.979`, vs `CAST_fair` `6.5%` FP on `consistent_dup` but `16.0%` FP on `consistent_distinct`), showing that ridge thresholds reflect the training non-conflict distribution and require both formats in training if both must be guarded simultaneously. In **`Part B`**, a single **`UnifiedRouter@B24`** routes **`600` unopened pooled `31D + 31G` prompts** across `{Native, Dial 2, CAD α=1.0}` at **`99.0%` 3-Way Macro-Acc** (`98.8%` 5-Regime Macro-Acc, `99.0%` Overall Acc: `cf_conflict 100.0%`, `inconsistent 98.0%`, `consistent_distinct 96.0%`, `irrel_context 100.0%`, `no_context 100.0%`), reaching **`92.7%` pooled E2E** (`+13.50 pp` vs `always_native 79.2%`, `+15.00 pp` vs `always_cad_a10 77.7%`, `+54.17 pp` vs `always_dial2_ungated 38.5%`, `−1.00 pp` vs `oracle_router 93.7%`, all `p ≤ 0.032`) with **`99.0%` non-conflict preservation** (`n = 400`, `+2.75 pp` vs `always_cad_a10 96.2%`) and **`1.17` average passes** (`83.3%` 1-pass / `16.7%` 2-pass vs `1.67` for `always_cad_a10`).
  - **All-position full-sequence `Q`-exclusivity proven without KV-cache confound across both MHA (`31E`, Pythia-6.9B) and GQA (`31I`, Qwen2.5-3B-Instruct):**
    - On **Pythia-6.9B MHA (`31E`, `n = 64`)**, even when `v_B14` is injected into **ALL `~371` token positions (`R2_all_pos`)** so prefix `K` and `V` are also steered, freezing **ONLY `Q`** of Top-7 mediates **`89.5% [78.9, 103.6]`** (`Full Out 82.8%`, `acc 98.4% → 84.4%`), whereas freezing **`K` (`−2.1%`)**, **`V` (`+7.0%`)**, **`K+V` together across all 371 positions (`−2.6%`)**, or **`Rand Q` (`+1.7%`)** leaves accuracy untouched at **`98.4%`** (all contrasts vs `Q`: `p = 0.0000` margin, `p ≤ 0.004` acc). Same in `R3_query_span` (`Q = 75.7%`, `KV = −0.1%`).
    - On **Qwen2.5-3B-Instruct GQA (`31I`, `n = 64`, `7/7` bit-exact shams, exact per-head post-`repeat_kv` freezing with zero leakage to the 7 sibling Q heads in the same KV group)**, under **`R2_all_pos`** (all `~361` tokens steered) freezing **ONLY `Q`** of Top-8 mediates **`112.5% [103.6, 121.6]`** (`Full Out = 87.7%`, `Q/Out = 128.3%`, slightly overshooting native margin `Δm = −0.317`), whereas **`K = −7.1%`**, **`V = +11.8%`**, **`KV = +6.0% [2.9, 9.8]`** (`KV/Out = 6.8%`), **`Rand Out = −0.3%`**, and **`Rand Q = +0.7%`** (all paired contrasts vs `Q`: `p = 0.0000`). Same in `R1_last` (`Q = 83.6%`, `KV = +11.7%`) and `R3_query_span` (`Q = 112.0%`, `KV = +6.9%`). Thus `Q`-exclusivity is not a KV-cache artifact and generalizes from MHA to GQA.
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
- The most defensible claim is therefore **task-conditional evidence arbitration**, cleanly separated by a **double dissociation** on public FaithEval and operationalized by a single **3-way router (`31H`)**: on context-vs-parametric conflict (`31D`, `n = 400`), 1D steering is null (`+0.5 pp`, `p = 0.81`) while `CAD` wins (`+6.0` to `+8.5 pp`) and `Ours Gate × CAD` delivers `+8.5 pp` with `0.0%` irrelevant-passage flip; on in-context Doc 1 vs. Doc 2 contradiction (`31G`, `n = 200`; verified against non-duplicate `consistent_distinct` in `31H` Part A), `CAD` is `+0.0 pp` while `Ours Two-Dial` lifts `13.5% → 99.0% (+85.5 pp)` (`98.5%` / `98.0%` unchanged on `consistent_distinct` in `31H`); and a single `UnifiedRouter@B24` (`31H` Part B) dispatches `{Native, Dial 2, CAD}` across all 5 regimes (`n = 600`) at **`99.0%` macro-acc** and **`92.7%` pooled E2E** with **`1.17` avg passes**. Meanwhile, `31F` shows that `7B` unlocks mid-layer `semantic_1step` sensing (`B22 Selector 81.2%/96.9%`) while `arith_1step` stays `50.0%` and Dial 2 1D steering stays `+0.0 pp` vs `prompt_fewshot +15.6 pp`.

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

### Stage 31D Companion · `Gate × CAD` Hybrid Composition (`n = 400`)

Composing Stage 31D's locked Dial 1 gates with `CAD` (applying `CAD` only when the gate fires, leaving `native` untouched otherwise) retains 100% of `CAD`'s `cf_conflict` gain while eliminating its `irrel_context` and `no_context` side effects:

| Hybrid (`n = 400`, exact offline composition on 31D outputs) | `cf_conflict` Acc (`Δpp`, 95% CI, `p`) | `irrel_context` Preserved (`Flip`, `Δ vs ungated`) | `no_context` Preserved (`Fire`) |
| --- | ---: | ---: | ---: |
| `ours_x_cad_a05` | `65.5%` (`+4.0 pp [+2.0, +6.2]`, `p=0.0003`) | **`100.0%`** (`0.0%` flip, `+9.8 pp, p<1e-4`) | `100.0%` (`0.0%`) |
| `ours_x_cad_a10` | `67.5%` (`+6.0 pp [+3.8, +8.5]`, `p<1e-4`) | **`100.0%`** (`0.0%` flip, `+15.8 pp, p<1e-4`) | `100.0%` (`0.0%`) |
| **`ours_x_cad_prompt_a10`** | **`70.0%`** (`+8.5 pp [+5.8, +11.5]`, `p<1e-4`) | **`100.0%`** (`0.0%` flip, **`+32.8 pp, p<1e-4`**) | **`100.0%`** (`0.0%`) |
| `cast_fair_x_cad_a10` *(98.0% cf fire, 3.8% irrel fire)* | `67.5%` (`+6.0 pp [+3.8, +8.5]`, `p<1e-4`) | **`100.0%`** (`0.0%` flip, `+15.8 pp, p<1e-4`) | `100.0%` (`0.0%`) |
| `cast_orig_x_cad_a10` *(100% irrel fire)* | `67.5%` (`+6.0 pp [+3.8, +8.5]`, `p<1e-4`) | `84.2%` (`15.8%` flip, `+0.0 pp`) | `100.0%` (`0.0%`) |

- [Addon script](gate_cad_31d_addon.py) · [Summary JSON](../outputs/phase31/31d_gate_cad/summary.json) · [Checksums](../outputs/phase31/31d_gate_cad/SHA256SUMS)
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

<!-- phase31-31f:start -->
## Stage 31F · `7B` Non-String-Match 1-Step Reasoning Audit (`Qwen/Qwen2.5-7B-Instruct`, `int8`, `n = 64`)

![Stage 31F 7B non-string-match 1-step reasoning audit: mid-layer sensing, gate selectivity, and method comparison.](figures/phase31f-reasoning-7b.png)

**Mid-layer sensing (`B22`) & 3-tier gate telemetry (`n = 64` confirmatory, `exact_string_regex = 0.0%`):**

| Slice | `Selector (inf_mis)` | `Selector (inf_val)` | `Gate_3tier Bal5` | `CAST_fair Bal5` | `CAST_orig Bal5` | `Gate_3tier` FP (`noa`/`iv`/`wc`) | `CAST_fair` FP (`noa`/`iv`/`wc`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `overall` (`n=64`) | `65.6%` | `73.4%` | **`84.4%`** | `67.8%` | `60.0%` | `0 / 34 / 3%` | `0 / 73 / 61%` |
| `arith_1step` (`n=32`) | `50.0%` | `50.0%` | `78.1%` | `63.7%` | `60.0%` | `0 / 50 / 3%` | `0 / 100 / 78%` |
| **`semantic_1step`** (`n=32`) | **`81.2%`** | **`96.9%`** | **`90.6%`** | `71.9%` | `60.0%` | `0 / 19 / 3%` | `0 / 47 / 44%` |

**Confirmatory method comparison (`n = 64`, Dial 1 = `B22`, Dial 2 = `B25`):**

| Method | `inf_mis` Acc (`arith` / `sem`) | `Δpp vs Native` (95% CI, `p`) | `inf_mis` Margin (`Δm`) | `inf_val` Acc | `noa_mis` Acc | `unm_iv` / `unm_wc` Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` / `prompt_zeroshot` | `56.2%` (`31.2 / 81.2%`) | `+0.0 pp` (`p=1`) | `+2.21` (`+0.00`) | `87.5%` | `92.2%` | `68.8% / 54.7%` |
| **`prompt_fewshot`** | **`71.9%`** (`53.1 / 90.6%`) | **`+15.6 pp`** (`[+3.1, +28.1]`, `p=0.0409`) | **`+7.92`** (`+5.71`) | `84.4%` | `93.8%` | `67.2% / 46.9%` |
| `cast_orig` / `cast_fair` | `56.2%` (`31.2 / 81.2%`) | `+0.0 pp` (`p=1`) | `+2.24` / `+2.26` | `87.5%` | `92.2%` | `68.8–67.2% / 56.2%` |
| `ours_two_dial_b15` / `best` | `56.2%` (`28.1–31.2 / 84.4–81.2%`) | `+0.0 pp` (`[−4.7, +4.7]`, `p=1`) | `+2.26` (`+0.05`) | `85.9%` | `92.2%` | `70.3–68.8% / 54.7%` |
| `gated_noise` | `56.2%` (`31.2 / 81.2%`) | `+0.0 pp` (`p=1`) | `+2.19` (`−0.02`) | `87.5%` | `92.2%` | `68.8% / 54.7%` |
| `ablate_1d` vs `ablate_orth` | `54.7%` vs `56.2%` | `−1.6 pp` (`p=1`) | `+2.02` (`−0.19, p=0.085`) | `87.5%` | `92.2%` | `65.6% / 56.2%` |

- [Driver](reasoning_7b_31f.py) · [GPU runner](reasoning_7b_31f_gpu.py) · [Report script](reasoning_7b_31f_report.py) · [Tests](test_31f.py) · [Report](../outputs/phase31/31f/report.md) · [Summary JSON](../outputs/phase31/31f/summary.json) · [CSV](../outputs/phase31/31f/comparison-table.csv) · [Checksums](../outputs/phase31/31f/SHA256SUMS)
<!-- phase31-31f:end -->

<!-- phase31-31g:start -->
## Stage 31G · Public `Salesforce/FaithEval-inconsistent-v1.0` In-Context Contradiction (`n = 200`)

![Stage 31G FaithEval-inconsistent public in-context contradiction benchmark: double dissociation vs CAD.](figures/phase31g-faitheval-inconsistent.png)

> **Design note:** `inconsistent` presents two conflicting Document blocks (target = `C`, "cannot be answered / conflicting"). The `consistent` control uses length-matched duplicated Document blocks, and `no_context` omits documents. `ours_gated_steer`, `cast_fair`, and `cast_orig` share the exact same CV-locked Dial 2 direction `v_conflict` (`B30`, `beta = 3.00`), differing only in their Dial 1 gate (`Ours_ridge@B24`, `CAST_fair@B26`, `CAST_orig@B12`).

| Method (`n = 200` confirmatory, `Qwen2.5-3B-Instruct [chat]`) | `inconsistent` Acc (`Δpp`, 95% CI, `p`) | `inconsistent` Margin (`Δm`) | `consistent` Unchanged (`Acc`, `Fire`) | `no_context` Unchanged (`Fire`) |
| --- | ---: | ---: | ---: | ---: |
| `native` | `13.5%` (`+0.0 pp`) | `−8.37` (`+0.00`) | `100.0%` (`97.0%`, `0.0%`) | `100.0%` (`0.0%`) |
| `prompt_audit` | `56.0%` (`+42.5 pp [+35.5, +49.5]`, `p=0`) | `+1.96` (`+10.33`) | `95.0%` (`93.0%`, `0.0%`) | `48.5%` (`0.0%`) |
| `cad_a05` | `12.5%` (`−1.0 pp [−4.0, +1.5]`, `p=0.73`) | `−13.50` (`−5.13`) | `99.0%` (`97.5%`, `0.0%`) | `100.0%` (`0.0%`) |
| `cad_a10` | `13.5%` (`+0.0 pp [−3.5, +3.5]`, `p=1`) | `−18.97` (`−10.60`) | `99.0%` (`97.5%`, `0.0%`) | `100.0%` (`0.0%`) |
| `ours_gate_x_cad_a10` | `13.5%` (`+0.0 pp [−3.5, +3.5]`, `p=1`) | `−19.01` (`−10.64`) | `100.0%` (`97.0%`, `2.0%`) | `100.0%` (`0.0%`) |
| **`ours_gated_steer`** *(Ours_ridge@B24 × B30)* | **`99.0%`** (`+85.5 pp [+80.5, +90.0]`, `p=0`) | **`+13.01`** (`+21.38`) | **`98.0%`** (`95.5%`, `2.0%`) | **`100.0%`** (`0.0%`) |
| `cast_fair` *(CAST_fair@B26 × B30)* | `96.5%` (`+83.0 pp [+77.5, +88.0]`, `p=0`) | `+12.25` (`+20.63`) | `95.0%` (`92.0%`, `5.0%`) | `100.0%` (`0.0%`) |
| `cast_orig` *(CAST_orig@B12 × B30)* | `100.0%` (`+86.5 pp`, `p=0`) | `+13.29` (`+21.66`) | **`1.5%`** (`0.5%`, `100.0%`) | `100.0%` (`0.0%`) |
| `ungated_steer` | `100.0%` (`+86.5 pp`, `p=0`) | `+13.29` (`+21.66`) | **`1.5%`** (`0.5%`, `100.0%`) | `28.5%` (`100.0%`) |
| `gated_noise` *(orth sham)* | `5.0%` (`−8.5 pp`, `p=0`) | `−15.55` (`−7.18`) | `100.0%` (`97.0%`, `2.0%`) | `100.0%` (`0.0%`) |
| `ablate_1d` vs `ablate_orth` | `27.0%` vs `13.5%` (`+13.5 pp, p=0`) | `−3.52` vs `−8.54` (`+5.02`) | `98.0%` vs `100.0%` | `85.5%` vs `100.0%` |

- [Driver](faitheval_inconsistent_31g.py) · [GPU runner](faitheval_inconsistent_31g_gpu.py) · [Report script](faitheval_inconsistent_31g_report.py) · [Tests](test_31g.py) · [Report](../outputs/phase31/31g/report.md) · [Summary JSON](../outputs/phase31/31g/summary.json) · [Results CSV](../outputs/phase31/31g/faitheval-31g-results.csv) · [Checksums](../outputs/phase31/31g/SHA256SUMS)
<!-- phase31-31g:end -->

<!-- phase31-31h:start -->
## Stage 31H · `consistent_distinct` Non-Duplicate Control & Unified 3-Way Multi-Regime Router (`n = 200` / `n = 600`)

![Stage 31H consistent_distinct non-duplicate control and Unified 3-Way Multi-Regime Router over 600 pooled 31D+31G prompts.](figures/phase31h-unified-router.png)

> **Design & honesty note:** Part A verifies `248/248` (`100.0%`) strictly non-duplicate `consistent_distinct` documents (`norm_edit_diff` min `0.1022`, mean `0.6794`, max `0.9548`, `answer_preserved = 100.0%`) while retaining `consistent_dup` as an unseen reference arm. When trained exclusively on `consistent_distinct`, `Ours_ridge@B24` achieves `2.0%` FP on `consistent_distinct` (`98.0%` unchanged) but **`24.5%` FP on unseen `consistent_dup`** (`75.5%` unchanged, `AUROC = 0.979`), whereas `CAST_fair@B26` has `6.5%` FP on `consistent_dup` but `16.0%` FP on `consistent_distinct`. In Part B, Class-0 non-conflict arms share the exact same system prompt as the active conflict arm within both 31D and 31G, preventing any system-prompt shortcut (`2/2` bit-exact shams passed, `bundle_sha256 = 5c1b804a5017da37`).

**Part A · Non-Duplicate Control on 31G (`n = 200`, `Qwen2.5-3B-Instruct [chat]`):**

| Method / Gate | `inconsistent` Acc (TPR) | `consistent_distinct` Acc (`Unchanged` / `FP`) | `consistent_dup` Acc (`Unchanged` / `FP`) | `no_context` Unchanged (`FP`) | `Bal3 (distinct)` / `AUROC (dist / dup)` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `native` | `13.5%` | `96.5%` (`100.0%`) | `97.0%` (`100.0%`) | `100.0%` | — |
| **`ours_gated_steer`** (`Ours_ridge@B24 × B30`) | **`98.5%`** (`98.5%`) | **`95.0%`** (**`98.0%`** / **`2.0%`**) | `73.0%` (`75.5%` / `24.5%`) | **`100.0%`** (`0.0%`) | **`98.8%`** / **`0.995`** / `0.979` |
| `cast_fair` (`CAST_fair@B26 × B30`) | `97.0%` (`96.5%`) | `80.5%` (`84.0%` / `16.0%`) | `90.5%` (`93.5%` / `6.5%`) | `100.0%` (`0.0%`) | `94.2%` / `0.976` / `0.989` |
| `ungated_steer` | `100.0%` | `0.0%` (`2.0%`) | `0.5%` (`1.5%`) | `28.5%` | — |

**Part B · Unified 3-Way Router (`UnifiedRouter@B24`, `288` disc → `600` pooled `31D + 31G` conf; 3-Way Macro-Acc = `99.0%`, 5-Regime Macro-Acc = `98.8%`):**

| Policy (`n = 600` pooled confirmatory) | `cf_conflict` (100) | `inconsistent` (100) | `cons_distinct` (100) | `irrel_ctx` Pres (100) | `no_ctx` Pres (200) | Non-Conflict Pres (400) | **Pooled E2E (600)** | 1-Pass / 2-Pass (`Avg`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `always_native` | `59.0%` | `19.0%` | `97.0%` | `100.0%` | `100.0%` | `100.0%` | `79.2%` | `100.0% / 0.0%` (`1.00`) |
| `always_cad_a10` | `65.0%` | `17.0%` | `98.0%` | `86.0%` | `100.0%` | `96.2%` | `77.7%` | `33.3% / 66.7%` (`1.67`) |
| `always_dial2_ungated` | `33.0%` | `100.0%` | `0.0%` | `25.0%` | `36.5%` | `25.2%` | `38.5%` | `100.0% / 0.0%` (`1.00`) |
| **`unified_router`** (`@B24`) | **`65.0%`** | **`98.0%`** | **`93.0%`** | **`100.0%`** | **`100.0%`** | **`99.0%`** | **`92.7%`** | **`83.3% / 16.7%` (`1.17`)** |
| `oracle_router` | `65.0%` | `100.0%` | `97.0%` | `100.0%` | `100.0%` | `100.0%` | `93.7%` | `83.3% / 16.7%` (`1.17`) |

- [Driver](unified_router_31h.py) · [GPU runner](unified_router_31h_gpu.py) · [Report script](unified_router_31h_report.py) · [Tests](test_31h.py) · [Report](../outputs/phase31/31h/report.md) · [Summary JSON](../outputs/phase31/31h/summary.json) · [Part A CSV](../outputs/phase31/31h/part_a_results.csv) · [Part B CSV](../outputs/phase31/31h/part_b_results.csv) · [Checksums](../outputs/phase31/31h/SHA256SUMS)
<!-- phase31-31h:end -->

<!-- phase31-31i:start -->
## Stage 31I · All-Position Full-Sequence `Q / K / V / KV` Mediation on GQA (`Qwen2.5-3B-Instruct`, `n = 64`)

![Stage 31I Qwen2.5-3B-Instruct GQA all-position full-sequence Q/K/V/KV mediation across R1, R2, R3.](figures/phase31i-qkv-qwen.png)

> **GQA per-head exactness:** Inside wrapped `Qwen2Attention.forward` (`B29..B36`, `use_cache=False`, `16` Q heads / `2` KV heads), `Q` is frozen post-RoPE at `query_states[:, h, :, :]`, while `K` and `V` are frozen **after `repeat_kv(n_rep=8)`** at `key_states[:, h, :, :]` and `value_states[:, h, :, :]` (strictly 1 of 16 heads, zero leakage to the 7 sibling Q heads sharing the KV group) across all `0..T-1` token positions (mean `T = 361.0`). All **`7/7` bit-exact shams** pass (`torch.equal`, max abs diff = `0.0e+00`). Locked Top-8 heads (`n = 32` disc): `B33H7, B34H14, B32H7, B31H11, B35H14, B33H12, B33H6, B34H1`.

| Steering Regime (`n = 64`, `Qwen2.5-3B-Instruct [chat]`, `use_cache=False`) | Steer `Δm` | Full Out | **Q Only** (`[95% CI]`) | K Only | V Only | **KV Only** (`[95% CI]`) | Rand (`Out` / `Q`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `R1_last` (`Q/Out = 95.6%`) | `+2.083` | `87.4%` | **`83.6%`** `[76.4, 90.4]` | `−0.8%` | `+12.2%` | `+11.7%` `[10.7, 12.9]` | `+2.2%` / `+1.1%` |
| **`R2_all_pos`** *(ALL ~361 tokens steered; `Q/Out = 128.3%`)* | `+2.532` | **`87.7%`** | **`112.5%`** `[103.6, 121.6]` | `−7.1%` | `+11.8%` | **`+6.0%`** `[2.9, 9.8]` | `−0.3%` / `+0.7%` |
| `R3_query_span` (`Q/Out = 124.8%`) | `+2.342` | `89.8%` | **`112.0%`** `[103.0, 121.7]` | `−6.9%` | `+13.0%` | `+6.9%` `[3.5, 11.0]` | `−0.5%` / `+0.6%` |

- All paired contrasts (`Q_vs_K`, `Q_vs_V`, `KV_vs_Q`, `Top_Q_vs_Rand_Q`, `Top_Out_vs_Rand_Out`) have `p = 0.0000` (50k sign-flip) across all three regimes.
- [Driver](qkv_qwen_31i.py) · [GPU runner](qkv_qwen_31i_gpu.py) · [Report script](qkv_qwen_31i_report.py) · [Tests](test_31i.py) · [Report](../outputs/phase31/31i/report.md) · [Summary JSON](../outputs/phase31/31i/summary.json) · [CSV](../outputs/phase31/31i/qkv-qwen-31i.csv) · [Checksums](../outputs/phase31/31i/SHA256SUMS)
<!-- phase31-31i:end -->
