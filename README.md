# AGI Behavior-First Research

This repository studies how small language models recognize errors, choose between conflicting answers, and revise their outputs when evidence or requirements change. Experiments establish correctness through symbolic checks for math and executable tests for code.

[Read the preprint](paper/Self_Arbitration_Zenodo.pdf) · [Browse the research phases](#research-by-phase) · [Phase 20 results](phase20/README.md)

## Main result

In *Why Self-Arbitration Looks Like Guessing: A Diagnostic Study of Small Language Models*, Manh Khang Tran tested whether a model can choose the correct one of two conflicting solutions it generated itself. The study tested four models on four math datasets and judged each pair in both orders. [Zenodo preprint and DOI](https://doi.org/10.5281/zenodo.23541462) · [Study design and results](phase14/README.md)

- **Judgment was informative across the tested settings.** Single-order accuracy ranged from **45% to 64%**. The judgment score that accounts for position bias was positive in all **16** model–dataset settings and passed all **4** preregistered tests.
- **Invalid choices explained most of the accuracy gap.** Only **51–90%** of judgments gave a valid choice between the two answers. Formatting errors, truncated outputs, and third answers contributed to the gap. Averaging across both orders improved the preregistered endpoint in **1 of 4** settings.
- **Voting was more accurate in this comparison.** The two-answer judge strategy had lower accuracy than voting over three solutions in all **16** settings. The paired 95% confidence interval was entirely below zero in **15**. [Full paper results](paper/summary/SUMMARY_ALL.md)

![Paired accuracy differences between two-answer judging and voting over three answers. All 16 point estimates favor voting and 15 confidence intervals lie below zero.](paper/figures/readme_judging_vs_voting.png)

The chart compares judging two candidate solutions with a random fallback for invalid judgments against voting over three independently sampled solutions. Whiskers show paired 95% bootstrap intervals. Negative values favor voting. [Source table](paper/results/phase14_practical.md) · [Plot data](paper/results/phase14_paper_tables.json) · [Chart script](paper/scripts/plot_readme_voting.py)

## Evidence boundaries (Phases 1–26)

Each phase README (`phase1/README.md` through `phase26/README.md`) now records an explicit **Evidence boundaries** summary separating what was measured, what is supported, and what remains open. Across Phases 1–26 as a whole:

- **What was measured:** Verifier-checked math and code self-correction, routing, hidden-state probes, blind vs. answer-visible re-solving, voting, and two-solution self-arbitration across four 7B–8B model families (Phases 1–14); one-shot LoRA/self-edit diagnostics, recovery-first CPU audits, and contract-change code pilots (Phases 15–18); and pretraining rule-conflict trajectories, head/MLP tracing, causal patching, late-block circuit mapping, source-conditional gating, first-order VJP/JVP logit prediction, inference-only controllers, and source-trust evaluation under misleading instructions on frozen Pythia 6.9B step 143,000 (Phases 19–26).
- **What can be concluded:**
  - **Internal signal exists without reliable autonomous repair:** Frozen activations linearly encode correctness and source/clause variables (Phases 5–6, 13–14, 21, 24), and small models possess real, generalizable two-solution judgment skill (positive in 16/16 model–dataset cells; 4/4 preregistered tests in Phase 14).
  - **Harnesses and output recovery drive the robust gains:** Hiding the prior wrong answer (Phases 7–8), independent voting (`vote@3`/`vote@5`, Phases 9–14), deterministic format normalization (Phase 15), explicit clause quoting (Phase 21), and isolated single-source lookup (Phases 24–25) outperform standalone review, judging, or fine-tuning.
  - **Local causal mechanisms and logit shifts are measurable and predictable:** Expired rules and ignored visible tables exert large competing logit effects (Phases 19–21, 24–25); B18H21 and its Query slice causally mediate source-priority shifts (Phases 20–22, 25); B31 MLP attenuates transferred perturbations across directions without distinguishing selected from ignored sources (Phases 22–24); first-order gradients accurately predict B18H21 logit shifts on fresh inputs (0.0138 vs. 0.0274 baseline MAE, Phase 26F); and under misleading cues, an inferred calibration observation raises answer accuracy from 35.9% to 77.3% even when explicit source naming remains 33.6% (Phase 26H).
- **What cannot yet be concluded:**
  - **Autonomous standalone self-correction:** No tested fine-tuning, preference objective, or inference-only circuit controller safely beats simple harnesses without causing harms or amplifying misleading cues (Phases 1–15, 22–26G).
  - **Generalization of mechanistic circuits beyond the tested setup:** Phase 20–26 mechanistic findings are anchored to frozen Pythia 6.9B step 143,000 on synthetic rule/table tasks; cross-model transfer, multi-source (≥3) gating, and full upstream circuits feeding B18H21/B20H11 remain open.
  - **How models internally select trustworthy sources under conflict:** Phase 26H measured source naming and answering in separate prompts, leaving open how evidence overrides misleading instructions inside the answer forward pass.

## Research by phase

| Phases | Question | Measured & supported | Not yet concluded |
| --- | --- | --- | --- |
| 1–8 | Can models detect and repair their own errors? | Frozen activations decode correctness (~71–74% BA); hiding the prior answer repairs far more errors than showing it (+26–30 pp); probe routing mainly saves compute over blind re-solving. [Phase 8 report](phase8/docs/FINAL_REPORT.md) | Autonomous standalone self-correction without external harnesses; specific self-anchoring beyond generic wrong-candidate distraction. |
| 9–14 | Can models choose between their own answers? | Order-adjusted judgment skill is positive in all 16 model–dataset cells (4/4 preregistered); invalid choices explain most of the single-order gap; `vote@5` beats judging everywhere. [Phase 14](phase14/README.md) · [Combined evidence](paper/summary/SUMMARY_ALL.md) | Any two-answer judge strategy that outperforms simple voting; universal out-of-sample gains from probe-weighted voting. |
| 15–17 | Can verified feedback yield reliable improvements? | Deterministic suffix normalization solved S-format safely (31/80 → 45/80, 0 harms) while LoRA regressed controls; two single-task code corrections and CPU backup/verifier contracts were verified. [Phase 15](phase15/docs/FINAL_REPORT.md) · [Phase 16](phase16/docs/FINAL_REPORT.md) · [Phase 17](phase17/docs/FINAL_REPORT.md) | Protected Phase 15 endpoints and RL self-editing (never run); independent cross-task code transfer or verifier-feedback vs. blind-retry GPU results. |
| 18 | Can a model update code after a requirement changes? | Pilots tested A→B contract changes; removing hidden vLLM `repetition_penalty 1.1` lifted scope L2 from 7/25 to 21/25 (15/15 greedy); logit lens/knockout traced a sign copy to L16/L20 (L20H19). [Phase 18](phase18/README.md) | Penalty-free reruns of the TP2 pilot and axes v2; causal generation-time head ablation; `self_A` adaptation accuracy. |
| 19 | How do learned knowledge and earlier rules affect rule following? | Neutral two-clause competence reached ≥70% by 32k (12B) / 64k (6.9B); an expired rule cut final-checkpoint accuracy by **33.6 pp** (6.9B) and **42.2 pp** (12B). [Phase 19 results](phase19/README.md) | Transfer to an independent task family (full M1); causal proof of a shared mechanism; training-time interventions. |
| 20 | Where do competing rules affect the answer? | Familiar and expired-rule conflicts interact sub-additively (+1.388 logit confirmed); head scans localized B18H21/B20H25 and direct B18H21 swaps shifted pilot choices (14.8–21.9%). [Phase 20 results](phase20/README.md) | Reliable active-rule selection (R3 paired 5.0%); upstream causal paths into B18H21; cross-model transfer. |
| 21 | How do models select and use the relevant rule? | Source/clause probes succeeded separately (79% / 100%) while two-rule answers stayed at 50%; quoting clauses restored 92–97%; B18H21 swap shifted margins by **+0.454** at B18 and **+0.167** at S32. [Phase 21 closeout](phase21/README.md#phase-21-closeout-and-handoff) | How source identity binds to answer computation; passing G21-0; formal upstream causal validation. |
| 22 | How does a measured influence propagate through later blocks? | Independent B18H21 swap shifted conflict margin by **+0.5383** at S18 and **+0.2173** at S32; LayerNorm scaling explained 77–78% of S18–S22 lens drop; B31 MLP attenuated swaps in both directions (**+0.0383**). [Phase 22 closeout](phase22/README.md) | Safe/selective accuracy gain (failed preservation on reverse agreement and neutral); exact B18→B31 pathway. |
| 23 | How does a model weigh feedback when it reviews an answer? | Challenging a wrong proposal raised the correct lead by **~+0.22 logit** on two cohorts; B31 MLP showed small, wording-dependent attenuation (**+0.01225 logit** independent). [Phase 23 closeout](phase23/README.md#closeout) · [B31 follow-up](phase23/B31.md) | Material B31 size (below +0.02 gate); net correction gain (0 helpful / 1 harmful in 384 cases); valid vs. misleading feedback discrimination. |
| 24 | Where do the last five blocks amplify or offset a signal? | Isolated lookup reached 100%, but with both tables visible the ignored table shifted S27 by **+2.99 logit** (95% of selected) despite 100% cue decodability; B31 damped both sources equally. [Phase 24 closeout](phase24/README.md#phase-24-closeout) | Any material single adjacent edge in B28–32 (all within ±0.02 logit); general cross-family B31 confirmation or passing G24-4 preservation. |
| 25 | Where does the selector change the influence of a source? | Repeated selectors hit 100% selection yet ignored tables kept 84.3% influence; B18H21 and its Query slice passed independent causal confirmation; FP4 profiled B27–32 gain/damping roles. [Phase 25 results](phase25/README.md#main-results) | Safe transfer under misleading cues (+4.46 pp target gain vs. **8** misleading-cue errors) or three tables (44.64%); B20 MLP confirmation. |
| 26 | Can changes inside the model predict changes at its output, and can it judge source trust? | Gradients predicted independent B18H21 logit shifts (**0.0138** vs. **0.0274** baseline MAE); in 26H under misleading cues, inferred observations lifted answers **35.9% → 77.3%** while source naming stayed **33.6%**. [Phase 26 closeout](phase26/README.md#phase-26-closeout) | Safe controller deployment (26G: **3** fixes, **4** misleading-cue errors); dense answer-flip prediction; internal source selection inside the 26H answer prompt. |
| 27 | How do source attributes affect which information a model uses? | Reliability and relevance reached **100%** in single-source assessment. With both sources shown, all five attributes scored **50%**. The relevance effect on source labels shrank from **−0.106** to **−0.017 logit** on 64 new originals, below the locked threshold. [Phase 27 results](phase27/README.md) | All 10 pairwise grids are complete. A material pair effect, content binding, and a causal route remain unconfirmed. |
| 28 | How general are the GELU-trough mechanism, upstream budget, 26H audit override, and cross-architecture damping? | GELU slope shift drives **72–77%** of locked top-64 sense selectivity across **B31 & B30** with bidirectional `GELU-dip` group reversals; top-8 B1–B30 writers recover **95.2%** of neuron 9046's input gap (direct 1.4–1.8× live); in 26H, a **100%-accurate B12** trusted-position probe and **4–8 heads** (**B18H21, B15H23, B15H0, B21H23**) carry **62–72%** of the +2.65 logit override (**20–24 fixes, 0 broken**); `Qwen2.5-3B` replicates symmetric damping (**24/24** pairs) and B35 sense clamping (+0.0083) while SwiGLU `up`-flips outweigh `SiLU`-dip and free-gen 26H reverses Pythia's source/answer gap (**87.5%** src vs **56.2%** ans). [Phase 28 results](phase28/README.md) | Safe inference-only controllers (0/4 passed 28E 6-arm preservation gate); `Qwen2.5-7B` scaling (T4 fell back to `3B` after L4 HTTP 503); zero-shot free-gen validity on table lookups (41.7%). |

<details>
<summary>Earlier phase reports</summary>

- Phases 1–4 · [Verified correction](phase1/README.md), [preference data](phase2/README.md), [routing](phase3/docs/FINAL_REPORT.md), [selective correction](phase4/docs/FINAL_REPORT.md).
- Phases 5–8 · [Correctness probes](phase5/docs/FINAL_REPORT.md), [detection and repair](phase6/docs/FINAL_REPORT.md), [blind re-solving](phase7/docs/FINAL_REPORT.md), [resampling](phase8/docs/FINAL_REPORT.md).
- Phases 9–14 · [Independent retries](phase9/docs/FINAL_REPORT.md), [supervised judgments](phase10/docs/FINAL_REPORT.md), [preference tuning](phase11/docs/FINAL_REPORT.md), [order-swapped judging](phase12/docs/FINAL_REPORT.md), [transfer and format](phase13/docs/FINAL_REPORT.md), [multi-model study](phase14/README.md).

</details>

## Reproduce and explore

- **Paper** · [Reproduce the tables and figures from saved outputs](paper/README.md) · [Evaluation data and checksums](phase14/DATA_CATALOG.md) · [LaTeX source](paper/zenodo/main.tex).
- **Rule following and switching** · [Standalone Phase 19 summary](phase19/results/phase19-summary.html) · [Detailed results and controls](phase19/results/extension-report.md).
- **Rule conflict** · [Phase 20 closeout and gate decisions](phase20/results/evidence-summary.md) · [Full head-scan and patching report](phase20/multi_signal_conflict/results/vast-v1/report.md).
- **Running models** · [Serving profiles and strategy client](serving/README.md) · [Router and model registry](phase3/docs/CODEBASE.md).

## Evidence conventions

- Deterministic verifiers decide whether an answer is correct. Canonical training uses mistakes generated by the model, kept separate from frozen evaluation data.
- KEEP and REVISE use the same neutral-review template distribution. Reports describe saved model-generated rationales as visible text.
- Primary endpoints are preregistered. Amendments are recorded before the affected run. Promoted adapters have a reproducible configuration, dataset hash, frozen evaluation, and local backup.
- Raw attempts and frozen results are preserved. Generated outputs and credentials stay local in gitignored locations. Published reports link to the evidence available in the repository.
