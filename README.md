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

## Research by phase

| Phases | Question | Main result |
| --- | --- | --- |
| 1–8 | Can models detect and repair their own errors? | Frozen activations contained information about correctness. Solving again without seeing the previous answer repaired more errors than retrying with that answer visible. [Phase 8 report](phase8/docs/FINAL_REPORT.md) |
| 9–14 | Can models choose between their own answers? | Testing both presentation orders revealed a useful judgment signal. Voting across independent solutions was a stronger accuracy baseline on the tested tasks. [Phase 14](phase14/README.md) · [Combined evidence](paper/summary/SUMMARY_ALL.md) |
| 15–17 | Can verified feedback yield reliable improvements? | Development studies tested output-format repairs, verified two individual corrections, and prepared a matched verifier-feedback experiment. Independent transfer remains unresolved. [Phase 15](phase15/docs/FINAL_REPORT.md) · [Phase 16](phase16/docs/FINAL_REPORT.md) · [Phase 17](phase17/docs/FINAL_REPORT.md) |
| 18 | Can a model update code after a requirement changes? | Engineering pilots tested changed contracts and traced a scope failure. The reports document how sampling settings affected the measured results. [Phase 18](phase18/README.md) |
| 19 | How do learned knowledge and earlier rules affect rule following? | On matched prompts, an expired rule reduced final-checkpoint accuracy by **33.6 points** for Pythia 6.9B and **42.2 points** for 12B. [Phase 19 results and checkpoint measures](phase19/README.md) |
| 20 | Where do competing rules affect the answer? | The interaction between familiar knowledge and expired rules replicated. Changing a single head output could change some answers in the pilot. Reliable active-rule selection remains unresolved. [Phase 20 results and numbers](phase20/README.md) |
| 21 | How do models select and use the relevant rule? | Models could recover source and clause information separately and still choose the wrong answer. Replacing B18H21 output changed the answer margin by **+0.454 logit at B18** and **+0.167 at the output** on 24 paired situations. [Phase 21 closeout](phase21/README.md#phase-21-closeout-and-handoff) |
| 22 | How does a measured influence propagate through later blocks? | On 32 independent originals, the B18H21 swap changed the margin by **+0.5383 logit at S18** and **+0.2173 at S32**. Restoring the B31 MLP write added **+0.0383** at S32 under conflict. The combined intervention fell short of the preservation criterion. [Phase 22 closeout](phase22/README.md) |
| 23 | How does a model weigh feedback when it reviews an answer? | Challenging a wrong proposal raised the correct answer's lead by **about +0.22 logit** on two cohorts. The independent B31 intervention effect was **+0.01225 logit**, below the locked minimum, with zero corrections and one harmful flip in 384 cases. [Phase 23 closeout](phase23/README.md#closeout) · [B31 follow-up](phase23/B31.md) |
| 24 | Where do the last five blocks amplify or offset a signal? | The integrity pilot matched all **32 archived GPU replays** and **720 self-replacements** across B28–32 exactly. Signal and circuit mapping are pending. [Phase 24 protocol and status](phase24/README.md) |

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
