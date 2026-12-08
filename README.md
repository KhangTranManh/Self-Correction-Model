# AGI Behavior-First Research

Can a small language model notice, judge, and repair its own mistakes? Every answer is checked by a deterministic
verifier (SymPy for math, test execution for code); an LLM is never the correctness oracle. The goal is behavior
(self-critique and self-correction), not domain knowledge.

## Main result: the paper (Phases 9–14)

**Published preprint (Phase 14):** Manh Khang Tran, *Why Self-Arbitration Looks Like Guessing: A Diagnostic Study
of Small Language Models*, Zenodo, 2026. [doi:10.5281/zenodo.23541462](https://doi.org/10.5281/zenodo.23541462) ·
[Zenodo record](https://zenodo.org/records/23541462)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23541462.svg)](https://doi.org/10.5281/zenodo.23541462)

LaTeX source of the Zenodo version: [paper/zenodo/main.tex](paper/zenodo/main.tex) (PDF:
[paper/Self_Arbitration_Zenodo.pdf](paper/Self_Arbitration_Zenodo.pdf)); working draft [paper/manuscript/main.tex](paper/manuscript/main.tex);
arXiv package in `paper/arxiv/`; remaining author tasks in [paper/PAPER_TODO.md](paper/PAPER_TODO.md); all numbers in
[paper/summary/SUMMARY_ALL.md](paper/summary/SUMMARY_ALL.md).

A 7B model solves a problem twice, gets two different answers, and is asked which of its own solutions is right.
Four models (Llama-3.1-8B, Mistral-7B, Self_Correction_v1, Qwen2.5-7B-Instruct) × four datasets (ASDiv, MATH
levels 1–3, GSM8K, SVAMP), both presentation orders, deterministic labels.

| Finding | Evidence | Status |
|---|---|---|
| Judged in one order, the choice looks like guessing | 45–64% right in the 16 cells | descriptive |
| **But the skill is real and general** | skill index above 0 in 16/16 cells; E1 passed in 4/4 preregistered endpoint cells (+0.32 to +0.36) | **preregistered** |
| Position bias costs little | 0–2.5 accuracy points (≤ 1.9 with a probit link) | exploratory |
| **The loss is the judge not making a valid choice** | only 51–90% of judgments pick A or B; the rest are format errors (up to 22.8 points for Qwen), loops cut at the token cap (up to 13.9), re-solving or a third answer (2.6–16.4) | exploratory |
| Part of it is an answer-format artefact | re-reading the final line lifts Qwen from 45–64% to 72–88% | exploratory |
| Forcing a "Verdict: A/B" line removes most invalid choices | valid 79–99%; gap 2–14 instead of 6–43 points | exploratory |
| Averaging over both orders adds little | E2 passed in 1/4 endpoint cells (Llama MATH +5.0 [0.9, 9.3]); close to Ren et al. 2023 | **preregistered** |
| Hidden states know which solution is right | probe AUC 0.66–0.90 across datasets; beats surface features consistently only for Self_Correction | exploratory |
| **Self-arbitration does not beat voting** | judge loses to vote@3 in 15/16 cells (−1.7 to −9.6 points); self-check ties vote@3; vote@5 beats every two-candidate strategy | exploratory |
| Probe-weighted vote@3 helps for some models | above vote@3 out of sample for Llama and Mistral (+1.7 to +4.4), not for Self_Correction or Qwen; still below vote@5 | exploratory |

Open question, not a claim: the untrained Qwen parent has a 2–3× larger skill index than its self-correction
fine-tune, but each model judged its own pairs. The fine-tune's SFT data carry a "later answer is right" prior in
513/513 training rows, which is *consistent with* its second-position preference.

## The self-arbitration line (Phases 9–14)

| Phase | Question | Result |
|---|---|---|
| 9 | Can the model check itself with independent attempts? | vote@5 +8 to +10.5 points (Holm p < 0.001); disagreement catches 82–85% of wrong answers; picking between two solutions at chance (44–52%) |
| 10 | Does SFT on its own correct judgments teach the choice? | No: 52.1% → 50.7%; trails voting |
| 11 | Does DPO on correct vs incorrect judgments teach it? | Likelihood moves (67%), choices do not (+2.8, n.s.); strong order bias |
| 12 | Does judging both orders reveal a skill? (SVAMP) | **Yes, preregistered:** consistent verdicts 74.9% right after order-swapped DPO (68.7% untrained); self-check non-inferior to vote@3; vote@5 still best |
| 13 | Does it transfer to GSM8K, and can invented answers be removed? | Transfers (79.3% consistent); forced verdict cuts invented answers to 2.1%; no judge strategy beats vote@5; the answer is readable in hidden states (~70%) and DPO does not change that |
| 14 | Is the skill general across model families and datasets? | **E1 4/4 (general), E2 1/4 (conditional)**; full 4 × 4 grid, bridge, regression and probes. **Produced the paper** ([doi:10.5281/zenodo.23541462](https://doi.org/10.5281/zenodo.23541462)) |

Reports: [Phase 9](phase9/docs/FINAL_REPORT.md), [10](phase10/docs/FINAL_REPORT.md),
[11](phase11/docs/FINAL_REPORT.md), [12](phase12/docs/FINAL_REPORT.md), [13](phase13/docs/FINAL_REPORT.md),
[14](phase14/README.md).

**What the evidence supports overall.** Every accuracy gain in this project comes from a harness around an
unchanged model: blind re-solving, probe routing, voting. At the model level the skill to judge exists, but it is
hidden by invalid choices, and training (SFT, DPO) changed how the choice is expressed, not the internal signal.
The Phase 0 goal of a model that reliably recognizes and repairs its own errors is only partly reached.

## Earlier phases (1–8)

| Phase | Question | Result |
|---|---|---|
| 1 | Can verified SFT teach critique and correction? | Produced `Kxck/Self_Correction_v1`; SFT mainly teaches the correction format; autonomous math correction weak |
| 2 | Verifier-labeled preferences (KTO)? | Pipeline validated, no finished adapter |
| 3 | Router KEEP vs REVISE? | Decision-Only V1 65.0% balanced accuracy, REVISE recall 49.0%; preference tuning did not improve detection |
| 4 | On-policy / selective-correction training? | GRPO, SFT, DPO, blind preferences, repeated review: no reliable gain |
| 5 | Is there a correctness signal before feedback? | Frozen probes generalize (71–74% balanced); neutral review does not use it safely |
| 6 | Can readout or a harness bridge signal to repair? | Detection exists, repair only 5–10% even when told the answer is wrong |
| 7 | Does seeing the earlier answer block repair? | Blind re-solving fixed 25–32 of 80 wrong answers vs 4–8 when the answer was visible |
| 8 | Resampling, distraction, or anchoring? | A second blind attempt alone gains ~6 points; probe → blind re-solve beats keep-all, not blind-all |

Each phase folder has its own README and final report.

## Phases 15 and 16 closed

Phase 15 completed development diagnostics on Qwen2.5-7B-Instruct. Its
S-format error was recoverable with a deterministic output normalizer; the
small remaining LoRA probe gain came with control regression. The protected
main evaluation was never opened, so the phase does not establish a general
yes/no claim about learning from corrections. See the
[Phase 15 final report](phase15/docs/FINAL_REPORT.md).

Phase 16 closed on 2026-11-21 after substantive-error discovery and CPU
verification. It produced two accepted single-task corrections, including a
Gemma feedback repair, but did not complete the fixed 64-correction and
140-task independent evaluation pool. A one-task rule/no-rule comparison
showed no difference; cross-task transfer and the micro-update threshold
remain unanswered. No Phase 16 weight update ran. See the
[Phase 16 final report](phase16/docs/FINAL_REPORT.md) for evidence and
reproducibility limits.

## Phase 17 closed and Phase 18 active

Phase 17 closed on 2026-12-01 without a scientific inference comparison or
training run. See its [final report](phase17/docs/FINAL_REPORT.md).
Its historical design asked whether a concrete verifier counterexample helps a model repair
the current task more effectively than blind retry or wrong-only feedback.
It defines a 30-task descriptive Python pilot with one fixed learner, matched
generation caps, independent held-out checks and verified remote-to-local
evidence snapshots. The definition is deployed on the remote host and a
snapshot has been downloaded and restored with matching hashes. No Phase 17
scientific task pool or model execution lock is frozen and no inference or
training ran in the committed Phase 17 evidence. See [Phase 17](phase17/README.md) and its
[prospective protocol](phase17/docs/PROTOCOL.md).

Phase 18 studies explicit requirement changes from A to B and preservation
of unchanged behavior. Its first Codex CLI engineering cohort contains 100
parameterized pairs in four change families; saved code and CPU assessments
are under `outputs/phase18/pilot100_v1/`. See [Phase 18](phase18/README.md) and
[pilot results and limitations](phase18/docs/PILOT100_REPORT.md). No training
or independent-family generalization result is claimed.

## Phase 19 — Rule following and rule changes during pretraining

Frozen Pythia and OLMo-2 checkpoints were tested on rules that agree with familiar knowledge, conflict with it, or describe neutral situations. On a reserve set, the zero-shot neutral-to-conflict gap was 19.3 points for Pythia 6.9B and 19.1 points for 12B. Both models followed neutral rules above 70% at later checkpoints.

In the separate rule-switching test, an expired rule lowered final-checkpoint neutral accuracy by 33.6 points for 6.9B and 42.2 points for 12B relative to a prompt with the same token count and an unrelated note. The position and example controls show how the result depends on the presentation of the history. The results establish behavioral effects on the tested tasks. The training mechanism and its relationship to self-correction remain open. [Phase 19 README](phase19/README.md) · [Standalone results summary](phase19/results/phase19-summary.html)

## Phase 20 — Mechanisms of rule conflict (Pythia 6.9B, step 143k)

Phase 20 moved from behavior to layer readouts and activation patching, using locked gates.

**Two kinds of conflict.** An expired rule in context costs 33.1 points relative to an agreeing second rule (+30.9 to +35.2), and the agreeing rule itself costs nothing. A rule that contradicts stored knowledge costs 28.1 points, and 40.9 with a strong prior.

**Rule selection.** The model does not use an explicit validity cue to choose between two rules. Accuracy is 50.0% when the rule in force comes first, and the behavioral gate of the conflict map failed. Under conflict it often cannot state the current mapping (55.5% versus 96.5%).

**Patching.** The expired rule’s answer token (layers 6–9) and subject and condition tokens (layers 8–12) were sensitive to disruption. Leak-free noise controls gave similar recovery. The Round 1 gate passed at its threshold for parametric conflict. [Round 1 evidence](phase20/results/evidence-summary.md)

**Interference tracing.** I1 measured conflict costs of 11.88 and 9.84 percentage points with two length-matched neutral controls, below the 15-point G0 threshold. In a separate I2 design, tune accuracy was 53.12% under conflict and 100% with matched neutral text. Held-out probe evaluation is pending. [Interference tracing](phase20/interference_tracing/README.md)

**Multi-Signal Conflict.** The R0 audit recovered the single-rule answer with 96.09% balanced accuracy on tune. The first A4 pilot crosses a familiar or reversed current rule with earlier-rule conflict. Seven of eight score groups were saved and verified before Colab was shut down. The interaction estimate awaits the final group. [Multi-Signal Conflict](phase20/multi_signal_conflict/README.md) · [Phase 20 README](phase20/README.md)

## Data rules

1. Correctness comes from a deterministic verifier, not an LLM judge.
2. Wrong answers are natural model failures; no synthetic wrong answers in canonical training.
3. Frozen evaluation sources never enter training or dataset selection.
4. KEEP and REVISE share the same neutral-review template distribution.
5. Model-visible rationales may be stored for audit but are not called hidden chain-of-thought.
6. Every promoted adapter has a reproducible config, dataset hash, frozen evaluation, and local backup.
7. Endpoints are preregistered and opened once; every change is an amendment recorded before the run it affects.

## Repository layout

```text
AGI/
├── paper/          # Paper: manuscript/, results/, scripts/, figures/, summary/SUMMARY_ALL.md, PAPER_TODO.md, arxiv/
├── phase1/ … phase13/   # One folder per closed phase (README, docs/FINAL_REPORT.md, scripts, data)
├── phase14/        # Generalization study: 4 models × 4 datasets, hidden-state probes, DATA_CATALOG.md, RUN_STATUS.md
├── phase15/        # Closed development study of correction-driven updates
├── phase16/        # Closed discovery/verification study; transfer and update threshold unresolved
├── phase17/        # Verifier feedback versus blind retry; definition and remote setup
├── phase19/        # Pretraining checkpoints, rule conflict, and contextual rule changes
├── phase20/        # Mechanisms of rule conflict: logit lens, activation patching, C0–C6 conflict map
├── instructionAI/  # Cross-phase architecture and data rules
├── serving/        # vLLM serving profiles and strategy client
└── outputs/        # Generated outputs and adapters (gitignored; Phase 14 hidden states on F:\AGI_data)
```

Reproducing the paper (CPU only, from saved outputs): [paper/README.md](paper/README.md). Phase 3 structure and
model registry: [phase3/docs/CODEBASE.md](phase3/docs/CODEBASE.md),
[phase3/configs/experiments.yaml](phase3/configs/experiments.yaml). Local audits:
`python phase3/scripts/validate_local_state.py [--hash-adapters]` and
`.venv-phase4-verify/Scripts/python.exe phase4/scripts/validate_local_state.py --hash-adapters`.

## Serving

[`serving/serve.sh`](serving/README.md) serves the solver checkpoints and the Phase 10/11 judge adapters
(profiles `original`, `v3`); `serving/client.py` runs the `single`, `vote` and `self_check` strategies with the
experimental prompts. Phase 3 routers use `phase3/scripts/serving/serve_phase3.sh`. Both bind to localhost; only set
`PHASE3_HOST=0.0.0.0` on a network you intend to expose (no authentication is added).

## Secrets and large artifacts

- `.env` is local-only; never read it for documentation work and never commit it.
- `outputs/` is gitignored; adapters and hidden states are backed up separately.
- Raw attempts and frozen result files are research evidence: never rewrite or delete them.
