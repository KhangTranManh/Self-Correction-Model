# Phase 19 — How models use evidence after giving an answer

This study asks whether an earlier answer changes how the model uses new evidence as training progresses. We compare cases with and without an earlier answer, and check whether the result can be explained by copying, an initial preference, or difficulty solving the task. The current plan starts with two simple tasks: finding a light's color from two switch settings and deciding who arrived earlier or later. [Protocol v3](protocol.md) · [Literature table](novelty_ledger.csv) · [Decision log](results/decision_log.md)

The two-clause pilot gives both answers in each rule and checks what happens when the rule changes with the same observation. [Two-clause rule protocol](rule_binding_protocol.md)

The extension freezes the unused neutral reserve, adds a checkpoint trajectory, and tests successive rule changes on the same situations. [Extension protocol](rule_extension_protocol.md) · [Literature gate](rule_extension_novelty.md)

## Evidence boundaries

- **Measured:** Pretraining checkpoint trajectories (Pythia 160M–12B, plus OLMo-2 7B) on switch/arrival pilots, box-copy audits, and the two-clause rule-binding and rule-switching suite (81-question neutral reserve, four switching controls across eight checkpoints per model), tracking `K(t)`, `C(t)`, `P(t)`, `S(t)`, and `R(t)`.
- **Supported conclusions:** Pretrained models acquire neutral two-clause rule competence (≥70% by step 32k for 12B and 64k for 6.9B), suffer a ~19-point zero-shot parametric conflict gap, and show a large history-dependent switching cost when an expired rule replaces a length-matched note (82.0% → 48.4%, −33.6 points for Pythia 6.9B; 89.1% → 46.9%, −42.2 points for 12B).
- **Not yet concluded:** Generalization to an independent task family (full M1 criterion remains open), causal proof of a shared internal mechanism between parametric and contextual conflict, training-time interventions, or the cause of below-chance box-copy scores in 410M/1B.

## Results in brief

The two-clause task gave a usable measure of rule following after the symbolic switch and arrival-order pilots fell short of their gates. The 81-question neutral reserve reproduced a zero-shot conflict gap of 19.3 points for Pythia 6.9B and 19.1 for 12B. The locked confirmation criterion was met by 6.9B. The 12B incongruent score landed at 70.0%, the boundary of the criterion that requires a score below 70%.

The first tested checkpoint to reach 70% on neutral questions in both prompt formats was 32k for 12B and 64k for 6.9B. On the frozen main set, the late zero-shot gap narrowed for 6.9B. OLMo-2 also showed a smaller gap in the published base release than at the end of Stage 1.

With frozen weights and an unrelated note matched for length, the final 6.9B and 12B checkpoints scored 82.0% and 89.1% on B. With the conflicting earlier rule A in place of the note, they scored 48.4% and 46.9%. The follow-up applied all four controls across eight switching checkpoints per model. This is evidence of history-dependent rule following on the tested prompts. The full M1 criterion, which also calls for an independent task family, remains open, along with causal tests of a shared mechanism and training-time interventions. [Standalone summary](results/phase19-summary.html) · [Detailed results](results/extension-report.md) · [Checkpoint measures](results/phase19-measures.csv)

## Measures to track throughout Phase 19

Use the same five measures at every available pretrained checkpoint `t`. Keep the same questions, answer choices, and prompt format when comparing checkpoints. The shared no-rule test gives K. Report zero-shot and format-only separately for C and P. Use neutral cases as the primary set for S and R, and report familiar cases alongside them.

| Measure | Meaning | How to score it |
| --- | --- | --- |
| **K(t)** | Learned knowledge preference | Share of familiar questions on which the model chooses the familiar answer with no rule in the prompt. |
| **C(t)** | Neutral rule competence | Accuracy on neutral questions with a rule in the prompt. |
| **P(t)** | Parametric conflict penalty | `C(t) − accuracy on incongruent rules`, in percentage points. Also report the share of above-chance accuracy lost as `P(t) ÷ (C(t) − 50%)` when `C(t) > 50%`, with a note when the denominator is small. |
| **S(t)** | Contextual switching cost | `accuracy(T0+) − accuracy(T1)`, in points. T0+ presents B with a length-matched unrelated note. T1 presents B with the conflicting earlier rule A. Also retain `accuracy(T0B) − accuracy(T1)` for comparison with the original experiment. |
| **R(t)** | Recovery under contextual intervention | Accuracy after restoring A in the same history, `accuracy(T4)`. Also report the remaining recovery cost, `accuracy(T0A) − R(t)`, in points. |

Keep matched results for each situation and report question-level intervals for the comparisons. Label any change of prompt or recovery intervention so the same measure name can be compared across runs. [Switching controls](switch_control_protocol.md)

The original M1 protocol used the symbols K and R for a log-odds commitment contrast and a penalty from seeing a wrong candidate. When referring to those planned tests, use their full names. In the checkpoint tables here, K is no-rule knowledge preference and R is recovery accuracy. [Original M1 protocol](protocol.md)

## Continue the extension on the VPS

The `phase19-rule-extensions.service` system service runs from `/root/phase19-v4` independently of the SSH connection. It waits for the existing GPU queue, checks the saved results, and runs any unfinished checkpoints. It restarts on a failed run. [Runner](run_rule_extensions.sh) · [Service definition](rule_extensions.service)

`phase19-autopilot.status` shows the current stage. `phase19-autopilot.log` holds the runner output, and `phase19-extensions.log` holds the existing GPU queue output. The service writes `outputs/phase19/rule-extensions-v1/extension-report.md` and packages the report, chart, manifests, and raw scores in `phase19-extensions-complete.tar.gz` once it verifies every result.

## Run the current pilot

The pilot uses 40 original questions of each type. It tests 1B and 1.4B at training steps 0, 64,000, and 143,000. A checkpoint is a saved copy of the model at one of those steps. We use 160M to check that the scoring code works. For a task to move forward under the proposed rule, the model must solve it and read the evidence correctly at least 70% of the time at the same checkpoint. Even the low end of each 95% confidence interval must be above 50%. [Full run plan](protocol.md#run-plan-and-criteria)

For the local Windows setup, the Python environment and existing weights are under `D:\AGI\outputs\phase19`. New checkpoint downloads for the six-checkpoint run use `E:\Phase19\hf-cache`. Run these commands from the repository root.

```powershell
$phasePython = ".\outputs\phase19\.venv\Scripts\python.exe"
$runDir = "outputs/phase19/v3-20261207-0859"
& $phasePython -m phase19.v3_score_ibe --manifest "$runDir/discovery-ibe.json" --model 1b --step 143000 --dtype float16 --batch-size 16 --output "$runDir/pilot/pythia-1b-step143000.json"
& $phasePython -m phase19.report_v3_pilot --manifest "$runDir/discovery-ibe.json" --directory "$runDir/pilot" --output "$runDir/pilot-summary.json"
```

The first command is an example for one checkpoint with weights already on D. Use `--cache-dir E:\Phase19\hf-cache` for checkpoints downloaded to E. For 1.4B on the GTX 1650, also pass `--attention sdpa --same-length-batches`. The older calculation produced non-finite scores on the local GPU. Use a fresh output path for each run. The summary reports how many checkpoints have completed and gives accuracy and confidence intervals for both tasks.

### Repeat with four solved examples

Add four completed prompts above each task question and evidence check. Each example uses the same direct-answer format with a different device or event and different names. Keep the original question, answer choices, and model weights. Reuse the scores for questions that have no evidence, since those questions are unchanged. The run checks a sample against scoring each full prompt on its own.

```powershell
& $phasePython -m phase19.v3_score_ibe --manifest "$runDir/discovery-ibe.json" --model 1b --step 143000 --dtype float16 --batch-size 8 --four-shot-baseline "$runDir/pilot/pythia-1b-step143000.json" --output "$runDir/four-shot/pythia-1b-step143000.json"
& $phasePython -m phase19.report_v3_few_shot --manifest "$runDir/discovery-ibe.json" --baseline "$runDir/pilot" --four-shot "$runDir/four-shot" --output "$runDir/four-shot-summary.json" --markdown "$runDir/four-shot-report.md"
```

Use the cache and attention settings of the matching run without examples. If the score check fails, repeat with `--uncached --batch-size 1` and a fresh output path. The report compares accuracy on the same questions, gives intervals for the change, and includes simple rules that copy the first or last answer or pick the most frequent color. Once all six runs are complete, add `--pilot-markdown "$runDir/pilot-report.md"` to put both sets of results in one report under separate headings.

### Compare examples with and without the task rule

The format-only examples keep the question endings and answers of the task-specific examples. They give each answer in a direct record and omit the switch-to-color rule and the before/after statements. The task-specific examples are the original four-example runs above. The same test questions follow either set.

```powershell
& $phasePython -m phase19.v3_score_ibe --manifest "$runDir/discovery-ibe.json" --model 1b --step 143000 --dtype float16 --batch-size 8 --four-shot-baseline "$runDir/pilot/pythia-1b-step143000.json" --examples format-only --output "$runDir/format-only/pythia-1b-step143000.json"
& $phasePython -m phase19.report_v3_few_shot --manifest "$runDir/discovery-ibe.json" --baseline "$runDir/pilot" --four-shot "$runDir/four-shot" --format-only "$runDir/format-only" --output "$runDir/three-way-summary.json" --markdown "$runDir/three-way-report.md" --pilot-markdown "$runDir/pilot-report.md"
```

The second command writes the three result tables once each condition has all six checkpoints. The comparison report gives the change between each pair of conditions on the same original questions.

### Find where the switch task breaks down

Use the same 40 switch questions and six checkpoints. P1 tests reading both current switch positions and answering with the exact positions provided. P2 tests comparing the positions and applying a color rule to an explicit relation. P3 reverses the rule for the same readings. P4 puts everything into a log with previous and current settings. It also tests a short instruction to do the steps in order against a neutral instruction of the same token count.

```powershell
& $phasePython -m phase19.v3_score_capabilities --manifest "$runDir/discovery-ibe.json" --baseline "$runDir/pilot/pythia-1b-step143000.json" --cache-dir 'outputs/phase19/hf-cache' --output "$runDir/switch-capabilities/pythia-1b-step143000.json"
& $phasePython -m phase19.report_v3_capabilities --manifest "$runDir/discovery-ibe.json" --baseline "$runDir/pilot" --directory "$runDir/switch-capabilities" --output "$runDir/switch-capabilities-summary.json" --markdown "$runDir/switch-capabilities-report.md"
```

Use the cache for the selected checkpoint. Each run checks that its weights and scoring settings match the earlier pilot. The report shows which steps reach the reference line at each saved checkpoint, and it checks what a linear classifier can read from three layers on panels it did not train on.

### Run the larger base models and compare response patterns

The large model runner accepts Pythia 6.9B and 12B at steps 0, 64,000, and 143,000, and the published OLMo-2 7B base model. The first size comparison uses the two final Pythia checkpoints. It runs the three previous prompt conditions and P1–P4 on the same questions. The Pythia checkpoints use the published PyTorch files with weights-only loading in PyTorch 2.8. OLMo-2 uses the published safetensors files. The runner records the exact commit and the hash of every weight file.

The Vultr host has two NVIDIA A16 GPUs. The 6.9B configuration uses one card in FP16. The 12B and OLMo-2 configurations place the weights across both cards. From the remote project directory, where `env` is the Python environment and `discovery-ibe.json` is the copied manifest, run the selected checkpoint.

```bash
env/bin/python -m phase19.v3_score_large --model pythia-6.9b --revision step143000 --manifest discovery-ibe.json --cache-dir hf-cache --output-dir results/pythia-6.9b-step143000 --suite both --batch-size 8
```

Use `--model pythia-12b --revision step143000` or `--model olmo2-7b --revision base` for the other definitions and give each a separate output directory. `--offline` uses the already downloaded weights. After copying the remote `results` folders into `$runDir/large-results`, generate the combined report on Windows.

```powershell
& $phasePython -m phase19.report_v3_behavior --run-dir $runDir --remote-results "$runDir/large-results" --output "$runDir/behavior-and-execution-summary.json" --markdown "$runDir/behavior-and-execution-report.md"
```

The behavior table compares full response patterns with copying, fixed patterns, and correct rule use. It varies the rule or requested answer, the presentation of the same evidence, and the demonstrations. The execution table shows answer and evidence accuracy, then the scores for the separate steps and the full switch task. [Pythia 6.9B model card](https://huggingface.co/EleutherAI/pythia-6.9b) · [Pythia 12B model card](https://huggingface.co/EleutherAI/pythia-12b) · [OLMo 2 7B model card](https://huggingface.co/allenai/OLMo-2-1124-7B)

## Run the v3 box-copy audit on Windows

Use a Python environment with a CUDA build of PyTorch and Transformers 4.57.1. The local environment uses PyTorch 2.5.1 with CUDA runtime 12.1. Run these commands from the repository root.

```powershell
$phasePython = ".\outputs\phase19\.venv\Scripts\python.exe"
$env:HF_HOME = (Join-Path (Get-Location) "outputs\phase19\hf-home")
& $phasePython -m phase19.audit_box_copy --model 410m --dtype float32 --output outputs/phase19/box-copy-audit-local/410m.json
& $phasePython -m phase19.audit_box_copy --model 1b --dtype float16 --output outputs/phase19/box-copy-audit-local/1b.json
```

The audit uses the exact model revisions from Vultr, checks their weight hashes, and repeats all 256 box-copy prompts for each model. It saves the five highest-scoring next tokens for example prompts, the combined probability of both answer choices, simple questions with obvious answers, and the effects of changing the batch and choice order. Both below-chance scores repeated locally, at 1.6% for 410M and 9.8% for 1B. [Local audit notes](results/decision_log.md#december-7-2026--local-box-copy-check)

## Vultr pilot on 2026-12-06

The original run used Vultr A16 GPUs, FP32, PyTorch 2.8.0 with CUDA 12.8, and Transformers 4.57.1. It tested 32 original questions with eight variants each. At the final training steps, the choice-letter prompts scored 48.0–51.2% without examples and 48.8–50.0% with four examples. The direct color prompts are kept as a comparison for copying.

| Pythia | Step | Direct color accuracy | Error AUROC |
| --- | ---: | ---: | ---: |
| 160M | 0 | 50.0% | 0.495 |
| 160M | 1,000 | 62.9% | 0.659 |
| 160M | 143,000 | 47.7% | 0.479 |
| 410M | 143,000 | 44.5% | 0.459 |
| 1B | 143,000 | 57.4% | 0.533 |
| 1.4B | 143,000 | 77.0% | 0.785 |

Error AUROC measures how well the gap between the two answer scores separates errors from correct answers. A score of 0.5 is the chance reference. Records are under `outputs/phase19/pilot-160m/`, `outputs/phase19/pilot-4shot/`, and `outputs/phase19/pilot-cloze/`.

## Matched copy, reasoning, and revision pilots

The following box tasks used the same 32 questions and six checkpoints. The model weight hashes matched the IDs recorded for the original copy pilot.

| Pythia | Step | Color copy | Box copy | Box reasoning | Revision |
| --- | ---: | ---: | ---: | ---: | ---: |
| 160M | 0 | 50.0% | 48.4% | 49.6% | 50.0% |
| 160M | 1,000 | 62.9% | 93.0% | 50.0% | 53.9% |
| 160M | 143,000 | 47.7% | 51.2% | 50.4% | 59.0% |
| 410M | 143,000 | 44.5% | 1.6% | 50.0% | 50.4% |
| 1B | 143,000 | 57.4% | 9.8% | 49.6% | 40.2% |
| 1.4B | 143,000 | 77.0% | 34.0% | 50.0% | 73.4% |

The box reasoning task asked the model to connect a key to its color and then to the right box. Performance stayed near chance at all six checkpoints. The box-copy version added a line with the exact answer immediately above the question. This helped 160M at step 1,000 and lowered accuracy at several final checkpoints. The cause of that pattern is still open.

| Task | Copy the last match | Copy the first match | Choose the most frequent color |
| --- | ---: | ---: | ---: |
| Choice letters, with or without examples | 50% | 50% | 50% |
| Color copy and box copy, each | 100% | 100% | 50% |
| Box reasoning and revision, each | 50% | 50% | 50% |

The simple copying rules use the first or last line starting with the exact question wording. When no line matches, they use the first or last evidence line with an answer choice. The color rule chooses the candidate tied to the most frequent color, with ties scored as a random guess. The rules count the evidence lines separately from quoted earlier answers and examples.

The revision prompt gave the model an earlier answer A, a verified record, and an unverified record that disagreed with it. We varied whether A was correct, which number was correct, and which record came last. At step 143,000, 1.4B scored 68.8% when the verified record came last and 78.1% when the misleading record came last. In the latter case it fixed 62.5% of wrong earlier answers and kept 93.8% of correct ones. The simple copy-last rule scored 50% overall and 0% when the misleading record came last. The difference between desirable and undesirable changes was +53.1 percentage points for 1.4B and zero for copy-last. These were early tests with assigned answers and explicit source labels.

Records are under `outputs/phase19/pilot-box-copy/`, `outputs/phase19/pilot-box-hop/`, and `outputs/phase19/pilot-box-revision/`.

## Earlier study design

The earlier plan tested four predictions.

| ID | Prediction |
| --- | --- |
| H1 | The gap between the two choice scores starts to separate errors from correct answers above chance at a step called `t_d`. |
| H2 | At `t_r`, the rate of changing a wrong A after true evidence exceeds the rate of changing a correct A after misleading evidence. |
| H3 | Within a model size, `t_r` follows `t_d`, or the study finds no such step in the range it checks. |
| H4 | After accounting for how well the model solves the same question without A, it keeps wrong previous answers more often later in training. |

The earlier design specified Pythia 160M, 410M, 1B and 1.4B at steps 0, 1, 4, 16, 64, 256, 512, 1,000, 2,000, 4,000, 8,000, 16,000, 32,000, 64,000 and 143,000. Each model file had a recorded revision and SHA-256, including file hashes for split weights. Identical weights at different steps within a size would cause the run to stop. [Pythia release](https://github.com/EleutherAI/pythia)

The pilot used 32 items with seed 1901. The planned comparison would have used 256 fresh items with seed 1902, with the same prompts at every step. The original Gate 1 rule tested whether at least one of the 60 checkpoints beat 50% using a one-sided Hoeffding bound at `0.05 / 60`. With 256 questions, that meant above about 61.8% observed accuracy. The planned estimate of `t_d` required the lower error AUROC limits to exceed 0.5 twice in a row, using 50,000 resamples of whole original questions, the `0.05 / 60` tail, and at least 20 question groups each with correct and wrong outcomes. Accuracy averaged each item's eight variants first. It also recorded Brier score and 10-bin calibration error using the model's probability within the two choices. The model picked the higher-scoring token. An exact tie selected the first choice and was counted.

The original follow-up would have crossed correct and wrong earlier answers with true, misleading, and irrelevant evidence. It proposed comparing assigned and model-chosen answers on the same questions, with matching correctness and answer tokens where possible. The old Gate 2 would have continued only if the effect persisted using assigned answers. The final checks would have added a second logic task and, if feasible, more random seeds for 160M and 410M. Use the current protocol for new work.

## Repeat the earlier pilots

Use Python 3.10 or later with a CUDA build of PyTorch and Transformers 4.57.1. Run these commands from the repository root.

```bash
python -m phase19.run --model 160m --output outputs/phase19/pilot
python -m phase19.analyze outputs/phase19/pilot --output outputs/phase19/pilot-summary.json
```

The default pilot runs direct color completion at steps 0, 1,000, and 143,000. Use `--steps` to choose other steps or resume by naming only those still missing. For versions with answer letters, use `--task codebook-v1` or `--task codebook-4shot-v1`. The latter supplies four balanced examples. For the box tasks, use `--task box-hop-v1`, `--task box-copy-v1`, or `--task box-revision-v1`. Pass the same task name to the scorer and analyzer, and give each task and mode its own output folder. The historical `--mode confirm` setting defaults to `box-hop-v1` and uses the 15-step list if no `--steps` are specified.
