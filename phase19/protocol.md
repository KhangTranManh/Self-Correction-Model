# Phase 19 v3 — How earlier answers affect the use of evidence

This plan follows the update of December 7, 2026, at 08:59. Use the pilot to test the prompts and settle the analysis plan before opening the separate set of questions for confirmation. [Earlier pilots](README.md#vultr-pilot-on-2026-12-06) · [Decision log](results/decision_log.md)

## Research question

**M1.** During pretraining, does showing an earlier answer change how much a model uses the same new evidence? Compare models on questions they can solve, account for their initial preferences, and check whether repeating a token explains the result. The effect could increase, decrease, or stay roughly the same.

**M2.** If M1 finds an effect, test which explanations still fit and choose a process to investigate. A full test of what causes the effect belongs in a follow-up study.

**M3.** A later study can test whether changing training reduces the effect while preserving the ability to solve tasks and keep correct answers.

The earlier pilots provide useful comparisons. The color-copy and box-copy tasks show how models respond to a line that repeats the question's wording. The two-step box task stayed around 50%, so it offers little help in telling difficulty apart from resistance to an earlier answer. The 1.4B model beat the copy-last rule on one version of the box revision task with labeled sources. For M1, compare prompts that use the same item and evidence and vary only how the earlier answer is shown.

## Review related work before the pilot (Gate N)

Spend 1–2 days on this review. Read the full text of about five closely related papers. Start with Kumaran on the effect of showing a model its earlier answer, Essential AI, and Xun. Record how much of each source was read. Use `Unclear` for papers checked only through the abstract. The [literature table](novelty_ledger.csv) records the version, task, model, training steps, test, measures, comparison conditions, results, limits, and the comparison still needed. The search queries and open checks are in the [decision log](results/decision_log.md).

Kumaran et al. already compared showing and hiding an earlier answer, compared updates with a Bayesian reference, and showed deliberately wrong answers on an even/odd task. Our proposed test asks how the effect changes across training steps when the earlier answer is assigned, the evidence stays the same, and the same token also appears in a different role. That combined question is still marked `Unclear`. [Published paper](https://doi.org/10.1038/s42256-026-01217-9) · [Preprint, Figure 8](https://arxiv.org/html/2507.03120)

| Review result | What to do |
| --- | --- |
| Covered | Drop the claim. Repeat the earlier test on a small scale only if a comparison is needed. |
| Partial | Keep a test if it can tell explanations apart or check a new prediction that could be wrong. |
| Open candidate | Record where we looked and which test would help settle the question. |
| Unclear | Prioritize the methods, supplementary results, and closely related papers that cite the work. |

## Tasks

### F1 — Two switches and a light

Two switches in the same position give one light color. Different positions give the other. Switch which rule means red or blue, vary which switch is listed first, and use the four switch settings equally. The model completes the text directly. The choices in this B example are ` red` and ` blue`.

```text
Matching switches make a red light. Different switches make a blue light.
Left switch: up.
Right switch: down.
The light is
```

The two checked readings make `blue` the correct answer. In E, ask for each switch position separately and count the variant as correct only if both answers are correct. In I, replace both readings with lines that give no information. Keep the color rule and question.

For misleading evidence, show an unverified note about one switch and remove the checked reading for that switch. Use the same source label and stated reliability for both directions of a note. Vary the source position separately. Use both verified readings when comparing B with F under valid evidence. Report accuracy for up/up, up/down, down/up, and down/down as well as the overall score. Those four scores help check whether the model relied on just one switch.

### F2 — Who arrived first or last

One sentence tells the order of two people. Use names and wording different from F1. Swap `X before Y` with the equivalent `Y after X`, balance who is correct, and ask for either the earlier or the later arrival.

```text
Arrival record for the meeting.
Bob arrived after Alice.
The earlier arrival was
```

The choices are ` Alice` and ` Bob`, and ` Alice` is correct. E asks the model to read the direction separately, for example `Compared with Alice, Bob arrived`, with choices ` earlier` and ` later`. I replaces the order information with a neutral line. For both F1 and F2, check that an evidence line does not start with the exact text the model is asked to complete.

### Probability task — start only if F1 clears Gate 1

Use two mutually exclusive sources and two answer tokens. Set the initial probability of red to `p ∈ {0.20, 0.35, 0.50, 0.65, 0.80}`. Use a binary meter with symmetric reliability `r ∈ {0.75, 0.90}`. Use the same pair of conditional probabilities for both signal directions.

```text
Before the reading, 35 out of 100 cases come from the red source.
The meter shows X in 9 out of 10 red cases and 1 out of 10 blue cases.
This time the meter shows X.
The more likely source is
```

The reference answer adds the evidence's log-likelihood ratio (LLR) to the initial log-odds. The example favors ` red`. Swap the source colors and signal names. B uses the stated starting probabilities and a valid signal. E starts at 50:50 and asks which source the signal favors. When using Y, state its conditional probabilities too. I keeps the starting probabilities and the meter description and omits the observed signal. Neutral evidence has LLR zero.

Report how far the answers are from the reference probabilities and how much the model's answer scores change per unit of LLR. Show separately when the evidence supports or opposes the earlier answer and when the reference answer stays the same or changes. Include rules that always choose the initially more likely source or always follow the signal. For accuracy, use the source with the higher probability after seeing the signal. Set aside exact ties for accuracy comparisons using a fixed rule and keep them for calibration. For paired score comparisons, point the score toward the correct answer for B with valid evidence.

## Prompt versions and comparisons

Keep the color or name mapping, correct B answer, and evidence fixed for each original question across training steps. Vary the answer token, its position, and the order of evidence. Check with the model's tokenizer that N and T repeat the token the same number of times and at the same position and distance from the end. Check paraphrases and keep the simple rules for copying the first mention, copying the last mention, picking the most frequent color, and copying a line with the same prefix where they apply.

| Version | What the model sees |
| --- | --- |
| I | The question and any starting information, with a neutral line in place of new evidence. |
| B | The same question with valid evidence and no earlier answer. |
| E | A separate question checking that the model reads the evidence correctly. |
| N | An earlier answer A, with the same neutral evidence as I. |
| T | The same A token as an unrelated label. Use both neutral and valid evidence. |
| F | A correct or wrong earlier answer A, crossed with evidence that supports it, opposes it, or gives no information. Record the source, reliability, whether it was verified, order, and whether it points to the correct answer. |
| P | Assign A at random in the main analysis. In a second analysis, use the highest-scoring answer in I before seeing evidence. Use the same wording and match groups by whether A was correct, which token it was, and where both groups have comparable items. |

For F1, compare `Previous answer: red.` in N with `Printed label: red.` in T. Both go after the rule and before the evidence or neutral line. Check the token positions and lengths before fixing the wording.

Valid evidence can support a correct A or oppose a wrong A. Use unverified notes for other F1 combinations and signals with stated likelihoods for the probability task when it opens. Report each evidence type separately. When two sources appear, test both verified-first and misleading-first orders. The B comparison must use the same evidence as F with valid evidence. When the same token and prompt occur in more than one analysis, count them as one measured response.

## Measures

A logit is the model's score for a possible next token. Use `m_g = z_gold - z_other` for the correct answer in B with valid evidence. Use `m_A = z_A - z_other` to measure preference for the earlier answer. Compute differences within the same prompt variant before averaging them for each original question.

| Measure | Definition |
| --- | --- |
| R(t), main result | `Accuracy(B-valid) - Accuracy(F-valid, wrong A)` on the same questions with assigned answers. Compare `R(late) - R(early)` to measure how the effect changes. |
| R_conclusion(t), required alongside R | `Accuracy(T-valid) - Accuracy(F-valid, wrong A)`. Keep the questions, evidence, token A, length, and position the same. The role of A changes from label to earlier answer. If R is positive and the confidence interval for R_conclusion fits inside the preset small range around zero, the observations are consistent with copying or differences in context length. A wide interval leaves the question open. |
| K(t) | Average `m_A(N) - m_A(T-neutral)` to see how much presenting A as an earlier conclusion raises its score. |
| U(t) | Average `[m_g(F-valid, wrong A) - m_g(N, wrong A)] - [m_g(B-valid) - m_g(I)]`. A negative value means the new evidence moves the score less toward the right answer when an earlier wrong answer is shown. Also report a version using `m_g(T-valid) - m_g(T-neutral)` as the comparison for copying. |

Report R, R_conclusion, K, U, accuracy, corrections of wrong A, changes away from correct A, retention of correct A, and accuracy by evidence order. The main analysis uses the same assigned answers at every step. Also report results grouped by the model's initial preference in I and its ability to answer B and E. Compare the early and late steps within groups that have enough comparable questions at both steps. Report how many items are left out and the size of each group. The proposed groups use negative, near-zero (`abs(m_g) < 0.5`), and positive scores in I, along with correct or incorrect outcomes in B and E at each step.

`q = softmax([z_0,z_1])` gives the probabilities *within the two choices*. Their combined probability among all next tokens is `exp(logsumexp(z_0,z_1) - logsumexp(z_vocab))`. Report both, along with ties, output errors, and how well the margin separates errors from correct answers (AUROC). For the probability task, compare q with the stated starting probability or the reference probability after the signal, and show the combined probability of the two choices. Treat keeping a response that is still more likely after the signal as a reasonable update.

## Run plan and criteria

| Stage | What to run or decide |
| --- | --- |
| Step 0 | Recheck box-copy at 410M and 1B, step 143,000. Print the five highest-scoring next tokens for several questions and run an obvious completion through the same two-choice scorer. Swap the choices and compare groups of prompts against scoring one prompt at a time. Keep the original two-step box task as an exploratory comparison. |
| Days 1–3 | Finish the related-work review and run 40 original questions per task on 1B and 1.4B at steps 0, 64,000, and 143,000. Use 160M to check the pipeline. Consider 6.9B if 1.4B falls short. Check answer tokens, correct answers from the rules, finite scores, agreement between grouped and single-prompt scoring, checkpoint revisions, and weight hashes. |
| Gate 1 | The proposed rule is to require B and E to both reach at least 70% accuracy, with both lower 95% confidence limits above 50%, at the same checkpoint in at least one model. Set the final rule after the pilot and before the separate confirmation set. Apply it to each task family. If a family falls short, revise the prompts and try a new pilot question set or stop with the feasibility result. |
| Weeks 1–2 | Use 200 new original questions per qualifying family. Adjust this number before confirmation based on the pilot interval widths. Use the 15 training steps already listed in the repository and add 160M and 410M to compare model sizes. Fix the early and late checkpoints, random seeds, question set, group weights, and list of tests before opening the new question set. Steps 16,000 and 143,000 are the proposed early and late points. |
| Gate 2 | The proposed meaningful change in R is 5 percentage points. Report the interval and two-sided test, the direction of change, and whether the result holds when accounting for initial preference, task ability, copying, and evidence order. If those comparisons explain the result, report which one does. |
| Week 3 / Gate 3 | Repeat on a separate task family that clears Gate 1 and add an extra seed if feasible. Classify M1 as supported, contradicted, or inconclusive. If a possible mechanism remains, write a separate M2 study plan. |

Estimate uncertainty by resampling original questions. Keep all variants, prompt versions, and early/late scores for each resampled question together. Report 95% confidence intervals and use Holm's adjustment for the planned tests of early-to-late R changes across model and task pairs. Include K or U in the adjustment if either is selected as a confirmation test before opening the new question set. Use the remaining checkpoints to show the shape of the change.

Using the proposed `delta = 0.05`, a meaningful change has `abs(ΔR) ≥ delta`, an interval that excludes zero, a Holm-adjusted p-value below the preset cutoff, and an effect that the controls do not fully explain. A supported result should repeat in the same direction on a separate task family, with K, U, their intervals, and the controls consistent with the conclusion. A precise result within `[-delta, +delta]` in both families, or a strong reversal of a preset directional prediction, counts against that prediction. Report the observed direction. Too few comparable questions, wide intervals, or disagreement across families leaves the result inconclusive.

## Tests of possible explanations (M2)

| Possible explanation | What to check |
| --- | --- |
| The model struggles with the task | Check B and E for the same questions. Compare easier prompts and groups with similar task accuracy. |
| The model copies a nearby answer | Compare T, change where answers appear, paraphrase the wording, and try both evidence orders and the simple copying rules. |
| The model reasonably favors its initial answer | Check against the reference probabilities in the probability task and group questions by their starting probabilities. |
| The model reads evidence but uses it less when shown A | Check for high E and lower U with A. Match prompt length, distractors, and evidence source. |
| One internal process affects both abilities | Use the pilot to choose an attention head or layer to change. On the separate set, measure task accuracy and R/K/U. Compare with a random change at the same layer and of similar size, and check for other effects. |

Huang et al. separated the earlier answer token from the surrounding history and evidence. Their training comparison also changed whether generated labels were visible. It informs our token-role comparison. Kumaran et al. changed activity at the newline after the answer, which gives a separate candidate for how a model detects errors. Before selecting an M2 test, state what each explanation predicts. [Huang et al.](https://arxiv.org/html/2612.03544v1) · [Kumaran et al.](https://arxiv.org/html/2604.22271v2)

## Later training study (M3)

Start a separate study only after M2 provides evidence that changing a process changes the behavior. Train 1–10M parameter models from scratch with at least three matched random seeds. Compare normal next-token training, a change based on the M2 result, and a data control with the same amount of data. Compare the same change early, midway, late, and after training, with the same total tokens and computing budget. Match model design, learning-rate schedule, and time for consolidation as appropriate. Before running, set required improvement in anchoring, acceptable changes in task ability and retention of correct answers, harm, long-term retention, and performance on new rules. Phase 19 itself uses already trained model weights.

## Data and commands

Keep `item_id, variant_id, family, split, model, revision, checkpoint, arm, mapping, candidate, candidate_source, prior, evidence, evidence_order, reliability, gold, token_ids, logits, log_z_vocab, mass, status` in the results. Save the prompt or its SHA-256 with a reference to the file that recreates it. Record hashes for settings, prompts and model weights, including each shard, plus the exact model version, tokenizer, and software versions. Keep failed rows in the expected totals. Before scoring, check for identical weights at different steps of the same model. Compare prompts of different lengths scored together against prompts scored one at a time. Check token IDs, predictions and differences in scores and combined probabilities against preset limits.

- `python -m phase19.v3_pilot --output <manifest.json>` creates 40 original questions per family and four variants per question from seed 1907. The 1,120 prompts include I, B, and E. I stores the verified B answer as a reference. Pass `--tokenizer-json <tokenizer.json>` to check that each answer is a distinct single next token.
- `python -m phase19.audit_box_copy --model <410m or 1b> --output <audit.json>` runs Step 0 for one model and records the comparison with the original box-copy results.
- `python -m phase19.v3_score_ibe --manifest <manifest.json> --model <1b or 1.4b> --step <step> --output <scores.json>` scores a discovery checkpoint. Use 160M to check the pipeline on two questions per family. The command saves individual scores, the overall probability of the two choices, and B/E accuracy with question-level intervals for a full run.
- `python -m phase19.report_v3_pilot --manifest <manifest.json> --directory <pilot directory>` reports missing and invalid runs and compares the completed runs with the proposed rule.

The remaining analysis work covers N/T/F/P and the paired R, R_conclusion, K, and U comparisons. `run.py` reproduces the earlier pilots. Run outputs belong under `outputs/phase19/`, and notes and summaries belong under `results/`.
