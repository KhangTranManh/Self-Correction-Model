# Phase 19 — Decision log

## December 7, 2026 — Expanded two-clause rules

The v2 amendment was written before the new scores. It added 20 neutral candidates per answer pair and widened the shared no-rule screen from 35–65% to 25–75%. The screen selected 40 originals, five per pair. Six selected originals came from the added pool. The audit retained all 416 candidates, including 295 rejected and 81 eligible beyond the quota. Both final models and all follow-up runs used the same frozen question list. Each run scored 40 originals per rule type, eight variants per original, and both prompt formats.

At step 143,000, neutral accuracy was 77.8% and 88.8% for 6.9B and 81.6% and 95.6% for 12B in zero-shot and format-only prompts, respectively. Incongruent zero-shot accuracy was 63.1% and 65.6%. Both checkpoints passed the planned neutral gate and the follow-up criterion. The zero-shot gaps from neutral to incongruent were 14.7 and 15.9 percentage points, respectively.

From step 64,000 to 143,000, the gap narrowed by 8.4 points for 6.9B (paired 95% interval −14.4 to −2.5) and widened by 3.8 points for 12B (−2.5 to +10.0). Familiar answers on no-rule prompts changed by −1.3 and +2.5 points, with both intervals including zero. The gap was already present at both intermediate checkpoints. OLMo-2 7B Base scored 94.4% neutral and 83.1% incongruent in zero-shot, and 98.4% in both groups with format-only examples. Pythia ran in FP16 and OLMo-2 ran in BF16. All five runs passed the score check.

The report is in `outputs/phase19/two-clause-rules-v2/two-clause-report.md`. The screening CSV, frozen evaluation manifest, and raw score files for all checkpoints are in the same run directory.

## December 7, 2026 — Two-clause rules and changing the rule

The new design states both answer words and crosses the observation with clause order. All 16 words passed the leading-space and full-prompt tokenizer checks for Pythia 6.9B, Pythia 12B, and OLMo-2 7B. The two final Pythia checkpoints each scored 256 preview prompts and 592 no-rule prompts on Vultr. The rule-change preview compares the same observation, wording, clause order, and examples under the familiar rule and its reverse.

In the zero-shot preview, 6.9B changed its answer on 31 of 64 matched pairs, and 12B changed on 36 of 64. With format-only examples, those counts were 53 and 48, respectively. The number correct under both rules was the same as the number that changed in each of these four conditions. On the exact rain example with no rain and the reversed rule, 12B chose `wet` in both formats, and 6.9B chose `dry` in both formats.

The shared no-rule filter selected 15 of the planned 40 neutral originals. Both observations had to fall within the 35–65% range at both final checkpoints. `light/dark` and `loud/quiet` yielded zero shared eligible originals. This preview covers familiar rules. The neutral gate stays pending. See `outputs/phase19/two-clause-rules-v1/two-clause-report.md` for scores, the matched pairs, and screening counts.

## December 7, 2026 — Repeated answers and a one-step language check

The comparison now reports the most common answer in P1 given states and both P2 tests. Every checkpoint chose a single answer on all 160 P2 comparison variants. Pythia 12B chose `red` on 155 of 160 P1 given-state variants and 140 of 160 P2 given-relation variants. It chose `different` on every P2 comparison variant.

The same 12B checkpoint and scorer answered four simple English questions correctly, including the rain example. The check used two `wet` and two `dry` answers. The correct token ranked first in the vocabulary on all four prompts. The test shows that the scorer can return the expected answer on simple language cases. These prompts vary in content as well as wording from the switch task. See `outputs/phase19/v3-20261207-0859/behavior-and-execution-report.md` for the exact prompts and scores.

## December 7, 2026 — Larger models and separate switch steps

The six local Pythia checkpoints completed P1–P4 on the GTX 1650. On the separate compare step, each scored 50%. Full-log accuracy ranged from 50.0% to 51.9%. The guided instruction on the 1.4B final checkpoint increased the conflicting-record subset score by 2.5 points over the equal-length neutral instruction. The paired 95% interval ran from −3.8 to +8.8 points.

Pythia 6.9B and 12B at step 143,000 completed all three earlier prompt conditions and P1–P4 on Vultr. The 6.9B run used one A16, and the 12B run used both cards. The 12B zero-shot and step tests repeated scoring one prompt at a time after the grouped score check changed an answer. The final records passed the check. The OLMo-2 7B base release has a pinned configuration and passed the tokenizer check for the same prompts.

On arrival order, 12B format-only reached 68.75% on the main question and 100% on the evidence check. Its main-question accuracy was 8.75 points higher than 6.9B with the same examples, with a paired 95% interval of 3.1 to 14.4 points. All conditions were below the proposed pilot rule. On P1–P4, 6.9B and 12B read both current switch settings correctly on 96.9% and 71.9% of variants. Both scored 50.6% on color when given the exact settings and 50.0% when asked only whether the settings match. Both answered correctly under both rules on 5.0% of full-log pairs.

The new report compares each model's full response patterns with copying, fixed patterns, and rule use, then shows the scores from the separate steps. Results and paired size comparisons are in `outputs/phase19/v3-20261207-0859/behavior-and-execution-report.md`. The local switch report is in `outputs/phase19/v3-20261207-0859/switch-capabilities-report.md`.

## December 7, 2026 — Format-only examples

The GTX 1650 scored the six checkpoints with four format-only examples before each question with evidence and each evidence check. The examples kept the question endings and answers from the task-specific run. They gave answers in direct records and omitted the switch rule and the before/after statements. The test questions were the same in all three conditions. The run scored 4,800 new prompts and reused the 1,920 scores for unchanged questions without evidence. All six runs passed the score check.

At 1.4B step 143,000, the light-color question scored 49.4% with no examples, 47.5% with format-only examples, and 63.75% with task-specific examples. Both kinds of examples brought the separate switch-reading check to 75.0%. The 95% interval for the task-specific gain over format-only reached zero at its lower end. At the same checkpoint, the arrival-order question scored 54.4%, 61.9%, and 50.6%, respectively. The format-only gain over task-specific was 11.25 percentage points, with a paired 95% interval of 6.9 to 15.6 points. Both example conditions scored 50.0% on the separate arrival-order evidence check at that checkpoint.

Both tasks fell short of Gate 1 in all three conditions. These comparisons cover the specific example sets tested, including their differences in wording and length. The three result tables are in `outputs/phase19/v3-20261207-0859/pilot-report.md`. The paired differences and example prompts are in `outputs/phase19/v3-20261207-0859/three-way-report.md`.

## December 7, 2026 — Four solved examples

The GTX 1650 repeated the direct-answer pilot at the same six checkpoints. Four solved examples went before each task question and evidence check. The run scored 4,800 new prompts and reused 1,920 scores for the unchanged questions without evidence. Each run used the same weights, precision, and attention calculation as its zero-shot match. All six accepted runs passed the score check. The grouped calculation for 1.4B step 143,000 exceeded the score tolerance, so the accepted run scored each full prompt on its own.

The best switch result was at 1.4B step 143,000. The answer accuracy rose from 49.4% to 63.75%, and the check for reading both switches rose from 64.4% to 75.0%. The paired 95% interval for the answer gain was 8.1 to 20.6 percentage points. The first-copy, last-copy, and most-frequent-color rules each scored 50.0% on that question. The best arrival-order answer accuracy was 56.9% at 1.4B step 64,000, up from 50.6%. All four trained checkpoints answered `later` on all 160 checks for reading arrival order after the examples were added. Each scored 50.0% on that check.

Both tasks fell short of the proposed Gate 1 rule, which requires at least 70% on both the main question and the evidence check at the same checkpoint, with both lower confidence limits above 50%. These results cover one fixed set of four examples per prompt type. The zero-shot and few-shot tables are in `outputs/phase19/v3-20261207-0859/pilot-report.md`. The paired changes and simple rule scores are also in `outputs/phase19/v3-20261207-0859/four-shot-report.md`.

## December 7, 2026 — Six-checkpoint pilot complete

The GTX 1650 scored all six planned 1B and 1.4B checkpoints at steps 0, 64,000, and 143,000. Each run scored 1,120 prompts from the same list of 40 original questions per task, for 6,720 scores total. The saved runs passed the checks that compare scores from grouped and single-prompt runs. The model files were checked against their recorded revisions and hashes.

Neither task met the proposed Gate 1 rule. The highest accuracy for the switches question was 50.0%. The highest accuracy for the arrival-order question was 54.4% (95% interval 51.2–57.5%) at 1.4B step 143,000. Two checkpoints scored 80.0% on the separate check for reading arrival-order evidence. Their accuracy on the main question was 52.5% at 1B step 143,000 and 50.6% at 1.4B step 64,000.

The first 1.4B attempts produced non-finite FP16 scores in the earlier attention calculation, including on prompts of equal length. All three accepted 1.4B runs kept the same weights in FP16 and used the SDPA math calculation with equal-length groups. The 1B runs used the original attention calculation. The run files record these settings. This pilot ends at Gate 1, before any test of earlier answers or any larger confirmation run. Full scores and intervals are in `outputs/phase19/v3-20261207-0859/pilot-report.md`.

## December 7, 2026 — Local box-copy check

The GTX 1650 ran on drive D using PyTorch 2.5.1+cu121, CUDA runtime 12.1, and Transformers 4.57.1. Both checkpoints had the same weight hashes as the Vultr runs. Each local run scored all 256 prompts in groups of four. We inspected the five highest-scoring tokens for eight prompts per checkpoint.

| Checkpoint | Local precision | Vultr score | Local score | Largest score change after swapping choices and scoring prompts one at a time |
| --- | --- | ---: | ---: | ---: |
| 410M, step 143,000 | FP32 | 4/256 (1.6%) | 4/256 (1.6%) | 0.00032 |
| 1B, step 143,000 | FP16 | 25/256 (9.8%) | 25/256 (9.8%) | 0.01563 |

Both models ranked Paris first for the capital-of-France prompt. For `1 + 1 =`, both chose 2 over 9, although 0 ranked first among all tokens. In one box-copy example with the correct answer 8, both models ranked 4 first. The checks found no error in matching the answer choices to tokens or in reading their scores. The low box-copy scores repeated on the local machine. The reason the models prefer the wrong number here is still open. Keep box-copy and the two-step box task as comparisons. Full reports are in `outputs/phase19/box-copy-audit-local/`.

The 160M model at step 143,000 scored 56 prompts from the new pilot in FP32. The largest score difference between grouped and single-prompt runs was 0.00079. The FP16 try stopped after producing non-finite scores, before saving results. Check score validity for each model and checkpoint before using that precision in the pilot. The report is in `outputs/phase19/v3-20261207-0859/smoke-160m.json`.

## December 7, 2026 — 08:59 protocol update

The source Word file had SHA-256 `a2ad400c9276176396452edfa6903a1ccd8500ec1486614b509c77e5fb671e9a`. The update added the box-copy check, chose a simple before/after task for the second family, and postponed the probability task until F1 clears Gate 1. It made `R_conclusion` a required comparison alongside R and limited the related-work review to 1–2 days.

The updated list contains 1,120 prompts for the two tasks. Both answers in each prompt were checked against the cached Pythia 160M tokenizer. The list is `outputs/phase19/v3-20261207-0859/discovery-ibe.json`. The pilot uses 1B and 1.4B at steps 0, 64,000, and 143,000. The 160M model is for checking that the pipeline runs. The local Python environment, package cache, existing checkpoints, and run logs are under `D:/AGI/outputs/phase19/`.

## December 7, 2026 — Earlier v3 setup

The first I/B/E prompt list used 40 original questions per family and four variants of each. There were 1,120 prompts. The generator checked balanced answers, answers from the task rules, and single-token choices before loading a model. At this point, the scoring changes and versions N/T/F/P were still to be built.

| Area | What had been done and what was decided |
| --- | --- |
| Earlier pilots | Retained six checkpoints for copying, two-step box reasoning, and answer revision with different evidence orders. The 1.4B model scored 78.1% with misleading evidence last. The box reasoning scores were 49.6–50.4%. |
| GPU scoring | Kept the code that reads next-token scores, checks answer tokens, records exact model revisions and hashes each weight file. The new study also needed batched versus single-prompt checks, reference answers, combined probability for both choices, and checks for duplicate weights across steps. |
| Related-work review | Kept a table of 14 papers. The proposed combination of training-step comparisons and prompt controls remained **Unclear**. Several findings on earlier answers, reflection, and the difference between reading a signal and changing behavior were already known. |
| M1 | Defined the two tasks, prompt versions I/B/E/N/T/F/P, R/K/U, and the rules for deciding whether to continue. The pilot and separate confirmation set had yet to run. |
| M2 and M3 | Set out tests of possible explanations and the conditions for a separate training study. This phase includes only the initial M2 checks. |

[Protocol v3](../protocol.md) · [Literature table](../novelty_ledger.csv) · [Earlier results](../README.md#matched-copy-reasoning-and-revision-pilots)

## December 7, 2026 — Related-work search (Gate N)

| Question | Search used | What we found |
| --- | --- | --- |
| M1 | `choice-supportive bias pretraining checkpoints belief revision training dynamics evidence integration anchoring developmental LLM arxiv ACL OpenReview Semantic Scholar` | Kumaran et al. is closest. They compared showing or hiding the earlier answer and used a Bayesian reference. Their preprint also showed a deliberately wrong prior answer for an even/odd task. |
| M1 | `site:aclanthology.org "belief revision" anchoring evidence language models checkpoints research` and `site:openreview.net choice supportive bias evidence "belief" language models pretraining checkpoints` | Kept Belief-R and When Tools Hurt. They are relevant to exact copying, initial preference, and presenting the same clue in different ways. The OpenReview result for Kumaran's group is another version of the same work. |
| M1 | `site:semanticscholar.org "Competing Biases underlie Overconfidence and Underconfidence in LLMs" citations pretraining belief revision` | Checked web search results. A full check of the papers citing it on Semantic Scholar is still open. |
| M2 | `competence rigidity shared mechanism induction heads copying belief update causal mediation pretraining language models arxiv ACL OpenReview` | Kept induction heads as one way a model might copy a pattern, along with work on learning from examples without copying. Compared with Lagged Coupling, Decodable In-Context State, and Kumaran et al. on changing confidence and abstention. |
| M3 | `self-correction from scratch early late training intervention loss of plasticity language model curriculum belief revision arxiv ACL OpenReview Semantic Scholar` | Kept SCoRe as a comparison for learning to repair answers and Constantinescu et al. for when to introduce a training change. A deeper search on timing and papers that cite these studies is still open. |
| M1/M2 | `"pretraining checkpoints" "belief revision" language models evidence anchoring developmental` and `"pretraining" "choice-supportive bias" checkpoint LLM update evidence Kumaran` | Added Huang et al. on changing the earlier answer token and Kumaran et al. on changing activity at the newline after an answer. |

We set aside summaries where the original paper was available, finance studies without the relevant evidence comparison, and persona-drift studies. Formal logic revision remains a related task because it asks the model to repair a set of statements. M1 asks how the effect of showing an earlier answer changes across training steps after accounting for initial preference, copying, and task accuracy.

To settle Gate N, check the published methods and supplement from Kumaran's initial-answer study and the full comparison table for Zhao's PAIT test. Check the papers that cite the closest sources numbered 2–7 in the proposal. Record the decision separately for each claim. For now the combined M1 question stays `Unclear`, and closely related individual papers stay `Partial`. [Kumaran et al.](https://doi.org/10.1038/s42256-026-01217-9) · [Zhao et al.](https://aclanthology.org/2026.findings-emnlp.446/) · [Wilie et al.](https://aclanthology.org/2024.emnlp-main.586/) · [Formal logic revision](https://aclanthology.org/2026.aacl-short.46/) · [Huang et al.](https://arxiv.org/html/2612.03544v1) · [Kumaran et al. on internal confidence](https://arxiv.org/html/2604.22271v2)
