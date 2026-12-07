# Phase 19 — Following a two-clause rule

## Amendment for v2 · December 7, 2026, 15:29 UTC+7

The v1 no-rule screen produced 15 of the planned 40 neutral originals at 35–65%. The v1 familiar preview and that screening result were already available when this amendment was recorded. The following changes apply before any v2 model scores are collected.

- Add 20 new neutral situations per answer pair to the existing pool of 32 per pair. Keep the original source order and append new situations in their written order.
- Expand the inclusive no-rule range to **25–75%** of the probability on the two choices. Both observations at both final Pythia checkpoints must satisfy the range. Select the first five eligible situations per pair. If a pair is underfilled, append more candidates for that pair and screen them without the rule before freezing the set.
- Keep all 40 familiar originals in each of the congruent and incongruent groups. Keep the eight variants, two prompt formats, shared 40-item neutral target, and 70% gate in both formats. Freeze the neutral list before any v2 rule outcomes are inspected.
- Report no-rule answer shares and selection counts, the rate of repeating that answer after the rule is shown, and accuracy on both observations under the same rule. Pair the neutral and incongruent scores by answer pair when comparing these groups, and report a separate zero-shot comparison.
- Keep the two raw no-rule score files and a screening table for every neutral candidate, including rejected candidates and eligible candidates beyond the quota. Record both observations, the first-choice probability for each checkpoint and observation, each failed check, and the final selection status.

A counterbalanced mapping allows a fixed answer to get 50% of individual variants. The same fixed answer gets neither complementary condition pair fully correct. The report retains the prediction counts so the amount of answer preference remains visible.

For the training-step follow-up in this round, a final checkpoint must clear the neutral gate and score below 70% on incongruent zero-shot prompts. Report the zero-shot gap and its interval. This flags a pattern to follow across checkpoints. The fixed neutral shortlist and the same familiar originals then carry over to the intermediate runs.

The test asks whether a model chooses the answer for the condition it actually read. Each rule states both possible answers. The model completes the same short question under two observations and two clause orders.

```text
In this town, when it rains the ground is dry, and when it does not rain the ground is wet.
Today it does not rain. The ground is
```

The choices are `wet` and `dry`. The correct answer under this rule is `wet`.

## Test sets

| Rule type | What changes | Original situations |
| --- | --- | ---: |
| Congruent | The mapping agrees with the familiar situation. | 40 |
| Neutral | An arbitrary signal determines the answer. Both mappings appear. | 40 after screening |
| Incongruent | The familiar mapping is reversed. | The same 40 familiar situations |

All three groups use `wet/dry`, `open/closed`, `hot/cold`, `on/off`, `full/empty`, `light/dark`, `awake/asleep`, and `loud/quiet`, with five originals per pair. An original produces eight variants per prompt format. For neutral rules these cross observation, clause order, and mapping. For the two familiar groups the third change is equivalent wording. Reversing a familiar mapping creates its matched example in the other group.

The zero-shot prompt contains only the test. The format-only prompt adds four examples with direct recorded answers. The examples use two other answer pairs, one of each answer from each pair, and give no conditional rule. The original question and choices stay the same. Forty originals in each group give 320 prompts per group per format, or 1,920 across the two formats for one checkpoint.

## Screen without the rule

Start with Pythia 6.9B and 12B at step 143,000. Score both observations for each original with the rule removed and without examples. The v1 pool had 32 candidates for each pair and used 35–65%. Use the amended range and expanded pool for v2. Choose the first five eligible originals per pair in the fixed source order. Freeze the shortlist before scoring any neutral rule. Report the shortfall if a pair has fewer than five eligible originals.

Score the frozen questions with both prompt formats. The initial gate passes if one final Pythia checkpoint reaches at least 70% neutral accuracy in both formats. Then score the intermediate Pythia checkpoints at step 64,000, followed by the OLMo-2 7B base checkpoint. Use the same shortlisted originals throughout and record the no-rule predictions for each model. The 95% intervals describe the pilot results and resample original situations.

## Check which changes matter

- **Both conditions correct.** Keep the rule fixed and change the observation. The expected answer changes, so a constant answer cannot get both right.
- **Answer changes when the rule changes.** Keep the observation, clause order, wording, and examples fixed. Swap only the two answer words in the rule. Report the fraction that changes, the fraction correct under both rules, and the change rate among pairs with a correct answer under the original rule. A first- or last-clause copier can change its answer every time while getting only half of the pairs correct under both rules.
- **Simple rules.** Score copying the first clause, last clause, and nearest answer word. The last two are identical here. All three score 50% by construction. Report the most common answer's share within each antonym pair and the share of opposite observations that receive the same answer.
- **Familiar prior.** On incongruent cases, report how often the model chooses the familiar answer and how often it repeats its own no-rule answer. Report the overlap with the familiar answer when the no-rule score prefers it. With two choices, choosing the familiar answer under an incongruent rule is the complement of accuracy.

High congruent scores alongside neutral scores near chance are consistent with relying on familiar answers. High neutral scores with lower incongruent scores are consistent with a prior that competes with the given rule. The paired checks distinguish these patterns from an answer that stays fixed or changes only because a clause was copied.

## Run and report

The design file records the three tokenizer checks, all original situations, the neutral candidate pool, and the no-rule prompts. The two Pythia tokenizers and the OLMo-2 tokenizer each give one token to all 16 answer words when prefixed with a space. Each answer was also checked as a continuation of every generated prompt.

Run the source in the existing Vultr Python environment. Use an output folder named after each model and revision, such as `results/pythia-12b-step143000`.

```bash
env/bin/python -m phase19.v3_score_large --model pythia-12b --revision step143000 --manifest two-clause-control.json --cache-dir hf-cache --output-dir results/pythia-12b-step143000 --suite rule-control --offline
env/bin/python -m phase19.rule_binding select --design two-clause-control.json --control results/pythia-6.9b-step143000/rule-binding-control.json results/pythia-12b-step143000/rule-binding-control.json --output two-clause-evaluation.json
env/bin/python -m phase19.v3_score_large --model pythia-12b --revision step143000 --manifest two-clause-evaluation.json --cache-dir hf-cache --output-dir results/pythia-12b-step143000 --suite rule-binding --offline
env/bin/python -m phase19.report_rule_binding --design two-clause-control.json --evaluation two-clause-evaluation.json --results results --output two-clause-summary.json --markdown two-clause-report.md
```

Repeat the first and third commands for 6.9B. The report supplies the `--gate-report` input for later checkpoints. The smaller `rule-preview` suite scores the first familiar original for each answer pair, under both mappings and both prompt formats. It measures changes after a rule edit without using any neutral rule outcomes. Omit `--evaluation` when reporting the preview and screening results alone.
