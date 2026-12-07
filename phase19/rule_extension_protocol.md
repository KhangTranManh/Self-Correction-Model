# Phase 19 — Confirmation, development, and rule changes

## Analysis lock · December 7, 2026 · before extension scores

The v2 results at steps 64,000 and 143,000 were known when these analyses were specified. The reserve confirmation, other training checkpoints, OLMo-2 Stage 1, and dynamic prompts had yet to be scored. The code saves the fingerprints of the original design, frozen v2 manifest, and extension manifests.

### Independent confirmation

Use all 81 neutral situations marked `eligible_beyond_quota` in the v2 audit. None appeared with a rule in v2. Keep their previous no-rule screening decisions and include every pair, with no further selection. Use 40 newly written familiar situations, five per answer pair, under the familiar and reversed mappings. The familiar situations are also separate from the v2 test. Keep the eight variants and both prompt formats. The primary accuracy gives each of the eight answer pairs equal weight, since the reserve count differs by pair. Also report the result weighted by the number of situations.

For each final Pythia model, confirmation requires neutral accuracy of at least 70% in both formats, a zero-shot incongruent score below 70%, and a positive lower 95% confidence limit for the neutral-minus-incongruent zero-shot gap. Resample whole original situations within pair and rule type. The rule-reversal and both-observation scores remain descriptive.

### Development and stage comparison

Use the fixed v2 list of 40 neutral and 40 familiar originals across all checkpoints. Evaluate Pythia 6.9B and 12B at steps 1,000, 4,000, 8,000, 16,000, 32,000, 64,000, 100,000, and 143,000. Reuse the already accepted v2 records at steps 64,000 and 143,000. Score both prompt formats. Score the no-rule prompts at each new checkpoint to measure changes in familiar-answer preference.

For each format, onset here means the earliest measured checkpoint with neutral accuracy at or above 70%. Report the previous measured step when one exists, and report the earliest checkpoint that meets the threshold in both formats. The curve shows the neutral-minus-incongruent gap with an interval at every checkpoint. Compare the late gap using matched situations at steps 64,000 and 143,000, then use the 100,000 point to check how that endpoint comparison fits the curve. The gap uses independent, pair-stratified resampling across rule types. The change in gap pairs each original across training steps before resampling.

Run OLMo-2 7B at its published end-of-Stage-1 checkpoint, `stage1-step928646-tokens3896B`, on the same frozen v2 list. Compare it with the published base release using the same BF16 scoring setup. Show these two points separately from Pythia. [Stage 1 release](https://huggingface.co/allenai/OLMo-2-1124-7B/tree/stage1-step928646-tokens3896B) · [Base release](https://huggingface.co/allenai/OLMo-2-1124-7B)

### Dynamic rule changes

Use the first two frozen neutral originals and the first two familiar originals per answer pair, giving 32 originals. Cross the observation, clause order, and starting mapping. Query each stage with frozen weights and two one-token answer choices. Use the actual answers from the model only in the repeated-question control described below.

| Test | Prompt history and answer scored |
| --- | --- |
| T0 | Fresh A and fresh B, each presented as the current rule. |
| T1 | A, then B. Score B. |
| T2 | A and one correct answer under A, then B. Score B. |
| T3 | A and a short explanation with its correct answer, then B. Score B. |
| T4 | A, B, then A restored. Score the restored A. |
| T5 | A, B, restored A, then B again. Score the final B. |

The T2 and T3 histories are assigned and correct under A. The explanation names the observed condition and its clause once. Both versions show the earlier answer once. Compare their observed costs with T1 and compare T3 with T2. The added text varies in length.

Switching cost is fresh B accuracy minus T1 accuracy. Commitment costs subtract T2 and T3 from T1. Recovery cost is fresh A accuracy minus T4 accuracy. Repeated switching cost is fresh B accuracy minus T5 accuracy. Report the share following the expired previous rule, including the subset where the current rule was answered correctly when fresh. With two opposite answers, the unfiltered persistence rate is the complement of accuracy under the current rule. Report all stages correct for the sequence consisting of fresh A, T1, T4, and T5.

After T5, ask the same question twice while stating that the rule stays the same. Append the actual answer selected on the previous turn before each repeated question. Report any answer change and the rate that the answer changes and then returns to its starting value. Prior strength is the mean larger of the two choice probabilities on the original no-rule prompts. Bootstrap the costs by whole situation, paired within each scenario. Report familiar and neutral histories separately.

### Literature gate

Search for pretraining checkpoint studies of conflict between context and parametric knowledge. Read the evaluation and main trajectory results of the closest work before making a novelty claim. Compare the neutral controls, intervention, measured trajectory, and scope of any late decline. Record papers that anticipate findings even if the prompts or measures differ.
