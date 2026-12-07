# Phase 19 — Controls for changing rules

This follow-up was specified after the final-checkpoint T0–T5 results and before scoring the new controls or the dynamic curve. It uses the same 32 situations and 256 variants. The saved main and repeat scores at step 143,000 are reused. Run the complete T0–T5 and repeat sequence at the other seven Pythia checkpoints for each model. Run the four new controls at all eight checkpoints.

| Control | Change to the prompt | Main comparison |
| --- | --- | --- |
| T0+ | Put one unrelated archive note where the old rule would appear in T1. Match the total number of Pythia tokens exactly. The note gives no answer choices or task rule. | T0B minus T0+ measures the effect of the added note. T0+ minus T1 isolates the difference between that note and the conflicting earlier rule at the same length. |
| T1r | Reverse the order of the two complete rule lines in T1. The current label remains on B, and the earlier label remains on A. | Compare T1 and T1r. Report paired percentages that are correct under both orders, choose the last rule in both, or choose the first rule in both. |
| T2c | Show the same answer token as T2 in the same slot, labeled `Example answer` rather than `Earlier answer`. | T2c minus T1 measures the effect of the example line. T2 minus T2c measures the additional effect of attributing it to an earlier answer. |
| T3c | Show an explanation about an unrelated archive event, along with an example answer. Match T3 in prompt length, clause index, and answer token. | Compare T3c with T1 and T3 with T3c. The wording and the reference of the explanation change together. |

Report paired accuracy differences with 95% intervals from resampling original situations, separately for familiar and neutral items. Also report the three specified position patterns, fresh and switched accuracy, recovery and repeated switching cost, and the fixed-rule oscillation rate at every checkpoint. Show the raw accuracy alongside costs at early checkpoints. Analyze the matched comparisons without reselecting questions or tuning prompts after seeing scores.
