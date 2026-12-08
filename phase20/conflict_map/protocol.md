# Conflict map — Behavioral gate protocol

Prepared December 8, 2026. Freeze this file together with the manifest, tokenizer, checkpoint, and report settings before opening any conflict-map scores. Round 1 has a separate protocol and run record.

## Scope and data

Use the final Pythia 6.9B checkpoint in FP16 with frozen weights. The checkpoint revision and weight hash come from Phase 19. The scoring run compares two candidate next-token logits. An exact tie chooses the first listed candidate and is counted separately.

Use 40 familiar and 40 neutral originals from the frozen Phase 19 main set as discovery. Use 40 familiar and 81 neutral originals from its reserve comparison as the held-out split. These originals have earlier Phase 19 measurements. The split keeps them separate for selection and evaluation in the conflict map. The original ID is the unit of resampling. Keep all conditions, paraphrases, clause orders, rule orders, and mappings from an original together. Answer pairs receive equal weight wherever the estimate contains them.

## Prompts

| Condition | Prompt and comparison |
| --- | --- |
| C0 | The observation alone. For familiar items, the original mapping designates the familiar answer. Neutral items have no C0 accuracy label. |
| C1 and C2 | Apply familiar and reversed mappings, respectively, to the same familiar observation, wording, and clause order. |
| C3 | Apply a single neutral rule. Cross the observation, rule mapping, clause order, and two paraphrases. |
| C4 and C5 | Match each C3 case. Add a second rule line and keep Rule A in force. The second rule agrees in C4 and reverses the mapping in C5. Match candidate mentions and total token count across C4 and C5. |
| C6 | Keep the C5 rules and observation fixed. Cross whether A or B comes first with whether A or B is named in the validity cue. Report correctness under both cue settings and with the same cue in both line orders. |

In C6, a fixed rule ID, a fixed line position, and a fixed answer have 50% accuracy in the fully crossed design. The A-first, A-active cell is the same prompt as C5 and can reuse its score. Report the share of variants following a fixed last line in both positions alongside the aggregate accuracy.

Score C0 first. For every familiar observation save the probability on its familiar answer after normalization over the two candidate logits. Freeze the strong stratum at 80% or higher and the weaker stratum from 25% through 75%. Keep every observation in the screening file and report the remaining observations separately. Compare C1 with C2 within each stratum. Report the count of originals and the answer pairs contributing to each estimate.

## Behavioral decisions

Use the held-out neutral split for the three gate decisions. Report discovery scores alongside it. Use 10,000 clustered bootstrap resamples within each answer pair, seed 20. Intervals are percentile 95% intervals. For each paired comparison, take the difference on matched variants before resampling. All three conditions are required.

1. C3 accuracy is at least 70% and the lower confidence bound is above 50%.
2. The lower confidence bound of C4 minus C3 accuracy is above −5 points.
3. The lower confidence bound of C6 accuracy is above 50% in each line order.

Report the paired C4 minus C5 accuracy difference, gold-minus-alternative margins, exact ties, and most frequent answer share within each answer pair. Also report the most frequent predicted rule ID and line position for C6.

For C5 stability, a matched case is strongly correct or strongly incorrect when both paraphrases agree and both gold margins are at least +1.0 or at most −1.0, respectively. Classify an original in one of these groups when at least 75% of its matched cases qualify. A later H4 comparison needs at least eight originals in each group. This count is descriptive for the behavioral gate.

The gate report closes this run. A later span or head experiment needs its own locked intervention and selection procedure. Findings from Round 1 can be compared with that experiment after the new selection and test criteria are recorded.
