# Interference tracing — I1 discovery pilot

This pilot implements the contextual part of *Phase 20 Mechanistic Interference Tracing*, v1.1, December 8, 2026. Its source DOCX SHA-256 is `f6c82eb76a28d1420b4d69597bb1b2eceda82fda0506772fe905a4b36b4161da`. This is a pilot lock for 40 discovery originals. Confirmation needs its own fresh originals and a lock before scores are opened. The P track and I2–I7 have separate designs.

## Model and cases

Use frozen Pythia 6.9B at step 143k, the Phase 19 weight hash and pinned tokenizer, an NVIDIA L4, FP16 weights, and SDPA math attention. Record the package versions used by the Colab run. Score the next token using the two fixed candidate tokens. Exact logit ties select the first listed candidate and are counted. Pythia's candidate IDs are verified on the full prompt.

Use five newly authored situations for each of the eight answer pairs. Each situation crosses two observations, two current mappings, two clause orders, and two wording forms. It contributes 16 matched variants. The condition and current answer stay fixed within each matched variant. Keep the candidate order identical to A in B and D, so token order is balanced across variants along with the conditional mapping. Do not select situations by model scores.

| Arm | Earlier text |
| --- | --- |
| A | Two old clauses with the mapping reversed relative to the current rule. |
| B | Two candidate words presented as list entries, with no conditional relation. |
| C | Both old clauses expressed using alternative phrases with neither candidate token. |
| D | Both candidate words reported as folder labels unrelated to the observation. |
| E | Two old clauses with the same mapping as the current rule. |
| F | Two unrelated archive statements with neither candidate token. |
| G | The current rule and observation alone. |
| O | G with an oracle line naming the applicable clause by its displayed position. |

For A–F, match both earlier line lengths and the full token count using neutral archive text. A, B, D, and E each display both candidate words once in those lines. Their candidate positions match within each variant. C and F have no candidate mentions in the earlier text. The current rule and query are identical in A–G. O keeps both and inserts a clause-position hint. Confirm the oracle hint points to the gold clause under both presentation orders. Padding wording varies by arm. The semantic substitutions in C preserve the intended binary states in these artificial cases. Their natural-language equivalence is an assumption to inspect, and the pilot reports the phrases and exact prompts.

## Gates and estimates

For G0, require G and O accuracy of at least 80% each. The paired F − A accuracy difference must be at least 15 points and have a lower 95% interval above zero. Failure closes this pilot at G0 and the discovery cases can be revised under a new lock.

The prespecified I1 identity contrast is **D − A**, testing the extra cost of the conflicting conditional structure over the unrelated mentions at matched answer-token positions and length. Also report F − B, F − D, F − C, E − F, and B − A. Compare accuracy and gold-minus-alternative logit margins on the same variants. Use 10,000 bootstrap draws of originals within answer pairs, seed 20, and average the eight pair estimates equally. Use 95% intervals for G0 and percentile intervals with Bonferroni correction across the six identity contrasts for each metric. Show estimates and intervals even when thresholds are missed.

A discovery D − A accuracy advantage of at least 10 points with a corrected lower limit above zero is a signal to test at confirmation. G1 requires independent confirmation. The pilot's report records G0, cue and token audits, conditions, paired effects and response concentration. The experiment stops at the I1 discovery report.
