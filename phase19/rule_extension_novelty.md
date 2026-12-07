# Gate N — Context, prior knowledge, and pretraining checkpoints

Reviewed December 7, 2026, before interpreting the reserve confirmation, new checkpoint scores, or dynamic switching runs. Searches combined “parametric and contextual knowledge conflict,” “Pythia pretraining checkpoints,” “counterfactual,” “neutral control,” and “training dynamics.” The comparison below uses the papers and their published evaluation sections.

## Closest prior work

Kim et al. already measure how contextual use and parametric preference develop over pretraining. Section 4.1 and Appendix F track real-world Pythia checkpoints, including 6.9B, and provide an original OLMo-7B comparison. They separate recall of real capitals, use of synthetic country–capital pairs supplied in the prompt, and preference under a fictitious capital for a real country. They report earlier use of supplied knowledge and a later shift toward parametric knowledge in their conflict task. Their design already covers the broad developmental question and has a novel-entity reference for competence. The present test uses bipolar rules about observations, a common set of antonym choices, no-rule screening for both observations, and a reserve confirmation. Its neutral-minus-incongruent accuracy gap measures a different contrast from their preference gap. [Kim et al., v3, §4.1 and Appendix F](https://arxiv.org/html/2510.02370v3#S4.SS1)

Ravfogel et al. evaluate Pythia-6.9B at many pretraining steps, including 100k through 143k, with true and false CounterFact prefixes. They track memorization, the entropy difference caused by prefix truth, and probe accuracy. Their work establishes checkpoint-level evidence about how earlier assertions influence factual prediction and provides a direct comparator for late changes. Their entropy and representation outcomes answer a different question from accuracy under a revised conditional rule. [Ravfogel et al., NeurIPS 2025, §5.3 and Appendix E.4](https://papers.nips.cc/paper_files/paper/2025/file/2736f33aa4ba2ac9de8d968b4307bc05-Paper-Conference.pdf#page=31)

## Related controls and interventions

| Source | What it establishes | Relevance here |
| --- | --- | --- |
| Longpre et al., EMNLP 2021 | Entity substitutions expose competition between the supplied text and a model's stored answer. | Counterfactual context is an established evaluation method. [Paper](https://aclanthology.org/2021.emnlp-main.565/) |
| Neeman et al., ACL 2023 | Factual, counterfactual, and answer-absent versions vary what the text supports while holding the query fixed. | Existing work separates contextual and parametric answers and includes missing-evidence controls. [Paper](https://aclanthology.org/2023.acl-long.559/) |
| Yu, Merullo, and Pavlick, 2023 | On capital questions, pretraining frequency helps explain source choice. Attention-head interventions change which source wins. | Fixed-model conflict and its mechanisms are already studied. Our behavioral scores do not identify the underlying circuit. [Paper](https://arxiv.org/abs/2310.15910) |
| Goyal et al., ICLR 2025 | Reliance on conflicting context first improves and later drops during instruction tuning, including in Pythia-6.9B. | A nonmonotonic conflict trajectory is already documented in instruction tuning. The present trajectory uses base-model pretraining checkpoints. [Paper and §3](https://proceedings.iclr.cc/paper_files/paper/2025/file/aa27ac7aca4e462da1439b43ceebc04c-Paper-Conference.pdf) |
| Shih et al., 2026 preprint | Matched authority prompts and activation interventions test which source a fixed model follows. | Rule authority and response choice have prior mechanistic tests. The A→B→A′ prompts here measure behavior while authority is always assigned to the current rule. [Paper](https://arxiv.org/abs/2609.00753) |
| Shnaidman, GroundLM 2026 | Repeated conversational pressure followed by retraction can leave a factual answer biased relative to a fresh context. | Recovery against a fresh baseline and history-dependent persistence are already measured. Here the sequence changes an explicit conditional rule and preserves the two possible answers. [Paper](https://aclanthology.org/2026.groundlm-1.53/) |
| Patel, 2026 preprint | Supersede measures whether agents use the current value after earlier values are replaced, and compares bounded memory with the full history. | Supersession and stale-answer rates are established. The present tests keep the full prompt, hold weights fixed, restore an earlier rule, and add an unchanged-rule repetition control. [Paper](https://arxiv.org/abs/2606.27472) |

## Claim boundaries

- **Covered by prior work.** Parametric–context competition, controlled conflict prompts, pretraining trajectories in Pythia, and earlier ability to use novel information in context.
- **Assessable in this round.** Whether a held-out, counterbalanced two-clause rule test reproduces a positive neutral-to-incongruent gap, how that particular gap changes late in the released Pythia checkpoints, and whether a fixed rule history weakens or supports the current answer.
- **Late decline.** The earlier 64k-to-143k result in 6.9B motivated this round. The 100k checkpoint tests how the endpoint comparison fits the trajectory. A decline in this accuracy gap supports a claim about this assay and model. A claim that prior knowledge itself weakens would require corresponding evidence in the no-rule condition.

The literature gate rules out claiming the conflict phenomenon or its pretraining trajectory as a new discovery. The prospective contribution is narrower and rests on the held-out behavior and the matched rule controls.
