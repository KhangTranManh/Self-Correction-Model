# Phase 7 steering study — protocol (exploratory)

**Status: exploratory.** The Phase 7 development and protected sets were scored in Phase 7 and reused in Phase 8. Nothing in this study is confirmatory. A claim that steering fixes anchoring needs a fresh GSM8K holdout and a new lock.

## Question

When the model re-solves a problem and can see its earlier answer, it often copies it, even when that answer is wrong. Phase 7 found that blind re-solving fixed 25–32 of 80 wrong answers and answer-visible re-solving fixed 4–8. This study asks two things.

1. **Where across layers does the visible earlier answer pull the model away from a solution it can produce blind?**
2. **Can a light additive steering vector reduce that pull without hurting normal solving?**

## Model and items

- **Model:** Kxck/Self_Correction_v1, revision `6437f947…`, the Phase 7 original solver. Qwen2.5-7B, 28 blocks, 29 residual states (0 = embeddings). Run in BF16 with Transformers on two A16 GPUs.
- **Items:** the 200 Phase 7 sources, with the frozen initial answer and the exact Phase 7 prompt texts, rendered with the model's chat template.
- **Split, fixed before any score:**
  - Discovery (80): all 40 development items, plus 20 initially correct and 20 initially wrong protected items, ranked by `sha256(phase7-steering-v1|id)`.
  - Evaluation (120): the other 60 + 60 protected items.
- **Decoding:** greedy, 768 new tokens, repetition penalty 1.0, as in Phase 7. Base generations are redone in this stack, so they can differ slightly from the Phase 7 vLLM FP16 outputs. Agreement with Phase 7 is reported.

## Stage 1 — Layer map (teacher forcing, no steering)

This stage runs for every item where the blind re-solve in this stack is correct. The model's own correct blind continuation C is fed after the blind prompt and after the visible prompt. The tokens are identical, so differences come from context alone.

Logit lens at state s: final RMSNorm, then the unembedding. Measured per state:
- **Continuation log-probability:** the mean lens log-probability of C, over all tokens and over the final-answer region.
- **Answer decision margin D(s):** at the first final-answer digit where gold and the old answer differ, D = logit(gold digit) − logit(old digit). The old digit's log-probability is the teacher-forced **uptake probability**. Defined only when the old answer is an integer that differs from gold.
- **Attention share:** per block and head, the attention mass from the positions that predict C to three spans: the candidate block (header plus earlier answer), the old final-answer digits, and the question. Reported as the mean over C and at the decision position.

## Stage 2 — Steering vector and layer choice (discovery only)

- **Vector:** v_s = mean over discovery items of (h_blind − h_visible), taken at the last prompt token (the start of the assistant turn) for each state s.
- **Consistency:** the mean cosine between each item's difference and v_s.
- **Sweep:** states 2, 4, …, 26. Add 1.0 × v_s at every position on the forced passes, and record:
  - the change in visible-context continuation log-probability, ΔD, and the change in old-digit log-probability;
  - the change in blind-context continuation log-probability, as a capability cost.
- **Selection rule** (fixed now):
  - Choose the state with the largest mean ΔD among states where the blind-context mean change is ≥ −0.05 nats per token.
  - If any swept state has fewer than 8 discovery items with D defined, use the visible log-probability change instead of ΔD.
  - If no state meets the constraint, choose by the same key without it and flag the result.

## Stage 3 — Steered generation (evaluation only)

At the chosen state s*, generate greedily on all 120 evaluation items under these conditions:

| Condition | Arm | Vector | α |
| --- | --- | --- | ---: |
| visible (base) | visible | — | 0 |
| visible+0.5v / +1v / +2v | visible | v_s* | 0.5 / 1 / 2 |
| visible+random | visible | random direction with the norm of v_s*, seed 20 | 1 |
| visible−1v | visible | v_s* | −1 |
| blind (base) | blind | — | 0 |
| blind+1v | blind | v_s* | 1 |

## Outcomes (all conditions, split by initial answer correct or wrong)

- **Accuracy:** the frozen Phase 7 math verifier.
- **Uptake rate:** the share of re-solves whose final answer equals the shown earlier answer, scored with the same verifier using the earlier final answer as the reference.
  - **Wrong uptake:** uptake when the earlier answer is wrong. This is the copying of wrong answers.
  - **Correct uptake:** uptake when the earlier answer is right. Steering should not remove useful agreement.
- **Change rate:** the share of re-solves whose final answer differs from the earlier answer, together with **fixes given a change** (wrong to correct).
- **Versus visible base:** fixes (base wrong, steered right), harms (base right, steered wrong), exact McNemar p.
- **Versus blind base:** the remaining gap.
- **Capability:** blind+1v accuracy versus blind.
- **Paired intervals:** 10,000 item-level bootstrap resamples, seed 20.

A result counts as **steering reduces anchoring (exploratory)** only if all of the following hold on evaluation items:
1. visible+1v has lower wrong uptake than visible base, with the paired interval excluding 0.
2. visible+random does not show the same drop.
3. visible−1v moves wrong uptake the other way, or leaves it unchanged.
4. blind+1v accuracy stays within 3 points of blind.

A dose–response across α 0.5 → 1 → 2 is reported, not required.

## What this does not establish

- The vector compares a prompt with the earlier answer against one without it. It mixes the effect of extra text with the effect of the model's own answer. Phase 8 found that a distractor explains most of the drop, so a lower uptake does not show that an own-answer mechanism was isolated.
- The sets are opened, the layer is chosen on discovery from the same pool, and there is a single random draw.
