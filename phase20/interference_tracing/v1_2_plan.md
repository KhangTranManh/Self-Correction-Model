# Interference tracing v1.2 work plan

This plan tracks *Phase 20 Mechanistic Interference Tracing*, v1.2, December 8, 2026. The source DOCX SHA-256 is `7b3b297d0f5425fabf7ac72d041bb2f8dfbcc9559cbc5f962932d720d54c2e9e`. The I1 discovery design and G0/G1 thresholds carry forward from v1.1. The additions are I8 and I9. [I1 protocol](i1_protocol.md) · [I2 protocol](i2_protocol.md)

| Work | Dependency | First deliverable |
| --- | --- | --- |
| I1 contextual discovery | Colab L4 and pinned Pythia 6.9B | All eight arms, G0 decision, and paired I1 contrasts. |
| I2 representation | Separate factorial probe dataset | Readouts and controls across residual states, with final-state parity. |
| I3 and I4 | G0/G1 and evidence from I1/I2 | Dose-response and controlled tests of candidate paths. |
| I8 inhibition | Evidence from I1/I2 and the I4 controls, with G0/G1 passed before interventions | Signed candidate attribution, routing, and role reversal. |
| I9 observation | After I2, starting with independent concept validation | Held-out validation and projections on matched rule prompts. |
| I9 causal check | Independent I9 observation result, safety review and G4 preservation | Bounded test on synthetic rule prompts with sham and preservation controls. |

## I8 inhibition

On discovery originals, rank head outputs by signed attribution to the current-answer logit and the expired-answer logit separately. Record the source span, destination token, block index, and head index. Follow the attribution screen with attention and QK diagnostics, and use OV contributions to prioritize candidates for the causality controls. Favor matched comparisons across agreeing and conflicting inputs, with the same rule content in both roles. This follows the distinction between descriptive routing and causal tests used in a GPT-2 Small study. [Wang et al., *Interpretability in the Wild*](https://arxiv.org/abs/2211.00593)

Before any follow-up intervention, register the candidate heads, expected signs, donors, sham and random-head matches, noise seeds, and corrected contrast family. Protective inhibition predicts more influence from the expired rule after removing the candidate contribution. Harmful suppression predicts greater influence from the current rule after removal. Amplification predicts support for the interfering answer. Compare the two logits separately, reverse the mapping and role, and require directional replication on new originals beyond sham, noise, and random-head controls. Content-specific recovery and selective control also require G3 and G4 respectively. Record noise-matched effects as localized sensitivity.

## I9 concept and state observations

Start with calm, surprise, and confusion as concept candidates, with confidence and uncertainty as separate candidates. Use an independent Pythia corpus of paired passages describing ordinary situations. Reserve topics, wording templates, and vocabulary for validation. Keep target words out of the primary passages, then use lexical baselines, shuffled labels, and random directions of the same norm as controls. Use centered positive-minus-comparison activation directions fitted on discovery, choose depth and token windows on tuning, and evaluate the registered candidates once on held-out text. Anthropic's study supplies the method precedent. [Anthropic, *Emotion Concepts and their Function in a Large Language Model*](https://transformer-circuits.pub/2026/emotions/)

After validation, compare standardized projections between matched fresh and conflict prompts within each original. Report estimates with and without controls for difficulty, length, answer identity, and wording. Keep P and S separate. Test whether the association persists on new originals, and report the full sample before examining correct and incorrect outputs separately. Projections measure the relationship to the validated concepts or states. A causal claim needs its own bounded experiment. I8–I9 interactions wait for evidence from each branch independently.

The I8 and I9 measures above are working choices. Register dataset splits, power, primary endpoints, and the correction family before opening held-out outputs. Store failed and null results with raw scores, identifiers, code and data hashes, and runtime provenance.
