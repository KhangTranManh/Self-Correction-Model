# Phase 21 — Information Influence Regulation

Draft based on the v1.0 specification with SHA-256 `d2d2e8f0af47c602a2388367f9026a14012198a8da27971a3936bb6d595719e8`. The R21-0 inputs are prepared for calibration. R21-1 and its decision rule remain draft until the calibration and power review. The historical Phase 20 gate decisions still apply to their own experiments.

## Questions and scope

Formation measures whether source and condition information can be recovered. Regulation measures whether validity, relevance, strength and prior knowledge change routing or the contribution to an answer. Preservation measures whether a useful signal survives to the final output, including cases where both candidate logits rise. Compare content-driven retrieval, validity-sensitive routing or writes, nonlinear interaction, alternative amplification and prompt or readout artifacts. Use a frozen Pythia 6.9B step-143000 checkpoint on benign synthetic rules.

The work tracks validity, relevance, strength, familiarity, reliability, recency, consistency, specificity, availability, persistence, redundancy and task conditions separately. Validity states which rule applies. Reliability states how an observation was verified. Strength manipulates repetition of a named source. A repeated record retains its source identity.

## R21-0 calibration

Use 24 newly authored originals, three per answer pair, separate from discovery. Retain no-rule preference, single-source one- and two-record prompts, an oracle cue naming the source and clause, source-specific content questions, and status questions under both assignments. The oracle cue contains no candidate answer. Report accuracy by dose, order and calibration tier. Evaluate status accuracy and the fraction of pairs correct under both assignments. Estimate dose response and derive strength bands from single-source margins with weak originals retained. Freeze tier boundaries and the power model after calibration and before scoring discovery. There is no empirical calibration estimate yet.

## R21-1 draft validity × strength

Use 40 new neutral originals across eight answer pairs. Cross agreement or conflict, active source A/B, one or two presentations of A, order AB/BA, both observations, both A mappings and two wording templates. B appears once. A's second slot contains the same record or length-matched unrelated filler. The registry stays after the source slots, and its A/B label order is fixed. A validity flip changes the active and expired labels while preserving the source texts. Each condition has exactly one active rule.

The draft includes 5,120 factorial prompts, 1,280 A-only prompts with B replaced by filler, 1,280 B-only neutral prompts with the A slots replaced by filler, and 5,120 oracle prompts. Controls cover both dose and order labels. The B-only prompt is identical across the two dose labels. Its duplicate rows preserve the matched comparison. Confirmation will use fresh originals and wording after the design and power criteria are frozen.

On conflict, orient logits toward A's answer for the current observation across both validity settings. The primary interaction J is the active-source dose slope minus the expired-source dose slope. Report both slopes, all four means, the paired 95% interval and both-assignments accuracy. Resample originals within answer pair 10,000 times with shared draws across cells. Use a two-sided test and a frozen Holm family for secondary tests. Retain signed and absolute effects. A small imprecise interval around zero leaves the comparison unresolved.

Power is evaluated before scoring discovery for an absolute J of 0.5 logit at 80% power. Calibration provides original-level variance and dependence inputs. Any extrapolation from single-source dose contrasts to the four-cell conflict interaction must be recorded. Increase the sample before locking if power falls short.

## Later packages

R21-2 crosses prior, rule validity and relevance with 40 separate originals. A current rule applies to the queried entity and condition, and the gold table resolves precedence before any two-valid-source case can enter scoring. R21-3 crosses reliability and commitment on 40 more originals, reports correction and retention separately, and balances the truth of the observation with its provenance cue.

R21-4 traces 24 discovery originals across all 33 states and all 384 heads in blocks 9–20. It extends attention and MLP summaries through block 32 and retains both candidate logits, full-vocabulary probabilities, source roles and normalization terms. Track fixed-role content, Q/K routing, signed value writes and final reversals with their denominators. B15H14, B15H18, B18H21 and B20H25 are landmarks. Retain the Phase 20 null sequence as a comparison.

R21-5 requires G21-0 through G21-2. Use paired swaps in both directions, matched sham, norm-matched noise, a random head, an unrelated donor and a small dose. Measure specificity and preservation on independent benign controls. R21-6 begins with 64K and 143K only after the relevant gates. Earlier checkpoints below the competence criterion stay descriptive. The Phase 20 results and related literature inform the study. A Phase 21 novelty claim remains open.

## Proposed gates

| Gate | Criteria in the source specification |
| --- | --- |
| G21-0 | Complete audit. Fresh single-rule ≥80% and oracle ≥90% by tier and order. Status ≥80% and both assignments correct ≥70% for interpreting validity. |
| G21-1 | Absolute J ≥0.5 logit, interval excluding zero, same direction in discovery and independent confirmation. |
| G21-2 | Held-out neutral ≥80% and conflict ≥70%. Above lexical and position controls and the 95th percentile permutation reference. Within-relation flips ≥80%. |
| G21-3 | Donorward effect ≥0.3 logit. Interval above matched sham, same-direction replication and effects specific to the target path. |
| G21-4 | Non-target accuracy difference lower interval bound ≥−2 points and harmful-switch upper interval bound ≤+2 points. |

Record failed gates and preserve scored cells and logs. An underpowered preservation test leaves preservation open. Store checkpoint, prompt and source IDs, tokenizer and artifact hashes, software versions, batch comparison, GPU, dtype and choice drift. Choose the activation subset and storage budget before starting the later tracing jobs.
