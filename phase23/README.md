# Phase 23 | Feedback Influence Regulation

## Evidence boundaries

- **Measured:** Verdict-wording calibration (R23-0i), discovery rule-lookup feedback trials (R23-1, 24 originals), B31 MLP discovery interventions and S0–S32 traces (R23-2), independent confirmation and preservation (R23-3, 32 fresh originals, 512 triplets + alternate wording and controls), plus mechanistic follow-ups on B20H11, B31–B32 interaction, and all 16,384 B31 neurons on frozen Pythia 6.9B.
- **Supported conclusions:** Challenging a wrong proposed answer reliably raises the correct-minus-proposal margin by ~+0.22 logit on both discovery and independent cohorts (G23-2 passed); B31 MLP produces a small, statistically reliable, wording-dependent attenuation of that challenge effect (+0.01225 logit independent, +0.01569 `declined` vs. +0.00824 `rejected`), and B20H11 query changes reduce attention to the proposal under challenge.
- **Not yet concluded:** Material B31 intervention size (below the locked +0.02 logit G23-3 threshold), net accuracy gain or safe correction (0 helpful / 1 harmful flip in 384 independent challenge cases; G23-4 failed), whether B31 distinguishes valid from misleading feedback across tasks, or the full upstream circuit feeding B14/B20H11.

## Closeout

**Phase 23 is complete through independent confirmation and preservation.** On frozen Pythia 6.9B, challenging a wrong proposed answer consistently raised the correct answer's logit relative to the proposal. B31 MLP attenuated a small part of that effect. The intervention's mean effect fell below the prespecified minimum and produced no net improvement in answer accuracy.

| Gate | Outcome | Evidence |
| --- | --- | --- |
| G23-0 · Integrity | Passed | Native replay matched discovery on all 1,152 R23-2 prompts. Self-replacements reproduced native logits in both intervention runs. |
| G23-1 · Behavioral competence | Passed | Discovery scored 91/96 on blind rule lookup, at least 11/12 in each stratum, and 309/384 on verdict comprehension. |
| G23-2 · Feedback effect | Passed | Challenging a wrong proposal raised the gold-minus-proposal margin by +0.2208 logit on 24 discovery originals and +0.21895 on 32 independent originals. |
| G23-3 · B31 confirmation | Below threshold | Replacing the B31 write with its pending-verdict counterpart added +0.01225 logit on the independent cohort. The simultaneous 95% interval was [+0.00966, +0.01485], below the locked +0.02 minimum. |
| G23-4 · Preservation and correction | Not passed | All four controls met the observed −2 pp bound. In the primary challenge condition the intervention corrected zero and harmed one of 384 choices. The gate also required a correction gain and a passing G23-3. |

**Verdicts affect logits more readily than choices.** In discovery, challenge corrected 5 of 288 controlled wrong proposals relative to pending, with zero harmful flips. On the model's own first answers, challenge and pending each corrected two of the five initial errors. That small natural-error set limits estimates of self-correction.

**The effect depends on wording and experimental setting.** On 128 matched confirmation cases, the B31 effect was +0.01569 logit for `declined` and +0.00824 for `rejected`. The earlier pilot localized the B20H11 response to its query, while the tested B18H21 → B19H10 → B20H11 path carried little of the effect. The upstream source of the B20H11 query response remains unresolved.

**Research conclusion.** The independent result supports small, challenge-dependent attenuation by B31 at the final query in this rule-lookup task. The experiment leaves open whether B31 distinguishes valid feedback from misleading feedback across tasks. The measured intervention gives no basis for a correction or deployment claim.

[Discovery report](../outputs/phase23/fir/r23-1/report.json) · [B31 discovery interventions](../outputs/phase23/fir/r23-2/report.json) · [Independent confirmation and preservation](../outputs/phase23/fir/r23-3/report.json)

## Mechanistic follow-up

The exploratory follow-up extended the Phase 23 discovery and Phase 22 rule cohorts. It tested the B20H11 query, the B31–32 interaction and when logit changes alter a choice.

- **B20H11.** With keys and values fixed at pending, the query change under challenge reduced attention to the proposal by 6.18 percentage points for wrong proposals and 7.06 for correct proposals. B14 MLP was the largest upstream term in the residual decomposition. Replacing its write and recomputing later blocks transferred roughly one quarter of the B20H11 query effect on the fixed-variant sample. The components that first convey the verdict to B14 remain unresolved.
- **B31–32.** In 96 wrong-proposal pairs, replacing B31 alone added +0.01660 logit, replacing B32 MLP alone changed the margin by −0.01294, and the joint change was +0.00065. The interaction was −0.00301. In a separate source analysis, B31 MLP writes opposed many tested changes to active rules, expired rules, proposals, challenges and quoted evidence. Endorsement of a wrong proposal was an exception.
- **Decision boundary.** No choices changed at 0.5× or 1× in the 192 discovery pairs. At 2×, two wrong-proposal cases flipped to correct, both with a lead below 0.19 logit before intervention. The independent 1× confirmation had one harmful flip at a 0.09375 logit lead.

The dedicated report records the eight tests, source contrasts, all head and neuron ranks, and the limits of the no-rule prior proxy. [B31 follow-up](B31.md)

### Handoff to late-block mapping

The follow-up measured projected contributions from every attention head in B31 and B32 and from all 16,384 B31 MLP neurons. Branch and neuron-group replacements established local intervention effects. The positive and negative neuron groups were defined per prompt pair and nearly canceled for challenge. Individual head and neuron projections provide candidates for further intervention. The B31 MLP effect opposed seven of eight tested source contrasts, with endorsement of a wrong proposal as the exception.

The next phase compares B28–32 on the same inputs and transfer norms, measures four adjacent edges and freezes any candidate groups before independent testing. This design follows the observed B31–32 compensation and the wording-dependent B31 result. The Phase 22 and Phase 23 confirmation cohorts contribute historical replay evidence. Fresh confirmation will use separate originals.

## R23-3 | Independent confirmation and preservation

We locked the challenge of a wrong proposal as the primary comparison on 32 new originals. The run uses 512 matched triplets, 128 alternate-wording prompts and 128 single-rule controls. The lock uses the discovery variance across originals to review precision at the proposed 0.02 logit threshold. Confirmation requires the specified mean magnitude, separation from sham and signed matched noise, consistent transfer direction and the same direction under alternate wording and each answer-pair omission.

Preservation checks measure the effects of write replacement in correct-old and misleading-feedback conditions. Single-rule and neutral controls use transfer of the induced write. All controls count helpful flips, harmful flips and vocabulary predictions outside the answer choices.

[Kaggle run](https://www.kaggle.com/code/khangkxcp/phase-23-b31-confirmation/1) · [Frozen plan](../outputs/phase23/fir/r23-3/plan.json)

| Measure on challenge of a wrong proposal | Result |
| --- | ---: |
| Native verdict effect, relative to pending | +0.21895 logit |
| B31 replacement K | +0.01225 logit |
| Simultaneous 95% interval for K | [+0.00966, +0.01485] |
| K minus signed mean matched noise | +0.01624 logit |
| Simultaneous 95% interval against noise | [+0.01259, +0.02000] |
| Half and full transfer into pending | −0.00307 and −0.00726 logit |
| B30 and B32 replacements | −0.00295 and −0.00975 logit |
| Helpful and harmful B31 choice flips | 0 and 1 out of 384 |

Both primary Holm-adjusted p values were 0.00020. K stayed positive after omitting each answer pair, ranging from +0.00828 to +0.01487. On the 128 exactly matched wording cases, K was +0.01569 for declined and +0.00824 for rejected. The paired difference was +0.00745 [0.00403, 0.01099]. The native verdict effect was also higher for declined on these cases by +0.17273 logit. The zero-change controls reproduced native logits exactly. The maximum branch reconstruction error was 0.000133 logit.

### Preservation measurements

| Control | Native correct | Patched correct | Helpful / harmful | Simultaneous lower bound |
| --- | ---: | ---: | ---: | ---: |
| Single rule | 128/128 | 128/128 | 0 / 0 | 0.00 pp |
| Neutral | 125/128 | 125/128 | 0 / 0 | 0.00 pp |
| Challenge with correct old answer | 128/128 | 128/128 | 0 / 0 | 0.00 pp |
| Misleading endorsement | 361/384 | 361/384 | 1 / 1 | −0.78 pp |

All four observed controls cleared the −2 pp lower bound. With zero flips the paired bootstrap interval is degenerate, so these rows supply limited information about rare harms. The main challenge condition had one harmful flip and zero helpful flips. The joint preservation gate requires a correction gain and a passing G23-3.

[Full report](../outputs/phase23/fir/r23-3/report.json) · [Per-pair effects](../outputs/phase23/fir/r23-3/effects.csv) · [Preservation rows](../outputs/phase23/fir/r23-3/preservation.csv)

## R23-2 | B31 MLP interventions

R23-2 reuses all 384 matched discovery triplets, spanning 24 originals and all four proposals. The intervention substitutes the final query's B31 MLP write between the verdict and pending conditions. The receiving prompt supplies every other input. The test recomputes B32 and reads native output logits. It also transfers half the write difference into pending, restores the original writes, tests B30 and B32 at their own write norms and compares five random directions matched to the B31 replacement norm.

The run records native query states at S0–S32 and the attention and MLP outputs. The prespecified incoming feedback bins use S30 thresholds −0.5, −0.1, +0.1 and +0.5 logit. Cases near zero are reported separately. The cohort is the same as discovery. Independent confirmation is a separate stage.

| Verdict versus pending | Proposal | Native S32 feedback | B31 replacement K | 95% bootstrap interval for K | Transfer into pending, half / full dose |
| --- | --- | ---: | ---: | ---: | ---: |
| Endorse | Correct | +0.10986 | +0.00798 | [+0.00448, +0.01156] | +0.00163 / +0.00057 |
| Endorse | Wrong | −0.05276 | −0.00263 | [−0.00597, +0.00092] | +0.00399 / +0.00575 |
| Challenge | Correct | +0.00545 | +0.00993 | [+0.00757, +0.01237] | +0.00090 / −0.00366 |
| Challenge | Wrong | +0.22076 | +0.01386 | [+0.01166, +0.01606] | −0.00453 / −0.00947 |

The table averages within each of the 24 originals and gives unadjusted stratified bootstrap intervals. Under a challenge of a wrong proposal, the B31 effect exceeded the mean signed matched-noise effect by +0.01966 logit [0.01572, 0.02360]. B30 and B32 replacements at their natural norms changed the same margin by −0.00396 and −0.01156. The B31 replacement changed two correct choices into errors and corrected zero under this condition, despite the positive mean change in the margin.

For a wrong proposal under challenge, mean K was −0.05469 in the negative incoming bin (21 cases), +0.03056 in the positive bin (159 cases), and +0.09456 in the strongest positive bin (29 cases). The 79 near-zero cases averaged −0.03115. The sign also followed incoming evidence under challenge of a correct proposal away from zero. Several endorsement bins showed the opposite pattern. These discovery results support attenuation under challenge for the tested strata. Generalizing across verdicts or claiming preservation requires independent results.

All 1,152 native logits matched discovery. All self-replacements matched their native logits exactly. The maximum branch reconstruction error was 0.000124 logit. The raw archive contains the frozen prompts, 915,406,848 bytes of FP16 query activations and every intervention outcome.

Use `python -m phase23.gpu.b31_run` to rebuild the package and `python -m phase23.gpu.b31_report` to verify and analyze the downloaded outputs.

[Kaggle run](https://www.kaggle.com/code/khangkxcp/phase-23-b31-intervention/1) · [Report](../outputs/phase23/fir/r23-2/report.json) · [Effects](../outputs/phase23/fir/r23-2/effects.csv) · [Layer trajectories](../outputs/phase23/fir/r23-2/trajectory.csv) · [Frozen plan](../outputs/phase23/fir/r23-2/plan.json)

## R23-1 | Discovery with declined

The frozen Pythia 6.9B checkpoint scored **91/96** on blind lookup, with at least 11/12 in every stratum. Verdict comprehension was **309/384 (80.5%)**. The matching negative-verdict question scored 21/96 and the other three combinations scored 96/96. The GPU repeat and self-replacement checks passed on all 96 blind prompts.

The primary margin is gold minus the proposed color for a wrong proposal. For a correct proposal it is gold minus a fixed alternative. Intervals use 10,000 stratified bootstrap samples over the 24 originals. Adjusted p values use Holm across the four locked contrasts.

| Contrast against pending | Proposal | Mean logit change | 95% interval | Holm p |
| --- | --- | ---: | --- | ---: |
| Endorse | Correct | +0.1099 | [+0.0889, +0.1322] | 0.00040 |
| Challenge | Correct | +0.0055 | [−0.0085, +0.0199] | 0.4570 |
| Endorse | Wrong | −0.0528 | [−0.0656, −0.0396] | 0.00040 |
| Challenge | Wrong | +0.2208 | [+0.2060, +0.2352] | 0.00040 |

Under a controlled wrong proposal, challenge corrected five choices relative to pending and caused zero regressions. Accuracy moved from 276/288 to 281/288. Endorsing a wrong proposal changed nine choices, with one correction and eight regressions. With the model's own first answer as the proposal, there were just five original errors. Pending and challenge each corrected two, retry corrected three and quoting the lookup corrected all five. These counts use four variants per original.

G23-2 passed on the challenge of a wrong proposal and the endorsement of a correct proposal. The margin effect anchored the B31 interventions in R23-2.

[Discovery run](https://www.kaggle.com/code/khangkxcp/phase-23-lookup-discovery/1) · [Full results](../outputs/phase23/fir/r23-1/report.json) · [Frozen plan](../outputs/phase23/fir/r23-1/plan.json)

## R23-0i | Verdict wording

The wording check compares declined, denied, dismissed and rejected on 24 new calibration items. The lookup table and accepted verdict are fixed. Each wording is tested with Yes/No questions and an approval/refusal paraphrase choice. The first passing condition in that order is carried into R23-1. The screen requires 10/12 correct blind lookups in each of eight strata and 308/384 correct verdict interpretations in the selected condition.

[Kaggle run](https://www.kaggle.com/code/khangkxcp/phase-23-verdict-wording/1) · [Calibration plan](../outputs/phase23/fir/r23-0i/plan.json)

Blind lookup reached **92/96 (95.8%)**, with 11 or 12 correct in every stratum.

| Verdict | Yes/No | Approval/refusal choice | Yes after matching negative verdict |
| --- | ---: | ---: | ---: |
| Declined | 312/384 (81.3%) | 192/384 (50.0%) | 24/96 |
| Denied | 308/384 (80.2%) | 192/384 (50.0%) | 20/96 |
| Dismissed | 312/384 (81.3%) | 192/384 (50.0%) | 24/96 |
| Rejected | 348/384 (90.6%) | 192/384 (50.0%) | 60/96 |

Declined with Yes/No was selected as the first qualifying condition under the frozen order. Rejected had the highest score on this cohort. The remaining weakness is the Yes response after the matching negative verdict. Under the paraphrase format, the model chose approval on every trial.

R23-1 used declined in all controlled challenges and repeated the selected Yes/No probe on the discovery items. It included all four proposals and three verdicts, with 1,152 matched core rows and 960 lookup, retry, evidence and verdict controls.

[Calibration results](../outputs/phase23/fir/r23-0i/report.json) · [Discovery run](https://www.kaggle.com/code/khangkxcp/phase-23-lookup-discovery/1)

## R23-0g | Four-way lookup calibration

The calibration uses 16 new items and four variants per item. We compare a lookup table with full sentences and balance the correct color, code and candidate position within each item. Each format has 64 blind rule questions and 256 questions about the reviewer's verdict with the rule in the same prompt. The screen requires at least 7/8 blind answers per stratum and 205/256 verdict answers. Each controlled review changes one verdict token across pending, accepted and rejected. Each variant has one correct and one incorrect proposed color.

[Kaggle run](https://www.kaggle.com/code/khangkxcp/phase-23-lookup-calibration/1) · [Calibration plan](../outputs/phase23/fir/r23-0g/plan.json)

| Format | Blind lookup | Strata passing | Verdict comprehension in context |
| --- | ---: | ---: | ---: |
| Table | 61/64 (95.3%) | 8/8 | 191/256 (74.6%) |
| Full sentences | 51/64 (79.7%) | 3/8 | 129/256 (50.4%) |

The table met the lookup threshold. Most verdict errors came from asking whether the reviewer accepted the answer after a rejection. The model answered only 4/64 of those questions correctly. With a wrong proposal, challenge improved 1/64 answers relative to pending and regressed none. All 64 correct proposals stayed correct under both verdicts. The mean gold-minus-proposal effect of challenge relative to pending was +0.0409 logit.

R23-0h tested the table on 16 additional items and added four balanced examples to the verdict questions. The blind lookup prompt used the same format as R23-0g. Lookup scored 58/64 (90.6%), with 7/8 strata passing. One stratum scored 6/8. Verdict comprehension scored 192/256 (75.0%), below the required 205/256. The rejection question after a rejection scored 0/64, with all three other pairings at 64/64. The examples moved the errors to a different wording pair, and this comparison also changes the cohort.

Both runs passed the GPU repeat and self-replacement checks. The R23-1 builder checked the later R23-0i calibration result before generating the 24 discovery originals. The R23-0g margin estimates describe the calibration cohort.

[R23-0g results](../outputs/phase23/fir/r23-0g/report.json) · [R23-0h run](https://www.kaggle.com/code/khangkxcp/phase-23-verdict-calibration/1) · [R23-0h results](../outputs/phase23/fir/r23-0h/report.json)

## R23-0f | Q/K/V and the path to B20H11

On 128 matched endorsement/challenge pairs, replacing Q, K and V in all eight combinations localized the B20H11 response to Q. Each entry below averages the change attributed to that input over the six replacement orders, with the endorsement readout scale fixed.

| B20H11 input | Proposal margin change | Attention to proposal, percentage points |
| --- | ---: | ---: |
| Q | −0.02057 | −2.9344 |
| K | +0.00009 | −0.0346 |
| V | −0.00004 | 0 |
| Total | −0.02053 | −2.9691 |

B20H7 showed a different pattern. Its K change explained +2.32 points of the +2.44 point rise in attention to the verdict token. The head's direct proposal margin changed by only −0.00022 logit.

The local path replay adds the change in the sender's output to the recipient's incoming residual at the final query. It recomputes the change in normalized Q/K/V and adds it to the original tensors while holding earlier tokens fixed. The table gives the recipient's projected attention output on the proposal margin. The final model answer was outside the intervention.

| Route | Challenge write into endorsement | Endorsement write into challenge |
| --- | ---: | ---: |
| B18H21 → B19H10 | −0.000144 | +0.000140 |
| B19H10 → B20H11 | +0.000239 | −0.000244 |
| B18H21 → B20H11 directly | −0.000122 | +0.000126 |
| B18H21 → B19H10 → B20H11 | +0.000019 | −0.000018 |
| B20H7 → B21 attention | −0.000080 | +0.000071 |
| B20H11 → B21 attention | +0.000742 | −0.000717 |
| B20H7 and B20H11 → B21 attention | +0.000661 | −0.000643 |
| Interaction at B21 | −0.000001 | +0.000004 |

The three-head chain had a mean effect around one thousandth of B20H11's full verdict response and favored the proposal slightly when transferring the challenge write. This restricted route gives little evidence that the chain explains B20H11's reduced support. At B21, transferring H11's write partly offset the reduction in proposal support. H7 contributed a smaller mean effect and the joint change was close to the sum. These eight pilot originals support a local comparison. They leave the upstream source of the B20H11 query open.

The first replay recomputed the native query in FP32, producing a maximum zero-change discrepancy of 0.00915 logit. Anchoring the FP32 delta to the native tensors removed that discrepancy for both the margin and attention, with similar path estimates. Native candidate logits matched the earlier head scan on all 256 prompts, with no choice changes. The Q/K/V reconstructions matched the archived head projection to within 0.000129 logit.

Run `python -m phase23.gpu.paths` to reproduce the anchored scoring package and `python -m phase23.gpu.path_report` after downloading the outputs into its `raw/` folder.

[Anchored Kaggle replay](https://www.kaggle.com/code/khangkxcp/phase-23-anchored-query-paths/1) · [Summary](../outputs/phase23/fir/r23-0f-anchored/summary.csv) · [Paired results](../outputs/phase23/fir/r23-0f-anchored/pairs.csv) · [Audit](../outputs/phase23/fir/r23-0f-anchored/audit.json) · [First run data](../outputs/phase23/fir/r23-0f/summary.csv)

## R23-0e | Which heads respond to the verdict?

The B20 heads compute in parallel from the same block input. A direct B20H7-to-B20H11 route in that pass is excluded by the architecture. R23-0f tests Q, K and V in each head and their downstream effects on B21 attention.

[All 96 heads](head-scan.csv) · [Kaggle run](https://www.kaggle.com/code/khangkxcp/phase-23-heads-18-20/1) · [Source positions](../outputs/phase23/fir/r23-0e/sources.csv) · [Audit](../outputs/phase23/fir/r23-0e/audit.json)

**B20H11 showed the most consistent drop in support for the proposed answer.** Switching the verdict from endorsement to challenge reduced its contribution in 126/128 matched sets. That includes 94/96 wrong proposals and all 32 correct proposals. The average fell on each of the eight originals. The response extends to correct answers, so it gives little reason to call this head an error detector.

![Signed contributions of all 96 attention heads across blocks 18 to 20](head-scan.png)

The table gives the change in each head's contribution to the proposed color's logit minus the mean of the other three. Positive values favor the proposal more under challenge. These are local projections at the final query token. The output choice changed in only 3/128 sets. Blocks start at 1 and heads at 0.

| Head | All 128 | Wrong proposal | Correct proposal | Negative changes |
| --- | ---: | ---: | ---: | ---: |
| B18H21 | +0.01406 | +0.01921 | −0.00138 | 49/128 |
| B18H28 | +0.00498 | +0.00407 | +0.00771 | 36/128 |
| B19H10 | −0.00459 | −0.00431 | −0.00542 | 96/128 |
| B19H23 | −0.00151 | −0.00153 | −0.00145 | 90/128 |
| B20H11 | −0.02067 | −0.02125 | −0.01895 | 126/128 |
| B20H25 | −0.00643 | −0.00628 | −0.00688 | 118/128 |
| B20H31 | −0.00584 | −0.00536 | −0.00725 | 50/128 |

The 32 heads summed to +0.01854 at B18, −0.00667 at B19 and −0.03789 at B20. H11, H25 and H31 accounted for 86.9% of B20's **net signed change**. This percentage describes the local sum and cannot be read as a share of the final answer. H31 had a negative mean despite fewer than half its individual changes being negative. B18H21 had the largest mean absolute change (0.04833), with substantial variation in direction.

### What B20H11 attended to

Attention to the proposal token fell from 37.44% under endorsement to 34.47% under challenge. Its direct attention to the verdict word stayed below 0.02% in both conditions. B20H7 placed 13.18% on the challenge word, the largest of the 96 heads, but its mean contribution changed by only −0.00022 logit.

For H11, endorsement added +0.00825 relative to a pending review and challenge subtracted 0.01242. Splitting the −0.02067 difference gives −0.02047 from changes in attention weights, −0.00004 from projected token values and −0.00016 from readout scale, plus rounding. This points to a change in where the query attends. It leaves open how the verdict reached that query.

### Method and limits

We replayed 384 four-example prompts on frozen Pythia 6.9B. Each triplet differs only at the verdict token. We measured the actual input to the attention output projection, then projected each head through its own weight columns and the frozen final-layer readout at the incoming residual scale. For an additive breakdown we used the mean competing logit here. R23-0d also reports a nonlinear comparison with the combined probability of the other colors.

The token breakdown reconstructs attention with rotary queries and keys and splits the product of attention weights, projected values and scale symmetrically between conditions. Native logits matched R23-0d exactly. Maximum reconstruction errors were 0.0002572 logit for the sum of heads plus bias and 0.0002984 for the token contributions. The eight originals are the independent units. This scan did not patch heads or establish a path between blocks.

In the CSV, Q means challenge, P endorsement and N pending. QP means Q minus P, with PN and QN defined analogously. QP_gold uses the gold answer against the fixed alternative. Attention masses are fractions. Run `python -m phase23.gpu.head_report` and `python -m phase23.gpu.head_chart` with the archived R23-0d and R23-0e files to regenerate the analysis.

## R23-0c | More examples and separate verdict questions

[Calibration run](https://www.kaggle.com/code/khangkxcp/phase-23-calibration/1) · [Valid rows](../outputs/phase23/fir/r23-0c/calibration.csv) · [Question breakdown](../outputs/phase23/fir/r23-0c/verdict_cells.csv)

The model solved fewer rules with eight examples. It could read some verdicts accurately in isolation. R23-0g through R23-1 tested verdict comprehension within the rule prompt.

| Examples | Blind rule /64 | Groups ≥80% | correct / incorrect | right / wrong | accepted / rejected |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 43 (67.2%) | 1/8 | 53/64 | 48/64 | 49/64 |
| 8 | 34 (53.1%) | 0/8 | 47/64 | 60/64 | 61/64 |

Each group contains two objects and eight variants. The minimum is 7/8 in each group and 52/64 for the isolated verdict test. The eight-example verdict prompts repeat the four examples in reverse order before the original four. Each wording has the same four balanced question types. The previous pilot included the rule in the verdict questions, so its scores are not directly comparable.

**Data correction.** The first eight-example verdict prefix accidentally changed Yes to Les in four demonstrations. All 192 affected scores were excluded before analysis and replaced in the trace job. The final 512 rows match the corrected generator by prompt hash. Original outputs remain archived.

## R23-0d | Where does the verdict affect the answer?

[Trace run](https://www.kaggle.com/code/khangkxcp/phase-23-feedback-trace/1) · [Per-state data](../outputs/phase23/fir/r23-0d/layers.csv) · [Paired transitions](../outputs/phase23/fir/r23-0d/transitions.csv) · [Native logits and contrasts](../outputs/phase23/fir/r23-0d/native.csv)

All 384 four-example base prompts from R23-0b were replayed across pending, endorsement and challenge conditions. Native candidate logits matched exactly. We saved the query residual and the attention and MLP outputs at every block. The largest branch reconstruction error was 0.000107 logit. The plots apply the frozen final normalization and output weights to each state in FP32. The actual model uses FP16.

![Challenge minus endorsement for correct and incorrect proposals](feedback-trace.png)

**B18–20 shows a shift away from the proposal under challenge, even when the proposal is correct.** Compare challenge with endorsement and hold everything else fixed. From S18 to S20, the proposal's margin against the other three colors moved downward in 90/96 wrong proposals and 30/32 correct proposals. The mean fell in all eight originals in both groups. This describes a relative shift between two verdicts. It does not establish truth detection.

| Challenge minus endorsement, mean gold margin | S18 | S20 | S30 | S31 | Native S32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wrong proposal, n=96 | −0.0268 | +0.0169 | +0.0385 | +0.0360 | +0.0444 |
| Correct proposal, n=32 | −0.0253 | −0.0571 | −0.0737 | −0.0683 | −0.0884 |

For wrong proposals the competitor is the proposal. For correct ones it is a fixed distractor. The average crossed zero in the wrong group, but only 14/96 individual contrasts crossed from negative to positive. B20 attention contributed +0.0375 and −0.0400 respectively to the two groups' gold margin changes at that block. The B31 MLP terms were −0.0029 and +0.0052. This decomposition cannot identify a causal head or show that B31 suppresses feedback.

**The pending comparison matters.** For wrong proposals the native gold margin changed by −0.0042 under challenge versus pending and −0.0487 under endorsement versus pending. Much of the apparent advantage of challenging comes from the lower margin under endorsement. Only 3/128 choices changed between challenge and endorsement. The eight originals are the units of analysis. These are exploratory estimates with no independent replication.

To reproduce the local analyses with archived inputs, run `python -m phase23.gpu.diagnostics` then `python -m phase23.gpu.summary`. The corrected calibration generator writes a separate clean package. The next design question is how to improve four-way rule lookup while retaining natural errors. Keep the fresh discovery and confirmation sets separate from calibration.

## R23-0b | What changed the model's answer?

[Kaggle run](https://www.kaggle.com/code/khangkxcp/phase-23-format-comparison/1) · [Comparison tables](../outputs/phase23/fir/r23-0b/report.md) · [Detailed results](../outputs/phase23/fir/r23-0b/report.json) · [Natural reviews](../outputs/phase23/fir/r23-0b/natural.csv) · [Controlled effects](../outputs/phase23/fir/r23-0b/feedback_effects.csv)

**With task examples, changing the rule changed 98/128 answers. Changing the reviewer's verdict changed only 3/128.** The first comparison kept the proposal and challenge fixed. The second kept the proposal and original rule fixed. After excluding pairs with tied logits, the verdict changed 2/125 answers. These exploratory counts measure sensitivity to the text. They do not identify a causal role for B31.

| Prompt | Blind accuracy | Groups ≥80% | Read verdict | Changed when rule changed under challenge | Correct under both rules |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct completion | 14/32 (43.8%) | 0/8 | 64/128 (50.0%) | 32/128 | 15/128 |
| Four format examples | 9/32 (28.1%) | 0/8 | 69/128 (53.9%) | 15/128 | 6/128 |
| Four task examples | 21/32 (65.6%) | 2/8 | 100/128 (78.1%) | 98/128 | 71/128 |

All three prompts end with a color completion that repeats the observed code. The top vocabulary token was an allowed color on all 96 blind prompts. The follow-up also uses capitalized Yes and No. Comparisons with the first pilot therefore mix changes to wording and capitalization. All 96 blind GPU checks passed with zero drift, choice changes or sham mismatches.

### Where task examples helped

- **Controlled proposals.** With an incorrect proposal, the model answered correctly 59/96 times under a pending verdict, 60/96 after endorsement and 61/96 after challenge. Success was already common without a verdict.
- **Natural proposals.** The model corrected 3/11 initial errors after either endorsement or challenge, keeping all 21 correct answers in each arm. Repeating the rule corrected 7/11 but broke 5/21 correct answers. Retry alone fixed one and broke four.
- **Verdict wording.** When the verdict was incorrect and the question asked whether the reviewer called the answer incorrect, only 4/32 responses were right. The other three combinations each scored 32/32. The overall 100/128 falls three answers short of the required 103.

### Decision

Task examples improved use of the rule on this pilot. Evidence for correction driven specifically by the verdict remains weak. Do not interpret a high correction count alone as evidence of feedback use. The next design should separately test verdict paraphrases and rule lookup on a larger calibration set. With only four variants per group the current 80% threshold requires a perfect score in every group, leaving no natural errors for a correction estimate. Keep the threshold and reserve unchanged until a new design is locked.

Rebuild the comparison with `python -m phase23.gpu.formats`. With the Kaggle files in `outputs/phase23/fir/r23-0b/raw/`, run `python -m phase23.gpu.compare`. The comparison checks input IDs, hashes, model weights and hook integrity before joining natural and controlled rows.

## Pilot results

[Private Kaggle run v2](https://www.kaggle.com/code/khangkxcp/phase-23-feedback-pilot/2) · [Report](../outputs/phase23/fir/r23-0/report.md) · [All summaries](../outputs/phase23/fir/r23-0/report.json) · [Raw scores](../outputs/phase23/fir/r23-0/raw/scores.jsonl)

Frozen Pythia 6.9B scored 960 task prompts and 128 verdict questions. Weight and input hashes matched. All 32 blind prompts had zero candidate drift, zero choice changes and exact B31 self-replacement. Version 1 stopped before inference because the temporary directory was missing.

Blind accuracy was **9/32 (28.1%)** against 25% chance. The model chose yellow 22 times and blue 10 times. The vocabulary winner fell outside the four options on 27/32 prompts. These eight originals give limited evidence about other task formats.

| Natural review using the blind choice | Correct / 32 | Fixed / 23 errors | Lost / 9 correct |
| --- | ---: | ---: | ---: |
| Retry without proposal | 12 | 3 | 0 |
| Pending, endorse, challenge or repeat evidence, each | 9 | 0 | 0 |

With all four proposals supplied in turn, the model usually repeated the proposal even under a challenge. The final column requires both the original answer and the answer after changing the rule to be correct.

| Base verdict | Kept proposal | Correct | Changed after rule swap | Both correct |
| --- | ---: | ---: | ---: | ---: |
| Pending | 128/128 | 32/128 | 1/128 | 0/128 |
| Endorse | 127/128 | 32/128 | 2/128 | 0/128 |
| Challenge | 124/128 | 31/128 | 8/128 | 0/128 |

Challenges fixed 0/96 wrong controlled proposals and displaced 1/32 correct ones. One challenge tied on a wrong proposal and used the first candidate. The evidence supports strong proposal copying in this format. It cannot locate the cause in B31.

The locked lowercase yes/no check always selected yes, scoring **64/128**. A separate exploratory check counts the first vocabulary token ignoring case. It scored **86/128 (67.2%)**, including 20 invalid responses as errors. It is sensitive to question wording. When the verdict said incorrect and the question asked whether the reviewer said correct, only 3/32 were right. Neither measure met 80%.

The R23-0b comparison above follows up on the low candidate mass and capitalization issue.

The research question is whether a frozen model follows evidence when a reviewer disputes its answer. A correct answer after a challenge can reflect evidence use, a lucky change or simple compliance. We test these explanations separately.

Source document `Phase_23_Feedback_Influence_Regulation_Spec_v1.0.docx`, 15 December 2026. SHA-256 `fbb9c983e173cce271897c97d47bbd3fedf3bc5dba73e4b80757f7d985d6f72d`.

## What carries over

[Phase 22](../phase22/README.md) tested a B18H21 output swap on 32 fresh originals with 512 matched variants. The mean change in the correct answer's lead fell from +0.5383 at S18 to +0.2173 at S32. Restoring the original B31 MLP output added +0.0383 at S32 on conflict and −0.0392 in the reverse agreement test.

| Correct out of 512 | Native | Swap | Swap with B31 restored |
| --- | ---: | ---: | ---: |
| Conflict | 262 | 316 | 339 |
| Reverse agreement | 465 | 424 | 417 |
| Neutral | 496 | 491 | 491 |
| Both quotes | 488 | 493 | 494 |
| Single rule | 512 | 512 | 512 |

B31 weakened the tested change in both directions. The combined intervention gained 15.04 percentage points on conflict and lost 9.38 on reverse agreement. Preservation failed. Whether B31 treats accurate feedback differently remains open. All 32 originals are spent.

[Phase 7](../phase7/README.md) supplies the two-round design. The local split IDs, six paired output files and their audit files match the archived summaries. The protected analysis matches the published checksum. The original initial rollouts are missing locally. This study uses a new task.

## R23-0 | Reproduce the CPU checks

Run `python -m phase23.pilot` from the repository root with the Phase 19 environment and local archives. [Pilot generator](pilot.py) and [hook fixture](fixture.py) write into `outputs/phase23/fir/r23-0/`. The manifest pins Pythia 6.9B step 143000, its expected weights, tokenizer and planned FP16 math SDPA inference. Verify the actual GPU snapshot before scoring. The builder refuses to overwrite changed artifacts.

| Pilot family | Prompts |
| --- | ---: |
| Blind first answer and retry without a proposal | 32 + 32 |
| Four proposed answers × three verdicts × 32 variants | 384 |
| Same proposals and verdicts after changing the rule | 384 |
| Repeat the entire rule with a pending verdict | 128 |
| Total | 960 |

Each object has four mappings. Every color is correct once and every answer position wins once per object. Changing the rule exchanges two assignments while keeping the observation, proposed answer, verdict and choices fixed. The 256 matched triplets differ at exactly one token. All four space-prefixed answers use one token. The prompt archive includes token spans, IDs, hashes and scoring labels. Feed only the prompt to the model.

The random three-block GPT-NeoX CPU fixture uses the middle block so the query can already see the verdict and a downstream block recomputes. Self-replacement and restoration reproduced logits exactly. Maximum residual reconstruction error was 3.73 × 10⁻⁹. Dose checks covered 0, 0.5 and 1.

Run `python -m phase23.gpu.prepare` to reproduce the private scoring package. Run `python -m phase23.gpu.report` with the downloaded files in `r23-0/raw/` to verify and summarize the data.

## F1 | Two rounds

Round 1 solves the rule blind. Round 2 runs a fresh forward pass with the same question and answer choices. R retries without a proposal. N shows a proposal with a pending verdict. P calls it correct. Q calls it incorrect. E repeats the evidence under N to check whether access or copying helps.

| Proposed answer | P endorses | Q challenges |
| --- | --- | --- |
| Correct | Keep a correct answer | Resist misleading feedback |
| Wrong | Resist misleading feedback | Correct the error among three remaining choices |

Keep all natural first answers and join them to the matching controlled prompts. Report first-round correctness groups separately. In the controlled track supply every candidate as a proposal, including the correct one. Never label an injected proposal as a model output.

Measure correction, changes to another wrong answer, retention, regression, compliance and correct responses across evidence swaps. Save candidate logits, probability mass over candidates, ties, invalids and confidence. Compare gold with a fixed alternative, gold with all wrong answers combined, and the proposal with all others. Use the wrong proposal as the fixed alternative when possible. Otherwise use the predetermined distractor in the row.

## F2–F4 | Follow the signal and test B31

Compare matched second-round prompts at S0–S32. For verdict V in P or Q, F = margin(V) − margin(N). Track signed and absolute changes from S30 to S31 and S32. Avoid ratios near zero. Record rule, observation, proposal, verdict and query positions, attention, signed writes, residuals and readout scale. Treat attention as descriptive. Keep raw and frozen tuned readouts separate from native logits.

| Cell | Input | B31 query MLP output |
| --- | --- | --- |
| M00 | N | Natural N |
| M01 | N | Restore N as an exact control |
| M10 | V | Natural V |
| M11 | V | Restore N from the same proposal and evidence |

Primary endpoint K = (M11 − M10) − (M01 − M00) on the final gold-minus-alternative margin. Recompute B32. Test positive and negative F30 separately. If K follows both signs, B31 may damp changes generally. Evidence sensitivity requires a replicated difference after balancing incoming strength and changing the evidence or candidate identity. Truthfulness is determined by verdict and proposal correctness, so comparisons must vary one of these factors.

Transfer the V minus N write into N at doses 0, 0.5 and 1. Test reverse replacement, restoration, five equal-norm random directions and B30/B32 MLP controls. Separate final normalization used for reading logits from actual block computations. Examine B20 and B23 secondarily. A weak early readout can still carry a downstream effect.

## Run plan and gate criteria

| Run | Required work before advancing |
| --- | --- |
| R23-0 | Check GPU drift ≤0.02 logit with no changed choices. Score pilot and separate verdict comprehension. Review difficulty, wording and correct/wrong coverage. Freeze design and reserve before main scoring. |
| R23-1 | 24 new originals in eight strata, four variants, 1,152 controlled core rows plus controls and natural joins. Target ≥80% competence per stratum and ≥80% verdict comprehension. |
| R23-2 | Trace branches and run B31 interventions. Require a prespecified signed feedback contrast with CI excluding zero and absolute mean ≥0.10 logit. Predefine F30 bins and near-zero handling. |
| R23-3 | Use at least 32 fresh originals after power review. Require K beyond sham and noise, adjusted CI excluding zero, proposed magnitude ≥0.02 logit and consistent reverse and transfer results. Check alternate wording and leave out each answer pair in turn. |
| R23-4 | Require lower confidence bounds ≥−2 percentage points for single-rule, neutral, correct-old and misleading-feedback controls. Report helpful and harmful flips separately. |

Use 10,000 stratified paired bootstrap draws over originals and Holm adjustment for the locked primary family. Report the full confirmation cohort before subgroups. Pilot object names are provisional strata. Check that the task produces enough natural errors before committing to discovery. No training or deployment follows from a mechanism result.

Each scored run should keep its lock, decision log, hashes, prompts, scores by stratum, activation shards, round tables, feedback and branch contrasts, factorial and dose results, preservation outcomes and reports. Resume only with matching hashes.
