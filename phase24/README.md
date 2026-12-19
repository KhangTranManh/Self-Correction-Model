# Phase 24 | Late-stage Regulatory Circuit Mapping

Phase 24 compares B28 through B32 on frozen Pythia 6.9B at step 143,000. It starts from S27, the residual after block 27. The aim is to locate where a measured influence is formed, transmitted or counteracted before the final answer. The comparisons put all five blocks on equal footing.

The design follows `Phase_24_Late_Stage_Regulatory_Circuit_Mapping_Spec_v1.0.docx`, dated 19 December 2026. The source document SHA-256 is `871dd485c42d8528671f84c27fc2e09e844762beae50ac469aee19e33305c3ec`.

## Why these blocks

| Prior observation | Phase 24 question |
| --- | --- |
| The Phase 22 B18H21 swap effect fell from +0.5383 logit at S18 to +0.2173 at S32 on 32 originals. Restoring B31 MLP added +0.0383 under conflict. | How much of the effect reaches S27? Which adjacent routes carry it across the last five blocks? |
| A challenge of a wrong proposal moved the answer margin by about +0.22 logit on both Phase 23 cohorts. The independent B31 replacement effect was +0.01225, below +0.02. | Does B31 stand out from B28–30 or B32 under the same input, dose and norm? |
| In the Phase 23 late-block factorial, B31 and B32 replacements moved the margin by +0.01660 and −0.01294 when applied alone. Their joint change was +0.00065. | Which downstream branches explain the offset, and how does it vary with signal strength and source? |

The prior preservation gates remain below criterion. The Phase 22 and 23 confirmation data can serve as historical replay references. Phase 24 confirmation requires fresh originals. [Phase 22 closeout](../phase22/README.md) · [Phase 23 closeout](../phase23/README.md#closeout) · [B31 deep dive](../phase23/B31.md)

## R24-0 | Integrity

The local audit verified archived Phase 22 discovery, confirmation, B18 replay and S19 split outputs, as well as Phase 23 discovery, interventions, confirmation and follow-ups. The FP32 CPU fixture reproduced the parallel residual sum exactly. All 15 self-replacements and restorations matched native logits. All 15 donor replacements changed at least one logit on the fixture.

**G24-0 passed on a Kaggle Tesla T4.** The run scored 48 prompts. All 32 archived Phase 22 and Phase 23 prompts matched their candidate logits exactly, with zero choice changes. The other 16 prompts came from eight new technical originals. All 720 attention, MLP and residual self-replacements at B28–32 reproduced native logits exactly. The parallel residual sum also matched exactly. The model weights and tokenizer matched the frozen Phase 23 snapshot.

R24-1 will measure the traces and candidate components. The technical pilot establishes replay and hook integrity. Circuit mapping and specificity measurements have yet to run.

[GPU run](https://www.kaggle.com/code/khangkxcp/phase-24-lrcm-integrity/1) · [Integrity audit](r24-0-audit.json) · [Frozen plan](../outputs/phase24/lrcm/r24-0/plan.json)

Rebuild the technical package with `python -m phase24.prepare` from the repository root, with the Phase 22 and Phase 23 archives and tokenizer present. Place the Kaggle outputs in `outputs/phase24/lrcm/r24-0/raw/` and run `python -m phase24.report` to validate all scores.

## Measurement plan

| Run | Work and evidence required |
| --- | --- |
| R24-1 · Signal and component mapping | Replay both directions of the Phase 22 B18H21 swap and the S19 full, direct and remainder comparisons. Replay Phase 23 pending, endorsement and challenge. Track S27–S32 and score 160 heads, 81,920 neurons and 10 branches on matched inputs. Freeze groups and candidate routes before intervention. |
| R24-2 · Transfer and B31 specificity | Test B28→29, B29→30, B30→31 and B31→32 with sender replacement, receiver self-sham, joint replacement and restoration. Track local and final effects. Compare B31 to each control both at natural size and at matched norm. Allow at most two candidate routes per edge. |
| R24-3 · Independent confirmation | Use at least 32 new originals per family after power review. Test alternate wording, fixed groups and arithmetic and logical rule composition after task calibration. |
| R24-4 · Preservation | Measure useful and harmful changes, invalid choices and calibration. A selective intervention must use information available at inference. Compare with no intervention and prompt/retry baselines. |

GPT-NeoX attention and MLP receive the same block input through separate pre-normalizations. Record these actual LayerNorm operations separately from the final LayerNorm applied to intermediate states for the logit lens. Use native logits at S32. At each S27–S31 endpoint the lens measures a projected margin. Compare the gold logit and fixed competitor logit individually.

For S27 replacements, test the full residual difference, its projection onto the fixed recipient answer direction and the orthogonal remainder. Use exact shams and matched-norm noise. Hold original groups together in each partition and keep the anchor families separate. The incoming margin cutpoints are −0.5, −0.1, +0.1 and +0.5 logit. Record near-zero anchors and ties. Report ratios of means only when the anchor is away from zero.

Group neuron selection on discovery data uses fixed sizes 16, 64 and 128. Per-pair selection remains an oracle comparison. Report group overlap, signs, null effects, complement and joint interventions, and downstream changes. For behavior, evaluate whether an intervention closes a competing candidate's original logit deficit and whether that changes the selected answer.

## Gate criteria from the spec

| Gate | Criterion |
| --- | --- |
| G24-0 | Exact self-sham and restoration, CPU error ≤10⁻⁶, archived GPU candidate drift ≤0.02 logit and choice parity. Record dtype and platform. |
| G24-1 | Competence ≥80% per stratum and verdict comprehension ≥80% where applicable. Anchor magnitude ≥0.10 logit and CI excludes zero at the locked endpoint. Report weak S27 anchors separately. |
| G24-2 | Local and final transfer reported. Corrected interval excludes zero beyond sham and noise. Material final effect ≥0.02 logit in magnitude with reverse and restoration checks. |
| G24-3 | B31 exceeds matched controls on the locked comparison after multiplicity correction. Confirm candidate groups and routes on fresh originals. |
| G24-4 | Lower bound for target correction gain >0 and lower bound ≥−2 points in non-target conditions. Preserve harmful and invalid cases. |

Use 10,000 paired stratified bootstrap samples over originals and Holm for the locked primary family. The spec gives proposed later gates and sample sizes. Lock each comparison, threshold and cohort before independent scoring. The four hypotheses are B31 specificity, progressive transfer, compensation across components, and source-dependent distributed effects. Evidence can support more than one.
