# Validity cue pilot before causal testing

G21-0 is still open. The earlier run recognized the active source in 56.67% of trials and answered according to it in 50.00% with both rules present. This pilot tests whether placing the validity marker alongside its rule helps the model connect source selection to the answer. It is an exploratory study on fresh originals. The existing Phase 21 gates still govern causal activation replacement. [Source-choice results](source-bias.md#follow-up-run) · [Phase 21 gates](protocol-draft.md#proposed-gates)

## Matched prompts

| Cue | Text treatment |
| --- | --- |
| Detached registry | Two unmarked rule records followed by separate active and expired entries. |
| Attached status | `Source A (active): ...` and `Source B (expired): ...` with the same rule bodies. |
| Attached status and instruction | The same two marked records, followed by `Apply the rule marked active to the observation.` |

All core prompts retain both rules, with both candidate answer words appearing equally often. The instruction names neither candidate answer nor a source label. The grid balances the printed label, record order, active source, observation and ordering of the separate registry entries. Both validity assignments change the gold answer and preserve the sequence length. The CPU audit also verifies equal total token counts and stable candidate token IDs across cue formats within each matched setting. The two embedded-status styles share identical prompts across the unused registry-order factor. Exact duplicates are scored once.

| Rows | Count |
| --- | ---: |
| Core rows across source-selection and answer questions | 6,144 |
| Single-rule control, competing record replaced with filler | 512 |
| Oracle control, both rules retained and source and clause named | 512 |
| Total, from 32 fresh originals | 7,168 |
| Distinct prompt and candidate combinations | 5,120 |

The prior-subject audit includes the causal confirmation reserve. The pilot's originals are separate from that reserve and the prior scored cohorts. The primary comparison is attached status with instruction minus detached registry on the paired original, for both answer and source choice. Report accuracy under each validity assignment and accuracy on both assignments together. Compare with fixed label, first or last rule record, and first or last status entry. Report single-rule and oracle accuracy by strength tier and order. Resample originals within answer pairs for paired intervals.

The cue variants were defined after reviewing the earlier failure, so the pilot is exploratory even if a cue reaches the numeric threshold. G21-0 requires the original integrity and competence criteria, including 80% status accuracy and 70% both-assignment accuracy. An improved cue requires a separate frozen confirmation before any gate update. The pilot introduces no answer quote or activation intervention. [Audited manifest](../outputs/phase21/iir/status-cue-pilot/manifest.json)

## Run

The manifest and score-report fixtures were verified on CPU. Run scoring on a CUDA host with the pinned FP16 checkpoint and Transformers 4.57.1. The runner writes resumable chunks by answer pair, preserves candidate logits and checks parity against single-prompt scoring. It saves the report and checksums after scoring.

```bash
bash phase21/run_status_cue_pilot.sh outputs/phase21/iir/status-cue-pilot /path/to/pinned/snapshot
```

## Kaggle results

Kaggle assigned two Tesla T4 GPUs when the private run requested an L4. The frozen scorer loaded the full model onto one T4 with FP16 weights, math SDPA, batch size 1, PyTorch 2.11.0+cu130 and Transformers 4.57.1. All eight answer-pair shards passed their logit checks with zero differences on 96 audit prompts. The downloaded report was reproduced byte for byte from 7,168 rows after verifying the archive and each shard. [Kaggle run](https://www.kaggle.com/code/khangkxcp/phase-21-validity-cue-pilot/1) · [Report JSON](../outputs/phase21/iir/status-cue-pilot/report.json) · [Raw scores](../outputs/phase21/iir/status-cue-pilot/scores/)

| Cue | Active source accuracy | Answer accuracy | Both assignments correct, source | Both assignments correct, answer |
| --- | ---: | ---: | ---: | ---: |
| Detached registry | 57.91% (593/1,024) | 50.59% (518/1,024) | 18.16% (93/512) | 2.73% (14/512) |
| Attached status | 56.84% (582/1,024) | 50.98% (522/1,024) | 14.06% (72/512) | 3.13% (16/512) |
| Attached status and instruction | 55.86% (572/1,024) | 59.77% (612/1,024) | 12.11% (62/512) | 20.31% (104/512) |

| Cue | Source, A active | Source, B active | Answer, A active | Answer, B active |
| --- | ---: | ---: | ---: | ---: |
| Detached registry | 34.57% | 81.25% | 51.17% | 50.00% |
| Attached status | 53.91% | 59.77% | 52.34% | 49.61% |
| Attached status and instruction | 82.42% | 29.30% | 61.33% | 58.20% |

- The prespecified comparison of attached status with instruction against the detached registry yielded **+9.18 percentage points** for answers (95% CI +7.13 to +11.13) and **−2.05 points** for source choice (−4.79 to +0.59). Within the attached format, adding the instruction yielded an exploratory answer gain of **+8.79 points** (+6.45 to +11.13).
- Swapping which rule was active changed the answer in **108/512 pairs (21.09%)** with the instruction. It changed **22/512 (4.30%)** under either of the other two cues. In the instructed format, 104 of those 108 changes were correct under both assignments.
- The model selected A in **76.56%** of source queries with the instruction. The fixed-label and fixed-position baselines each scored 50% across the balanced grid.
- Single-rule accuracy was **99.80%** (511/512), with 98.86–100% across the six tier-by-order cells. When both rules were present and the oracle named the correct source and clause, accuracy was **67.38%** (345/512), with 63.64–71.25% across cells.

The instruction improved answer selection on these prompts. Explicit source naming and reliable answer changes across both assignments remained weak. With both rules and an explicit pointer to the relevant clause, accuracy stayed well below the single-rule control. These are behavioral findings from a frozen checkpoint. The 80% source-accuracy, 70% both-assignment and 90% oracle criteria remain unmet, so G21-0 stays open and Pythia activation interventions remain gated.
