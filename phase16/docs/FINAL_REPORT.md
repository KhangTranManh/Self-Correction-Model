# Phase 16 final report

**Closed on 2026-11-21 at the user's request.** Phase 16 produced discovery,
verification tooling and two accepted single-task corrections. It did not
establish transfer from a correction to independent tasks or determine when
a weight update outperforms a bounded harness. No Phase 16 weight update ran.

## Research question and disposition

The recovery-first design asked whether verified substantive corrections
improve answers to new tasks after deterministic output recovery, whether
bounded correction memory suffices, and at what correction count a micro-update
reliably beats that harness without harming near-negatives or unrelated tasks.
The planned comparison used nested 8/16/32/64 correction batches and a fixed
80/20/40 held-out evaluation set.

The phase closes before that comparison: a complete certified pool and real
aggregate CPU release were not assembled. This is an incomplete transfer
study, not a negative result about the possibility of learning from corrections.
The proposed smaller transfer pilot based on position 56 was not run and is
not an outstanding Phase 16 task.

## Evidence retained

| Evidence | Supported interpretation |
|---|---|
| Qwen A0 independent-oracle review: 168 queued records, 142 oracle-ready and 26 contract rejects | A discovery and review inventory, not 142 admitted corrections. Later checks found oracle/contract problems requiring amendments. |
| Exact CPU sandbox closure across 142 records: 141 outputs completed with mismatches, one execution error | Reproduction evidence subject to subsequent oracle review; a mismatch alone does not certify a correction. |
| Position 10, `identify_weapon` | Accepted correction for the invalid-input fallback being wrapped in the success format; validated on 3,130 constructed string cases and 11 supplemental type cases. |
| Position 56, `uncollapse` | Accepted Gemma repair preserving digit words instead of returning numeric symbols; passed 11,121 constructed cases within the stated domain. |
| Position 0, `remove_parentheses` | Excluded for semantic overlap with historical task `mbpp_train_640`, despite passing 6,930 constructed cases. |

The two accepted records represent two source tasks with different model
provenance. They are not a homogeneous 64-correction residual batch. Constructed
cases strengthen bounded verification of one task; they do not increase the
independent source-task count.

Accepted records and their approval scope:

- [Position 10 final record](../candidates/position_010_v1/correction_record_final_v1.json).
- [Position 56 final record](../candidates/gemma_position_056_v1/correction_record_final_v1.json).

The committed tree at closure contains neither the previously discussed
135-admitted-correction ledger nor the 64-item selection draft. Those earlier
conversational counts are not certified results of this repository snapshot.
There is no certified 80-positive/20-near-negative/40-control evaluation manifest.

## Exploratory model observations

The [single-task Gemma comparison](../results/a0_correction_technical_v1/position_010_vps_arm_comparison_v1.json)
used one generation with a rule and one without on position 10. Both passed
3,130/3,130 primary cases and 7/11 supplemental cases. The observed difference
was zero; this already-reviewed task does not measure transfer.

The [feedback routing gate](../results/gemma_test_feedback_v1/repair_gate_v1.json)
selected the position-56 repair for further review, retained the prior
position-51 candidate because development tests still failed, and rejected
the position-42 repair for regression on a previously passed case. Position 21
required no repair in that routing episode. Position 56 later received the
single-correction approval above. These development observations do not
estimate model-wide accuracy or stable learning from feedback.

## Reproducibility at closure

The 2026-11-21 audit ran 22 focused tests for correction packaging,
finalization, feedback routing and the arm comparison: 17 passed and five
errored. Rebuilding the position-10 final record also stopped at a file-hash
check. The local checkout uses CRLF for evidence whose recorded hashes bind
LF bytes. For the checked position-10 technical report and position-56 technical
review, the Git blob hashes match the recorded hashes, while worktree bytes
do not; converting their CRLF to LF also restores the expected hashes.

This identifies a checkout byte-preservation issue, not evidence that those
two committed reports were altered. The entire dependency chain has not been
revalidated in an LF-preserving checkout. Closure does not waive those hash
checks or claim a reproducible CPU release. Frozen evidence remains intact;
no hash was recomputed to accommodate changed worktree bytes.

## Final disposition

Retain all source locks, raw model outputs, oracle amendments, exclusions,
review decisions and exploratory results as research evidence. Earlier
protocols and run-status entries are historical plans and milestones; this
report governs the final status. No new inference, data acquisition or training
is scheduled by this closure.

A future study can reuse the verification tooling and single-task findings
under a new prospective design with independent task families and matched
model provenance. Phase 16 makes no claim of cross-task transfer, a learning
threshold, or superiority of weight updates over the harness.
