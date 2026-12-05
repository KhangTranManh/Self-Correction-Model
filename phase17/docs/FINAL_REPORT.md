# Phase 17 final report

Phase 17 closed on 2026-12-01 at the user's request. It prepared a comparison
of verifier feedback, wrong-only feedback, and blind retry, but did not produce
a scientific comparison result. Phase 18 studies adaptation to an explicit
change in requirements instead.

## Completed preparation

The merged main tree at `764a664` contains the protocol, a registry of 923
candidates outside the Phase 16 discovery lock, a prepared 30-task pilot,
240 development cases and 480 held-out cases, CPU engineering artifacts,
run provenance and execution identity checks, an offline snapshot scorer,
and a verified remote-to-local bootstrap backup round trip.

These artifacts establish preparation, not task eligibility or a working
scientific GPU deployment. The committed readiness report remains false.
Phase 17 has no recorded scientific model calls or weight updates in this tree.

## Unresolved limits

Historical source and semantic clearance remained incomplete. Task and runtime
admission, sandbox certification, and a final scientific execution lock were
not completed. The owner rejected dependence on a claim that benchmark data
was entirely clean. The local lineage-uncertainty proposal was not implemented
or used to override readiness gates.

Additional work exists on remote branches `feat/p17-gpu-bootstrap` and
`feat/p17-problem-set-v2`; they were fetched but not merged into main at closure.
The latter records 0/30 approved tasks and zero model calls. The former is
GPU preparation, not evidence that a scientific run happened.

## Disposition

Preserve the locks, cases, logs, and historical protocols. Do not reopen held-out
outcomes for prompt tuning or silently mark Phase 17 ready. Reusable runner,
sandbox, backup and scoring components may be used under a separately recorded
Phase 18 protocol. No assertion about feedback superiority, generalization or
training effectiveness follows from this phase.

Closure is a repository research-status change, not a claim that any remote
machine was stopped, released, or inspected on this date.
