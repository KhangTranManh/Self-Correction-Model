# A0 CPU follow-up after sandbox closure

Status: **in progress; no correction admitted**.

The 142 records in the original oracle-ready queue were executed in the CPU
sandbox. Subsequent contract review found two incorrect frozen definitions,
so the 141 initially reported sandbox mismatches are observations, not 141
certified residuals. The original review, sandbox artifacts and summary are
immutable historical evidence. Use `../results/a0_cpu_followup_worklist_v1.json`
for current gate states.

## Contract audit and amendments

The input-shape triage compared only broad types and argument counts, without
reading published expected values to construct an oracle. It flagged two of
142 positions:

- Position 343 (`bucketize`): one independent test uses eight positional
  arguments, a count not present in the discovery samples. The prompt itself
  explicitly demonstrates that variadic call and gives an eight-argument
  example. This is not an input-shape defect; the full contract audit remains
  pending.
- Position 392 (`pay_cheese`): the frozen oracle and tests expect one scalar
  and return a number, while the prompt specifies an array of five daily
  values and a currency-formatted string. The sandbox runtime error therefore
  does not establish a model error on valid input. The currency symbol is `£`
  (U+00A3), verified in the frozen bank and pinned TACO shard; the prior report
  of a replacement character was a terminal rendering error. The exact number
  of fractional digits in the returned string is not stated. This record is
  held pending resolution of serialization. The source check and pinned-shard
  hash are recorded in `../results/a0_position392_source_audit_v1.json`.

Shape agreement does not prove that inputs obey the contract or that expected
values are correct. A separate prompt review found that the frozen position
398 (`big_primefac_div`) oracle reversed the specified result order and used
the wrong result for fractional values. The versioned amendment
`../results/a0_cpu_sandbox_v2/position_398_amendment_v2.json` binds the same
frozen item to corrected, mutually checked contract implementations. Its
networkless sandbox rerun completed with two of six independent cases matching;
the original sandbox observation is superseded for that position. Independent
review of the amendment remains pending.

The worklist records 140 full contract audits pending, one amended oracle
awaiting independent review, and one held contract. All 142 still have
semantic-history, cross-history/near-duplicate, corrected-implementation and
human-approval gates pending. An exact or near-duplicate check does not by
itself produce an approved correction.

## Existing history evidence

`../results/a0_existing_history_evidence_v1.json` binds each candidate to the
previous exact-overlap scan and its hashed metadata. The prior scan covered
393 local JSON/JSONL files with no parse errors, and found no exact hit among
the 142 worklist records. This step did not reopen historical task text. The
old scan excludes other formats and remote registries and cannot establish
semantic non-overlap; all semantic and manual cross-history gates remain open.

No pool has been certified. GPU training and protected data opening remain
unauthorized. A human must perform the explicit approval gate; the existence
of a user request to continue work is not an approval of individual corrections
that have not yet been produced and reviewed.

## Technical correction follow-up (2026-11-16)

The frozen worklist above remains historical. New per-record evidence is in
`../results/a0_correction_technical_v1/`; it does not rewrite earlier reviews.

- Position 0 now has a corrected implementation passing 6,930 constructed
  cases, but is conservatively excluded for semantic overlap with Phase 1/3
  `mbpp_train_640`. Exact matching alone missed that task-family overlap.
- Position 10 has a complete correction draft: the recovered model output
  passes only the six valid names in 3,130 constructed string cases; the
  correction passes all 3,130 plus 11 extra invalid-JSON-type cases, with
  deterministic reruns. A fresh 286-file Phase 1--4 keyword screen has no
  source-specific hits. Full semantic/cross-history and protected/reserved
  overlap clearance and human approval remain pending. See
  `../candidates/position_010_v1/README.md` for code, evidence and reproduction.

There is one technically verified draft still under consideration, one
conservative semantic-history exclusion, and zero admitted corrections.

### Authorized blind historical comparison

The user then explicitly authorized offline comparison with protected history,
with only aggregate results and opaque match metadata emitted. The scoped
exception does not authorize training or general opening of protected data.

`../results/a0_correction_technical_v1/position_010_blind_history_v2.json`
records 900 files scanned across Phases 1--15 and the engineering smoke fixture,
including 362 Phase 5--15 files; 107,594 documents; 2,300,000 string fields;
and zero parse errors. The known position-0 overlap is detected. Position 10
has no flags under exact/source-identity, lexical and localized task-family
checks. The first version's six broad flags are retained as historical evidence;
v2 requires nearby lookup/entity/invalid-fallback cues instead of treating
distant words in a log/archive as one task. Seven synthetic privacy and
detector-control tests pass.

This closes the authorized automated screen only. Its skipped formats and
remote-registry limits are explicit; full manual semantic/cross-history review
and human approval remain pending. The current per-item packet is
`../candidates/position_010_v1/review_status.json`. There is one technically
verified candidate and zero admitted corrections.

### Single-correction record packaging

`../candidates/position_010_v1/correction_record_v1.json` packages the current
correction, generalized rule, applicability/boundary, five independently
checked synthetic illustrations and immutable evidence references. These
illustrations do not increase the independent source-task count. The builder
checks exact file and canonical evidence hashes and current code/source hashes.
Eight focused tests pass, including stale-review and evidence-tampering checks.

The corresponding final-review template is pending and bound to the exact
proposal hash. The record is `ready_for_final_review`; no human approval or
semantic attestation has been fabricated. No frozen inventory, historical
review or CPU evidence report was rewritten. Admission remains zero and
training remains unauthorized.
