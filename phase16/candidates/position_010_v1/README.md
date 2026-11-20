# Reviewed correction draft: identify_weapon

This directory contains one technically verified correction draft for frozen
A0 position 10 (`taco_train_16524`). It has not passed full historical
eligibility review or human approval and is not admitted to a study pool.

The model formats a missing-key message as though it were a successful lookup.
For an unknown string such as `Guest`, it returns `Guest-Not a character`;
the task requires exactly `Not a character`. `correction.py` returns the
failure response before constructing the success string. The six recognized
names and their exact success responses are preserved. No case folding or
whitespace trimming is introduced.

The finite mapping comes from the six pairs explicitly given in the frozen
prompt. Dictionary lookup and a separately implemented linear search agree
on the validation cases. The corrected implementation also has a direct
case argument: every recognized string takes the exact success branch;
every other string takes the exact rejection branch. The extra rejection
of non-string JSON inputs is robustness evidence beyond the primary
string-domain residual.

CPU sandbox evidence is saved in
`../../results/a0_correction_technical_v1/position_010.json`:

- Original recovered code: 6/3,130 constructed string cases pass.
- Corrected code: 3,130/3,130 string cases and 11/11 extra invalid-type cases pass.
- All six valid keys pass; the other 3,124 strings are rejected correctly.
- Both versions and the extra-type checks reproduce identically on rerun.
- Mutants that prefix the fallback, ignore case, trim whitespace, or reject
  every input are all caught.

These counts describe a deliberately constructed validation suite, heavily
weighted toward invalid names. They are not a model benchmark, population
accuracy estimate, learning result, or count of independent source tasks.
There is one source task here. No new model inference or training occurred.
The source prompt, dataset tests and dataset solutions are not republished
in this directory. Generated validation inputs remain in the verifier, with
only their hashes and aggregate observations in the saved evidence.

## Eligibility and authorized blind-history audit

The existing 393-file historical exact-overlap evidence has no exact hit for
this item. A fresh keyword screen of 286 JSON/JSONL files in Phases 1--4
finds no Chima/identify_weapon/source-specific weapon-name matches and no
parse errors. This is partial screening only. Bank-local token-five-gram
Jaccard has maximum similarity 0.00819672131147541, below the frozen 0.80
threshold. Neither fact establishes semantic independence from all history.

The user subsequently authorized an offline blind comparison with protected
historical data, with only aggregate numbers and opaque match metadata leaving
the scan. This scoped authorization was used for the audit below; it is not
approval of this candidate, permission to train, or permission for other uses
of protected data.

`../../results/a0_correction_technical_v1/position_010_blind_history_v2.json`
records 900 scanned files across Phases 1--15 plus the Phase 16 engineering
smoke fixture. Of these, 362 are in Phases 5--15. The scan covers JSON/JSONL,
Parquet, notebooks, and the text formats listed in the report. It processed
107,594 documents and 2,300,000 string fields without a parse error.

There are zero overlap flags for position 10 under normalized statement,
canonical source URL/source hash, token-five-gram Jaccard, source-specific
identity, and localized character/weapon lookup-family checks. The known
position-0 overlap remains detected as a positive control. The audit emits
no historical prompts, answers, IDs or paths, and executes no historical code.

The first audit version retained six broad co-occurrence flags in unprotected
history. Those flags covered three distinct strings, including a 1.5 MB
archive/log and long documents. Version 2 requires lookup/entity/invalid-input
cues within 600 characters of a weapon cue, preventing unrelated parts of a
large document from being treated as one task. Seven synthetic privacy,
positive-control, renamed-task, URL, parse-failure and locality tests pass.
Both audit versions are retained; v2 is the current automated conclusion.

This completes the authorized automated screen, not full semantic certification.
Binary/archive formats explicitly listed as skipped in the audit and remote
registries are outside its coverage. Manual semantic/cross-history review and
explicit human approval remain pending. `review_status.json` binds the current
technical evidence and the new audit without changing either immutable report.
There is one technically verified candidate ready for review, zero admitted
corrections, and no training authorization.

Position 0 was considered first, and its corrected code passes 6,930 tests,
but it is conservatively excluded because Phase 1/3 `mbpp_train_640` already
asks to remove the parenthesis area in a string. This semantic overlap was
missed by exact matching. Its evidence remains in
`../../results/a0_correction_technical_v1/position_000_excluded.json`.
Position 6 remains pending; no rejection or approval was invented for it.

## Packaged correction record

`correction_record_v1.json` now contains the authored correction code, error
family, explanation, applicability, boundary, evidence hashes and five new
synthetic rule illustrations. Its proposal hash is
`9486053faccfa0b3806ae8c89a8648a1fdf176fd35e468835570c50f7aa4eca8`.
The record status is `ready_for_final_review`, not admitted.

The illustrations use a separate small lookup table, with dictionary and
linear-search oracles agreeing on all five expected results. They cover an
unknown key, a recognized key, case sensitivity, significant whitespace and
a different contract that intentionally formats missing values. Three defect
mutants are discriminated: prefixing the invalid response, rejecting valid
keys, and applying the rule to the different missing-value contract. These
are development illustrations, not additional source tasks or the study's
held-out probes/near-negative/control pool. The source-task count stays one.

`final_review_template_v1.json` binds a pending final review to that exact
proposal hash. No approval is pre-filled. A genuine final human review must
provide the reviewer, decision and reason; an approval additionally requires
the manual semantic/cross-history attestation to be `passed`. Permission to
prepare a record or run an audit is not substituted for that review.

The builder validates the evidence file bytes and canonical hashes, checks
current source/code hashes against the technical evidence, and derives
admission from the attached final review. A review for a different proposal
is refused. It records an attestation, not an authenticated human identity.
Even an individually accepted correction does not certify the 204-item pool
or authorize training. This standalone record is not an executable harness
memory or a release artifact for the existing pool validator.

After completing a separate copy of the review template, record its decision
without overwriting this pending record:

```powershell
python -B phase16/scripts/build_a0_single_correction_record.py `
  --review PATH_TO_COMPLETED_FINAL_REVIEW.json `
  --output phase16/candidates/position_010_v1/correction_record_final_v1.json
```

The eight focused builder tests cover default non-admission, illustrations,
missing attestation, incomplete semantic review, stale approval, rejected
decisions, evidence tampering, and separation of acceptance from training.

## Reproduce the stored evidence

Use the existing `phase16-a0-cpu-sandbox:local` image (image ID at this run:
`sha256:ecc56b2fc3d60f568616d658c95125ec793a9ee6a9a2d5e20a87085e35cbed58`).
From `D:\AGI`, run:

```powershell
docker run --rm --network none --read-only --cpus 2 --memory 1g --pids-limit 64 `
  --cap-add SYS_ADMIN --cap-add NET_ADMIN --security-opt seccomp=unconfined `
  --tmpfs /tmp:rw,exec,nosuid,size=256m -e P16_A0_SANDBOX_BACKEND=docker `
  --mount 'type=bind,source=D:\AGI,target=/repo,readonly' `
  phase16-a0-cpu-sandbox:local python -B phase16/scripts/verify_a0_position010_correction.py `
  --check /repo/phase16/results/a0_correction_technical_v1/position_010.json
```

The outer container has no network and a read-only repository. Bubblewrap
creates a separate filesystem/PID/network boundary for each run and drops
candidate execution to UID/GID 65534. Its preflight fails closed when these
conditions cannot be established. `NET_ADMIN` is needed for bubblewrap to
configure loopback inside its isolated namespace on the current Docker setup.
The verifier checks frozen hashes before executing recovered code and refuses
to overwrite an output artifact. `--check` recomputes the full report and
requires equality with the stored evidence.

To rerun the scoped blind history screen to a new report (the authorization
flag is intentionally explicit):

```powershell
python -B phase16/scripts/audit_a0_blind_history.py --authorized-blind-history-audit `
  --output phase16/results/a0_correction_technical_v1/position_010_blind_history_recheck.json
```

The script refuses to overwrite an existing report and suppresses exception
payloads that could disclose historical text. No language model receives the
historical corpus. Its absent-match result must not be promoted to arbitrary
semantic proof or automatically used to approve training data.
