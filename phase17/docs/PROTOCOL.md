# Phase 17 prospective development protocol v1

Defined 2026-11-21 before Phase 17 scientific generation. This is a development
pilot design; the main-study sample size and significance threshold remain
undefined until pilot costs and discordant outcomes can inform power planning.

## Question and scope

Does a deterministic verifier counterexample improve complete Python-task
correctness relative to another independent attempt with the same generation
budget? Separate the information in a counterexample from merely being told
that an answer is wrong. Model APIs may summarize completed logs, but do not
choose feedback, judge correctness or intervene in the primary arms.

Use one fixed learner, model revision/weight identity, tokenizer, serving
version, output extraction and callable interface. The original 2026-11-21
protocol left model selection pending; the amendment below records the later
selection. Freeze actual serving/decoding settings after excluded engineering
fixtures establish feasibility. No weight training.

### Amendment 2026-11-29: owner-approved learner

The owner selected `Qwen/Qwen2.5-7B-Instruct` at the exact Phase16 revision
`a09a35458c702b33eeacc393d103063234e8bc28` for comparability (Tech Lead
question `msg_cf03a645000e`). This supersedes the original pending-model
statement and the provisional default wording in A6. Both the execution lock
and observed loaded model must match this approved pair.

At selection, no Phase17 scientific held-out outcomes had been opened:
RUN_STATUS.md records no inference/model output and only bootstrap integrity,
backup and source-preparation work. Earlier CPU oracle, task-split and snapshot
integrity checks inspect fixture/task artifacts; they are not scientific
held-out outcomes from learner generations. Historical bootstrap snapshots
retain the original definition and are not rewritten by this amendment.
Selection does not establish GPU capacity or model feasibility, authorize
inference, or waive researcher approval, sandbox/serving proof or readiness.

## Tasks and enrollment

Target 30 new, source/family-disjoint Python callable tasks for a descriptive
pilot. Register source revisions, candidate order, semantic-family decisions
and exclusions before generating baseline answers. Do not reuse Phase 16
correction tasks as scientific evaluation tasks. Engineering fixtures are
explicitly excluded. A failure to supply 30 eligible tasks is a capacity
finding; no post-outcome resizing or task replacement.

Each task has a clear contract, independent oracle plus cross-check, and two
fixed disjoint case sets: development cases may generate feedback; held-out
cases are unavailable to generation, routing and prompt tuning. Hash all
prompts, oracles and cases before baseline generation. Check historical and
near-duplicate overlap using authorized inventories; unresolved lineage stays
on hold. Source solutions/published tests alone do not certify the oracle.

Run one shared baseline per task. Enroll a task in the repair comparison only
when its baseline yields an executable, substantive failure on development
cases. Syntax errors, truncation, timeout and infrastructure errors remain
separate classifications. Development-all-pass tasks retain their baseline
and are reported separately; held-out failure cannot trigger repair. Report
all 30 screened tasks, enrollment counts and every exclusion.

## Matched arms

For each enrolled task, branch from the identical saved baseline:

| Arm | Visible input for the one additional generation |
|---|---|
| `blind_retry` | Original task only; fresh conversation, no previous answer or verdict |
| `wrong_only` | Task, saved baseline and fixed notice that a development case failed |
| `counterexample` | Same as wrong-only plus the first failing case in the frozen development order, its expected value and actual value |

All arms share the same model, seed, task text and output-token limit. Use
2,048 output tokens per call as a proposed initial setting, subject to an
engineering-only amendment before task freeze. Each task costs at most four
calls: one baseline plus three branch calls; 30 tasks cap at 120 calls and
245,760 generated tokens. No extra model repair attempt on invalid output.
Transport retries are logged separately and must not select the best answer.

Equal calls/output caps do not imply equal total compute: feedback arms have
longer inputs. Record input/output tokens, wall time and available billing.
Report both correctness and cost rather than asserting exact FLOP matching.
Arm order rotates deterministically by task index to reduce service-time bias.

## Outcomes and interpretation

Primary descriptive contrast: paired full held-out task correctness for
counterexample minus blind retry among development-enrolled tasks. Secondary
contrast: counterexample minus wrong-only. Also report baseline correctness,
per-case results, development fixes, loss of baseline-passed cases, syntax,
runtime and timeout rates, and prompt/output cost. Partial-case improvement
does not substitute for whole-task correctness.

Evaluate held-out cases only after all three outputs for the task are durably
saved. Keep per-task pairing; tests within a task are not independent samples.
Report paired wins/losses and uncertainty at the task unit. A 30-task pilot is
not a confirmatory superiority test or a representative accuracy estimate.
Once held-out results are examined, those tasks become development evidence
for any later changed prompts or design.

## Execution and storage gates

Before scientific generation: freeze the 30-task manifest, case split,
oracle/cross-check evidence, model identity, seeds, prompts, decoding settings,
networkless sandbox limits and verified backup smoke. Sandbox preflight must
demonstrate network/filesystem isolation and candidate privilege drop; host
inventory does not establish these properties.

Write raw request/response, recovered code, verdicts, usage and audit events
after every call. Use run IDs and task/arm IDs for resume; validate saved
hashes before skipping work. Never silently regenerate a completed arm.
Checkpoint on every task, snapshot at most every five completed tasks and
sync/verify locally before starting the next batch. Final local verification
is mandatory before stopping a paid machine. Stop inference if persistence,
backup, identity or sandbox checks fail. Exact retry/time/resource budgets
must be bound in the execution lock; no such lock exists yet.
