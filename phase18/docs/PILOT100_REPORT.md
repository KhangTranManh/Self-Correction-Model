# Phase 18 pilot100 engineering results

The GPT-6 Luna Codex CLI worker completed 100 contract-change pairs in a
retained context. Each pair has saved A and B Python code. All 100 A programs
and all 100 B programs passed their respective frozen tests. No model weights
were updated.

## Observed outcomes

| Family | Pairs | B cases passed | Changed behavior | Preserved behavior |
|---|---:|---:|---:|---:|
| Lookup | 25 | 425/425 | 100/100 | 325/325 |
| Ordering | 25 | 200/200 | 100/100 | 100/100 |
| Parser | 25 | 350/350 | 75/75 | 275/275 |
| Fee rounding | 25 | 250/250 | 97/97 | 153/153 |
| Total | 100 | 1225/1225 | 372/372 | 853/853 |

The saved A programs fail all 372 changed-policy cases when scored against B
requirements. The B programs pass those cases and lose none of the previously
passed preservation cases. Inputs remained unchanged on all examined cases.
Candidate execution used a pinned CPU Docker image, a non-root user, no network,
read-only mounts, bounded resources and an isolation preflight. Each scoring
observation was repeated for equality.

## What these results establish

The generation, A preservation, explicit B amendment, sandbox evaluation and
hash-verification workflow functions on these four simple policy changes.
The worker received requirements, not verifier scores or failed test cases.
Output lives under `outputs/phase18/pilot100_v1/`; raw A files were never replaced
by the B programs.

## What these results do not establish

The 100 pairs are 25 parameter configurations in each of four related families,
not 100 independent reasoning problems. The same worker had earlier engineering
exposure to lookup and ordering amendments and retained context across batches.
Later A tasks therefore cannot be called naive to the families of B changes.
The simple, explicit changes and complete success leave a ceiling effect; this
pilot does not locate the model's adaptation limit.

The worker shared the repository filesystem and was instructed not to inspect
oracles or tests; secrecy was not enforced by an access-control boundary. CLI
defaults and agent orchestration are not a pinned direct model API experiment.
Requested model identity and worker completion were observed, but immutable
model revision, exact per-task provider call counts and token usage were not
independently captured. Saved code files are not a proxy for model calls.

There is no blind rewrite control, untouched-family transfer test, weight update
or evidence that training on this dataset would improve a learner. Constructed
test cases remain clustered within their source tasks. No significance claim
or population accuracy estimate is warranted.

## Reproduction and next design

`pilot_progress.py` checks assessment hashes, candidate file hashes and paired
outcomes. `recheck_pilot100.py` reruns the 200 saved programs in the pinned CPU
sandbox without changing the original reports. `package_pilot100.py` exports
the repository-shaped verification sources, saved code, prompts and cases,
then restores the ZIP and reproduces offline totals. The CPU image is identified
in the archive but its image layers are not embedded.

A later, separately frozen study should use genuinely different change families,
fresh isolated sessions, matched fresh-B rewrites, and harder contracts with
multi-part invariants. Do not tune on this pilot and then count its families as
unseen evaluation. Phase 18 remains open; this engineering cohort is complete.
