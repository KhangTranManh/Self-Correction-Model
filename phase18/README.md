# Phase 18 adaptation to changed contracts

## Status: closed on 2026-12-06

The owner closed Phase 18 on 2026-12-06 to start a different approach. No training was
done. Details and provenance are in [RUN_STATUS.md](RUN_STATUS.md); HTML reports and the
interactive explainers are in [docs/reports/](docs/reports/).

Final conclusions:

- With neutral sampling, Qwen2.5-Coder-7B revises a correct A to B well on this fee family:
  275/300 given_A samples pass every case. Scope L2 (17/25) and baseline complexity L2
  (11/25) remain the hardest levels.
- The earlier "scope is very hard" result was mostly a serving artifact: vLLM applied the
  model's `repetition_penalty 1.1` and `top_k 20` without being asked. Any future vLLM run
  must set every sampling parameter explicitly or start with `--generation-config vllm`.
- Mechanism of the remaining sign error: layers 16 and 20 (mainly layer 20 head 19) copy the
  just-written positive formula; layers 21-26 propose `-(`; layers 27-28 mostly correct it.
- Writing A itself is the bottleneck: only 12/200 self-written A are fully correct.

Not done (defined in docs/RERUN_NEUTRAL_PLAN.md): head ablation during generation, and a
larger self_A arm. All findings come from one synthetic task family and one 7B model.

The neutral rerun was an owner-requested exploratory run with the original unguarded runners;
neutrality came from the server flag, not from per-request sampling fields. It is not the B6
run of [docs/PROTOCOL.md](docs/PROTOCOL.md), whose gates (B1 onward) were never passed; the
protocol closes unexecuted.

History:

1. Pilots: GPT CLI 100-pair pilot and a self-hosted Qwen2.5-Coder-7B pilot (TP2, two A16).
2. Difficulty axes v1 and v2 (800 calls). v2 primary arm `given_A`: 253/300 B samples
   pass every case; the clear drops were scope L2 (4/25) and baseline complexity L2 (15/25).
   The `self_A` arm produced no fully correct A.
3. Scope follow-up. The scope failure is one token: `fee = -(x + D - 1) // D`
   (`floor(-x/D)`) instead of negating after rounding.
4. Methodology defect: vLLM 0.8.5 silently applied the model's `repetition_penalty 1.1`
   and `top_k 20` to every Qwen request so far. With penalty 1.0, scope L2 rises from 7/25
   to 21/25 at T=0.7 and greedy passes 15/15; with the hidden penalty greedy fails all L1/L2.
5. Layer analysis of the sign decision: logit lens shows a `' -('` proposal at layers 21-26,
   corrected at 27-28; attention knockout locates the copy of the just-written positive
   formula at layers 16 and 20, with the largest individual effect at layer 20 head 19.

6. Neutral rerun (2026-12-06): the same requests on a `--generation-config vllm` server.
   Axes v2 given_A 253 -> 275/300 (scope L2 4 -> 17/25); self_A A all-pass 0 -> 12/200 and
   A format failures 62 -> 8; axes v1 B cases 1,620 -> 2,048/2,515; TP2 B all-pass 83 -> 75.
   See RUN_STATUS.md; cite these neutral numbers instead of the earlier ones.

Infrastructure: the Tokyo GPU VPS was temporary and was reinstalled several times; host
keys and credentials are never written to the repository. Raw results live under
`outputs/phase18/` (git-ignored).

Phase 18 starts on 2026-12-01. It asks whether a model can revise code after
one explicit requirement changes from contract A to contract B while retaining
the behaviors that were not changed. It does not require a claim that the
programming pattern never appeared in pretraining.

The first run is a two-task engineering observation using one GPT-6 Luna
worker through Codex CLI, as selected by the user. No training or local model
loading is involved. This is not the proposed 40-pair study or a representative
accuracy estimate. The user selected GPT-6 Luna after the CLI reported that
GPT-5.4 Mini was unavailable, before any task generation. The later pilot target
is 100 contract pairs across distinct change families, not 100 independent
samples obtained by renaming constants. Expansion follows the engineering check.

The subsequent [self-hosted Qwen test](docs/GPU_TP2_REPORT.md) is also complete:
100 pairs on both A16 GPUs, with 72/100 correct A tasks and 83/100 correct B
tasks. Its raw responses and assessments are saved separately under
`outputs/phase18/gpu_serving_tp2_v1`. The private GPU service was running at
completion; the owner later reported it stopped.

## Prepared difficulty axes

`outputs/phase18/difficulty_axes_v1/` contains a separate synthetic dataset,
prepared without model calls. It has 60 B branches, 40 distinct A baselines
and 2,515 case evaluations across the B branches. Each axis has three levels
and five parameter configurations. Compare levels within an axis only.

| Axis | Three prepared levels |
| --- | --- |
| Distance | Rounding change; rounding plus output format; those two plus a fee cap |
| Scope | One public function; three functions in one file; three functions in three files |
| Edge reminders | Explicit formula and reminders; formula only; conceptual amendment retaining A requirements |
| Baseline complexity | Integer amounts; validated active records; nested groups with quantities and discounts |

The edge axis tests omitted reminders of existing requirements, rather than
scoring arbitrary unspecified intent. Complexity levels are constructed fee
examples; no MBPP, HumanEval, APPS or LiveCodeBench samples were imported.

Worker prompts are separate from coordinator cases and oracle expectations.
Every changed rule has a distinguishing ablation witness, and oracle results
are cross-checked against an independent implementation. B branches fork the
same A output where baseline identifiers match; they must not run sequentially
through previous B outputs. Incorrect A outputs remain in the cohort, with
the A-correct subset reported separately.

The ZIP and adjacent receipt verify restored hashes and offline data checks.
This is data preparation only. A future model run needs an isolated evaluator
that supports multiple modules and all declared entrypoints; the existing
single-function scorer cannot score the three-file arm. No serving restart
or generation is authorized by the preparation step.

## Difficulty axes run completed

The owner subsequently authorized a fresh GPU run and result exports. The
module-aware sandbox is now implemented in `scripts/axes_sandbox.py`, with
cross-file import, mutation, missing-function and isolation checks.

`outputs/phase18/axes_run_v1/` contains the completed run: 40 A generations
and 60 independent B branches, totaling 100 model calls in 689.99 seconds.
The 40 baseline groups include 25 distinct A contract texts. Both A and B
have zero solutions passing every case; B passes 1,620/2,515 case evaluations.
Consequently, accuracy conditional on a fully correct A is undefined. This
run cannot establish an adaptation difficulty threshold from that subset.

Partial behavior still matters: the three-function single-file arm passes
all 105 changed-policy cases, while strict input validation keeps every task
from passing completely. Other errors include `.astype()` on Python numbers,
rounding to nearest instead of upward, missing imports, and parsing already
decoded input with `json.loads`. Preserve these failed baselines when reviewing
the results. The earlier pilot used different contracts, cases and response
framing, so a direct score drop is not solely attributable to difficulty.

Use `export/overview.csv` for the twelve axis/level rows,
`export/paired_levels.csv` for configuration comparisons, and
`export/failures.csv` for individual failures. `export/RESULTS.txt` explains
the summary and limitations. The complete ZIP and four ZIPs in
`outputs/phase18/axes_run_v1_by_axis/` contain raw completions, extracted
sources, assessments and oracle cases. The full archive was restored and its
offline summary reproduced; receipts record hashes for all five ZIPs.

## First observation

The coordinator fixes executable oracles and cases. The worker only generates
the requested code: A first, then B after A has been saved. It must not inspect
the oracles, tests, past phase results, or invoke another agent. The worker
may use the file-editing tool solely to save the requested code files.

The two tasks are a finite lookup and record ordering. Each changes exactly
one policy. CPU sandbox evaluation separates A correctness, B changed behavior,
and behavior that must remain unchanged. Code is never executed directly on
the host. A failure on A is reported rather than hidden or replaced.

The worker shares the repository filesystem and the coordinator handles both
design and scoring. Therefore restricted test access is an instruction, not
a security boundary. Results are exploratory engineering evidence only.
No claim of causal advantage or independent-task transfer is permitted.

## Records

The [100-pair engineering cohort](docs/PILOT100_REPORT.md) is now complete:
200 saved programs and 1,225 passing B test cases in four parameterized change
families. See [run status](RUN_STATUS.md) for evidence locations and limitations.

- `configs/engineering_v1.json`: prospective contracts, budgets and limitations.
- `scripts/contracts.py`: executable A/B oracle pairs and fixed cases.
- `worker_specs/stage_a.txt`: bounded CLI worker assignment for A only.
- `../../outputs/phase18/worker_probe_v1/`: generated code and portable CPU assessment bundle; no acceptance by default.

After the first worker returns, record its actual launch/model provenance,
validate candidate code in the sandbox, then send the B amendment to the same
worker. Model selection refusal is a blocker, not permission to substitute.

## Guarded Qwen plans and raw records

Use a fresh output directory for a prospective run. For axes v2, prepare it
with `python phase18/scripts/prepare_axes_v2.py --output outputs/phase18/axes_v2_guarded`.
Repeat with `--verify` to check the frozen plan. The transport accepts
`--prepared` for that plan directory and `--output` for the new run directory.
The scorer accepts the same plan directory via `--prepared` and the run directory
via `--run`. B1 approval and a separate owner go are required before GPU work.

The [sampling profiles](configs/qwen_sampling.json) supply the shared request
settings. Each plan item supplies its explicit seed. Each of the TP2, axes v1,
axes v2, scope logprob and scope penalty clients validates its sampling settings
before making requests. The runners inspect the live serving container and
check that its launch arguments bind the requested address and use
`--generation-config vllm`. The one-token scope probes read saved prompts and
seeds, take a profile via `--sampling-config` and inspect PID 1 in the serving
container's PID namespace.

- `sampling_params_sent` contains the six sampling values from the outgoing
  payload plus the three explicit neutral controls `min_p`, `presence_penalty`
  and `frequency_penalty`.
- `sampling_params_reported` is present when the response includes an explicit
  sampling field. It preserves the original response field names and values,
  including partial reports. The primary runners also retain the response and
  attempt records in their existing layouts. The penalty probe records each
  request under its corresponding penalty label.
- `serving_launch.json` preserves launch flags, redacts other option values,
  and records hashes of the original argv, endpoint and runtime identity.
  `run_manifest.json` binds the evidence file by SHA-256. Guarded scoring
  requires both files and the matching version of the sampling guard.
- Historical scoring requires explicit `--legacy-superseded`. Its console
  output and newly generated reports carry the `legacy-superseded` label.
  The recorded experiment history is in [run status](RUN_STATUS.md).
