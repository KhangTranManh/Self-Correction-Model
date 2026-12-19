# Phase 18 run status

## Engineering observation

On 2026-12-01 the owner closed Phase 17 and selected an alternate managed
Codex account and GPT-6 Luna through Codex CLI for code generation. The earlier
GPT-5.4 Mini launch was refused before task generation. No model was loaded on
the local machine or VPS.

The two-pair probe is saved in `outputs/phase18/worker_probe_v1/` with a verified
ZIP and file manifest. Lookup A passed 12/14 cases and B passed 14/14. Ordering
A and B each passed 6/6. The five changed-policy cases failed with A code and
passed with B code. No previously passed preservation case was lost. Lookup B
also fixed two A errors, so that improvement is not solely adaptation to the
new requirement. CLI defaults, shared context and shared filesystem limit the
interpretation to exploratory agent behavior.

## Pilot preparation

The owner authorized continuation toward 100 pairs. The frozen definition is
`outputs/phase18/pilot100_v1/coordinator/contracts_v1.json`, SHA-256
`cbed34b977a88c183482e6abd5a9217785bcb514d4293d0584ccb45caa09cb17`.
It contains 25 configurations in each of four change families: lookup,
ordering, parser and fee rounding, with 1,225 cases cross-checked by oracle
pairs. These are four clustered task families, not 100 independent families.

Generate in ten-task batches. Preserve A before releasing B, send no verifier
feedback, retain failed baselines, and do not select or regenerate outputs
after scores are seen. Worker-visible A prompts omit B and all test cases.
The retained CLI worker already has exposure to related engineering tasks;
this is not a first-exposure experiment. Model call/token counts must come
from actual usage records, not from the number of saved solution files.

Generation assignments are bounded to A and B, with no repair assignment.
The target count is not a statement that 100 pairs have already been generated,
verified or admitted. No training is authorized by this run.

## Pilot100 cohort completed

All ten A/B batches are now saved and scored: 100 pairs, 200 code files, 100/100
tasks passing each contract, 1,225/1,225 B cases passing. B passed 372 changed
cases and 853 preservation cases, losing no prior pass. The earlier target-only
entry above describes preparation; the cohort is now complete.

Results and limitations are in [PILOT100_REPORT.md](docs/PILOT100_REPORT.md).
The primary local evidence is `outputs/phase18/pilot100_v1/progress_100.json`.
There are four clustered change families, no naive independent sessions or
causal control, and no training or scientific-study certification. Phase 18
remains open. A portability receipt, when present beside the exported ZIP,
records the actual successful archive checks; this status does not substitute
for that receipt.

## Self hosted Qwen test completed

The owner authorized the Tokyo GPU VPS and use of both cards. A private
Qwen2.5-Coder-7B-Instruct FP16 service now runs with tensor parallel size 2
on two A16 GPUs, at `127.0.0.1:18018`. Final inspection showed 12,198 MiB
allocated on each card. The service remains running.

All 100 pairs completed in 200 calls. A passed all cases in 72 tasks, B in
83 tasks; B passed 1,190/1,225 cases, including 360/372 changed cases and
830/853 preservation cases. No previously passing preservation case was
lost. All 72 correct A tasks passed B completely. Parser A already matched
B on its changed cases, so its apparent improvement is not evidence of
adaptation. No training occurred.

See [GPU_TP2_REPORT.md](docs/GPU_TP2_REPORT.md) and
`outputs/phase18/gpu_serving_tp2_v1/summary_v1.json` for actual self-hosted
results. The GPT CLI pilot above remains a separate generation environment.

## Difficulty axes prepared on CPU

On 2026-12-02 the owner requested preparation only, after reporting that the
GPU had stopped. The serving state above records the earlier run's completion;
it is not a fresh health check. No GPU connection or model call was made for
the new data preparation.

The frozen dataset is `outputs/phase18/difficulty_axes_v1/coordinator/contracts_v1.json`.
It contains 60 B branches on four separate axes, 40 distinct A baselines and
2,515 case evaluations. Its canonical manifest digest is
`e3a68c1cd2a2a724d6ad86d933b8810f8f6bf5b0fdf573724de157fdd3c541c0`.
If subsequently run once with shared A baselines, the prospective generation
budget is 40 A calls plus 60 independent B calls; no repairs are planned.

All 21 local unit checks passed, including eight new preparation checks.
The exported ZIP was restored, all 104 file hashes matched, and its data
validator and eight new tests passed offline. Archive SHA-256 is
`ce7654cfa0e9e0cf30f1170f9a1542e6b14282a7da08d5d52daf3b8fba8a5a04`.
No candidate results exist for this cohort. A module-aware sandbox evaluator
is required before a future multi-file generation experiment.

## Difficulty axes GPU run and exports completed

After preparation, the owner explicitly authorized execution and supplied
temporary VPS access. A fresh pinned Qwen2.5-Coder-7B-Instruct FP16 service
was deployed on both A16 GPUs. All eleven model artifact hashes match the
previous serving run. No SSH profile or credentials were saved; the temporary
SSH identity inspection was removed and transport sessions were closed.

The runner completed exactly 40 A generations and 60 B branches in 689.99
seconds. All 100 completions ended with `stop`. Usage was 34,591 prompt tokens
and 14,234 completion tokens, totaling 48,825. No feedback, repairs or
training occurred. Candidate code was evaluated twice per branch and stage
in the module-aware isolated CPU container. The 25 earlier checks and three
new aggregation checks passed.

No A generation passes every case, and no B branch passes every case.
B passes 1,620/2,515 cases, including 347/630 changed cases. There are 44
previously correct exact-preservation case rows lost across B branches;
shared A case rows are repeated where the design shares a baseline.
Since no fully correct A is available, conditional adaptation accuracy is
undefined. API framing, stricter cases and baseline defects prevent a direct
causal comparison with the earlier 100-pair pilot.

Results are under `outputs/phase18/axes_run_v1/export/`. Four axis archives
are under `outputs/phase18/axes_run_v1_by_axis/`; the full archive is
`outputs/phase18/axes_run_v1.zip`. Its SHA-256 is
`cf526fbc07b159be0c2fadf3b7364ee5fefc8f35ff951bb6e229304fc6106740`.
All 418 full-export file hashes were checked after restoration and the
offline aggregate was reproduced. Per-axis member hashes were also checked.
The GPU serving container remains running after the bounded experiment.

## Axes v2 prepared and GPU defined (not run)

On 2026-12-02 the owner reviewed v1 and requested v2 preparation plus a GPU
definition. Nothing was deployed and no model was called.

v1 findings that drove the redesign: no A generation was fully correct, so
adaptation was confounded with baseline errors; A failures were dominated by
`json.loads` on already-parsed input plus missing imports; greedy decoding made
the five configurations near-duplicates; and scope levels 1-2 already passed
all 105 changed cases at A, so they did not discriminate.

`outputs/phase18/axes_v2/` freezes 60 tasks, 2,515 case evaluations per sample
pass and an 800-call plan (manifest `4a8b6902...116b`, plan `883c813b...f27a`):

- Primary arm `given_A` (300 calls): B revises a canonical correct A. The
  canonical sources pass 2,515/2,515 A cases in the pinned sandbox and match B
  on none of the changed cases. Each public function has its own fee loop, so
  scope levels require 1, 3 and 3-in-3-files edits.
- Secondary arm `self_A` (200 A + 300 B calls): v1 design with a clarified
  input contract, enabling the A-correct-to-B-correct metric.
- Five samples per item at temperature 0.7, top-p 0.95; no repair, retry or
  feedback. Primary metric: B all-pass share per axis level with a 95% bootstrap
  interval over configurations.

The GPU definition is `configs/axes_v2_gpu.json`: the same pinned vLLM image and
Qwen2.5-Coder-7B-Instruct revision, with weight hashes equal to the v1 manifest,
on two idle A16 GPUs (tensor parallel 2, FP16, `max_num_seqs` 4, client
concurrency 4), capped at 800 calls and 7,200 seconds. Scripts:
`deployment/bootstrap_axes_v2.py`, `deployment/run_axes_v2.py`,
`scripts/axes_v2_vps.py` and `scripts/score_axes_v2.py`. All 37 phase 18 tests
pass, including nine v2 checks. Execution needs a separate owner request with
VPS access supplied at run time.

## Axes v2 GPU run and scoring completed

On 2026-12-04 the owner authorized execution on the temporary Tokyo VPS
(two A16, 15,356 MiB each). The pinned Qwen2.5-Coder-7B-Instruct FP16 TP2
service was deployed fresh; all eleven weight hashes matched the config. The
runner completed 800/800 calls in 2,121 s, all `stop`, with no retry, repair,
feedback or training. Raw results are in `outputs/phase18/axes_v2_run/raw/`.

Scoring used the pinned CPU sandbox image `sha256:ecc56b2f...ed58`. Local Docker
Desktop failed repeatedly under memory pressure, so the image (tar SHA-256
`6da6c251...7ea5b`) and the scoring bundle were moved to the VPS and all 800 items
were scored there. 728 items scored locally before the failures are identical to
the VPS assessments. Seven local `timeout` rows written just before a daemon
crash are kept in `quarantine_infra_timeout/` and are not used; on the VPS they
complete normally. See `scoring_provenance.json` and `summary_v2.json`.

Primary arm `given_A` (B all-pass out of 25 per level, L0/L1/L2):
distance 25/23/23, scope 25/17/4, edge reminders 24/25/22, baseline complexity
25/25/15. Scope level 2 (edits across three files) and baseline complexity level 2
are the clear difficulty steps.

Secondary arm `self_A`: no A sample passes every case (mean A case pass 46%,
best 31/32), so `B_all_pass_given_A_correct` is undefined again and B all-pass is
0 everywhere. Most A failures return wrong values rather than raising; the
remaining failures are TypeError, NameError, SyntaxError and AttributeError.

## Scope temperature sweep, layer trace and repetition-penalty finding

On 2026-12-04 the owner asked for a scope-only run at temperatures 0, 0.7 and 1.0 and a
layer-by-layer analysis. Prompts are the frozen v2 given_A scope items (225 calls,
`outputs/phase18/scope_temp_v1/`, scored on the VPS in the pinned CPU sandbox).

Methodology defect found: vLLM 0.8.5 applies the model's `generation_config.json` defaults
to any sampling parameter a request omits. Every Phase 18 Qwen request so far (TP2 pilot,
axes v1, axes v2, this sweep) therefore ran with `repetition_penalty 1.1` and `top_k 20`,
not stated in any plan. A control with these set explicitly to neutral values (90 calls,
`t000_rp100`, `t070_rp100`) changes the scope result:

| given_A scope, all-pass | L0 | L1 | L2 |
|---|---|---|---|
| T0, penalty 1.1 | 25/25 | 0/25 | 0/25 |
| T0.7, penalty 1.1 | 24/25 | 17/25 | 7/25 |
| T1.0, penalty 1.1 | 23/25 | 13/25 | 7/25 |
| T0, penalty 1.0 (1 sample per config) | 5/5 | 5/5 | 5/5 |
| T0.7, penalty 1.0 | 25/25 | 23/25 | 21/25 |

At the 50 refund decision points, greedy flips from a correct token to the bug token `' -('`
in 29 cases when the penalty goes from 1.0 to 1.1 (`penalty_probe.json`).

Layer trace (`outputs/phase18/layer_scope_v1/`, HF transformers, fp16 weights, fp32
attention, no sampling): logit lens shows `' -('` proposed at layers 21-26 (mean 93% at
layer 22), then reduced by layers 27-28 to 19% versus 43% for `' ('`; these final values
match the vLLM penalty-1.0 probe. Bug samples attend about twice as much to the just-written
positive formula at layers 18-24. Last-position residual patching restores 54% at layer 23
and 92% at layer 27 (4 informative pairs). Report: `scope_temp_v1/report/scope_layer_trace.html`.

Consequence: the v2 scope difficulty step is mostly a sampling artifact, and earlier Qwen
results should be rerun with all sampling parameters explicit (or `--generation-config vllm`)
before comparison. Three failed layer attempts (fp16 NaN, two OOM) are kept on the VPS under
`/opt/p18-layer-scope.failed_*`. The serving container was restarted for the control and is running.

## Layer 10-20 probe and attention knockout

On 2026-12-04 the owner asked to probe layers 10-20. `deployment/layer_probe_v1.py` (GPU,
no sampling) saved decision-point residuals for 242 scope L1/L2 completions (v2, temperature
sweep, penalty control) and ran attention knockout on the 50 v2 samples. The vLLM serving
container was stopped for this run and has not been restarted.

Linear probes (`scripts/fit_layer_probes.py`, leave-one-configuration-out) decode the final
`' -('` versus `' ('` preference from layer 1 onward (AUC about 0.99; embedding layer and
permuted labels at chance). This reflects context, not computation: the preference is
mostly fixed by whether the earlier code used `ceil(...)` or the `(x + D - 1) // D` idiom.
With that idiom and no penalty, the final layer prefers `' ('` at 97% of decision points.

Knockout (`outputs/phase18/layer_probe_v1/knockout_summary.json`, 30 v2 samples using the
idiom): blocking attention from the decision position to the just-written positive formula
in layers 10-20 lowers `logit(' -(') - logit(' (')` by 1.27 in 30/30 samples (`' -('` 21% to
7%, `' ('` 71% to 90%); an equal-length control span changes nothing (+0.01). Per layer, the
largest contributions are layer 20 (-0.54) and layer 16 (-0.40), smaller at 10 and 17;
layers 18-19 push slightly the other way. Report section added to `scope_layer_trace.html`.

## Per-head knockout in layers 16 and 20

On 2026-12-05 the owner supplied a reinstalled VPS (host key recorded privately) and asked
to continue. The pinned image and weights were redeployed with
`axes_v2_vps.py --action bootstrap` (all weight hashes matched),
then the serving container was stopped for `deployment/head_knockout_v1.py` (same 30 samples
as the layer knockout; no sampling). Results: `outputs/phase18/head_knockout_v1/`.

Layer 20 head 19 alone accounts for -0.37 of the layer's -0.54 delta change (45% of its
attention on the formula). Layer 16 is distributed across several heads, whose effects add up to
about the whole-layer effect. Attention mass does
not imply effect (layer 20 head 14: 53% attention, -0.04). Knocking out the six top heads
together lowers `' -('` from 21% to 11% and raises `' ('` from 71% to 85% in 30/30 samples;
these heads were selected on the same samples, so this figure is in-sample.

## Neutral-default rerun of the Qwen results (step 1 of docs/RERUN_NEUTRAL_PLAN.md)

On 2026-12-06 the owner supplied another reinstalled Tokyo VPS (host key
`gkiIv+wzBWQHOwxUH+Z6ARSxMgfGaE5Hr0M1YdT646U`). The pinned image and weights were deployed
with `configs/rerun_neutral_gpu.json` (identical serving plus `--generation-config vllm`;
all weight hashes matched). Step 0 passed: at the known decision prefix the server-default
greedy token equals the explicit-1.0 token (`' ('`) and differs from 1.1 (`' -('`).
The unchanged runners then made 800 (axes v2), 100 (axes v1) and 200 (TP2) calls; all
completed, no retry. Scoring used the pinned sandbox on the VPS; one TP2 scoring attempt
stopped on a sandbox `docker rm` timeout and was rerun from scratch (log kept).
Results: `outputs/phase18/rerun_neutral_v1/`, `comparison_v1.json` (`scripts/compare_rerun_neutral.py`).

| Set | Metric | Hidden penalty 1.1 | Neutral |
|---|---|---|---|
| Axes v2 given_A | B all-pass | 253/300 | 275/300 |
| | changed / preserved cases | 2,743/3,150 · 8,849/9,425 | 2,916/3,150 · 9,152/9,425 |
| | scope L1 / L2 all-pass | 17/25 · 4/25 | 24/25 · 17/25 |
| | baseline complexity L2 all-pass | 15/25 | 11/25 |
| Axes v2 self_A | A all-pass | 0/200 | 12/200 |
| | A / B output-format failures | 62/200 · 92/300 | 8/200 · 12/300 |
| Axes v1 (greedy) | B case passes, changed passes | 1,620/2,515 · 347/630 | 2,048/2,515 · 560/630 |
| | A or B all-pass | 0 | 0 |
| TP2 pilot (greedy) | A all-pass, B all-pass | 72 · 83 | 72 · 75 |
| | B cases, lost previous passes | 1,190 · 0 | 1,178 · 4 |

The hidden penalty mainly hurt multi-file JSON outputs (scope, self_A formatting) and greedy
axes v1. It did not hurt everything: baseline complexity L2 and the single-function TP2
pilot are somewhat better with it. Earlier conclusions should cite the neutral numbers.

## Phase 18 closed

On 2026-12-06 the owner closed Phase 18 to start a different approach. The serving container
on the temporary VPS was stopped (GPUs idle); nothing else was left running. No training was
performed at any point. Head ablation during generation and a larger self_A arm remain
defined but not run. Final conclusions are in README.md. The neutral rerun used the original unguarded runners
and the server flag; it is exploratory and not the protocol's B6, which closes unexecuted.
