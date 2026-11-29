# A8a owner runbook â€” preparation, no execution authorization

This draft approves no adapter or scientific task. Independent adapter review,
A2 independent backup/restore, A5 real history/admission/oracle, A8 measurement,
and final owner approval remain required. No fixture can satisfy those gates.
Integration tests use merged main `764a664af01a672d2111b2f2716335b6056b2d22`,
including final A6 PR #5 `e357ba3` and A11 PR #4 `d86abe2`.

## Capacity and billing

Use one dedicated NVIDIA L40S 48 GB as the operational minimum for this eager-mode protocol. L4 24 GB is a memory-capacity floor only and is excluded from the current rental recommendation: its 300 GB/s bandwidth gives an approximate 19.7 tok/s weight-read ceiling, before overhead, below our stop criterion.
Qwen 7.61B FP16 weights occupy approximately 14.18 GiB. One 8192-token FP16 KV
cache is `2 * 28 layers * 4 KV heads * 128 * 2 bytes * 8192` = 0.438 GiB.
CUDA kernels, activations and allocator need measured additional space. Reserve
10% GPU memory. No quantization, offload, training or multiple sequences.
Pin context 8192: at most 6144 prompt tokens plus 2048 output tokens, one sequence.
After A5, tokenize every actual feedback prompt before renting; overflow stops
for reviewed context/capacity changes, never silent truncation.

Assume 35-50 sustained tokens/s (unmeasured): decode takes 1.37-1.95 h.
Add setup/download 0.5-1.5 h, smoke 0.15-0.3 h, load 0.05-0.10 h,
prefill 0.1-0.4 h, verification 0.2-0.5 h, snapshots 0.15-0.4 h,
initial operator hold 0.25 h and six receipt holds of 0.25 h each.
Total is approximately 4.27-6.90 h; with 1.25 margin, 5.34-8.63 h.
Propose a **9 billed GPU-hour cap**, subject to explicit owner choice before
renting. Billing continues during all holds; recalculate with measured values.
Recalibrate `ceil(1.25*(setup+smoke+load+tokens/rate/3600+prefill+verification+snapshots+initial_hold+6*receipt_hold))`
after A8. There are six five-task batches, at most 20 calls per batch, with the
unchanged 2400-second batch and 180-second call limits. Stop/resize for OOM,
prompt overflow, VRAM headroom below 10%, sustained rate below 35 tok/s,
p95 approaching 180 s, estimated next batch exceeding 2400 s, or insufficient
remaining billed time for a complete batch and backup. Never raise call/token
budgets to compensate. Reload after a crash cannot continue an existing lock.

## Later host prerequisites and immutable runtime

Rent only when authorized. Require Linux x86_64, Ubuntu 22.04 class host,
8 CPU cores, 32 GiB RAM (64 preferred), 100 GiB free disk, exactly one visible
GPU, Linux NVIDIA driver >=550.54.14, Docker Engine, NVIDIA Container Toolkit,
and an independently reviewed **statically linked Docker CLI** already present.
Replace incompatible hosts; bootstrap never installs/upgrades host drivers.
Record the static CLI binary's SHA256 in the independent launch review. No
hostnames, addresses, credentials or access details enter Git.

Run from a fresh standalone clean clone (not a linked worktree) at the reviewed
merged source commit: `bash phase17/bootstrap/bootstrap.sh`. This is a later
operator action, not part of A8a. It pulls only the immutable runtime image,
checks platform/driver/memory and refuses effective runtime mismatches.
`runtime-image.json` binds linux/amd64 manifest
`sha256:6956052a3491118df885b37e240abebaf839b62495c3d54e617cb8401c54717b`
and OCI config `sha256:6a43a2dfb6fb4681fe1732d7cd1a0834590b44b7d2bc483886883655468a4591`.
It is the resolved environment artifact; do not pip install into it.

Official image config/build history establish Python 3.12 and CUDA runtime
12.1.0; vLLM v0.6.6's official requirements specify Torch 2.5.1. Versioned docs
state prebuilt CUDA 12.1 and supported Python 3.9â€“3.12. Metadata does **not**
establish the installed Python patch or full pip inventory. Those are fixed by
the image digest but unobserved until A8 runs `python3 --version` and
`python3 -m pip freeze --all` inside that image. Bootstrap and engine startup
check Python 3.12, vLLM 0.6.6, Torch 2.5.1 and expected Torch CUDA 12.4; any mismatch
stops, with no fallback. Actual `sys.version` and installed engine versions
are included in the serving identity. The worker also obtains its actual container image/config from the local Docker daemon (using the default container identity), verifies the immutable image pin and networkless/read-only launch, and binds that proof plus the installed-distribution inventory hash. It never echoes an expected execution-lock image field. No image layers were fetched in A8a.

Owner downloads each of the 11 exact keys in `model-artifacts.json` later from
`https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/resolve/a09a35458c702b33eeacc393d103063234e8bc28/<file>`.
For each key: `curl --fail --location --output "$MODEL_DIR/<file>" '<immutable URL>'`.
Use a new directory with only these regular files, no symlinks or remote code.
Pre-established weight SHA256s came from upstream LFS metadata for four shards;
seven small config/tokenizer/index files were independently hashed. No weights
were fetched. Verify before load:
`python3 phase17/scripts/gpu_bootstrap.py --model-dir "$MODEL_DIR" --output "$PRIVATE/deployment-plan.json"`.
The deployment plan says model_loaded=false and is not an execution lock.
Tokenizer identity is SHA256 of compact sorted UTF-8 JSON (ensure_ascii=False)
mapping tokenizer.json, tokenizer_config.json, vocab.json and merges.txt to
SHA256s. Engine loading uses only the verified read-only local snapshot.

## One explicit local topology

Use **one trusted runner container** from the immutable vLLM image. It holds the
engine and A4 runner, with no network, read-only repository/model mounts, a
writable ignored outputs mount, and a reviewed static Docker CLI plus
the local host Docker socket. The socket is privileged host control held by
trusted runner code. This is root-equivalent host access: runner code can start
privileged or networked containers despite runner restrictions. Trust the
reviewed vLLM image, runner dependencies and scripts as host root; explicitly
record acceptance in the A8 review. No socket proxy is implemented. It is never mounted into candidate containers. Candidate
containers remain the existing networkless, unprivileged, read-only CPU
sandbox with no GPU/socket/model mount. This is a local Docker topology, not a
remote inference service. Never expose an API or open a port.

On the later host, define placeholders locally (do not commit their values):

```bash
REPO=<absolute fresh standalone clone>
MODEL_DIR=<absolute verified snapshot directory>
PRIVATE="$REPO/outputs/p17-private"
DOCKER_CLI=<absolute independently reviewed static docker binary>
DOCKER_SHA256=<reviewed binary SHA256>
SANDBOX_REF=<independently reviewed immutable sandbox repository@sha256 reference>
mkdir -p "$PRIVATE/runtime-tmp" "$PRIVATE/receipts" "$PRIVATE/excluded"
[[ "$SANDBOX_REF" =~ @sha256:[0-9a-f]{64}$ ]] || exit 1
docker pull "$SANDBOX_REF"
SANDBOX_IMAGE=$(docker image inspect --format '{{.Id}}' "$SANDBOX_REF")
cd "$REPO"
# Compare $SANDBOX_IMAGE with independently reviewed actual image ID before use.
```

The chosen host sandbox image is external trusted operator input; no digest is
invented here. Commands are generated by `gpu_topology.py`, which only prints
shell-quoted commands and never executes them. It validates the static CLI
hash and same absolute host/container paths. The absolute `TMPDIR` is inside
the same writable mount on host and runner: the host Docker daemon therefore
sees exactly the candidate directory the runner created. Do not substitute
container-only temporary paths or a remote Docker daemon.

Generate the CPU sandbox check command (no --gpu), inspect it, then run the
printed command as an explicit later operator action:

```bash
python3 phase17/scripts/gpu_topology.py --model-dir "$MODEL_DIR" --outputs "$PRIVATE" \
  --docker-cli "$DOCKER_CLI" --docker-cli-sha256 "$DOCKER_SHA256" --sandbox-image "$SANDBOX_IMAGE" \
  -- phase17/scripts/gpu_sandbox_preflight.py --image "$SANDBOX_IMAGE" --output "$PRIVATE/sandbox.json"
```

`gpu_sandbox_preflight.py` invokes the existing sandbox probe and binds its
actual evaluator source SHA256; it publishes only a passing report. The
existing command also exists: `python3 phase17/scripts/cpu_sandbox.py --image
"$SANDBOX_IMAGE" --output <new report>`, but that raw report needs the evaluator
binding supplied by the wrapper. Both CLI help paths were checked on CPU. The adapter requires gpu_launch.py; invoking inference_driver --execute directly on this dynamic A6-loaded module is unsupported and fails closed. No standalone adapter launch is claimed.
Offline tests check mounts, socket boundary, CLI hash rejection and wrapper
output through a stub. Actual Docker socket permissions, static CLI ABI,
NVIDIA devices/NVML, candidate isolation probe, CUDA behavior and host temporary
mount visibility still require A8 on the chosen host. No container ran in A8a.

## Strict A6 execution-lock generation

The independent reviewer prepares `p17_independent_lock_review_v1` JSON under
ignored `outputs/p17-private/`; the tool never creates approval attestations.
Required top-level fields: schema_version, fixture_only=false, reviewed=true,
review_reference (real review evidence), scope, and inputs. `scope` is exactly
`task_manifest_sha256`, `heldout_manifest_sha256`, `prompt_config_sha256` using
A6 canonical hashes; preparation_sha256 and heldout_sha256 self-hash fields
are excluded from their corresponding canonical dataset hashes.

`inputs` has exactly the following required roles, each `{ "file":
"workspace-relative-path", "sha256": "reviewed raw-file SHA256" }`:
task_manifest, heldout_manifest, history_report, task_admission, oracle_evidence,
sandbox_smoke, backup_smoke, config, observation. The observation is produced
by the actual retained engine, never copied from an expected execution lock.
The review itself is also bound as an artifact. The builder requires:

- Thirty distinct admitted task IDs and no fixture IDs/evidence in scientific mode.
- Actual history complete_history_clearance=true; actual task admission
  all_gates_passed=true and exactly matching approved_task_ids.
- Independently reviewed oracle passed=true and identical dataset/config scope.
- Backup independent_backup_verified=true and restore_drill_passed=true,
  supported by actual independent storage and restore evidence reviewed by a human.
- Passed sandbox report matching actual image ID and evaluator bytes.
- Exact A6 config/decoding, approved immutable model/tokenizer identity, local
  transport, and observed current deployment map covering all actual scripts
  and bootstrap artifacts. Missing A6 implementation fails rather than bypasses.

These flags are trusted human inputs whose supporting evidence must be
independently reviewed; hashes cannot establish that a human review occurred.
No real evidence is currently supplied or fabricated. To build after the live
launcher has emitted its observation and paused:

```bash
python3 phase17/scripts/gpu_lock.py --review "$PRIVATE/review.json" --output "$PRIVATE/execution-lock.json"
python3 phase17/scripts/inference_driver.py --lock "$PRIVATE/execution-lock.json" \
  --run-dir "$PRIVATE/run" --config "$PRIVATE/config.json"
```

Run both inside the same pinned runner environment via the topology command,
with no --gpu needed for lock/preflight. Lock publication is atomic and
exclusive: it never overwrites. It calls strict A6 schema/runtime validators,
then the actual A6 `verified_inputs` artifact/evidence verifier before publishing.
A6 no--execute output is `{"lock_valid": true, "model_calls": 0}`. This verifies
scientific evidence and locked bytes, not a loaded model or owner authorization.
It must fail while genuine A5/history/admission/backup inputs are incomplete.
The synthetic fixture path is only a test API requiring a separate temporary
root, fixture-only review and synthetic model/task IDs. It invokes the same A6
verifier; no fixture lock/evidence is written to tracked scientific data.

## Excluded representative A8 smoke (opt-in, explicit owner sign-off required)

Only after explicit owner authorization for billed excluded inference, generate a GPU topology command by adding `--gpu` before `--`, with these
script arguments, then inspect and explicitly execute the printed command:

```bash
phase17/scripts/gpu_smoke.py --excluded-fixture-only --owner-authorized-smoke \
  --output <private excluded smoke JSON> --snapshot-dir <new private excluded drill directory>
```

It builds protocol-shaped system/task/assistant/counterexample messages using
synthetic arithmetic only, verifies the pinned local tokenizer, and requires
exactly 6144 prompt tokens. It runs a complete 20-call batch, each <=2048 output
tokens, total <=2400 seconds and each call <=180 seconds. It records actual
prompt/output tokens, per-call latency, p95, load/batch time, tok/s, allocator
peak and 100-ms NVML sampled total-device peak (including load). Sampling may
miss brief peaks; compare a host device monitor and retain safety margin.
The report projects a full 40960-output-token batch using measured throughput;
early EOS means this is an estimate, not proof of sustained maximum output.
It creates/verifies/restores an excluded snapshot and checks the same retained
engine identity before resume preflight. CPU tests separately exercise actual
A4 two-batch snapshot/receipt resume and identity rejection. No A2 independence
or scientific receipt is inferred from an excluded local snapshot drill.
Keep all smoke files outside phase17/results and scientific locks/cohorts.
Record a host/device monitor and independently back up the excluded report.

## Retained engine, batches, backup and stopping

After all gates and explicit owner approval, generate a GPU topology command
for the following launch arguments, then inspect and explicitly run it:

```bash
phase17/scripts/gpu_launch.py --observation <private observation JSON> \
  --execute-after-owner-approval --lock <private A6 execution lock> \
  --run-dir <new private run directory> --config <exact A6 config JSON> \
  --runtime-adapter phase17/scripts/gpu_runtime.py --execute
```

It emits the actual loaded observation and pauses while the reviewer builds
and verifies the lock above. First batch starts at zero. Do not supply --start
or --receipt-dir yourself: the session owns exact 0,5,10,15,20,25 progression.
The same cached immutable engine handle and serving digest remain alive across
all six driver entries. No generation happens while paused. Lock, config,
A4 run ID/manifest and checkpoint lineage must stay identical. Input an empty
archive path to stop. A new process refuses an existing run; if the engine or
host dies, stop for independent reconciliation/owner decision rather than
rewrite an A4 manifest, roll an identity, or automatically retry uncertain calls.

After each batch (and before any continuation), snapshot:
`python3 phase17/scripts/evidence_bundle.py create <run> <new archive>`.
Download via owner-controlled transfer. On the local owner machine:

```bash
python phase17/scripts/evidence_bundle.py verify <archive>
python phase17/scripts/evidence_bundle.py restore <archive> <fresh restore directory>
python phase17/scripts/local_backup_receipt.py <archive> --completed 5 --output <local_receipt_005.json>
```

Use counts 5/10/15/20/25/30 and exact receipt names. Copy archive to independently
owned storage, verify that copy and restored hashes there; a second rental
directory is insufficient. The receipt issuer must establish this independence
before transferring the receipt back. At the launcher prompt provide the
verified archive path and receipt directory. The session verifies archive
hash/file count, receipt/checkpoint identity, restored lineage bytes, current
result bytes and exact next checkpoint before dispatch; A6/A4 repeat their
own validation. Same-instance CPU tests reproduce start=5 resume, wrong/repeated
start, missing receipt, swapped engine and new-process refusal.

Before stopping rental, verify the final archive, restore and independent
backup, retain private accounting, stop the engine/container, stop/delete the
rental through the provider and confirm billing stopped. The 9-hour proposal
is not automatic provider billing control; owner must configure it and monitor
wall time. Owner authorizes real Phase17 only after independent review and
A1â€“A8 readiness. This runbook grants no such authorization.

## Primary sources and remaining limits

- [Pinned Qwen card](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/a09a35458c702b33eeacc393d103063234e8bc28/README.md)
- [Pinned upstream model metadata](https://huggingface.co/api/models/Qwen/Qwen2.5-7B-Instruct/revision/a09a35458c702b33eeacc393d103063234e8bc28?blobs=true)
- [NVIDIA L4](https://www.nvidia.com/en-us/data-center/l4/), [L40S](https://www.nvidia.com/en-us/data-center/l40s/)
- [CUDA 12.4 release/driver bounds](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-toolkit-release-notes/index.html)
- [Official Torch 2.5.1 package metadata](https://pypi.org/pypi/torch/2.5.1/json)
- [vLLM 0.6.6 installation](https://docs.vllm.ai/en/v0.6.6/getting_started/installation.html)
- [vLLM 0.6.6 Dockerfile](https://github.com/vllm-project/vllm/blob/v0.6.6/Dockerfile)
- [vLLM 0.6.6 CUDA requirements](https://github.com/vllm-project/vllm/blob/v0.6.6/requirements-cuda.txt)

No live GPU, rental, remote-host access, image-layer/weight download, inference,
training, paid call or large install occurred. Actual GPU/vLLM/tokenizer/sampler,
Linux process-group cancellation and the specified Docker topology await A8.
Adapter remains a candidate pending independent review. Final A6/A11 review
fixes need exact-head overlay retesting when available; no untested newer head
is implied by the recorded test results.

Before any rental, an independently authorized CPU Docker operator must pull the exact image and run `docker run --rm --network none --read-only --entrypoint python3 --mount "type=bind,src=$REPO,dst=/p17,readonly" --workdir /p17 <exact pinned image> phase17/scripts/gpu_environment.py`, retaining its Python patch, Torch CUDA and complete distribution inventory. This command was not run in A8a because image-layer downloads are excluded. Any mismatch blocks rental pending independent runtime review.

## Durable scientific cohort budget

All private run directories share `outputs/.p17-cohort-budget.sqlite3` in the
clone; the trusted runner mounts the entire ignored outputs directory.
Retain this file and its SQLite journal on durable local storage across all
restarts and replacements. Never delete, relocate, restore an older copy, or
use a new clone/storage root to reset it. The trusted root-equivalent operator
owns this persistence boundary. Back up the ledger with generation stopped;
never roll it back when restoring run artifacts.

After A6 verifies the immutable lock, the driver binds the adapter to its
(task_manifest_sha256, heldout_manifest_sha256, prompt_config_sha256) hash.
Deployment observations and run directories are absent, so replacements share
one budget. Each scientific call commits an append-only SQLite reservation of
one call and 2048 tokens with BEGIN IMMEDIATE and synchronous=FULL before pipe
dispatch. No refunds follow short responses, errors, timeouts or crashes.
Cumulative caps are 120 calls / 245760 generated tokens; corrupt or unavailable
storage refuses dispatch. An excluded smoke engine cannot bind a scientific
cohort. Replacement still requires reviewed owner reconciliation; the budget
never authorizes uncertain task retries.
