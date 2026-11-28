# A8a rented GPU preparation — no execution authorization

This branch contains preparation only. A8 smoke, independent adapter review,
A2 backup, A5 actual history/admission and final owner authorization remain open.
No real task is approved here. Never substitute fixtures for these gates.
Integration target: PR #5 `cc595ce84ac5ce19f1010e3188369358f5e81e2a`.
Clean-checkout CPU tests also require PR #4
`5f3915242424a17b1d91d01690813ff5fa2a5d1e` while unmerged.
Neither diff belongs to this PR; merge dependencies through normal owner review.

## Capacity and time planning

Use one dedicated NVIDIA L4 24 GB as practical minimum, or L40S 48 GB preferred.
FP16 Qwen 7.61B weights occupy about 14.18 GiB; 8192-token FP16 KV cache is
`2 * 28 layers * 4 KV heads * 128 head dimension * 2 bytes * 8192`
= 0.438 GiB for one sequence. CUDA kernels, activations and allocator need
additional measured space. Reserve 10% GPU memory; no quantization/offload.
Pin context 8192, prompt at most 6144, output at most 2048, sequence count one.
After A5, tokenize every actual feedback prompt before renting; if any exceeds
6144, stop for reviewed context/capacity amendment, never truncate silently.

Assumed sustained end-to-end decode throughput: 20–60 tokens/s, not measured.
`T_decode = 245760 / rate / 3600` = 1.14–3.41 hours for 120 calls.
Add fresh setup/download 0.5–1.5 h, smoke 0.15–0.3 h, six engine loads
0.05–0.10 h each, total prefill 0.1–0.4 h, sandbox verification 0.2–0.5 h,
and snapshots/independent restore receipts 0.15–0.4 h: about 2.5–7.1 hours.
Proposed billed cap **9 GPU-hours**, including margin; owner must explicitly
set it with the provider before renting. Elapsed billing includes waiting.
Formula: `ceil(1.25*(setup+smoke+loads*load_time+tokens/rate/3600+
prefill+verification+snapshots))`; recalibrate every component after A8.
Six five-task batches each allow 20 calls and have a fixed 2400-second deadline.
Per-call bound remains 180 s. Stop/resize if OOM, prompt overflow, p95 call
latency approaches 180 s, projected 20-call batch exceeds 2400 s, sustained
throughput below 20 tok/s, VRAM headroom below 10%, or remaining billed time
cannot cover a complete next batch plus backup. Never raise scientific budgets.

## Later host and environment steps (not performed in A8a)

Rent only after owner chooses GPU and cap. Require Linux x86_64, Ubuntu 22.04
class host, 8 CPU cores, 32 GiB RAM (64 preferred), 100 GiB free disk, exactly
one visible GPU, Docker Engine and NVIDIA Container Toolkit already installed.
Require Linux driver >=530.30.02 (CUDA 12.1 GA bound); newer compatible drivers
are permitted subject to A8 smoke. Incompatible hosts must be replaced, never
silently upgraded. No host identifiers or access credentials enter Git.

1. Check out a clean reviewed merged commit. Run from repository root:
   `bash phase17/bootstrap/bootstrap.sh`. It pulls only the immutable runtime
   image, checks platform, VRAM, driver and installed Python 3.12/vLLM 0.6.6/
   Torch 2.5.1/CUDA 12.1. This image is a complete resolved dependency artifact,
   not a pip requirements suggestion. Python patch and all transitive packages
   are fixed by its digest; capture effective `sys.version` and `pip freeze`
   locally at A8. Patch version has not been executed/observed in A8a.
   `runtime-image.json` records upstream OCI config/environment/build history.
   Do not pip install or upgrade anything inside it.
2. Sandbox is a separate host Docker image: owner supplies independently
   reviewed immutable Python sandbox image reference `$SANDBOX_REF`.
   `docker pull "$SANDBOX_REF"`; obtain
   `docker image inspect --format '{{.Id}}' "$SANDBOX_REF"` as
   `P17_SANDBOX_IMAGE=sha256:<actual image ID>`; run
   `python3 phase17/scripts/cpu_sandbox.py --help` and its documented preflight.
   Do not invent the digest or a passing smoke report. Docker access is needed
   by the host runner, never by candidate code. Retain existing isolation flags.
3. Owner downloads weights later using immutable paths, one file for each key
   in `phase17/bootstrap/model-artifacts.json`, from
   `https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/resolve/a09a35458c702b33eeacc393d103063234e8bc28/<file>`.
   Example: `curl --fail --location --output "$MODEL_DIR/<file>" '<immutable URL>'`.
   No aliases, pickle files, remote code, extra files or symlinks. Download to
   a fresh directory, verify before loading, then mount read-only. Model hashes
   were pre-established from upstream LFS SHA256s for all four weight shards
   and streamed SHA256 of seven small config/tokenizer/index files. Metadata
   fetch only, no weights downloaded in A8a. Tokenizer identity is canonical
   sorted JSON map of tokenizer.json, tokenizer_config.json, vocab.json and
   merges.txt SHA256s, UTF-8, compact separators, ensure_ascii=False.
4. `python3 phase17/scripts/gpu_bootstrap.py --model-dir "$MODEL_DIR" --output "$PRIVATE_DIR/deployment-plan.json"`.
   Without `--model-dir`, this validates deployment bytes only. The output
   explicitly says model_loaded=false, adapter_review=pending and
   execution_authorized=false. It is a deployment plan, not an A6 research lock.
   Copy no private paths or host details into Git. A6 deployment map covers
   every actual script and bootstrap artifact, generated on final merged bytes.

## Excluded smoke, lock and execution handoff

Smoke is an explicit A8 action, never an automatic bootstrap step. Launch the
pinned image with `--gpus all --network none --read-only --ipc private`, a
writable bounded tmp/cache mount, repository and verified model mounts read-only,
`--entrypoint python3`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`,
`P17_MODEL_DIR=<mounted verified path>` and the verified `P17_SANDBOX_IMAGE`.
Run `phase17/scripts/gpu_smoke.py --excluded-fixture-only --output <private excluded output>`.
Record actual generated tokens, tok/s, load and batch seconds, peak allocator
VRAM; sample `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits`
throughout for total device peak. Allocator peak alone understates GPU usage.
The synthetic prompt is excluded from research cohorts, locks, manifests and
results. A8 must add a reviewed worst-length synthetic feedback prompt and
full 20-call timing (this supplied smoke is one call). No admission/history
evidence is produced. Snapshot/resume drill uses only disposable CPU fixtures.

For actual execution after review, the host runner needs the same exact Python
runtime and a trusted local Docker sandbox transport. **This host/container
packaging integration has not been validated; do not execute research until
A8 establishes it.** Never expose Docker control to generated candidates.
`gpu_launch.py` preserves one loaded engine while the operator prepares a lock:
`python3 phase17/scripts/gpu_launch.py --observation <private launch JSON> --execute-after-owner-approval --lock <real execution lock> --run-dir <run> --config <A6 config> --runtime-adapter phase17/scripts/gpu_runtime.py --execute`.
The launcher pauses before dispatch; the independently prepared A6 lock must
use this observed instance's serving digest, actual deployment map, sandbox ID,
tokenizer identity, response_model_id and system_fingerprint=serving digest.
Do not use the launch observation as approval or read expected identity back
into observe(). The same engine object is reused through the reviewed adapter.
Reload/resume creates a new instance: stop and have the independent operator
resolve instance binding with immutable A4 lock lineage; **never rewrite an
existing run manifest or lock**. A6/A4 instance lifecycle across six process
restarts remains a design/review gap; retaining the engine across batches or
reviewed continuation support is required before real runs.

Before dispatch, run A6's existing command without --execute:
`python3 phase17/scripts/inference_driver.py --lock <real lock> --run-dir <run> --config <A6 config>`.
It checks lock hash, required immutable artifact hashes, real history/admission,
task count, held-out identity and sandbox evidence; it does not prove a live
model is loaded, inspect host CUDA or authorize inference. It must fail today
while A5 is incomplete. Never manufacture approvals to make preflight pass.

After each five-task batch, stop generation, create archive with
`python3 phase17/scripts/evidence_bundle.py create <run> <new archive>`.
Download via owner-controlled transfer, verify on local machine:
`python phase17/scripts/evidence_bundle.py verify <archive>` and
`python phase17/scripts/evidence_bundle.py restore <archive> <fresh dir>`.
Copy to independently owned storage, verify the second copy and restored hashes.
Create receipt locally:
`python phase17/scripts/local_backup_receipt.py <archive> --completed 5 --output <receipt>`
(then 10/15/20/25/30); transfer receipt back. Next batch uses original run,
`--start 5 --receipt-dir <verified receipts>`, preserving A4 lineage. A missing
receipt or changed checkpoint stops execution. A2 independence/restore must be
established by the owner; a second directory on the rental is insufficient.
Before ending rental, verify final archive, restore and independent backup,
record final accounting privately, stop engine, stop/delete rental through the
provider and confirm billing has stopped. Owner approves real runs only after
A1–A8 and independent adapter review; this document grants no authorization.

## Primary sources and limits

* [Pinned Qwen card](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/a09a35458c702b33eeacc393d103063234e8bc28/README.md)
* [Pinned upstream metadata](https://huggingface.co/api/models/Qwen/Qwen2.5-7B-Instruct/revision/a09a35458c702b33eeacc393d103063234e8bc28?blobs=true)
* [NVIDIA L4](https://www.nvidia.com/en-us/data-center/l4/), [L40S](https://www.nvidia.com/en-us/data-center/l40s/)
* [CUDA 12.1 release/driver bounds](https://docs.nvidia.com/cuda/archive/12.1.0/cuda-toolkit-release-notes/index.html)
* [vLLM 0.6.6 installation](https://docs.vllm.ai/en/v0.6.6/getting_started/installation.html)
* [vLLM 0.6.6 Dockerfile](https://github.com/vllm-project/vllm/blob/v0.6.6/Dockerfile)

No rental, real remote access, GPU execution, inference, weight download,
training, paid API or large install occurred. GPU imports are lazy. Runtime
API, actual FP16 load, tokenizer behavior, sampler defaults, full device VRAM,
process-group cancellation and container sandbox wiring require A8 measurement
and independent review. Adapter approval remains pending.
