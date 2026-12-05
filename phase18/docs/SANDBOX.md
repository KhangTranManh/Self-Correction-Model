# Phase 18 CPU sandbox

How candidate code is executed for scoring, where scoring is canonical, how to get the pinned
image, and what breaks. Code: `phase18/scripts/axes_sandbox.py` (multi-module evaluator),
`phase17/scripts/cpu_sandbox.py` (`docker run` flags and preflight).

## Canonical scoring environment

**Full scoring runs (hundreds of items) are canonical on Linux Docker Engine on the scoring
VPS**, with the pinned image below, run right after generation while the VPS is up.
The 800 axes v2 assessments were produced there (2026-12-04), after local Docker Desktop
crashed repeatedly mid-run.

**Local Docker Desktop (Windows 11, WSL2 backend) is supported for two things only:**

1. the three Docker sandbox tests in `phase18/tests/test_axes_sandbox.py`;
2. the seeded re-score spot check (`rescore_sample_v2.py`, 50 items, `--workers 2`),
   which must reproduce the canonical assessments exactly.

Why not make local Docker canonical with a WSL memory limit instead:

- The sandbox result does not depend on the host: each item runs in the same pinned image
  with the same `--memory 768m --cpus 1 --pids-limit 32 --network none --read-only`
  limits, so local and VPS assessments are identical (728/728 local-before-crash rows
  matched the VPS rows in the axes v2 run; the 50-item check below repeats this).
- What differs is daemon reliability. A native Linux dockerd has no VM between it and the
  host memory; Docker Desktop runs inside a WSL2 VM whose memory is shared with
  everything else on the Windows desktop. A crash mid-run produces infrastructure
  `timeout` rows that look like candidate failures (see failure modes).
- Every GPU run already has the VPS up, so scoring there costs nothing extra and keeps one
  environment for the numbers that go into reports.
- A WSL memory limit is a change to the owner's machine and has not been applied; it is
  listed below as an optional workaround for the owner to decide on.

Any Linux x86_64 host with Docker Engine and the pinned image loaded by `docker load` is
equivalent to the VPS. GPU, model calls and network are never used by the sandbox.

## Pinned image

| Field | Value |
|---|---|
| Image ID (the pin used by all scorers) | `sha256:ecc56b2fc3d60f568616d658c95125ec793a9ee6a9a2d5e20a87085e35cbed58` |
| Source | `phase16/docker/a0-cpu-sandbox.Dockerfile` (`python:3.11-slim-bookworm` + bubblewrap), built once in Phase 16 |
| Tag | `phase16-a0-cpu-sandbox:local` (the only tag name used in this document) |
| Distribution | `docker save` tar of `phase16-a0-cpu-sandbox:local` |
| Tar SHA-256 | **PENDING**: not yet available on this machine. The repository only has the truncated form `6da6c251...7ea5b` (RUN_STATUS). The full 64-hex value will be copied from `outputs/phase18/axes_v2_run/scoring_provenance.json` once that arrives. Never accept a tar whose hash does not start `6da6c251` and end `7ea5b` |
| Registry digest (`{{index .RepoDigests 0}}`) | none: the image was never pushed to a registry, so the image ID is the pin |

Scorers reference the image only by ID (`IMAGE` in `axes_sandbox.py`,
`score_pilot_batch.py`, Phase 16 scripts). `docker run sha256:<id>` never pulls; if the
ID is absent the run fails with exit 125.

**Do not rebuild and re-pin.** A rebuild of the same Dockerfile produces a different
image: on the owner's Windows machine a local rebuild of the same Dockerfile (built 2026-11-13) has ID
`sha256:43827b8b7ff1d7228dae1e6934b3ecef3dbfd2a161b4afb849cb2f9802ab8bf0` and Python
3.11.18, because the base image and apt packages moved. Load the saved tar instead.
The readiness check (`sandbox_status` in `axes_sandbox.py`) treats any image under the
sandbox repository names (`SANDBOX_REPOSITORIES`) whose ID differs from the pin as a
wrong image, and the Docker tests then fail rather than skip; that rebuild triggers it.

## Commands

PowerShell, from the repository root. `<tar>` is the saved image tar; `<run>` is a stored
run directory such as `D:/AGI/outputs/phase18/axes_v2_run`.

```powershell
# 1. Docker running?
docker version --format '{{.Server.Version}} {{.Server.Os}}/{{.Server.Arch}}'

# 2. Load the pinned image once (verify the tar first)
Get-FileHash -Algorithm SHA256 <tar>          # must equal the recorded tar SHA-256
docker load -i <tar>
docker image inspect --format '{{.Id}}' sha256:ecc56b2fc3d60f568616d658c95125ec793a9ee6a9a2d5e20a87085e35cbed58

# 3. Isolation preflight (uid 65534, /root hidden, /work read-only, no network)
python phase17/scripts/cpu_sandbox.py --image sha256:ecc56b2fc3d60f568616d658c95125ec793a9ee6a9a2d5e20a87085e35cbed58 --output <new file>.json

# 4. The three Docker sandbox tests; P18_REQUIRE_SANDBOX=1 turns "skipped" into a failure
#    (a sandbox image with the wrong ID always fails, with or without the variable)
$env:P18_REQUIRE_SANDBOX = '1'
python -m pytest phase18/tests/test_axes_sandbox.py -v -rs
Remove-Item Env:P18_REQUIRE_SANDBOX

# 5. Re-score a seeded 50-item sample and compare with the stored assessments
python phase18/scripts/rescore_sample_v2.py --run <run> --prepared D:/AGI/outputs/phase18/axes_v2 `
  --n 50 --seed 18 --workers 2 --report <new file outside outputs>.json
```

Step 5 never writes into the run directory. Fresh assessments stay in memory, and a
`--report` path inside the run directory is refused. Every field of each assessment is
compared type-exactly. Only `evaluator_sha256` is ignored: it is the hash of the scorer
file, an environment field, and the report still records per item whether it is equal.
The sample is drawn from the plan, not from the stored files, so a sampled item without a
stored assessment counts as a mismatch. A plan item missing from `assessments/` fails the
check even when it is not sampled; the report lists it under `missing_assessments`. A
report is written in every case, including errors (an `error` field, for example "sandbox
not ready"). Exit status 0 means every sampled item matched and no assessment is missing.

Without Docker, or with no sandbox image at all, `python -m pytest phase18/tests` skips the
three Docker tests with the reason printed by `-rs`. With a sandbox image whose ID is not the
pin, they fail; the other tests in the module run without Docker.

## Failure modes

| Symptom | Cause | Workaround |
|---|---|---|
| Tests skipped: `docker daemon not reachable`; pipe `dockerDesktopLinuxEngine` not found | Docker Desktop not started (it has `AutoStart: false` on the owner's machine) | Start Docker Desktop and wait until `docker version` prints a server version (about a minute after the UI appears) |
| Tests skipped: `pinned sandbox image ... is not loaded`; scorer raises `exit=125 (image missing ...)` | No sandbox image of any ID on this host; scorers never pull | `docker load -i <tar>` (step 2); do not rebuild |
| Tests fail in setup: `sandbox image present but its ID differs from the pin` | A sandbox image is present, but it is a rebuild or a different load, not the pinned image | `docker load -i <tar>` of the verified tar; do not rebuild, retag or edit `IMAGE` |
| After `docker load`, `docker image inspect sha256:ecc56b2f...` still fails (`No such image`, run exit 125) | Image IDs depend on the daemon's image store. The classic store uses the **config** digest; Docker Desktop's containerd store (`UseContainerdSnapshotter: true` on the owner's Windows machine) uses the **OCI index** digest and does not resolve a config digest. Verified 2026-12-06 on Docker Desktop 4.38 with the local rebuild: `docker run sha256:<index digest 43827b8b...>` works, `docker run sha256:<config digest efbe68c8...>` fails with `No such image` | Check `docker images --no-trunc` for the loaded tag and compare its ID and the tar's `manifest.json` `Config` blob with the pin. If the pin is a config digest and the host uses the containerd store, stop and report; do not edit `IMAGE`. A classic-store host (the VPS's Docker Engine) keeps the config-digest ID |
| Mid-run: several `timeout` rows in a short window, then `docker` commands fail or Docker Desktop restarts | Docker Desktop / WSL2 VM killed or wedged under host memory pressure. Each running item holds up to 768 MiB; `--workers N` means up to N x 768 MiB plus daemon overhead inside the VM, on top of whatever else uses Windows RAM | Treat rows written in the minutes before a crash as infrastructure failures: move them aside (axes v2 kept 7 such rows in `quarantine_infra_timeout/`), restart Docker, re-run; `score_axes_v2.py` resumes and skips existing assessment files. Locally use `--workers 2` or less and close memory-heavy apps. For full runs, score on the VPS |
| Docker Desktop memory never returns to Windows (`vmmem` / `VmmemWSL` large after a run) | WSL2 VM keeps page cache; default VM ceiling is 50% of host RAM (here: 31.6 GB host, Docker reports 16.6 GB) | `wsl --shutdown` after a scoring run. Optional, owner decision, not applied: `%UserProfile%\.wslconfig` with `[wsl2]` `memory=8GB`, `swap=4GB` and `[experimental]` `autoMemoryReclaim=gradual` (WSL 2.3.26 supports it), then `wsl --shutdown` |
| A legitimate candidate shows `timeout` on a loaded host | The evaluator's 18 s wall timeout includes container start; a slow daemon can exceed it although the child is limited to 4 s CPU | Re-score that item on an idle daemon; a real candidate timeout repeats |

Investigation note (2026-12-06): this Windows machine's Docker Desktop logs contain no OOM
kill events, only the `oom-tracer` startup lines; the axes v2 crash happened on the owner's
other scoring computer, whose logs are not available here.

## Verification

See the PR for this document for the exact test output and the 50-item comparison report.
