# Phase 17 run status

**Closed 2026-12-01 by user request.** The final disposition is in
[FINAL_REPORT.md](docs/FINAL_REPORT.md). Earlier entries are historical;
no inference, rental, or training is scheduled by this closure.

| Date | Entry |
|---|---|
| 2026-11-21 | User authorized creation of Phase 17, connection to the remote host and remote definition with local evidence recovery. Defined a 30-task descriptive feedback-versus-retry pilot, three matched branch calls and a five-task verified local snapshot boundary. Scientific data/model locks remain pending; no inference or training has run. |
| 2026-11-21 | SSH connected to remote. Python 3.12.3, Docker and two idle NVIDIA A16 GPUs with 15,356 MiB each were observed. No existing model listener was observed in the inspected listening sockets. Deployment and round-trip backup results are recorded after verification below. |
| 2026-11-21 | Deployed the Phase 17 definition and tools to `<REMOTE_WORKDIR>/deployments/bootstrap_v1/phase17`. Source archive SHA-256: `923adf85fac51f9edbd39d54d059947ec8a822a13f566ecf23666068d53249a3`. All four backup tests passed locally and remotely. Wrote host preflight and pilot definition to the dedicated remote bootstrap run, created a two-file snapshot, downloaded it and restored exact bytes locally. Snapshot SHA-256: `b62e201dc38a6e0075bb33f5ae7c63f48a8b5e3e0c01a6e6ba97fe45e43b9ffa`. Local archive: `outputs/phase17_backups/bootstrap_v1.tar.gz`; restored evidence: `results/bootstrap_v1/`. No model installed/launched, inference or candidate execution. |

## Current handoff

Infrastructure definition and a verified remote/local backup round trip are
complete. Source deployment is versioned; the deployed bootstrap is the
original source archive above, not a continuously synchronized working tree.
Later local documentation/status changes do not rewrite it. Remote snapshots
remain in `<REMOTE_WORKDIR>/backups/`; no unattended process is running.

Next: register new task sources and independent oracles, certify the candidate
sandbox, select a fixed feasible model/serving configuration, and freeze the
scientific execution lock before generation. The bootstrap inventory is not
a certification of candidate isolation or a scientific result. Scoped Git
attributes now preserve Phase 17 file bytes through checkout; older phase
artifact hashes were not modified.

## Source preparation started

Registered 923 candidates outside the 400-task A0 lock, verifying source hashes
and fixing review order. First five contracts: four bounded oracle cross-checks,
one contract hold (`solve_for_x`), zero scientifically eligible tasks. See
[source review](docs/SOURCE_REVIEW_V1.md). Fresh history/semantic review, case
splits and sandbox evidence remain pending. No model output was generated.

One remote inspection found no torch/transformers/vLLM package reported by
default Python and no model directory reported at the default Hugging Face
cache path; other environments have not been fully inventoried. Model setup
remains pending. Progress checks occur at batch boundaries, not continuously.
