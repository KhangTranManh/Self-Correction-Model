# Phase 17 — verifier feedback versus blind retry

**Status: definition deployed and backup smoke verified, 2026-11-21.** Compare
blind retry, wrong-only feedback and a concrete verifier counterexample at
matched generation budgets. No scientific task pool is frozen and no model
inference or training has run in this phase.

Current CPU readiness: [v2 report](results/readiness_v2.json), with
[qualification evidence and remaining gaps](docs/PROBLEM_QUALIFICATION_V2.md).
All 30 tasks remain pending full history clearance; 0/30 are approved.

Phases 7–8 motivate the blind-retry baseline. Phase 16 produced bounded
single-task corrections but no independent transfer result. Phase 17 tests
the value of feedback on the current task; it does not claim learning across
tasks or update model weights.

| Path | Contents |
|---|---|
| `docs/PROTOCOL.md` | Prospective development design, arms, outcomes and freeze gates |
| `docs/REMOTE_AND_BACKUP.md` | remote deployment, checkpoints and verified local recovery |
| `configs/pilot_v1.json` | Exact proposed budgets and readiness gates |
| `RUN_STATUS.md` | Decisions and execution record |
| `scripts/host_preflight.py` | Read-only machine inventory saved as a new result |
| `scripts/evidence_bundle.py` | Create, verify and safely restore hashed evidence archives |
| `tests/` | Backup integrity and restore-path checks |
| `data/` | Source registry and later frozen task manifests |
| `results/` | Downloaded preflight and later compact research evidence |

Remote work lives under `<REMOTE_WORKDIR>`; local copies under `D:/AGI`.
Credentials are supplied interactively and are not part of any artifact.
Remote disk alone is not a backup: verify a downloaded snapshot before calling
a batch locally archived. See the backup runbook for the exact procedure.

The [bootstrap preflight](results/bootstrap_v1/preflight.json) records two A16
GPUs and Docker availability. Its two-file snapshot was downloaded, hash-checked
and restored locally; all four backup tests passed on both hosts. Scientific
data, model identity and sandbox certification remain pending.

See [publication provenance](docs/PUBLICATION.md): bootstrap evidence is a
redacted public projection, not an exact-byte private archive restore.
