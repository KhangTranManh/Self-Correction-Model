# Phase 17 remote execution and evidence retention

remote host: `<SSH_USER>@<REMOTE_HOST>`. No password, private key, environment dump
or service authorization header belongs in this repository or run evidence.
Use interactive SSH/SCP authentication or an explicitly configured SSH agent.

Remote layout:

```text
<REMOTE_WORKDIR>/
  deployments/bootstrap_v1/phase17/   # versioned scripts/config/docs
  runs/bootstrap_v1/                 # host preflight evidence only
  runs/<scientific-run-id>/          # later task/arm outputs and checkpoints
  backups/<snapshot-id>.tar.gz       # immutable evidence snapshots
```

Deploy only the Phase 17 package; do not copy old phase data or local secrets.
Do not overwrite an existing deployment/run. Before a scientific run, hash
and lock the deployment's code, prompt/config and task manifests. No model
service is installed or launched by this bootstrap.

## Checkpoint and local recovery

Run `scripts/evidence_bundle.py create RUN_DIR ARCHIVE` to snapshot a quiescent
checkpoint. It includes regular files under the dedicated run directory,
rejects symlinks and credential-like filenames, records byte lengths/SHA-256,
and verifies the archive before returning success. It never deletes source
data. Snapshot names must be unique; existing targets are rejected.

Download each remote archive with SCP into
`outputs/phase17_backups/<snapshot-id>.tar.gz`. Then run:

```powershell
scp <SSH_USER>@<REMOTE_HOST>:<REMOTE_WORKDIR>/backups/bootstrap_v1.tar.gz outputs/phase17_backups/bootstrap_v1.tar.gz
.\.venv-verify310\Scripts\python.exe -B phase17/scripts/evidence_bundle.py verify outputs/phase17_backups/bootstrap_v1.tar.gz
.\.venv-verify310\Scripts\python.exe -B phase17/scripts/evidence_bundle.py restore outputs/phase17_backups/bootstrap_v1.tar.gz phase17/results/bootstrap_v1
```

Restore requires a nonexistent destination, verifies the complete member list
and all hashes before writing, and rejects traversal, duplicates and links.
Preserve both the archive and restored compact evidence. Raw large future
runs may remain in gitignored local `outputs/`, with their archive manifests
and summaries committed under `results/`. Local disk and remote disk are two
copies, not geographically independent archival storage; an additional user
backup is appropriate before retiring both machines.

Never mark a batch archived merely because the remote archive exists. Record
the verified local archive path and hash in run status. The coordinator must
enforce the five-task sync boundary; these utilities do not schedule uploads
or keep a remote machine running after this session ends.
