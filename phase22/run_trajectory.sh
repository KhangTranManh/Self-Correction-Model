#!/usr/bin/env bash
set -euo pipefail

run=$1
snapshot=$2
module=${3:-phase22.trajectory}
phase_python=${PHASE_PYTHON:-python}
exec 9>"$run/run.lock"
flock -n 9
trap 'rc=$?; printf "%s %s\n" "$(date -u +%FT%TZ)" "$rc" > "$run/status.pending"; mv "$run/status.pending" "$run/status"' EXIT
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

{
  "$phase_python" -m "$module" score --run "$run" --snapshot "$snapshot"
  "$phase_python" -m "$module" report --run "$run"
} 2>&1 | tee -a "$run/run.log"
(
  cd "$run"
  if [[ "$module" == phase22.branch_trace || "$module" == phase22.propagation ]]; then
    sha256sum manifest.json report.json scores/*.json scores/*.npz > SHA256SUMS.pending
  elif [[ "$module" == phase22.s19_signal || "$module" == phase22.discovery || "$module" == phase22.restoration || "$module" == phase22.pathway ]]; then
    sha256sum manifest.json report.json scores/*.json scores/*.jsonl > SHA256SUMS.pending
  else
    sha256sum manifest.json report.json replay-scores.json replay-scores.jsonl scores/*.json scores/*.jsonl > SHA256SUMS.pending
  fi
  mv SHA256SUMS.pending SHA256SUMS
  sha256sum -c --quiet SHA256SUMS
)
