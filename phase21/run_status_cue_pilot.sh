#!/usr/bin/env bash
set -euo pipefail

run=$1
snapshot=$2
phase_module=${3:-phase21.status_cue_pilot}
phase_python=${PHASE_PYTHON:-python}
exec 9>"$run/run.lock"
flock -n 9
trap 'rc=$?; printf "%s %s\n" "$(date -u +%FT%TZ)" "$rc" > "$run/status.pending"; mv "$run/status.pending" "$run/status"' EXIT
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

{
  "$phase_python" -m "$phase_module" score --run "$run" --snapshot "$snapshot"
  "$phase_python" -m "$phase_module" report --run "$run"
} 2>&1 | tee -a "$run/run.log"
(
  cd "$run"
  sha256sum manifest.json report.json scores/*.json scores/*.jsonl > SHA256SUMS.pending
  mv SHA256SUMS.pending SHA256SUMS
  sha256sum -c --quiet SHA256SUMS
)
