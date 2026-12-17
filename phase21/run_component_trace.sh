#!/usr/bin/env bash
set -euo pipefail

run=$1
clause=$2
snapshot=$3
phase_python=${PHASE_PYTHON:-python}
mkdir -p "$run"
exec 9>"$run/run.lock"
flock -n 9
trap 'rc=$?; printf "%s %s\n" "$(date -u +%FT%TZ)" "$rc" > "$run/status.pending"; mv "$run/status.pending" "$run/status"' EXIT
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

"$phase_python" -m phase21.component_trace --run "$run" --clause-run "$clause" --snapshot "$snapshot" 2>&1 | tee -a "$run/run.log"
(
  cd "$run"
  sha256sum pair-*.json pair-*.npz > SHA256SUMS.pending
  mv SHA256SUMS.pending SHA256SUMS
  sha256sum -c --quiet SHA256SUMS
)
