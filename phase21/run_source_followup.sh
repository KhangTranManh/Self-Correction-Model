#!/usr/bin/env bash
set -euo pipefail

run=$1
snapshot=$2
phase_python=${PHASE_PYTHON:-python}
exec 9>"$run/run.lock"
flock -n 9
trap 'result=$?; printf "%s %s\n" "$(date -u +%FT%TZ)" "$result" > "$run/status.pending"; mv "$run/status.pending" "$run/status"' EXIT
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

"$phase_python" -m phase21.source_followup score --run "$run" --snapshot "$snapshot" 2>&1 | tee -a "$run/run.log"
(
  cd "$run"
  sha256sum manifest.json scores/*.json scores/*.jsonl > SHA256SUMS.pending
  mv SHA256SUMS.pending SHA256SUMS
  sha256sum -c --quiet SHA256SUMS
)
tar -czf "$run/evidence.tar.gz.pending" -C "$run" manifest.json scores SHA256SUMS run.log attempts.jsonl
mv "$run/evidence.tar.gz.pending" "$run/evidence.tar.gz"
sha256sum "$run/evidence.tar.gz"
