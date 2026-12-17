#!/usr/bin/env bash
set -euo pipefail

input=$1
output=$2
snapshot=$3
lens=$4
shift 4
phase_python=${PHASE_PYTHON:-python}
mkdir -p "$output"
exec 9>"$output/run.lock"
flock -n 9
trap 'rc=$?; printf "%s %s\n" "$(date -u +%FT%TZ)" "$rc" > "$output/status.pending"; mv "$output/status.pending" "$output/status"' EXIT
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

"$phase_python" -m phase21.collect_signal_followups --input "$input" --output "$output" \
  --snapshot "$snapshot" --lens "$lens" "$@" 2>&1 | tee -a "$output/collection.log"
(
  cd "$output"
  find . -type f \( -name 'pair-*.json' -o -name 'pair-*.npz' \) -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.pending
  mv SHA256SUMS.pending SHA256SUMS
  sha256sum -c --quiet SHA256SUMS
)
