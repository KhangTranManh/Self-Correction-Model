#!/usr/bin/env bash
set -euo pipefail

root="$(realpath "${1:?Pass the existing Vast study directory}")"
snapshot="$(realpath "${2:?Pass the pinned checkpoint snapshot}")"
python="${WINDOW_TRACE_PYTHON:-/venv/main/bin/python}"
code="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
base="$root/window-trace-v1"
mkdir -p "$base"

exec 9>"$base/run.lock"
flock -n 9
export PYTHONUNBUFFERED=1
export PYTHONPATH="$root/deps-py312:$code${PYTHONPATH:+:$PYTHONPATH}"
cd "$code"
manifest="$root/token-lens/lens-manifest.json"
common=(--manifest "$manifest" --snapshot "$snapshot" --runtime-lock "$root/a4"
        --reference "$root/token-lens/out")
layout="$root/attention-sources-v1/code/layout.json"

"$python" -m phase20.multi_signal_conflict.window_trace scan "${common[@]}" \
  --layout "$layout" --output "$base/scan"
"$python" -m phase20.multi_signal_conflict.window_trace_report select --manifest "$manifest" \
  --scan "$base/scan" --output "$base"
"$python" -m phase20.multi_signal_conflict.window_trace chain "${common[@]}" \
  --layout "$layout" --selection "$base/selection.json" --output "$base/chain"
"$python" -m phase20.multi_signal_conflict.window_trace tuned "${common[@]}" \
  --calibration "$root/calibration.json" --output "$base/tuned"

cd "$base"
find scan chain tuned selection.json -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.pending
mv SHA256SUMS.pending SHA256SUMS
printf '[%s] Block 9–20 trace complete\n' "$(date -u +%FT%TZ)"
