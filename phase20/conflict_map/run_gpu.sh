#!/usr/bin/env bash
set -euo pipefail

# Run from the parent of the conflict_map package, including when unpacked on the GPU host.
if (( $# < 2 )); then
    printf 'Usage: %s MANIFEST OUTPUT_DIR [runner options]\n' "$0" >&2
    exit 2
fi
manifest=$1
output_dir=$2
shift 2
python=${CONFLICT_MAP_PYTHON:-python}
mkdir -p -- "$output_dir"
exec 9>"$output_dir/.lock"
if ! flock -n 9; then
    printf 'A conflict-map process is already using %s\n' "$output_dir" >&2
    exit 1
fi

"$python" -m conflict_map.run --manifest "$manifest" --output-dir "$output_dir" "$@"
"$python" -m conflict_map.report --manifest "$manifest" --run-dir "$output_dir"
