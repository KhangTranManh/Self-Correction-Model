#!/usr/bin/env bash
set -euo pipefail

cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python=${PHASE19_PYTHON:-env/bin/python}
inputs=phase19-extension-inputs
results=phase19-extension-results
trajectory=two-clause-v2-results
v2_report_inputs=phase19-v2-report-inputs
report_dir=outputs/phase19/rule-extensions-v1
screening_audit=outputs/phase19/two-clause-rules-v2/neutral-screening.csv
status=phase19-autopilot.status
models=(pythia-6.9b pythia-12b)

exec 9>phase19-autopilot.lock
if ! flock -n 9; then
    printf '%s\n' 'A Phase 19 supervisor is already running.'
    exit 0
fi

record_status() {
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" > "$status.tmp"
    mv -- "$status.tmp" "$status"
    cat -- "$status"
}

on_exit() {
    local code=$?
    if ((code != 0)); then
        record_status "failed code=$code"
    fi
}
trap on_exit EXIT

if [[ ! -x $python || ! -d hf-cache || ! -r two-clause-v2-initial-gate.json || ! -d $inputs || ! -r $screening_audit ]]; then
    printf '%s\n' 'The Phase 19 environment, cached checkpoints, and frozen inputs are required.' >&2
    exit 2
fi

if [[ $# -gt 1 || ( $# -eq 1 && ! $1 =~ ^[1-9][0-9]*$ ) ]]; then
    printf '%s\n' 'Pass the PID of the existing development queue, if one is running.' >&2
    exit 2
fi
if [[ $# -eq 1 ]]; then
    existing_pid=$1
    while [[ -r /proc/$existing_pid/cmdline ]] && grep -aq 'resume_phase19_development\.sh\|run_phase19_extensions\.sh' "/proc/$existing_pid/cmdline"; do
        if [[ ! -e $status ]] || ! grep -Fq "waiting for existing queue PID $existing_pid" "$status"; then
            record_status "waiting for existing queue PID $existing_pid"
        fi
        sleep 15
    done
fi

export HF_HOME="$PWD/hf-home" HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1

accepted() {
    "$python" - "$@" <<'PY'
import json
import sys
from pathlib import Path

for specification in sys.argv[1:]:
    name, count = specification.rsplit(":", 1)
    try:
        score = json.loads(Path(name).read_text(encoding="utf-8"))
        if not score["batch_invariance"]["passed"] or len(score["rows"]) != int(count):
            sys.exit(1)
    except (OSError, KeyError, ValueError):
        sys.exit(1)
PY
}

retry() {
    local attempt
    for attempt in 1 2 3; do
        if "$@"; then
            return 0
        fi
        if ((attempt < 3)); then
            printf 'Attempt %s failed. Retrying in %s seconds.\n' "$attempt" "$((30 * attempt))" >&2
            sleep "$((30 * attempt))"
        fi
    done
    return 1
}

score() {
    retry "$python" -m phase19.v3_score_large --cache-dir hf-cache --batch-size 16 --offline "$@"
}

for model in "${models[@]}"; do
    out="$results/confirmation/$model-step143000"
    if ! accepted "$out/rule-binding-control.json:242" "$out/rule-binding.json:2576"; then
        record_status "running confirmation $model step143000"
        score --model "$model" --revision step143000 --suite rule-binding --output-dir "$out" \
            --manifest "$inputs/confirmation-evaluation.json" --rule-control-manifest "$inputs/confirmation-control.json"
    fi
    out="$results/switching/$model-step143000"
    if ! accepted "$out/rule-switching.json:1792" "$out/rule-switching-repeat1.json:256" "$out/rule-switching-repeat2.json:256"; then
        record_status "running rule switching $model step143000"
        score --model "$model" --revision step143000 --suite rule-switching --output-dir "$out" \
            --manifest "$inputs/switching-manifest.json"
    fi
done

development() {
    local model=$1 revision=$2 dtype=$3 out
    out="$trajectory/$model-$revision"
    if ! accepted "$out/rule-binding-control.json:912" "$out/rule-binding.json:1920"; then
        record_status "running development $model $revision"
        score --model "$model" --revision "$revision" --dtype "$dtype" --suite rule-binding --output-dir "$out" \
            --manifest two-clause-v2-evaluation.json --rule-control-manifest two-clause-v2-control.json \
            --gate-report two-clause-v2-initial-gate.json
    fi
}

development olmo2-7b stage1 bfloat16
development olmo2-7b base bfloat16
for step in 1000 4000 8000 16000 32000 64000 100000 143000; do
    for model in "${models[@]}"; do
        development "$model" "step$step" float16
    done
done

record_status 'writing and checking reports'
mkdir -p -- "$v2_report_inputs"
ln -sfn ../two-clause-v2-control.json "$v2_report_inputs/control-design.json"
ln -sfn ../two-clause-v2-evaluation.json "$v2_report_inputs/evaluation-manifest.json"
"$python" -m phase19.report_rule_extensions --input-dir "$inputs" --extension-results "$results" \
    --v2-dir "$v2_report_inputs" --trajectory-results "$trajectory" --output-dir "$report_dir"
"$python" - "$report_dir/extension-report.json" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if (len(report["confirmation"]["models"]) != 2 or len(report["switching"]["models"]) != 2
        or not report["development"]["complete"] or len(report["development"]["points"]) != 36):
    raise SystemExit("The report does not contain every planned result")
PY

tar -czf phase19-extensions-complete.tar.gz.tmp "$inputs" "$results" "$trajectory" "$report_dir" "$screening_audit" \
    phase19/rule_extension_protocol.md phase19/rule_extension_novelty.md two-clause-v2-control.json two-clause-v2-evaluation.json
mv -- phase19-extensions-complete.tar.gz.tmp phase19-extensions-complete.tar.gz
record_status 'complete phase19-extensions-complete.tar.gz'
