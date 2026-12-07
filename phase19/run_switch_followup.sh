#!/usr/bin/env bash
set -euo pipefail

cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python=${PHASE19_PYTHON:-env/bin/python}
original=phase19-extension-inputs/switching-manifest.json
controls=phase19-switch-followup-inputs/switch-controls-manifest.json
prior_results=phase19-extension-results/switching
results=phase19-switch-followup-results
status=phase19-switch-followup.status

exec 9>phase19-switch-followup.lock
if ! flock -n 9; then
    exit 0
fi
export HF_HOME="$PWD/hf-home" HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1

record_status() {
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" > "$status.tmp"
    mv -- "$status.tmp" "$status"
    cat -- "$status"
}

on_exit() {
    local code=$?
    if ((code != 0)); then record_status "failed code=$code"; fi
}
trap on_exit EXIT

for model in pythia-6.9b pythia-12b; do
    name="$model-step143000"
    mkdir -p "$results/$name"
    for file in rule-switching.json rule-switching-repeat1.json rule-switching-repeat2.json; do
        source_file="$prior_results/$name/$file"
        if [[ ! -s $source_file ]]; then
            printf 'Missing prior accepted result %s\n' "$source_file" >&2
            exit 2
        fi
        if [[ ! -e $results/$name/$file ]]; then ln -s "$PWD/$source_file" "$results/$name/$file"; fi
    done
done

score() {
    local model=$1 step=$2 devices=$3 batch=$4 destination attempt
    destination="$results/$model-step$step"
    if [[ -s $destination/rule-switch-controls.json && -s $destination/rule-switching.json
          && -s $destination/rule-switching-repeat1.json && -s $destination/rule-switching-repeat2.json ]]; then
        return 0
    fi
    for attempt in 1 2 3; do
        printf 'SWITCH %s step%s attempt %s\n' "$model" "$step" "$attempt"
        if CUDA_VISIBLE_DEVICES="$devices" "$python" -m phase19.v3_score_large --model "$model" --revision "step$step" \
            --suite rule-switching --manifest "$original" --switch-controls-manifest "$controls" \
            --output-dir "$destination" --cache-dir hf-cache --batch-size "$batch" --offline; then
            printf 'SWITCH DONE %s step%s\n' "$model" "$step"
            return 0
        fi
        if ((attempt < 3)); then sleep "$((30 * attempt))"; fi
    done
    return 1
}

archive() {
    tar -chzf phase19-switch-followup-progress.tar.gz.tmp "$controls" "$results"
    mv -- phase19-switch-followup-progress.tar.gz.tmp phase19-switch-followup-progress.tar.gz
}

small_pair() {
    local first=$1 second=$2 pid_a pid_b failed=0
    record_status "running Pythia 6.9B at $first and $second"
    score pythia-6.9b "$first" 0 16 & pid_a=$!
    score pythia-6.9b "$second" 1 16 & pid_b=$!
    wait "$pid_a" || failed=1
    wait "$pid_b" || failed=1
    if ((failed)); then return 1; fi
    archive
}

large_checkpoint() {
    local step=$1 batch=16
    if ((step >= 100000)); then batch=1; fi
    record_status "running Pythia 12B at $step"
    score pythia-12b "$step" 0,1 "$batch"
    archive
}

small_pair 143000 1000
large_checkpoint 143000
small_pair 4000 8000
small_pair 16000 32000
small_pair 64000 100000
for step in 1000 4000 8000 16000 32000 64000 100000; do
    large_checkpoint "$step"
done

mv -- phase19-switch-followup-progress.tar.gz phase19-switch-followup-results.tar.gz
record_status 'complete phase19-switch-followup-results.tar.gz'
