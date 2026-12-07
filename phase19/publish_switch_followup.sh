#!/usr/bin/env bash
set -euo pipefail

cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python=${PHASE19_PYTHON:-env/bin/python}
archive=phase19-switch-followup-results.tar.gz
report_dir=outputs/phase19/rule-extensions-v1
manifest=phase19-switch-followup-inputs/switch-controls-manifest.json
bundle=phase19-switch-followup-complete.tar.gz

until [[ -s $archive ]]; do
    state=$(systemctl show phase19-switch-followup.service -p ActiveState --value)
    if [[ $state == failed || $state == inactive ]]; then
        printf 'Switching queue exited before producing %s\n' "$archive" >&2
        exit 1
    fi
    sleep 15
done

"$python" -m phase19.report_rule_extensions --input-dir phase19-extension-inputs \
    --extension-results phase19-extension-results --v2-dir phase19-v2-report-inputs \
    --trajectory-results two-clause-v2-results --switch-controls-manifest "$manifest" \
    --switch-followup-results phase19-switch-followup-results --output-dir "$report_dir"
"$python" - "$report_dir/extension-report.json" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if not report["switch_followup"]["complete"] or len(report["switch_followup"]["runs"]) != 16:
    raise SystemExit("The switching report is missing a checkpoint")
PY

tar -chzf "$bundle.tmp" "$manifest" phase19-switch-followup-results "$report_dir" \
    outputs/phase19/two-clause-rules-v2/neutral-screening.csv phase19/README.md phase19/rule_extension_protocol.md \
    phase19/rule_extension_novelty.md phase19/switch_control_protocol.md
mv -- "$bundle.tmp" "$bundle"
printf '%s Verified all 16 switching checkpoints and wrote %s\n' "$(date -u +%FT%TZ)" "$bundle"
