#!/usr/bin/env bash
# Explicit later operator action only. No driver installs, weights, or inference.
set -euo pipefail
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]]
command -v docker >/dev/null
command -v python3 >/dev/null
command -v nvidia-smi >/dev/null
python3 - <<'PY'
import subprocess
rows = subprocess.check_output(['nvidia-smi','--query-gpu=driver_version,memory.total','--format=csv,noheader,nounits'],text=True).strip().splitlines()
if len(rows) != 1: raise SystemExit('require exactly one visible GPU')
driver, memory = rows[0].split(',')
if tuple(map(int, driver.strip().split('.'))) < (550,54,14): raise SystemExit('require Linux driver >=550.54.14; replace host')
if int(memory) < 45000: raise SystemExit('require 48 GB class operational GPU minimum')
PY
image=$(python3 -c "import json; print(json.load(open('phase17/bootstrap/runtime-image.json'))['image'])")
docker pull --platform linux/amd64 "$image"
docker run --rm --network none --read-only --entrypoint python3 \
  --mount "type=bind,src=$(pwd),dst=/p17,readonly" --workdir /p17 \
  "$image" phase17/scripts/gpu_environment.py
echo 'Environment verified; no model loaded; no inference authorized.'
