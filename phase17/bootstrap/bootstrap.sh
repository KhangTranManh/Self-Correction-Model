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
assert len(rows) == 1, 'require exactly one visible GPU'
driver, memory = rows[0].split(',')
assert tuple(map(int, driver.strip().split('.'))) >= (530,30,2), 'require Linux driver >=530.30.02; replace host, do not upgrade here'
assert int(memory) >= 22000, 'require 24 GB class or larger GPU'
PY
image=$(python3 -c "import json; print(json.load(open('phase17/bootstrap/runtime-image.json'))['image'])")
docker pull --platform linux/amd64 "$image"
docker run --rm --network none --entrypoint python3 "$image" -c '
import sys, importlib.metadata as m, torch
assert sys.version_info[:2] == (3,12)
assert m.version("vllm") == "0.6.6"
assert m.version("torch").split("+")[0] == "2.5.1"
assert torch.version.cuda == "12.1"
print(sys.version, m.version("vllm"), m.version("torch"), torch.version.cuda)
'
echo 'Environment verified; no model loaded; no inference authorized.'
