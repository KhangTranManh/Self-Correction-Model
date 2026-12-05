"""Versioned cache-only launch amendment; preserve the failed container/evidence."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import urllib.request


def command(args):
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


def serving_command(previous):
    # Accept a historical command with no flag, or an already guarded command.
    flags = [i for i, arg in enumerate(previous) if arg == '--generation-config']
    if (any(arg.startswith(('--generation-config=', '--override-generation-config')) for arg in previous)
            or len(flags) > 1 or (flags and previous[flags[0] + 1:][:1] != ['vllm'])):
        raise ValueError('unexpected generation config in prior serving command')
    return previous if flags else [*previous, '--generation-config', 'vllm']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    prior_path = root / 'deployment.json'
    prior = json.loads(prior_path.read_text())
    old = json.loads(command(['docker', 'inspect', prior['container_id']]))[0]
    if old['State']['Running'] or old['Id'] != prior['container_id']:
        raise ValueError('prior container is still running or differs; do not replace')
    if command(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader']).strip():
        raise ValueError('GPU workload present')
    active = root / 'deployment_active.json'
    if active.exists():
        raise ValueError('active deployment already recorded')
    name = 'p18-qwen-coder7b-tp2-v2'
    if command(['docker', 'ps', '-a', '--filter', 'name=^/' + name + '$', '--format', '{{.ID}}']).strip():
        raise ValueError('v2 container already exists')
    environment = ['HF_HOME=/tmp/hf', 'XDG_CACHE_HOME=/tmp/cache', 'VLLM_CACHE_ROOT=/tmp/vllm',
        'VLLM_USE_V1=0', 'VLLM_NO_USAGE_STATS=1', 'DO_NOT_TRACK=1',
        'TRITON_CACHE_DIR=/tmp/triton', 'TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor',
        'CUDA_CACHE_PATH=/tmp/cuda']
    launch = ['docker', 'run', '-d', '--name', name, '--gpus', 'all', '--network', 'host',
        '--read-only', '--shm-size', '8g', '--tmpfs', '/tmp:rw,exec,nosuid,size=4g']
    for value in environment:
        launch += ['-e', value]
    launch += ['--mount', 'type=bind,src=' + str(root / 'model') + ',dst=/model,readonly',
               '--entrypoint', 'python3', prior['image_digest']] + serving_command(old['Config']['Cmd'])
    # The saved command includes the exact API server/model/TP2 arguments.
    if '--tensor-parallel-size' not in launch or '--read-only' not in launch:
        raise ValueError('required launch settings absent')
    container_id = command(launch).strip()
    receipt = dict(prior)
    receipt.update(container_id=container_id, container_name=name,
        prior_deployment_file_sha256=hashlib.sha256(prior_path.read_bytes()).hexdigest(),
        generation_config='vllm',
        amendment='Move caches into writable /tmp and launch with vLLM generation defaults.',
        repair_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with active.open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, sort_keys=True, indent=2)
        stream.write('\n')
    print('CACHE_AMENDMENT_CONTAINER_STARTED ' + container_id, flush=True)
    for index in range(120):
        try:
            with urllib.request.urlopen('http://127.0.0.1:18018/health', timeout=3) as response:
                if response.status == 200:
                    print('SERVICE_HEALTHY', flush=True)
                    print(command(['nvidia-smi', '--query-gpu=index,name,memory.used,memory.free', '--format=csv,noheader']), flush=True)
                    return
        except (OSError, TimeoutError):
            pass
        if command(['docker', 'inspect', '--format', '{{.State.Running}}', name]).strip() != 'true':
            raise RuntimeError('cache-amended engine exited; inspect logs before another change')
        if index % 6 == 0:
            print('Waiting for TP2 load/cache warmup', flush=True)
        time.sleep(5)
    raise TimeoutError('health deadline exceeded')


if __name__ == '__main__':
    main()
