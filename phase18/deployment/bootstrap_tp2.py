"""Dedicated two-A16 serving bootstrap. Run on the authorized GPU host only."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import urllib.request

MODEL = 'Qwen/Qwen2.5-Coder-7B-Instruct'
IMAGE_TAG = 'vllm/vllm-openai:v0.8.5'
NAME = 'p18-qwen-coder7b-tp2-v1'
PORT = 18018


def command(args, **kwargs):
    return subprocess.run(args, check=True, text=True, **kwargs)


def write_new(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if root == Path('/') or root.parent != Path('/opt'):
        raise ValueError('dedicated /opt deployment root required')
    root.mkdir(exist_ok=True)
    receipt = root / 'deployment.json'
    if receipt.exists():
        raise ValueError('deployment receipt exists; inspect rather than repeat bootstrap')
    gpu = command(['nvidia-smi', '--query-gpu=name,memory.total,memory.free', '--format=csv,noheader'], capture_output=True).stdout
    rows = gpu.strip().splitlines()
    if len(rows) != 2 or any('A16' not in row for row in rows):
        raise ValueError('expected exactly two A16 devices')
    processes = command(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True).stdout.strip()
    if processes:
        raise ValueError('GPU workload already running; do not interfere')
    docker = json.loads(command(['docker', 'info', '--format', '{{json .Runtimes}}'], capture_output=True).stdout)
    if 'nvidia' not in docker:
        raise ValueError('NVIDIA container runtime is not installed; bootstrap will not modify host drivers')
    existing = command(['docker', 'ps', '-a', '--filter', 'name=^/' + NAME + '$', '--format', '{{.ID}}'], capture_output=True).stdout.strip()
    if existing:
        raise ValueError('dedicated container already exists; inspect before reuse')
    with urllib.request.urlopen('https://huggingface.co/api/models/' + MODEL, timeout=30) as response:
        model_info = json.load(response)
    revision = model_info['sha']
    if len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError('model revision is not an immutable SHA')
    write_new(root / 'intent.json', {'model_id': MODEL, 'revision': revision, 'image_tag': IMAGE_TAG,
        'tensor_parallel_size': 2, 'dtype': 'float16', 'max_model_len': 8192,
        'max_num_seqs': 1, 'gpu_memory_utilization': .85, 'listen': '127.0.0.1',
        'port': PORT, 'training': False, 'gpu_inventory': gpu})
    print('PREFLIGHT_OK; pulling dedicated runtime image', flush=True)
    with (root / 'image_pull.log').open('x') as log:
        command(['docker', 'pull', IMAGE_TAG], stdout=log, stderr=subprocess.STDOUT)
    image = json.loads(command(['docker', 'image', 'inspect', IMAGE_TAG], capture_output=True).stdout)[0]
    digest = image['RepoDigests'][0]
    print('IMAGE_PINNED ' + digest, flush=True)
    weights = root / 'model'
    weights.mkdir(exist_ok=True)
    download = ('from huggingface_hub import snapshot_download; '
        'snapshot_download(repo_id=' + repr(MODEL) + ',revision=' + repr(revision) +
        ',local_dir="/model",allow_patterns=["*.json","*.safetensors","*.txt","*.model"],max_workers=4); '
        'print("MODEL_DOWNLOAD_COMPLETE",flush=True)')
    print('Downloading pinned model ' + revision, flush=True)
    with (root / 'model_download.log').open('x') as log:
        command(['docker', 'run', '--rm', '--entrypoint', 'python3', '-e', 'HF_HUB_DISABLE_XET=1',
                 '--mount', 'type=bind,src=' + str(weights) + ',dst=/model', digest, '-c', download],
                stdout=log, stderr=subprocess.STDOUT)
    files = {}
    for path in sorted(weights.iterdir()):
        if path.is_file():
            h = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    h.update(block)
            files[path.name] = h.hexdigest()
    if not any(name.endswith('.safetensors') for name in files) or 'tokenizer_config.json' not in files:
        raise ValueError('model snapshot incomplete')
    write_new(root / 'model_files.json', {'model_id': MODEL, 'revision': revision, 'files': files})
    print('MODEL_HASHED; verifying container GPU access', flush=True)
    check = command(['docker', 'run', '--rm', '--gpus', 'all', '--entrypoint', 'python3', digest,
        '-c', 'import torch; assert torch.cuda.device_count()==2; print(torch.__version__,torch.cuda.get_device_name(0),torch.cuda.get_device_name(1))'], capture_output=True).stdout
    print(check.strip(), flush=True)
    container_id = command(['docker', 'run', '-d', '--name', NAME, '--gpus', 'all', '--network', 'host',
        '--read-only', '--shm-size', '8g', '--tmpfs', '/tmp:rw,exec,nosuid,size=4g',
        '-e', 'HF_HOME=/tmp/hf', '-e', 'XDG_CACHE_HOME=/tmp/cache', '-e', 'VLLM_CACHE_ROOT=/tmp/vllm',
        '-e', 'VLLM_USE_V1=0', '-e', 'VLLM_NO_USAGE_STATS=1', '-e', 'DO_NOT_TRACK=1',
        '--mount', 'type=bind,src=' + str(weights) + ',dst=/model,readonly',
        '--entrypoint', 'python3', digest, '-m', 'vllm.entrypoints.openai.api_server',
        '--model', '/model', '--generation-config', 'vllm', '--served-model-name', 'p18-qwen-coder7b',
        '--host', '127.0.0.1', '--port', str(PORT), '--tensor-parallel-size', '2',
        '--dtype', 'half', '--max-model-len', '8192', '--max-num-seqs', '1',
        '--gpu-memory-utilization', '.85', '--enforce-eager', '--disable-log-requests'], capture_output=True).stdout.strip()
    write_new(receipt, {'container_id': container_id, 'container_name': NAME, 'image_digest': digest,
        'image_config_id': image['Id'], 'model_id': MODEL, 'model_revision': revision,
        'cuda_probe': check.strip(), 'listen': '127.0.0.1', 'port': PORT,
        'tensor_parallel_size': 2, 'weights_manifest_sha256': hashlib.sha256((root / 'model_files.json').read_bytes()).hexdigest(),
        'generation_config': 'vllm', 'training_performed': False, 'model_requests_sent': 0})
    print('CONTAINER_STARTED ' + container_id, flush=True)
    for attempt in range(120):
        try:
            with urllib.request.urlopen('http://127.0.0.1:%d/health' % PORT, timeout=3) as response:
                if response.status == 200:
                    print('SERVICE_HEALTHY', flush=True)
                    return
        except (OSError, TimeoutError):
            pass
        state = command(['docker', 'inspect', '--format', '{{.State.Running}}', NAME], capture_output=True).stdout.strip()
        if state != 'true':
            print(command(['docker', 'logs', '--tail', '40', NAME], capture_output=True).stdout, flush=True)
            raise RuntimeError('dedicated serving container exited; no automatic replacement')
        if attempt % 6 == 0:
            print('Waiting for model load', flush=True)
        time.sleep(5)
    raise TimeoutError('model health timeout; inspect dedicated container without duplicate launch')


if __name__ == '__main__':
    main()
