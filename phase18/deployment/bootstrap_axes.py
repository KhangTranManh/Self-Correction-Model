"""Rebuild the pinned two-GPU runtime for the axes run on a fresh VPS."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import urllib.request

MODEL = 'Qwen/Qwen2.5-Coder-7B-Instruct'
REVISION = 'c03e6d358207e414f1eca0bb1891e29f1db0e242'
IMAGE = 'vllm/vllm-openai@sha256:6cf9808ca8810fc6c3fd0451c2e7784fb224590d81f7db338e7eaf3c02a33d33'
NAME = 'p18-axes-qwen-tp2-v1'


def command(args):
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


def write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, sort_keys=True, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    root = parser.parse_args().root.resolve()
    if root.parent != Path('/opt') or (root / 'intent.json').exists():
        raise ValueError('dedicated fresh deployment root required')
    root.mkdir(exist_ok=True)
    gpu = command(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'])
    if len(gpu.strip().splitlines()) != 2 or any('A16' not in r for r in gpu.strip().splitlines()):
        raise ValueError('requires two A16 GPUs')
    if command(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader']).strip():
        raise ValueError('existing GPU workload')
    if 'nvidia' not in json.loads(command(['docker', 'info', '--format', '{{json .Runtimes}}'])):
        raise ValueError('NVIDIA runtime missing')
    write(root / 'intent.json', {'model_id': MODEL, 'model_revision': REVISION,
        'image_digest': IMAGE, 'gpu_inventory': gpu, 'tensor_parallel_size': 2,
        'dtype': 'half', 'training_performed': False})
    print('Pulling pinned vLLM image', flush=True)
    with (root / 'image_pull.log').open('x') as stream:
        subprocess.run(['docker', 'pull', IMAGE], stdout=stream, stderr=subprocess.STDOUT, check=True)
    weights = root / 'model'
    weights.mkdir(exist_ok=True)
    download = ('from huggingface_hub import snapshot_download; snapshot_download(repo_id=' + repr(MODEL)
        + ',revision=' + repr(REVISION) + ',local_dir="/model",allow_patterns=["*.json","*.safetensors","*.txt","*.model"],max_workers=4)')
    print('Downloading identical pinned model revision', flush=True)
    with (root / 'model_download.log').open('x') as stream:
        subprocess.run(['docker', 'run', '--rm', '--entrypoint', 'python3', '-e', 'HF_HUB_DISABLE_XET=1',
            '--mount', 'type=bind,src=' + str(weights) + ',dst=/model', IMAGE, '-c', download],
            stdout=stream, stderr=subprocess.STDOUT, check=True)
    hashes = {}
    for path in sorted(weights.iterdir()):
        if path.is_file():
            h = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    h.update(block)
            hashes[path.name] = h.hexdigest()
    if not any(name.endswith('.safetensors') for name in hashes):
        raise ValueError('missing weights')
    write(root / 'model_files.json', {'revision': REVISION, 'files': hashes})
    launch = ['docker', 'run', '-d', '--name', NAME, '--gpus', 'all', '--network', 'host',
        '--read-only', '--shm-size', '8g', '--tmpfs', '/tmp:rw,exec,nosuid,size=4g']
    for env in ['HF_HOME=/tmp/hf', 'XDG_CACHE_HOME=/tmp/cache', 'VLLM_CACHE_ROOT=/tmp/vllm',
                'VLLM_USE_V1=0', 'VLLM_NO_USAGE_STATS=1', 'DO_NOT_TRACK=1',
                'TRITON_CACHE_DIR=/tmp/triton', 'TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor', 'CUDA_CACHE_PATH=/tmp/cuda']:
        launch += ['-e', env]
    launch += ['--mount', 'type=bind,src=' + str(weights) + ',dst=/model,readonly', '--entrypoint', 'python3',
        IMAGE, '-m', 'vllm.entrypoints.openai.api_server', '--model', '/model', '--generation-config', 'vllm',
        '--served-model-name', 'p18-qwen-coder7b', '--host', '127.0.0.1', '--port', '18018',
        '--tensor-parallel-size', '2', '--dtype', 'half', '--max-model-len', '8192',
        '--max-num-seqs', '1', '--gpu-memory-utilization', '.85', '--enforce-eager', '--disable-log-requests']
    cid = command(launch).strip()
    write(root / 'deployment.json', {'container_id': cid, 'container_name': NAME,
        'model_id': MODEL, 'model_revision': REVISION, 'image_digest': IMAGE,
        'tensor_parallel_size': 2, 'dtype': 'half', 'listen': '127.0.0.1:18018',
        'weights_manifest_sha256': hashlib.sha256((root / 'model_files.json').read_bytes()).hexdigest(),
        'generation_config': 'vllm', 'training_performed': False})
    print('Serving container started', flush=True)
    for index in range(120):
        try:
            with urllib.request.urlopen('http://127.0.0.1:18018/health', timeout=3) as response:
                if response.status == 200:
                    print('SERVICE_HEALTHY', flush=True)
                    return
        except (OSError, TimeoutError):
            pass
        if command(['docker', 'inspect', '--format', '{{.State.Running}}', NAME]).strip() != 'true':
            raise RuntimeError('serving stopped; inspect logs before retry')
        if index % 6 == 0:
            print('Waiting for model load', flush=True)
        time.sleep(5)
    raise TimeoutError('serving health deadline')


if __name__ == '__main__':
    main()
