"""Deploy the pinned two-GPU vLLM service for axes v2 from gpu_config.json (VPS side)."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import urllib.request


def command(args):
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


def write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, sort_keys=True, indent=2)


def file_sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def check_gpus(hw):
    rows = command(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits']).strip().splitlines()
    if len(rows) != hw['gpu_count']:
        raise ValueError('expected %d GPUs, found %d' % (hw['gpu_count'], len(rows)))
    for row in rows:
        name, memory = [x.strip() for x in row.rsplit(',', 1)]
        if hw['gpu_model_substring'] not in name or int(memory) < hw['min_memory_mib_per_gpu']:
            raise ValueError('unsuitable GPU: ' + row)
    if hw['require_idle_gpus'] and command(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader']).strip():
        raise ValueError('existing GPU workload')
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    root = parser.parse_args().root.resolve()
    config = json.loads((root / 'gpu_config.json').read_text())
    rt, model, serving = config['runtime'], config['model'], config['serving']
    if str(root) != rt['remote_root'] or (root / 'intent.json').exists():
        raise ValueError('dedicated fresh deployment root required')
    gpus = check_gpus(config['hardware'])
    if 'nvidia' not in json.loads(command(['docker', 'info', '--format', '{{json .Runtimes}}'])):
        raise ValueError('NVIDIA runtime missing')
    write(root / 'intent.json', {'gpu_config_sha256': file_sha(root / 'gpu_config.json'),
        'gpu_inventory': gpus, 'training_performed': False})
    print('Pulling pinned vLLM image', flush=True)
    with (root / 'image_pull.log').open('x') as stream:
        subprocess.run(['docker', 'pull', rt['image']], stdout=stream, stderr=subprocess.STDOUT, check=True)
    weights = root / 'model'
    weights.mkdir(exist_ok=True)
    download = ('from huggingface_hub import snapshot_download; snapshot_download(repo_id=' + repr(model['model_id'])
        + ',revision=' + repr(model['revision']) + ',local_dir="/model",allow_patterns=["*.json","*.safetensors","*.txt","*.model"],max_workers=4)')
    print('Downloading pinned model revision', flush=True)
    with (root / 'model_download.log').open('x') as stream:
        subprocess.run(['docker', 'run', '--rm', '--entrypoint', 'python3', '-e', 'HF_HUB_DISABLE_XET=1',
            '--mount', 'type=bind,src=' + str(weights) + ',dst=/model', rt['image'], '-c', download],
            stdout=stream, stderr=subprocess.STDOUT, check=True)
    hashes = {p.name: file_sha(p) for p in sorted(weights.iterdir()) if p.is_file()}
    write(root / 'model_files.json', {'revision': model['revision'], 'files': hashes})
    if hashes != model['expected_file_sha256']:
        raise ValueError('model files differ from the pinned manifest; not serving')
    launch = ['docker', 'run', '-d', '--name', rt['container_name'], '--gpus', 'all', '--network', 'host',
        '--read-only', '--shm-size', '8g', '--tmpfs', '/tmp:rw,exec,nosuid,size=4g']
    for env in rt['environment']:
        launch += ['-e', env]
    launch += ['--mount', 'type=bind,src=' + str(weights) + ',dst=/model,readonly', '--entrypoint', 'python3',
        rt['image'], '-m', 'vllm.entrypoints.openai.api_server', '--model', '/model', '--generation-config', 'vllm',
        '--served-model-name', model['served_model_name'], '--host', serving['host'], '--port', str(serving['port']),
        '--tensor-parallel-size', str(serving['tensor_parallel_size']), '--dtype', serving['dtype'],
        '--max-model-len', str(serving['max_model_len']), '--max-num-seqs', str(serving['max_num_seqs']),
        '--gpu-memory-utilization', str(serving['gpu_memory_utilization']), '--disable-log-requests']
    if serving['enforce_eager']:
        launch.append('--enforce-eager')
    cid = command(launch).strip()
    write(root / 'deployment.json', {'container_id': cid, 'container_name': rt['container_name'],
        'gpu_config_sha256': file_sha(root / 'gpu_config.json'),
        'weights_manifest_sha256': file_sha(root / 'model_files.json'),
        'listen': '%s:%d' % (serving['host'], serving['port']), 'generation_config': 'vllm',
        'training_performed': False})
    print('Serving container started', flush=True)
    deadline = time.monotonic() + serving['health_deadline_seconds']
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen('http://%s:%d/health' % (serving['host'], serving['port']), timeout=3) as r:
                if r.status == 200:
                    print('SERVICE_HEALTHY', flush=True)
                    return
        except (OSError, TimeoutError):
            pass
        if command(['docker', 'inspect', '--format', '{{.State.Running}}', rt['container_name']]).strip() != 'true':
            raise RuntimeError('serving stopped; inspect logs before retry')
        time.sleep(5)
    raise TimeoutError('serving health deadline')


if __name__ == '__main__':
    main()
