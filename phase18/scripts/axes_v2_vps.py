"""Ephemeral SSH transport for axes v2. No credentials, address or host keys persisted.

Actions: bootstrap (deploy service), run (start bounded runner once), monitor (download
results of an existing run), status (GPU/container/runner tail), stop (remove container).
"""
import argparse
import getpass
import json
from pathlib import Path
import time

import paramiko
from deploy_gpu_vps import PinnedKey
from qwen_run_support import check_vllm_generation_config, upload_qwen_files

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'phase18/configs/axes_v2_gpu.json'
OUT = ROOT / 'outputs/phase18/axes_v2_run'
PREPARED = ROOT / 'outputs/phase18/axes_v2'


def stream(client, command, timeout):
    stdin, stdout, stderr = client.exec_command(command, timeout=timeout)
    stdin.close()
    for line in iter(stdout.readline, ''):
        print(line.rstrip(), flush=True)
    errors = stderr.read().decode()
    return stdout.channel.recv_exit_status(), errors


def exists(sftp, path):
    try:
        sftp.stat(path)
        return True
    except FileNotFoundError:
        return False


def monitor(sftp, remote, output, deadline_seconds):
    results = output / 'raw'
    results.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + deadline_seconds
    while time.monotonic() < deadline:
        names = sftp.listdir(remote + '/raw') if exists(sftp, remote + '/raw') else []
        new = 0
        for name in sorted(names):
            if name.endswith('.json') and Path(name).name == name and not (results / name).exists():
                sftp.get(remote + '/raw/' + name, str(results / name))  # only atomically renamed files
                new += 1
        if new:
            print(json.dumps({'downloaded': len(list(results.glob('*.json')))}), flush=True)
        if (results / 'completed.json').exists():
            print('RUN_COMPLETE', flush=True)
            return
        if any(results.glob('session_*.json')):
            raise RuntimeError('runner session ended before completion; inspect session receipt, no retry')
        time.sleep(10)
    raise TimeoutError('monitor deadline; use --action monitor again, never relaunch')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', required=True)
    parser.add_argument('--fingerprint', required=True)
    parser.add_argument('--action', choices=['bootstrap', 'run', 'monitor', 'status', 'stop'], required=True)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--config', type=Path, default=CONFIG, help='GPU config (e.g. configs/rerun_neutral_gpu.json)')
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    remote = config['runtime']['remote_root']
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(PinnedKey(args.fingerprint))
    password = getpass.getpass('GPU VPS password: ')
    try:
        client.connect(args.host, username='root', password=password, timeout=20, auth_timeout=20,
                       look_for_keys=False, allow_agent=False)
        del password
        sftp = client.open_sftp()
        if args.action == 'bootstrap':
            if exists(sftp, remote):
                raise ValueError('remote root exists; inspect before repeating')
            sftp.mkdir(remote, mode=0o700)
            sftp.put(str(args.config), remote + '/gpu_config.json')
            sftp.put(str(ROOT / 'phase18/deployment/bootstrap_axes_v2.py'), remote + '/bootstrap_axes_v2.py')
            code, errors = stream(client, 'python3 -u %s/bootstrap_axes_v2.py --root %s' % (remote, remote), 3900)
            for name in ('intent.json', 'deployment.json', 'model_files.json', 'image_pull.log', 'model_download.log'):
                if exists(sftp, remote + '/' + name) and not (output / name).exists():
                    sftp.get(remote + '/' + name, str(output / name))
            if errors:
                print(errors[-4000:], flush=True)
            if code:
                raise RuntimeError('bootstrap exited %d' % code)
        elif args.action == 'run':
            if exists(sftp, remote + '/axes_plan_v2.json') or exists(sftp, remote + '/raw'):
                raise ValueError('run already started; use --action monitor')
            with sftp.open(remote + '/deployment.json') as stream:
                deployment = json.load(stream)
            check_vllm_generation_config(client, deployment['container_id'])
            sftp.put(str(args.prepared / 'axes_plan_v2.json'), remote + '/axes_plan_v2.json')
            upload_qwen_files(sftp, remote, 'run_axes_v2.py')
            launch = ('nohup python3 -u {r}/run_axes_v2.py --root {r} > {r}/run.log 2>&1 < /dev/null & echo $!'
                      .format(r=remote))
            _, stdout, _ = client.exec_command(launch, timeout=20)
            pid = stdout.read().decode().strip()
            if not pid.isdigit():
                raise ValueError('runner PID unavailable')
            with (output / 'start_receipt.json').open('x', encoding='utf-8') as handle:
                json.dump({'remote_pid': int(pid), 'max_model_calls': config['budget']['max_model_calls'],
                           'automatic_retry': False}, handle)
            print('Bounded run started', flush=True)
            monitor(sftp, remote, output, config['budget']['max_wall_seconds'] + 600)
        elif args.action == 'monitor':
            monitor(sftp, remote, output, config['budget']['max_wall_seconds'] + 600)
        elif args.action == 'status':
            command = ("nvidia-smi --query-gpu=index,name,memory.used,memory.free --format=csv,noheader; "
                       "docker ps -a --format '{{.Names}} {{.Status}}'; tail -n 5 %s/run.log 2>/dev/null" % remote)
            _, stdout, stderr = client.exec_command(command, timeout=30)
            print(stdout.read().decode(), stderr.read().decode())
        else:
            code, errors = stream(client, 'docker rm --force ' + config['runtime']['container_name'], 60)
            print(errors, flush=True)
        sftp.close()
    finally:
        client.close()


if __name__ == '__main__':
    main()
