"""Ephemeral SSH transport. No credentials, address or host keys persisted."""
import argparse
import getpass
import json
from pathlib import Path
import shlex
import time
import paramiko
from deploy_gpu_vps import PinnedKey
from qwen_run_support import check_vllm_generation_config, upload_qwen_files

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', required=True)
    parser.add_argument('--fingerprint', required=True)
    parser.add_argument('--action', choices=['bootstrap', 'run', 'recover', 'status'], required=True)
    args = parser.parse_args()
    out = ROOT / 'outputs/phase18/axes_run_v1'
    out.mkdir(parents=True, exist_ok=True)
    remote = '/opt/p18-axes-v1'
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(PinnedKey(args.fingerprint))
    password = getpass.getpass('GPU VPS password: ')
    try:
        client.connect(args.host, username='root', password=password, timeout=20, auth_timeout=20,
                       look_for_keys=False, allow_agent=False)
        del password
        sftp = client.open_sftp()
        if args.action == 'bootstrap':
            try:
                sftp.stat(remote)
            except FileNotFoundError:
                sftp.mkdir(remote, mode=0o700)
            else:
                raise ValueError('remote root exists; inspect before repeating')
            sftp.put(str(ROOT / 'phase18/deployment/bootstrap_axes.py'), remote + '/bootstrap_axes.py')
            stdin, stdout, stderr = client.exec_command('python3 -u ' + remote + '/bootstrap_axes.py --root ' + remote, timeout=3900)
            stdin.close()
            for line in iter(stdout.readline, ''):
                print(line.rstrip(), flush=True)
            errors = stderr.read().decode()
            code = stdout.channel.recv_exit_status()
            for name in ('intent.json', 'deployment.json', 'model_files.json', 'image_pull.log', 'model_download.log'):
                try:
                    if not (out / name).exists():
                        sftp.get(remote + '/' + name, str(out / name))
                except FileNotFoundError:
                    pass
            if errors:
                print(errors[-4000:], flush=True)
            if code:
                raise RuntimeError('bootstrap exited ' + str(code))
        elif args.action == 'status':
            command = "nvidia-smi --query-gpu=index,name,memory.used,memory.free --format=csv,noheader; docker ps -a --format '{{.Names}} {{.Status}}'; tail -n 4 " + remote + '/run.log 2>/dev/null'
            _, stdout, stderr = client.exec_command(command, timeout=20)
            print(stdout.read().decode())
            print(stderr.read().decode())
        else:
            if args.action == 'run':
                with sftp.open(remote + '/deployment.json') as stream:
                    deployment = json.load(stream)
                check_vllm_generation_config(client, deployment['container_id'])
                for name in ('axes_plan.json', 'run_axes.py', 'sampling_guard.py', 'serving_evidence.py'):
                    try:
                        sftp.stat(remote + '/' + name)
                    except FileNotFoundError:
                        pass
                    else:
                        raise ValueError('run exists; use recover')
                sftp.put(str(out / 'axes_plan.json'), remote + '/axes_plan.json')
                upload_qwen_files(sftp, remote, 'run_axes.py')
                # Detached, one bounded runner; connection loss never triggers new model calls.
                launch = 'nohup python3 -u ' + remote + '/run_axes.py --root ' + remote + ' > ' + remote + '/run.log 2>&1 < /dev/null & echo $!'
                _, stdout, stderr = client.exec_command(launch, timeout=20)
                pid = stdout.read().decode().strip()
                if not pid.isdigit():
                    raise ValueError('runner PID unavailable')
                with (out / 'start_receipt.json').open('x', encoding='utf-8') as stream:
                    json.dump({'remote_pid': int(pid), 'model_call_budget': 100, 'no_automatic_retry': True}, stream)
                print('Bounded run started', flush=True)
            results = out / 'raw'
            results.mkdir(exist_ok=True)
            deadline = time.monotonic() + 4200
            while time.monotonic() < deadline:
                try:
                    names = sftp.listdir(remote + '/raw')
                except FileNotFoundError:
                    names = []
                new = 0
                for name in sorted(names):
                    if not name.endswith('.json') or Path(name).name != name or (results / name).exists():
                        continue
                    # Only atomic finalized files are downloaded.
                    sftp.get(remote + '/raw/' + name, str(results / name))
                    new += 1
                if new:
                    print(json.dumps({'downloaded_json_files': len(list(results.glob('*.json')))}), flush=True)
                if (results / 'completed.json').exists():
                    print('RUN_COMPLETE', flush=True)
                    break
                if (results / 'failed.json').exists():
                    raise RuntimeError('runner stopped; saved failure receipt, no retry')
                time.sleep(5)
            else:
                raise TimeoutError('monitor deadline; recover existing process instead of relaunching')
        sftp.close()
    finally:
        client.close()


if __name__ == '__main__':
    main()
