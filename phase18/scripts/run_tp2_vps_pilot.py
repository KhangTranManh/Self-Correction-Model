"""Send prompt-only pilot to the GPU host; download every completion immediately."""

import argparse
import getpass
import hashlib
import json
from pathlib import Path
import shlex

import paramiko

from deploy_gpu_vps import PinnedKey
from prepare_pilot100 import dataset

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', required=True)
    parser.add_argument('--fingerprint', required=True)
    parser.add_argument('--remote-root', default='/opt/p18-qwen-coder7b-tp2-v1')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if (args.output / 'pilot_start_intent.json').exists():
        raise ValueError('local pilot attempt exists; inspect and recover, do not repeat')
    frozen_path = ROOT / 'outputs/phase18/pilot100_v1/coordinator/contracts_v1.json'
    frozen = json.loads(frozen_path.read_text(encoding='utf-8'))
    if frozen != dataset():
        raise ValueError('frozen pilot source changed')
    plan = {'source_manifest_sha256': sha(frozen_path), 'tasks': [
        {key: task[key] for key in ('task_id', 'contract_A', 'contract_B_delta')} for task in frozen['tasks']]}
    args.output.mkdir(parents=True, exist_ok=True)
    plan_path = args.output / 'pilot_prompts.json'
    with plan_path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(plan, stream, indent=2, sort_keys=True)
        stream.write('\n')
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(PinnedKey(args.fingerprint))
    password = getpass.getpass('GPU VPS password: ')
    try:
        client.connect(args.host, username='root', password=password, timeout=20, auth_timeout=20,
                       look_for_keys=False, allow_agent=False)
        del password
        sftp = client.open_sftp()
        for name in ('run_tp2_pilot.py', 'pilot_prompts.json'):
            path = args.remote_root + '/' + name
            try:
                sftp.stat(path)
            except FileNotFoundError:
                pass
            else:
                raise ValueError('remote pilot source already exists; inspect before repeat')
        source = ROOT / 'phase18/deployment/run_tp2_pilot.py'
        sftp.put(str(source), args.remote_root + '/run_tp2_pilot.py')
        sftp.put(str(plan_path), args.remote_root + '/pilot_prompts.json')
        with (args.output / 'pilot_start_intent.json').open('x', encoding='utf-8') as stream:
            json.dump({'prompt_plan_sha256': sha(plan_path), 'runner_sha256': sha(source),
                       'max_calls': 200, 'no_automatic_retry': True}, stream, indent=2)
        stdin, stdout, stderr = client.exec_command('python3 -u ' + shlex.quote(args.remote_root + '/run_tp2_pilot.py')
                                                   + ' --root ' + shlex.quote(args.remote_root), timeout=3900)
        stdin.close()
        local_results = args.output / 'pilot_results'
        local_results.mkdir(exist_ok=True)
        for line in iter(stdout.readline, ''):
            print(line.rstrip(), flush=True)
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if 'saved' in event:
                name = event['saved']
                if Path(name).name != name:
                    raise ValueError('invalid result filename')
                for filename in (name, name.replace('.json', '.attempt.json')):
                    target = local_results / filename
                    if target.exists():
                        raise ValueError('local result already exists')
                    sftp.get(args.remote_root + '/pilot_results/' + filename, str(target))
                manifest_target = local_results / 'run_manifest.json'
                if not manifest_target.exists():
                    sftp.get(args.remote_root + '/pilot_results/run_manifest.json', str(manifest_target))
        errors = stderr.read().decode()
        code = stdout.channel.recv_exit_status()
        if errors:
            print(errors[-4000:], flush=True)
        if code == 0:
            sftp.get(args.remote_root + '/pilot_results/completed.json', str(local_results / 'completed.json'))
        sftp.close()
        print(json.dumps({'remote_exit_status': code, 'downloaded_results': len(list(local_results.glob('*.json')))}))
        if code:
            raise SystemExit(code)
    finally:
        client.close()


if __name__ == '__main__':
    main()
