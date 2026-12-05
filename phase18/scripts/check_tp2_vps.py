"""Read-only final serving inspection over pinned, password-authenticated SSH."""

import argparse
import getpass
import json
from pathlib import Path

import paramiko
from deploy_gpu_vps import PinnedKey


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('refusing overwrite')
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(PinnedKey('p/KKeZfMqKOPJt4doMIzDR6qRIDxreMT0cNtdxNw55Y'))
    password = getpass.getpass('GPU VPS password: ')
    commands = {
        'utc_time': 'date -u +%Y-%m-%dT%H:%M:%SZ',
        'gpu': 'nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader',
        'container': "docker inspect --format '{{.Id}} {{.State.Status}} {{.Config.Image}}' p18-qwen-coder7b-tp2-v2",
        'listener': 'ss -ltn sport = :18018',
        'models': 'curl --fail --silent --max-time 15 http://127.0.0.1:18018/v1/models',
    }
    results = {}
    try:
        client.connect('108.61.187.217', username='root', password=password,
                       look_for_keys=False, allow_agent=False, timeout=20, auth_timeout=20)
        del password
        for name, command in commands.items():
            stdin, stdout, stderr = client.exec_command(command, timeout=30)
            stdin.close()
            results[name] = {'stdout': stdout.read().decode(), 'stderr': stderr.read().decode(),
                             'exit_code': stdout.channel.recv_exit_status()}
        if any(value['exit_code'] for value in results.values()):
            raise ValueError('inspection command failed: ' + json.dumps(results))
        with args.output.open('x', encoding='utf-8', newline='\n') as stream:
            json.dump(results, stream, indent=2)
            stream.write('\n')
        print(json.dumps(results))
    finally:
        client.close()


if __name__ == '__main__':
    main()
