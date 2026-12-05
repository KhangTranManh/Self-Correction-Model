"""Interactive password SSH deployment; secrets never saved or placed in argv."""

import argparse
import base64
import getpass
import hashlib
import json
from pathlib import Path
import shlex

import paramiko

ROOT = Path(__file__).resolve().parents[2]


class PinnedKey(paramiko.MissingHostKeyPolicy):
    def __init__(self, expected):
        self.expected = expected

    def missing_host_key(self, client, host, key):
        actual = base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip('=')
        if actual != self.expected:
            raise ValueError('SSH host key mismatch')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', required=True)
    parser.add_argument('--fingerprint', required=True)
    parser.add_argument('--remote-root', default='/opt/p18-qwen-coder7b-tp2-v1')
    parser.add_argument('--local-output', type=Path, required=True)
    parser.add_argument('--cache-repair', action='store_true')
    args = parser.parse_args()
    script_name = 'repair_tp2_cache.py' if args.cache_repair else 'bootstrap_tp2.py'
    source = ROOT / 'phase18/deployment' / script_name
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(PinnedKey(args.fingerprint))
    password = getpass.getpass('GPU VPS password: ')
    try:
        client.connect(args.host, username='root', password=password, look_for_keys=False,
                       allow_agent=False, timeout=20, auth_timeout=20)
        del password
        sftp = client.open_sftp()
        if args.cache_repair:
            sftp.stat(args.remote_root + '/deployment.json')
        else:
            try:
                sftp.stat(args.remote_root)
            except FileNotFoundError:
                sftp.mkdir(args.remote_root, mode=0o700)
            else:
                raise ValueError('remote root already exists; inspect before re-running deployment')
        target = args.remote_root + '/' + script_name
        try:
            sftp.stat(target)
        except FileNotFoundError:
            pass
        else:
            raise ValueError('deployment script already exists; refusing repeated launch')
        sftp.put(str(source), target)
        sftp.close()
        stdin, stdout, stderr = client.exec_command('python3 -u ' + shlex.quote(target) +
            ' --root ' + shlex.quote(args.remote_root), timeout=3600)
        stdin.close()
        for line in iter(stdout.readline, ''):
            print(line.rstrip(), flush=True)
        errors = stderr.read().decode()
        code = stdout.channel.recv_exit_status()
        args.local_output.mkdir(parents=True, exist_ok=True)
        sftp = client.open_sftp()
        names = ('deployment_active.json',) if args.cache_repair else ('intent.json', 'deployment.json', 'model_files.json', 'image_pull.log', 'model_download.log')
        for name in names:
            try:
                local = args.local_output / name
                if local.exists():
                    raise ValueError('local receipt already exists')
                sftp.get(args.remote_root + '/' + name, str(local))
            except FileNotFoundError:
                pass
        sftp.close()
        if errors:
            print(errors[-4000:], flush=True)
        print(json.dumps({'remote_exit_status': code, 'local_evidence': str(args.local_output)}), flush=True)
        if code:
            raise SystemExit(code)
    finally:
        client.close()


if __name__ == '__main__':
    main()
