"""Ephemeral SSH transport for the per-head knockout run (head_knockout_v1.py).

Stops (does not remove) the vLLM serving container to free both GPUs, runs the analysis
once in a throwaway container of the same pinned image with the hash-verified weights
mounted read-only, and downloads the JSON summary. Nothing about the host is persisted.
"""
import argparse
import getpass
import json
from pathlib import Path

import paramiko
from deploy_gpu_vps import PinnedKey

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'phase18/configs/axes_v2_gpu.json'
LOCAL = ROOT / 'outputs/phase18/head_knockout_v1'
REMOTE = '/opt/p18-head-knockout'
V2 = '/opt/p18-axes-v2'


def run(client, command, timeout=120):
    _, stdout, stderr = client.exec_command(command, timeout=timeout)
    out, err = stdout.read().decode(), stderr.read().decode()
    return stdout.channel.recv_exit_status(), out, err


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', required=True)
    parser.add_argument('--fingerprint', required=True)
    parser.add_argument('--action', choices=['launch', 'status', 'fetch'], required=True)
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(PinnedKey(args.fingerprint))
    password = getpass.getpass('GPU VPS password: ')
    try:
        client.connect(args.host, username='root', password=password, timeout=20, auth_timeout=20,
                       look_for_keys=False, allow_agent=False)
        del password
        sftp = client.open_sftp()
        if args.action == 'launch':
            if run(client, 'test -e ' + REMOTE)[0] == 0:
                raise ValueError('remote root exists; use status/fetch, never relaunch')
            sftp.mkdir(REMOTE, mode=0o700)
            for name in ('layer_scope_v1.py', 'head_knockout_v1.py'):
                sftp.put(str(ROOT / 'phase18/deployment' / name), REMOTE + '/' + name)
            sftp.put(str(ROOT / 'outputs/phase18/axes_v2/axes_plan_v2.json'), REMOTE + '/axes_plan_v2.json')
            sftp.mkdir(REMOTE + '/raw')
            for path in sorted((ROOT / 'outputs/phase18/axes_v2_run/raw').glob('given_scope_*_L[12]_s[0-9].json')):
                sftp.put(str(path), REMOTE + '/raw/' + path.name)
            script = ('set -u\ndocker stop {c} > {r}/stop.log 2>&1\n'
                      'docker run --rm --gpus all --network none --ipc host -e HF_HUB_OFFLINE=1 '
                      '-e PYTHONUNBUFFERED=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --mount type=bind,src={v2}/model,dst=/model,readonly '
                      '--mount type=bind,src={r},dst=/work --entrypoint python3 {img} /work/head_knockout_v1.py '
                      '--plan /work/axes_plan_v2.json --raw /work/raw --out /work/result > {r}/layer.log 2>&1\n'
                      'echo $? > {r}/EXIT_CODE\n').format(c=config['runtime']['container_name'], r=REMOTE, v2=V2,
                                                          img=config['runtime']['image'])
            with sftp.open(REMOTE + '/driver.sh', 'w') as stream:
                stream.write(script)
            print(run(client, 'nohup bash %s/driver.sh > /dev/null 2>&1 < /dev/null & echo started' % REMOTE)[1])
        elif args.action == 'status':
            print(run(client, 'cd %s; cat EXIT_CODE 2>/dev/null; tail -n 4 layer.log; nvidia-smi --query-gpu='
                              'index,memory.used --format=csv,noheader' % REMOTE)[1])
        else:
            code, out, err = run(client, 'cd %s && test "$(cat EXIT_CODE)" = 0 && tar -czf /tmp/p18_layer.tgz result layer.log '
                                         '&& sha256sum /tmp/p18_layer.tgz' % REMOTE, 300)
            if code:
                raise RuntimeError('analysis not finished successfully: ' + out + err)
            print(out)
            LOCAL.mkdir(parents=True, exist_ok=True)
            sftp.get('/tmp/p18_layer.tgz', str(LOCAL / 'remote_heads.tgz'))
        sftp.close()
    finally:
        client.close()


if __name__ == '__main__':
    main()
