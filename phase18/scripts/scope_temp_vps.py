"""Ephemeral SSH transport for the scope temperature sweep and logprob probe.

Actions: launch (upload plans, start logprob probe then the three bounded runs, once),
status, fetch (download raw results and logprobs). Reuses the running v2 serving
container and the unchanged v2 runner. Nothing about the host is persisted locally.
"""
import argparse
import getpass
import json
from pathlib import Path

import paramiko
from deploy_gpu_vps import PinnedKey
from qwen_run_support import check_vllm_generation_config, upload_qwen_files

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / 'outputs/phase18/scope_temp_v1'
REMOTE = '/opt/p18-scope-temp'
V2 = '/opt/p18-axes-v2'
CONTAINER = 'p18-axes-qwen-tp2-v2'
ORDER = ('t000', 't070', 't100')

DRIVER = '''set -u
cd {r}
# logprob probe runs afterwards via --action logprobs (serving rootfs is read-only)
for t in {order}; do
  python3 -u {r}/run_axes_v2.py --root {r}/$t > {r}/$t/run.log 2>&1 < /dev/null
done
echo done > {r}/DRIVER_DONE
'''


def run(client, command, timeout=120):
    _, stdout, stderr = client.exec_command(command, timeout=timeout)
    out, err = stdout.read().decode(), stderr.read().decode()
    return stdout.channel.recv_exit_status(), out, err


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', required=True)
    parser.add_argument('--fingerprint', required=True)
    parser.add_argument('--action', choices=['launch', 'status', 'logprobs', 'fetch'], required=True)
    args = parser.parse_args()
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(PinnedKey(args.fingerprint))
    password = getpass.getpass('GPU VPS password: ')
    try:
        client.connect(args.host, username='root', password=password, timeout=20, auth_timeout=20,
                       look_for_keys=False, allow_agent=False)
        del password
        sftp = client.open_sftp()
        if args.action == 'launch':
            code, _, _ = run(client, 'test -e ' + REMOTE)
            if code == 0:
                raise ValueError('remote root exists; use status/fetch, never relaunch')
            code, out, err = run(client, "docker inspect --format '{{.State.Running}}' " + CONTAINER)
            if out.strip() != 'true':
                raise RuntimeError('serving container not running: ' + err)
            check_vllm_generation_config(client, CONTAINER)
            sftp.mkdir(REMOTE, mode=0o700)
            for name in ORDER:
                sftp.mkdir(REMOTE + '/' + name)
                sftp.put(str(LOCAL / 'plans' / name / 'axes_plan_v2.json'), '%s/%s/axes_plan_v2.json' % (REMOTE, name))
                run(client, 'cp %s/deployment.json %s/%s/deployment.json' % (V2, REMOTE, name))
            upload_qwen_files(sftp, REMOTE, 'run_axes_v2.py', 'measure_scope_logprobs.py', profiles=True)
            with sftp.open(REMOTE + '/driver.sh', 'w') as stream:
                stream.write(DRIVER.format(r=REMOTE, v2=V2, c=CONTAINER, order=' '.join(ORDER)))
            code, out, err = run(client, 'nohup bash %s/driver.sh > %s/driver.log 2>&1 < /dev/null & echo $!' % (REMOTE, REMOTE))
            print(json.dumps({'driver_pid': out.strip(), 'note': 'single launch; no automatic retry'}))
        elif args.action == 'logprobs':
            check_vllm_generation_config(client, CONTAINER)
            # The serving container's rootfs is read-only, so run the tokenizer-side client in a
            # separate throwaway container of the same pinned image (CPU only, weights read-only).
            image = json.loads((ROOT / 'phase18/configs/axes_v2_gpu.json').read_text(encoding='utf-8'))['runtime']['image']
            code, _, _ = run(client, 'test -e %s/DRIVER_DONE && test ! -e %s/logprobs' % (REMOTE, REMOTE))
            if code:
                raise ValueError('runs not finished, or logprobs already exist')
            command = ('docker run --rm --network host --pid container:{container} -e HF_HUB_OFFLINE=1 '
                       '--mount type=bind,src={v2}/model,dst=/model,readonly '
                       '--mount type=bind,src={v2},dst=/v2,readonly --mount type=bind,src={r},dst=/work '
                       '--entrypoint python3 {img} /work/measure_scope_logprobs.py --plan /v2/axes_plan_v2.json '
                       '--raw /v2/raw --sampling-config /work/qwen_sampling.json '
                       '--out /work/logprobs > {r}/logprobs.log 2>&1; echo exit=$?'
                       ).format(v2=V2, r=REMOTE, img=image, container=CONTAINER)
            code, out, err = run(client, command, 1800)
            print(out, err[-2000:])
        elif args.action == 'status':
            command = ('cd %s; ls logprobs 2>/dev/null | wc -l; tail -n 2 logprobs.log; '
                       'for t in %s; do echo $t $(ls $t/raw 2>/dev/null | grep -c "_s[0-9].json$"); done; '
                       'ls DRIVER_DONE 2>/dev/null; tail -n 3 driver.log') % (REMOTE, ' '.join(ORDER))
            print(run(client, command)[1])
        else:
            code, out, err = run(client, 'cd %s && test -e DRIVER_DONE && tar -czf /tmp/p18_scope_temp.tgz '
                                 'logprobs logprobs.log t000/raw t070/raw t100/raw t000/run.log t070/run.log '
                                 't100/run.log && sha256sum /tmp/p18_scope_temp.tgz' % REMOTE, 300)
            if code:
                raise RuntimeError('not finished or archive failed: ' + err)
            print(out)
            LOCAL.mkdir(parents=True, exist_ok=True)
            sftp.get('/tmp/p18_scope_temp.tgz', str(LOCAL / 'remote_results.tgz'))
        sftp.close()
    finally:
        client.close()


if __name__ == '__main__':
    main()
