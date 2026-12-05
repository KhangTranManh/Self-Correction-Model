"""Ephemeral SSH transport for the repetition-penalty control (prepare_scope_rp.py plans
and penalty_probe.py). Restarts the stopped v2 serving container (same pinned image,
weights and flags), waits for health, runs the probe once and each bounded plan once.
"""
import argparse
import getpass
from pathlib import Path

import paramiko
from deploy_gpu_vps import PinnedKey
from qwen_run_support import check_vllm_generation_config, upload_qwen_files

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / 'outputs/phase18/scope_temp_v1'
REMOTE = '/opt/p18-scope-rp'
V2 = '/opt/p18-axes-v2'
CONTAINER = 'p18-axes-qwen-tp2-v2'
PLANS = ('t000_rp100', 't070_rp100')

DRIVER = '''set -u
cd {r}
docker start {c} > start.log 2>&1
for i in $(seq 1 120); do curl -sf http://127.0.0.1:18018/health > /dev/null && break; sleep 5; done
curl -sf http://127.0.0.1:18018/health > /dev/null || {{ echo unhealthy > DRIVER_DONE; exit 1; }}
docker run --rm --network host --pid container:{c} -e HF_HUB_OFFLINE=1 --mount type=bind,src={v2}/model,dst=/model,readonly \\
  --mount type=bind,src={v2},dst=/v2,readonly --mount type=bind,src={r},dst=/work --entrypoint python3 {img} \\
  /work/penalty_probe.py --plan /v2/axes_plan_v2.json --raw /v2/raw --sampling-config /work/qwen_sampling.json \\
  --out /work/penalty_probe.json > probe.log 2>&1
for t in {plans}; do python3 -u {r}/run_axes_v2.py --root {r}/$t > {r}/$t/run.log 2>&1 < /dev/null; done
echo done > DRIVER_DONE
'''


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
    import json
    image = json.loads((ROOT / 'phase18/configs/axes_v2_gpu.json').read_text(encoding='utf-8'))['runtime']['image']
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
                raise ValueError('remote root exists; never relaunch')
            if run(client, 'docker ps -q | wc -l')[1].strip() != '0':
                raise RuntimeError('another container is running')
            check_vllm_generation_config(client, CONTAINER)
            sftp.mkdir(REMOTE, mode=0o700)
            for name in PLANS:
                sftp.mkdir(REMOTE + '/' + name)
                sftp.put(str(LOCAL / 'plans' / name / 'axes_plan_v2.json'), '%s/%s/axes_plan_v2.json' % (REMOTE, name))
                run(client, 'cp %s/deployment.json %s/%s/deployment.json' % (V2, REMOTE, name))
            upload_qwen_files(sftp, REMOTE, 'run_axes_v2.py', 'penalty_probe.py', 'layer_scope_v1.py', profiles=True)
            with sftp.open(REMOTE + '/driver.sh', 'w') as stream:
                stream.write(DRIVER.format(r=REMOTE, v2=V2, c=CONTAINER, img=image, plans=' '.join(PLANS)))
            print(run(client, 'nohup bash %s/driver.sh > %s/driver.log 2>&1 < /dev/null & echo started' % (REMOTE, REMOTE))[1])
        elif args.action == 'status':
            print(run(client, 'cd %s; cat DRIVER_DONE 2>/dev/null; tail -n 2 probe.log; for t in %s; do echo $t '
                              '$(ls $t/raw 2>/dev/null | grep -c "_s[0-9].json$"); done; tail -n 3 driver.log'
                      % (REMOTE, ' '.join(PLANS)))[1])
        else:
            code, out, err = run(client, 'cd %s && grep -q done DRIVER_DONE && tar -czf /tmp/p18_rp.tgz penalty_probe.json penalty_probe.provenance '
                                 'probe.log t000_rp100/raw t070_rp100/raw t000_rp100/run.log t070_rp100/run.log && '
                                 'sha256sum /tmp/p18_rp.tgz' % REMOTE, 300)
            if code:
                raise RuntimeError('not finished: ' + out + err)
            print(out)
            sftp.get('/tmp/p18_rp.tgz', str(LOCAL / 'remote_rp.tgz'))
        sftp.close()
    finally:
        client.close()


if __name__ == '__main__':
    main()
