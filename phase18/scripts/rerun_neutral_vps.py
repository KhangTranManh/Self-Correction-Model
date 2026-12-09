"""Ephemeral SSH transport for the neutral-default rerun (docs/RERUN_NEUTRAL_PLAN.md).

Precondition: the server was deployed with configs/rerun_neutral_gpu.json via
`axes_v2_vps.py --config ... --action bootstrap` (root /opt/p18-rerun).
launch: upload frozen plans and unchanged runners, start one detached driver:
        step 0 check (abort on failure) -> axes v2 -> axes v1 -> TP2 pilot. Never relaunches.
status / fetch: progress, then download raw results only.
"""
import argparse
import getpass
import json
from pathlib import Path

import paramiko
from deploy_gpu_vps import PinnedKey

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/phase18/rerun_neutral_v1'
REMOTE = '/opt/p18-rerun'

DRIVER = '''set -u
cd {r}
python3 {r}/rerun_check.py --plan {r}/axes_plan_v2.json --completion {r}/check/given_scope_04_L2_s0.json \\
  --out {r}/check_result.json > {r}/check.log 2>&1 || {{ echo check_failed > DRIVER_DONE; exit 3; }}
python3 -u {r}/run_axes_v2.py --root {r} > {r}/run_v2.log 2>&1 < /dev/null
python3 -u {r}/v1/run_axes.py --root {r}/v1 > {r}/v1/run.log 2>&1 < /dev/null
python3 -u {r}/tp2/run_tp2_pilot.py --root {r}/tp2 > {r}/tp2/run.log 2>&1 < /dev/null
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
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(PinnedKey(args.fingerprint))
    password = getpass.getpass('GPU VPS password: ')
    try:
        client.connect(args.host, username='root', password=password, timeout=20, auth_timeout=20,
                       look_for_keys=False, allow_agent=False)
        del password
        sftp = client.open_sftp()
        if args.action == 'launch':
            if run(client, 'test -e %s/DRIVER_DONE -o -e %s/raw -o -e %s/v1' % (REMOTE, REMOTE, REMOTE))[0] == 0:
                raise ValueError('rerun already started; use status/fetch')
            deployment = json.loads(run(client, 'cat %s/deployment.json' % REMOTE)[1])
            gpu = json.loads(run(client, 'cat %s/gpu_config.json' % REMOTE)[1])
            if gpu['serving'].get('generation_config') != 'vllm':
                raise ValueError('server was not deployed with the neutral generation config')
            put = lambda local, remote: sftp.put(str(local), REMOTE + '/' + remote)  # noqa: E731
            put(ROOT / 'outputs/phase18/axes_v2/axes_plan_v2.json', 'axes_plan_v2.json')
            put(ROOT / 'phase18/deployment/run_axes_v2.py', 'run_axes_v2.py')
            put(ROOT / 'phase18/deployment/rerun_check.py', 'rerun_check.py')
            sftp.mkdir(REMOTE + '/check')
            put(ROOT / 'outputs/phase18/axes_v2_run/raw/given_scope_04_L2_s0.json', 'check/given_scope_04_L2_s0.json')
            sftp.mkdir(REMOTE + '/v1')
            put(ROOT / 'outputs/phase18/axes_run_v1/axes_plan.json', 'v1/axes_plan.json')
            put(ROOT / 'phase18/deployment/run_axes.py', 'v1/run_axes.py')
            run(client, 'cp %s/deployment.json %s/v1/deployment.json' % (REMOTE, REMOTE))
            sftp.mkdir(REMOTE + '/tp2')
            put(ROOT / 'outputs/phase18/gpu_serving_tp2_v1/pilot_prompts.json', 'tp2/pilot_prompts.json')
            put(ROOT / 'phase18/deployment/run_tp2_pilot.py', 'tp2/run_tp2_pilot.py')
            active = dict(deployment, model_id=gpu['model']['model_id'], model_revision=gpu['model']['revision'],
                          port=gpu['serving']['port'], tensor_parallel_size=gpu['serving']['tensor_parallel_size'],
                          generation_config='vllm', model_requests_sent=0,
                          amendment='Neutral-default rerun server (configs/rerun_neutral_gpu.json).')
            with sftp.open(REMOTE + '/tp2/deployment_active.json', 'w') as stream:
                stream.write(json.dumps(active, indent=2, sort_keys=True))
            with sftp.open(REMOTE + '/driver.sh', 'w') as stream:
                stream.write(DRIVER.format(r=REMOTE))
            print(run(client, 'nohup bash %s/driver.sh > %s/driver.log 2>&1 < /dev/null & echo started' % (REMOTE, REMOTE))[1])
        elif args.action == 'status':
            print(run(client, ('cd %s; cat DRIVER_DONE 2>/dev/null; cat check.log 2>/dev/null | tail -1; '
                               'echo v2 $(ls raw 2>/dev/null | grep -vc attempt); echo v1 $(ls v1/raw 2>/dev/null | grep -vc attempt); '
                               'echo tp2 $(ls tp2/pilot_results 2>/dev/null | wc -l); tail -n 2 driver.log') % REMOTE)[1])
        else:
            code, out, err = run(client, 'cd %s && grep -q done DRIVER_DONE && tar -czf /tmp/p18_rerun.tgz check_result.json '
                                 'check.log raw run_v2.log deployment.json gpu_config.json model_files.json v1/raw v1/run.log '
                                 'tp2/pilot_results tp2/run.log tp2/deployment_active.json && sha256sum /tmp/p18_rerun.tgz'
                                 % REMOTE, 600)
            if code:
                raise RuntimeError('not finished: ' + out + err)
            print(out)
            OUT.mkdir(parents=True, exist_ok=True)
            sftp.get('/tmp/p18_rerun.tgz', str(OUT / 'remote_rerun.tgz'))
        sftp.close()
    finally:
        client.close()


if __name__ == '__main__':
    main()
