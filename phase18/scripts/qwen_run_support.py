"""Local helpers shared by Phase 18 plan, score and SSH entrypoints."""

import json
from pathlib import Path
import shlex
import sys


DEPLOYMENT = Path(__file__).resolve().parents[1] / 'deployment'
sys.path.insert(0, str(DEPLOYMENT))
import sampling_guard as guard  # noqa: E402
import serving_evidence as serving  # noqa: E402


def tp2_prompt_plan(frozen, source_sha):
    sampling = guard.profile('tp2')
    tasks = [dict({key: task[key] for key in ('task_id', 'contract_A', 'contract_B_delta')},
                  seed=180000 + index) for index, task in enumerate(frozen['tasks'])]
    for task in tasks:
        guard.item_sampling(sampling, task)
    return {'source_manifest_sha256': source_sha, 'sampling': sampling, 'tasks': tasks}


def upload_qwen_files(sftp, remote, *scripts, profiles=False):
    for name in (*scripts, 'sampling_guard.py', 'serving_evidence.py'):
        sftp.put(str(DEPLOYMENT / name), remote + '/' + name)
    if profiles:
        sftp.put(str(guard.PROFILES), remote + '/qwen_sampling.json')


def check_vllm_generation_config(client, container):
    command = "docker inspect --format '{{json .Config.Cmd}}' " + shlex.quote(container)
    _, stdout, stderr = client.exec_command(command, timeout=20)
    output = stdout.read()
    if stdout.channel.recv_exit_status():
        raise RuntimeError('cannot inspect serving command: ' + stderr.read().decode())
    args = json.loads(output)
    if (not isinstance(args, list) or args.count('--generation-config') != 1
            or args[args.index('--generation-config') + 1:][:1] != ['vllm']
            or any(arg.startswith('--generation-config=') or arg.startswith('--override-generation-config')
                   for arg in args)):
        raise ValueError('serving command must use --generation-config vllm without overrides')


def scoring_mode(run, raw, endpoint, *, legacy=False):
    if legacy:
        if (any(key in run for key in ('sampling_guard_sha256', 'serving_launch_sha256'))
                or (raw / serving.EVIDENCE).exists()):
            raise ValueError('guarded run evidence cannot be scored as legacy')
        return 'legacy-superseded'
    serving.verify_manifest(run, raw, endpoint)
    if run['sampling_guard_sha256'] != serving.sha(Path(guard.__file__)):
        raise ValueError('run does not match this sampling guard revision')
    return 'guarded'


def verify_record(saved, request, *, legacy=False):
    actual = {k: saved[k] for k in ('sampling_params_sent', 'sampling_params_reported') if k in saved}
    if legacy:
        if actual:
            raise ValueError('guarded raw record cannot be scored as legacy')
        return
    expected = guard.sampling_record(guard.validate_sampling(request), saved['response'])
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError('raw sampling provenance differs from the attempt or response')
