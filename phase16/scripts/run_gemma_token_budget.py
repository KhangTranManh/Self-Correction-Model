"""Retry only the two truncated tasks at 2048 output tokens, temperature zero.

All inference uses the existing VPS service; candidate execution uses Docker.
"""

import argparse
import base64
import copy
import getpass
import json
import subprocess
from pathlib import Path

import run_gemma_discovery_pilot as pilot
from build_a0_single_correction_record import read, require
from colab_a0_discovery import canonical_sha256, extract_code, sandbox_execute, sandbox_preflight, sha256_file, write_new_json
from reevaluate_gemma_pilot import guard_infrastructure


ROOT = pilot.ROOT
SOURCES = [(6, ROOT / 'results/gemma_discovery_pilot_v1'),
           (42, ROOT / 'results/gemma_discovery_expansion_v1')]


def manifest():
    tasks = []
    for position, directory in SOURCES:
        source_manifest = directory / 'manifest.json'
        source_result = directory / ('position_%03d.json' % position)
        task = copy.deepcopy(next(t for t in read(source_manifest)['tasks'] if t['position'] == position))
        saved = read(source_result)
        require(saved['remote_exit_status'] == 0
                and saved['result']['response']['model'] == pilot.MODEL
                and saved['result']['response']['choices'][0]['finish_reason'] == 'length',
                'source is not a truncated Gemma response')
        old_request = copy.deepcopy(task['request'])
        require(old_request['max_tokens'] == 768 and old_request['temperature'] == 0,
                'source decoding settings changed')
        task['request']['max_tokens'] = 2048
        task['prior_request_sha256'] = canonical_sha256(old_request)
        task['prior_result_file_sha256'] = sha256_file(source_result)
        task['prior_manifest_file_sha256'] = sha256_file(source_manifest)
        task['prior_server_fingerprint'] = saved['result']['response'].get('system_fingerprint')
        tasks.append(task)
    return {'schema_version': 'p16_gemma_token_budget_manifest_v1', 'tasks': tasks,
            'runner_file_sha256': sha256_file(Path(__file__)),
            'change': 'Only max_tokens 768 -> 2048; temperature already 0, prompt unchanged.',
            'decision': 'Determine whether extra output budget completes code and whether that code passes the same cases.',
            'limits': ['Two selected truncated development tasks, one new generation each.',
                       'Not a model-wide accuracy or rule-improvement measurement; no training.']}


def generate(directory):
    import paramiko
    from run_a0_vps_one_turn import HOST, PinnedHostKey, REMOTE
    value = manifest()
    path = directory / 'manifest.json'
    if path.exists():
        require(read(path) == value, 'manifest changed')
    else:
        write_new_json(path, value)
    pending = []
    for task in value['tasks']:
        target = directory / ('position_%03d.json' % task['position'])
        if target.exists():
            require(read(target)['remote_exit_status'] == 0, 'previous request failed; inspect before retry')
            continue
        require(not target.with_suffix('.attempt.json').exists(), 'ambiguous attempt; refusing retry')
        pending.append((task, target))
    if not pending:
        print('Both results already saved; no new inference')
        return
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(PinnedHostKey())
    password = getpass.getpass('VPS password: ')
    try:
        client.connect(HOST, username='root', password=password, timeout=15, auth_timeout=20,
                       look_for_keys=False, allow_agent=False)
        del password
        for task, target in pending:
            attempt = target.with_suffix('.attempt.json')
            write_new_json(attempt, {'manifest_file_sha256': sha256_file(path),
                'request_sha256': canonical_sha256(task['request']), 'maximum_inference_requests': 1})
            print('GENERATE', task['position'], 'max_tokens=2048 temperature=0', flush=True)
            command = "python3 -c \"import base64; exec(base64.b64decode('" + base64.b64encode(REMOTE.encode()).decode() + "'))\""
            stdin, stdout, stderr = client.exec_command(command, timeout=210)
            stdin.write(json.dumps(task['request']))
            stdin.channel.shutdown_write()
            raw, diagnostic = stdout.read().decode(), stderr.read().decode()
            status = stdout.channel.recv_exit_status()
            result = {'position': task['position'], 'remote_exit_status': status,
                      'attempt_file_sha256': sha256_file(attempt), 'result': json.loads(raw), 'diagnostic': diagnostic}
            write_new_json(target, result)
            require(status == 0, 'remote request failed; no automatic retry')
            response = result['result']['response']
            require(response['model'] == pilot.MODEL, 'model drift')
            print('SAVED', task['position'], response['choices'][0]['finish_reason'],
                  'tokens', response['usage']['completion_tokens'], flush=True)
    finally:
        client.close()


def evaluate(directory):
    value = read(directory / 'manifest.json')
    require(value == manifest(), 'manifest no longer matches source')
    import colab_a0_discovery as sandbox
    original = sandbox.subprocess.run
    sandbox.subprocess.run = lambda *a, **kw: guard_infrastructure(original(*a, **kw))
    rows = []
    try:
        sandbox_preflight()
        for task in value['tasks']:
            path = directory / ('position_%03d.json' % task['position'])
            saved = read(path)
            attempt = path.with_suffix('.attempt.json')
            require(saved['remote_exit_status'] == 0
                    and saved['attempt_file_sha256'] == sha256_file(attempt)
                    and read(attempt)['manifest_file_sha256'] == sha256_file(directory / 'manifest.json')
                    and read(attempt)['request_sha256'] == canonical_sha256(task['request']), 'provenance changed')
            response = saved['result']['response']
            require(response['model'] == pilot.MODEL and len(response['choices']) == 1
                    and response.get('system_fingerprint') == task['prior_server_fingerprint'], 'model/server drift')
            choice = response['choices'][0]
            code, recovery = extract_code(choice['message']['content'])
            observations = []
            if choice['finish_reason'] == 'stop' and recovery != 'rejected':
                for test in task['tests']:
                    payload = {'function_name': task['function_name'],
                               'test_inputs': [test['args']], 'test_outputs': [test['expected']]}
                    result = sandbox_execute(code, payload, exact_expected=True)
                    require(result == sandbox_execute(code, payload, exact_expected=True), 'sandbox rerun changed')
                    observations.append({'case_id': test['id'], 'observation': result})
            rows.append({'position': task['position'], 'function_name': task['function_name'],
                         'result_file_sha256': sha256_file(path), 'finish_reason': choice['finish_reason'],
                         'completion_tokens': response['usage']['completion_tokens'], 'recovery': recovery,
                         'case_count': len(task['tests']), 'cases_executed': len(observations),
                         'pass_count': sum(o['observation'].get('all_correct') is True for o in observations),
                         'observations': observations})
    finally:
        sandbox.subprocess.run = original
    result = {'schema_version': 'p16_gemma_token_budget_evaluation_v1',
              'manifest_file_sha256': sha256_file(directory / 'manifest.json'),
              'rows': rows, 'sandbox_image': pilot.IMAGE, 'sandbox_init_reaper': True,
              'sandbox_deterministic_reruns': True, 'additional_inference_requests': 0,
              'weights_changed': False, 'limits': value['limits']}
    result['evaluation_sha256'] = canonical_sha256(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--generate', action='store_true')
    mode.add_argument('--evaluate', action='store_true')
    mode.add_argument('--in-sandbox', action='store_true')
    args = parser.parse_args()
    if args.generate:
        generate(args.directory)
    elif args.in_sandbox:
        print(json.dumps(evaluate(args.directory)))
    else:
        target = args.directory / 'evaluation_v1.json'
        require(not target.exists(), 'refusing to overwrite evaluation')
        command = ['docker', 'run', '--rm', '--init', '--network', 'none', '--read-only',
            '--cpus', '2', '--memory', '1g', '--pids-limit', '64', '--cap-add', 'SYS_ADMIN',
            '--cap-add', 'NET_ADMIN', '--security-opt', 'seccomp=unconfined',
            '--tmpfs', '/tmp:rw,exec,nosuid,size=256m', '-e', 'P16_A0_SANDBOX_BACKEND=docker',
            '--mount', f'type=bind,source={ROOT.parent},target=/repo,readonly', pilot.IMAGE,
            'python', '-B', 'phase16/scripts/run_gemma_token_budget.py', '--in-sandbox',
            '--directory', '/repo/' + args.directory.resolve().relative_to(ROOT.parent).as_posix()]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=180)
        require(completed.returncode == 0, 'sandbox failed: ' + completed.stderr)
        report = json.loads(completed.stdout)
        write_new_json(target, report)
        print(json.dumps([{k: r[k] for k in ('position', 'function_name', 'finish_reason',
            'completion_tokens', 'cases_executed', 'pass_count', 'case_count')} for r in report['rows']]))


if __name__ == '__main__':
    main()
