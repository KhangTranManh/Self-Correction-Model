"""Four-task VPS trial of a public-example self-check instruction, no feedback."""

import argparse
import base64
import copy
import getpass
import json
import subprocess
from pathlib import Path

import run_gemma_token_budget as runner
from build_a0_single_correction_record import read, require
from colab_a0_discovery import canonical_sha256, sha256_file, write_new_json


ROOT = runner.ROOT
SOURCES = [(21, 'gemma_discovery_pilot_v1', 'evaluation_v2.json'),
           (51, 'gemma_discovery_expansion_v1', 'evaluation_v1.json'),
           (56, 'gemma_discovery_expansion_v1', 'evaluation_v1.json'),
           (42, 'gemma_token_budget_2048_v1', 'evaluation_v1.json')]
INSTRUCTION = (
    'Before finalizing, silently validate your candidate against every explicit '
    'input-output example in the user task. Also check the stated input constraints, '
    'boundary conditions, required callable, and exact output representation. Revise '
    'any draft that conflicts with these. Return only the final Python solution code.'
)


def manifest():
    tasks, baseline_rows = [], []
    for position, name, evaluation_name in SOURCES:
        directory = ROOT / 'results' / name
        old_manifest = directory / 'manifest.json'
        old_result = directory / ('position_%03d.json' % position)
        old_evaluation = directory / evaluation_name
        task = copy.deepcopy(next(t for t in read(old_manifest)['tasks'] if t['position'] == position))
        saved = read(old_result)
        evaluation = read(old_evaluation)
        body = dict(evaluation)
        digest = body.pop('evaluation_sha256')
        require(canonical_sha256(body) == digest, 'baseline evaluation hash mismatch')
        rows = evaluation.get('new_rows', evaluation.get('rows', []))
        baseline = next(r for r in rows if r['position'] == position)
        response = saved['result']['response']
        require(saved['remote_exit_status'] == 0 and response['model'] == runner.pilot.MODEL
                and response['choices'][0]['finish_reason'] == 'stop'
                and baseline['result_file_sha256'] == sha256_file(old_result), 'baseline not complete or changed')
        require(task['request']['temperature'] == 0
                and task['request']['messages'][0]['content'] == 'Return only Python solution code.\n\n',
                'unexpected baseline instruction')
        task['baseline_request_sha256'] = canonical_sha256(task['request'])
        task['request']['messages'][0]['content'] += INSTRUCTION
        task['prior_server_fingerprint'] = response.get('system_fingerprint')
        task['baseline_result_file_sha256'] = sha256_file(old_result)
        task['baseline_evaluation_file_sha256'] = sha256_file(old_evaluation)
        tasks.append(task)
        baseline_rows.append({'position': position, 'function_name': task['function_name'],
            'completion_tokens': response['usage']['completion_tokens'],
            'max_tokens': task['request']['max_tokens'], 'case_count': baseline['case_count'],
            'cases_executed': baseline['cases_executed'], 'pass_count': baseline['pass_count']})
    return {'schema_version': 'p16_gemma_selfcheck_prompt_manifest_v1',
            'tasks': tasks, 'baseline_rows': baseline_rows,
            'runner_file_sha256': sha256_file(Path(__file__)),
            'change': 'Only append generic public-example self-check instruction; preserve each baseline request otherwise.',
            'decision': 'Compare completed code correctness and output length on the same cases, keeping truncation separate.',
            'limits': ['Four known-failure development tasks, one new generation per task; not held-out generalization.',
                       'Requested mental self-check is not evidence of model-side execution.',
                       'No verifier feedback, hidden test inputs, or independent expected answers are added to prompts.',
                       'Per-baseline max_tokens: 768 for positions 21/51/56 and 2048 for position 42; temperature 0.',
                       'No training or automatic correction admission.']}


def generate(directory):
    import paramiko
    from run_a0_vps_one_turn import HOST, PinnedHostKey, REMOTE
    value = manifest()
    path = directory / 'manifest.json'
    if path.exists():
        require(read(path) == value, 'frozen manifest changed')
    else:
        write_new_json(path, value)
    pending = []
    for task in value['tasks']:
        target = directory / ('position_%03d.json' % task['position'])
        if target.exists():
            require(read(target)['remote_exit_status'] == 0, 'prior failure needs inspection')
            continue
        require(not target.with_suffix('.attempt.json').exists(), 'ambiguous prior attempt; refusing retry')
        pending.append((task, target))
    if not pending:
        print('All four results already saved; no new inference')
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
            print('GENERATE', task['position'], 'max_tokens', task['request']['max_tokens'], flush=True)
            command = "python3 -c \"import base64; exec(base64.b64decode('" + base64.b64encode(REMOTE.encode()).decode() + "'))\""
            stdin, stdout, stderr = client.exec_command(command, timeout=210)
            stdin.write(json.dumps(task['request']))
            stdin.channel.shutdown_write()
            raw, diagnostic = stdout.read().decode(), stderr.read().decode()
            status = stdout.channel.recv_exit_status()
            result = {'position': task['position'], 'remote_exit_status': status,
                      'attempt_file_sha256': sha256_file(attempt), 'result': json.loads(raw), 'diagnostic': diagnostic}
            write_new_json(target, result)
            require(status == 0, 'remote request failed; stopping without retry')
            require(result['result']['response']['model'] == runner.pilot.MODEL, 'model drift')
            print('SAVED', task['position'], result['result']['response']['choices'][0]['finish_reason'], flush=True)
    finally:
        client.close()


def evaluate(directory):
    original = runner.manifest
    runner.manifest = manifest
    try:
        report = runner.evaluate(directory)
    finally:
        runner.manifest = original
    report.pop('evaluation_sha256')
    report['schema_version'] = 'p16_gemma_selfcheck_prompt_evaluation_v1'
    report['baseline_rows'] = manifest()['baseline_rows']
    report['evaluation_sha256'] = canonical_sha256(report)
    return report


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
            '--mount', f'type=bind,source={ROOT.parent},target=/repo,readonly', runner.pilot.IMAGE,
            'python', '-B', 'phase16/scripts/run_gemma_selfcheck_prompt.py', '--in-sandbox',
            '--directory', '/repo/' + args.directory.resolve().relative_to(ROOT.parent).as_posix()]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=180)
        require(completed.returncode == 0, 'sandbox failed: ' + completed.stderr)
        report = json.loads(completed.stdout)
        write_new_json(target, report)
        print(json.dumps({'baseline_rows': report['baseline_rows'], 'rows': [
            {k: r[k] for k in ('position', 'function_name', 'finish_reason', 'completion_tokens',
                               'cases_executed', 'pass_count', 'case_count')} for r in report['rows']]}))


if __name__ == '__main__':
    main()
