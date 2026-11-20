"""Freeze and run 15 additional Gemma baseline tasks, retaining the prior five."""

import argparse
import base64
import copy
import getpass
import hashlib
import importlib
import json
import subprocess
from pathlib import Path

import close_a0_cpu_sandbox_gates as registry
import run_gemma_discovery_pilot as pilot
from build_a0_single_correction_record import read, require
from colab_a0_discovery import canonical_sha256, extract_code, sandbox_execute, sandbox_preflight, sha256_file, write_new_json
from reevaluate_gemma_pilot import guard_infrastructure


POSITIONS = [28, 29, 30, 31, 39, 40, 41, 42, 43, 44, 47, 48, 51, 56, 58]
ROOT = pilot.ROOT
PRIOR = ROOT / 'results/gemma_discovery_pilot_v1/evaluation_v2.json'


def manifest():
    # The prior builder verifies the immutable inventory and bank hashes.
    pilot.manifest()
    bank = read(ROOT / 'data/a0_discovery_v1/candidate_bank.json')
    inventory = read(ROOT / 'results/a0_admission_inventory_v1.json')
    worklist = read(ROOT / 'results/a0_cpu_followup_worklist_v1.json')
    selected = [r['position'] for r in worklist['records'] if r['position'] not in [0, 6, 10, 12, 21, 22, 23, 392, 398]][:15]
    require(selected == POSITIONS, 'selection changed')
    tasks, sources = [], {Path(__file__).name: sha256_file(Path(__file__)),
                         Path(pilot.__file__).name: sha256_file(Path(pilot.__file__))}
    for position in POSITIONS:
        row = next(r for r in inventory['records'] if r['position'] == position)
        task = next(t for t in bank['tasks'] if t['item_id'] == row['item_id'])
        require(hashlib.sha256(task['prompt'].encode()).hexdigest() == row['prompt_sha256'], 'prompt changed')
        cases, oracle, normalizer = registry.SPECS[position]
        module = importlib.import_module(oracle.__module__)
        reference = getattr(module, oracle.__name__.replace('_oracle', '_reference'))
        sources[Path(module.__file__).name] = sha256_file(Path(module.__file__))
        tests = []
        for name, args in normalizer(cases):
            expected = json.loads(json.dumps(oracle(*copy.deepcopy(args))))
            independent = json.loads(json.dumps(reference(*copy.deepcopy(args))))
            require(expected == independent, 'oracle disagreement')
            tests.append({'id': name, 'args': args, 'expected': expected})
        tasks.append({'position': position, 'item_id': row['item_id'], 'family_id': row['family_id'],
                      'function_name': row['function_name'], 'prompt_sha256': row['prompt_sha256'], 'tests': tests,
                      'request': {'_expected_model': pilot.MODEL, 'messages': [
                          {'role': 'system', 'content': 'Return only Python solution code.\n\n'},
                          {'role': 'user', 'content': task['prompt']}],
                          'temperature': 0, 'max_tokens': 768, 'stream': False,
                          'chat_template_kwargs': {'enable_thinking': False}}})
    return {'schema_version': 'p16_gemma_expansion_manifest_v1', 'model': pilot.MODEL,
            'tasks': tasks, 'source_file_sha256': sources, 'prior_evaluation_sha256': sha256_file(PRIOR),
            'selection': 'Next 15 eligible frozen worklist positions after the prior five; selected before outcomes.',
            'decision': 'Identify additional reproducible failure candidates, not certify corrections or measure rule benefit.',
            'limits': ['Qwen-error-enriched development sample, not representative model accuracy.',
                       'One generation per task; semantic history and individual correction approval remain pending.',
                       'Only public task prompts sent to the existing service; no verifier answers or correction rules.']}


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
        print('All 15 results already saved; no connection or inference needed')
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
            print('GENERATE', task['position'], task['function_name'], flush=True)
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
            require(result['result']['response']['model'] == pilot.MODEL, 'model drift')
            print('SAVED', task['position'], result['result']['response']['choices'][0]['finish_reason'], flush=True)
    finally:
        client.close()


def evaluate(directory):
    value = read(directory / 'manifest.json')
    require(value == manifest(), 'manifest changed')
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
            require(saved['attempt_file_sha256'] == sha256_file(attempt)
                    and read(attempt)['manifest_file_sha256'] == sha256_file(directory / 'manifest.json')
                    and read(attempt)['request_sha256'] == canonical_sha256(task['request'])
                    and saved['remote_exit_status'] == 0, 'result provenance failed')
            response = saved['result']['response']
            require(response['model'] == pilot.MODEL and len(response['choices']) == 1, 'model response drift')
            choice = response['choices'][0]
            code, recovery = extract_code(choice['message']['content'])
            observations = []
            if choice['finish_reason'] == 'stop' and recovery != 'rejected':
                for test in task['tests']:
                    payload = {'function_name': task['function_name'], 'test_inputs': [test['args']],
                               'test_outputs': [test['expected']]}
                    result = sandbox_execute(code, payload, exact_expected=True)
                    require(result == sandbox_execute(code, payload, exact_expected=True), 'sandbox rerun differs')
                    observations.append({'case_id': test['id'], 'observation': result})
                verdict = 'passes_examined_cases' if all(o['observation'].get('all_correct') is True for o in observations) else 'candidate_failure_requires_contract_review'
            else:
                verdict = 'generation_or_recovery_incomplete_not_semantic_error'
            rows.append({'position': task['position'], 'function_name': task['function_name'],
                         'item_id': task['item_id'], 'finish_reason': choice['finish_reason'],
                         'result_file_sha256': sha256_file(path), 'case_count': len(task['tests']),
                         'cases_executed': len(observations),
                         'pass_count': sum(o['observation'].get('all_correct') is True for o in observations),
                         'observations': observations, 'verdict': verdict})
    finally:
        sandbox.subprocess.run = original
    prior = read(PRIOR)
    previous_body = dict(prior)
    previous_hash = previous_body.pop('evaluation_sha256')
    require(canonical_sha256(previous_body) == previous_hash, 'prior evaluation changed')
    all_rows = prior['rows'] + rows
    report = {'schema_version': 'p16_gemma_expansion_evaluation_v1',
              'manifest_file_sha256': sha256_file(directory / 'manifest.json'),
              'prior_evaluation_file_sha256': sha256_file(PRIOR), 'new_rows': rows,
              'total_tasks': len(all_rows),
              'counts': {label: sum(r['verdict'] == label for r in all_rows) for label in (
                  'passes_examined_cases', 'candidate_failure_requires_contract_review',
                  'generation_or_recovery_incomplete_not_semantic_error')},
              'sandbox_init_reaper': True, 'sandbox_infrastructure_errors_fail_closed': True,
              'sandbox_deterministic_reruns': True, 'additional_inference_requests': 0,
              'training_performed': False, 'limits': value['limits']}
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
            '--mount', f'type=bind,source={ROOT.parent},target=/repo,readonly', pilot.IMAGE,
            'python', '-B', 'phase16/scripts/expand_gemma_discovery.py', '--in-sandbox',
            '--directory', '/repo/' + args.directory.resolve().relative_to(ROOT.parent).as_posix()]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=300)
        require(completed.returncode == 0, 'sandbox failed: ' + completed.stderr)
        report = json.loads(completed.stdout)
        write_new_json(target, report)
        print(json.dumps({'total_tasks': report['total_tasks'], 'counts': report['counts'],
                          'new_rows': [{k: r[k] for k in ('position', 'function_name', 'cases_executed', 'pass_count', 'case_count', 'verdict')} for r in report['new_rows']]}))


if __name__ == '__main__':
    main()
