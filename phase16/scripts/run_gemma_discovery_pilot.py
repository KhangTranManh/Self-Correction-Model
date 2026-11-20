"""Five-task no-rule Gemma pilot, with independent CPU sandbox evaluation.

This is a Qwen-error-enriched development sample, not a held-out benchmark.
Passwords stay in memory. Each recorded attempt permits at most one POST.
"""

import argparse
import base64
import copy
import getpass
import hashlib
import json
import subprocess
from pathlib import Path

import audit_a0_cpu_review_batch2 as b2
import audit_a0_cpu_review_batch3 as b3
import audit_a0_cpu_review_batch4 as b4
from audit_a0_cpu_review_batch1 import EXPECTED_BANK_SHA256, EXPECTED_INVENTORY_SHA256
from build_a0_single_correction_record import read, require
from colab_a0_discovery import (canonical_sha256, extract_code, sandbox_execute,
                                sandbox_preflight, sha256_file, write_new_json)


ROOT = Path(__file__).resolve().parents[1]
POSITIONS = [6, 12, 21, 22, 23]
MODEL = 'gemma-4-12b-it-qat-w4a16-ct'
IMAGE = 'sha256:ecc56b2fc3d60f568616d658c95125ec793a9ee6a9a2d5e20a87085e35cbed58'
SPECS = {
    6: (b2.TAB_CASES, b2.transpose_grid_oracle, b2.transpose_grid_reference, True),
    12: (b2.PAIR_CASES, b2.closest_pair_oracle, b2.closest_pair_reference, False),
    21: (b3.CASE_ID_CASES, b3.case_id_oracle, b3.case_id_reference, False),
    22: (b3.DIFFERENCE_CASES, b3.difference_oracle, b3.difference_reference, False),
    23: (b4.SCRAP_CASES, b4.calculate_scrap_oracle, b4.calculate_scrap_reference, True),
}


def manifest():
    bank = read(ROOT / 'data/a0_discovery_v1/candidate_bank.json')
    body = dict(bank)
    digest = body.pop('bank_sha256')
    require(canonical_sha256(body) == digest == EXPECTED_BANK_SHA256, 'bank changed')
    inventory = read(ROOT / 'results/a0_admission_inventory_v1.json')
    inventory_body = dict(inventory)
    inventory_digest = inventory_body.pop('inventory_sha256')
    require(canonical_sha256(inventory_body) == inventory_digest == EXPECTED_INVENTORY_SHA256,
            'inventory changed')
    rows = []
    for position in POSITIONS:
        record = next(r for r in inventory['records'] if r['position'] == position)
        task = next(t for t in bank['tasks'] if t['item_id'] == record['item_id'])
        require(hashlib.sha256(task['prompt'].encode()).hexdigest() == record['prompt_sha256'], 'prompt changed')
        cases, oracle, reference, multiple = SPECS[position]
        tests = []
        for name, value in cases:
            args = list(value) if multiple else [value]
            expected = json.loads(json.dumps(oracle(*copy.deepcopy(args))))
            independent = json.loads(json.dumps(reference(*copy.deepcopy(args))))
            require(expected == independent, 'oracle disagreement')
            tests.append({'id': name, 'args': args, 'expected': expected})
        rows.append({'position': position, 'item_id': record['item_id'],
                     'family_id': record['family_id'], 'function_name': record['function_name'],
                     'prompt_sha256': record['prompt_sha256'], 'tests': tests,
                     'request': {'_expected_model': MODEL, 'messages': [
                         {'role': 'system', 'content': 'Return only Python solution code.\n\n'},
                         {'role': 'user', 'content': task['prompt']}],
                         'temperature': 0, 'max_tokens': 768, 'stream': False,
                         'chat_template_kwargs': {'enable_thinking': False}}})
    return {'schema_version': 'p16_gemma_discovery_pilot_manifest_v1',
            'selection': 'First five worklist positions excluding 0,10,392,398; frozen before Gemma outcomes.',
            'model': MODEL, 'tasks': rows,
            'source_file_sha256': {p.name: sha256_file(p) for p in (
                Path(__file__), Path(b2.__file__), Path(b3.__file__), Path(b4.__file__))},
            'decision': 'Find at least one reproducible Gemma failure on valid contract inputs; otherwise expand the development sample, not claim improvement.',
            'limits': ['Qwen-error-enriched convenience sample, not representative model accuracy.',
                       'One generation per task; no across-generation repeatability measured.',
                       'Historical semantic clearance and correction approval remain pending.',
                       'No protected tasks, training, or rules in inference requests.']}


def generate(directory):
    # Keep paramiko and password handling out of the CPU evaluator image.
    import paramiko
    from run_a0_vps_one_turn import HOST, PinnedHostKey, REMOTE
    value = manifest()
    path = directory / 'manifest.json'
    if path.exists():
        require(read(path) == value, 'manifest differs from frozen attempt')
    else:
        write_new_json(path, value)
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(PinnedHostKey())
    password = getpass.getpass('VPS password: ')
    try:
        client.connect(HOST, username='root', password=password, timeout=15,
                       auth_timeout=20, look_for_keys=False, allow_agent=False)
        del password
        for task in value['tasks']:
            target = directory / ('position_%03d.json' % task['position'])
            attempt = target.with_suffix('.attempt.json')
            if target.exists():
                print('SKIP saved position', task['position'], flush=True)
                continue
            require(not attempt.exists(), 'unfinished prior attempt; refusing ambiguous retry')
            write_new_json(attempt, {'manifest_file_sha256': sha256_file(path),
                'position': task['position'], 'maximum_inference_requests': 1,
                'request_sha256': canonical_sha256(task['request'])})
            print('GENERATE position', task['position'], flush=True)
            command = "python3 -c \"import base64; exec(base64.b64decode('" + base64.b64encode(REMOTE.encode()).decode() + "'))\""
            stdin, stdout, stderr = client.exec_command(command, timeout=210)
            stdin.write(json.dumps(task['request']))
            stdin.channel.shutdown_write()
            raw = stdout.read().decode()
            diagnostic = stderr.read().decode()
            status = stdout.channel.recv_exit_status()
            result = {'position': task['position'], 'remote_exit_status': status,
                      'attempt_file_sha256': sha256_file(attempt),
                      'result': json.loads(raw), 'diagnostic': diagnostic}
            write_new_json(target, result)
            require(status == 0, 'remote request failed; stopping batch without retry')
            response = result['result']['response']
            require(response['model'] == MODEL, 'served model drift')
            print('SAVED position', task['position'], 'finish', response['choices'][0]['finish_reason'], flush=True)
    finally:
        client.close()


def evaluate(directory):
    value = read(directory / 'manifest.json')
    require(value == manifest(), 'frozen manifest no longer matches source')
    sandbox_preflight()
    rows = []
    for task in value['tasks']:
        path = directory / ('position_%03d.json' % task['position'])
        saved = read(path)
        attempt = path.with_suffix('.attempt.json')
        require(saved['attempt_file_sha256'] == sha256_file(attempt)
                and read(attempt)['manifest_file_sha256'] == sha256_file(directory / 'manifest.json'),
                'generation provenance changed')
        require(saved['remote_exit_status'] == 0, 'generation failed')
        response = saved['result']['response']
        require(response['model'] == MODEL and len(response['choices']) == 1, 'unexpected model response')
        choice = response['choices'][0]
        code, recovery = extract_code(choice['message']['content'])
        observations = []
        if choice['finish_reason'] == 'stop' and recovery != 'rejected':
            for test in task['tests']:
                payload = {'function_name': task['function_name'],
                           'test_inputs': [test['args']], 'test_outputs': [test['expected']]}
                observation = sandbox_execute(code, payload, exact_expected=True)
                require(observation == sandbox_execute(code, payload, exact_expected=True), 'sandbox rerun differs')
                observations.append({'case_id': test['id'], 'observation': observation})
            verdict = 'passes_examined_cases' if all(o['observation'].get('all_correct') is True for o in observations) else 'candidate_failure_requires_contract_review'
        else:
            verdict = 'generation_or_recovery_incomplete_not_semantic_error'
        rows.append({'position': task['position'], 'item_id': task['item_id'],
                     'function_name': task['function_name'], 'finish_reason': choice['finish_reason'],
                     'result_file_sha256': sha256_file(path), 'recovery': recovery,
                     'case_count': len(task['tests']), 'cases_executed': len(observations),
                     'pass_count': sum(o['observation'].get('all_correct') is True for o in observations),
                     'observations': observations, 'verdict': verdict})
    report = {'schema_version': 'p16_gemma_discovery_pilot_evaluation_v1',
              'manifest_file_sha256': sha256_file(directory / 'manifest.json'),
              'sandbox_image': IMAGE, 'rows': rows, 'sandbox_deterministic_reruns': True,
              'candidate_failure_count': sum(r['verdict'] == 'candidate_failure_requires_contract_review' for r in rows),
              'additional_inference_requests': 0, 'training_performed': False,
              'limits': value['limits']}
    report['evaluation_sha256'] = canonical_sha256(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--generate', action='store_true')
    modes.add_argument('--evaluate', action='store_true')
    modes.add_argument('--in-sandbox', action='store_true')
    args = parser.parse_args()
    if args.generate:
        generate(args.directory)
    elif args.in_sandbox:
        print(json.dumps(evaluate(args.directory)))
    else:
        target = args.directory / 'evaluation_v1.json'
        require(not target.exists(), 'refusing to overwrite evaluation')
        command = ['docker', 'run', '--rm', '--network', 'none', '--read-only',
            '--cpus', '2', '--memory', '1g', '--pids-limit', '64',
            '--cap-add', 'SYS_ADMIN', '--cap-add', 'NET_ADMIN', '--security-opt', 'seccomp=unconfined',
            '--tmpfs', '/tmp:rw,exec,nosuid,size=256m', '-e', 'P16_A0_SANDBOX_BACKEND=docker',
            '--mount', f'type=bind,source={ROOT.parent},target=/repo,readonly', IMAGE,
            'python', '-B', 'phase16/scripts/run_gemma_discovery_pilot.py', '--in-sandbox',
            '--directory', '/repo/' + args.directory.resolve().relative_to(ROOT.parent).as_posix()]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=240)
        require(completed.returncode == 0, 'sandbox evaluation failed: ' + completed.stderr)
        result = json.loads(completed.stdout)
        write_new_json(target, result)
        print(json.dumps(result))


if __name__ == '__main__':
    main()
