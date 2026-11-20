"""One repair per failing public-example development suite; sealed checks later."""

import argparse
import base64
import copy
import getpass
import json
import subprocess
from pathlib import Path

import audit_a0_cpu_review_batch3 as b3
import audit_a0_cpu_review_batch6 as b6
import audit_a0_cpu_review_batch7 as b7
import audit_a0_cpu_review_batch8 as b8
import run_gemma_token_budget as runner
from build_a0_single_correction_record import read, require
from colab_a0_discovery import (RESULT_PREFIX, canonical_sha256, extract_code,
                                sandbox_execute, sandbox_preflight, sha256_file, write_new_json)
from reevaluate_gemma_pilot import guard_infrastructure


ROOT = runner.ROOT
SOURCE = ROOT / 'results/gemma_selfcheck_prompt_v1'
DEV_IDS = {
    21: {'kebab_two', 'kebab_many', 'snake_two', 'snake_many', 'camel_two', 'camel_many',
         'none_plain', 'none_double_separator', 'none_mixed_case_snake', 'none_mixed_case_kebab'},
    51: {'just_wally', 'space_before', 'no_match', 'attached_both_sides', 'period_after',
         'apostrophe_after', 'first_of_two', 'apostrophe_before'},
    56: {'single', 'two', 'three', 'four', 'long'},
    42: {'camel_to_snake', 'kebab_to_camel', 'snake_to_kebab', 'acronym_to_kebab',
         'mixed_invalid', 'target_invalid', 'empty'},
}
ORACLES = {21: (b3.case_id_oracle, b3.case_id_reference),
           51: (b7.wheres_wally_oracle, b7.wheres_wally_reference),
           56: (b8.uncollapse_oracle, b8.uncollapse_reference),
           42: (b6.change_case_oracle, b6.change_case_reference)}


def checked(path, key):
    value = read(path)
    body = dict(value)
    digest = body.pop(key)
    require(canonical_sha256(body) == digest, 'artifact content hash mismatch')
    return value


def make_plan():
    source = read(SOURCE / 'manifest.json')
    prior = checked(SOURCE / 'evaluation_v1.json', 'evaluation_sha256')
    require(prior['manifest_file_sha256'] == sha256_file(SOURCE / 'manifest.json'), 'source manifest changed')
    tasks = []
    for task in source['tasks']:
        position = task['position']
        old_path = SOURCE / ('position_%03d.json' % position)
        old = read(old_path)
        row = next(r for r in prior['rows'] if r['position'] == position)
        require(row['result_file_sha256'] == sha256_file(old_path), 'source response changed')
        dev = [copy.deepcopy(t) for t in task['tests'] if t['id'] in DEV_IDS[position]]
        require(len(dev) == len(DEV_IDS[position]), 'public development cases changed')
        prompt = task['request']['messages'][1]['content']
        require(all(all(str(arg) in prompt for arg in t['args']) for t in dev),
                'development input is not in public task text')
        heldout = [copy.deepcopy(t) for t in task['tests'] if t['id'] not in DEV_IDS[position]]
        extra = []
        if position == 51:
            extra = [[s] for s in ['Wally!', 'Look Wally?', 'AWally', 'Wallyish', 'Here .Wally',
                ' .Wally Wally!', 'Wally1', 'find Wally, please', 'Wally-Wally', 'XWally Wally.',
                'WALLY', 'Wally Wallyd', '  Wally;', "'Wally", "Wally's coat"]]
        elif position == 56:
            words = list(b8.WORDS)
            extra = [[w] for w in words]
            extra += [[''.join(words[(i + j) % 10] for j in range(size))]
                      for size in (2, 3) for i in range(10)]
        elif position == 42:
            identifiers = ['fooBar', 'readJSONValue', 'plain', 'alpha_beta', 'red-green-blue',
                           'xY', 'xABC', '_bad', 'bad_', 'bad__tag', 'bad--tag', 'bad_Tag', 'bad-tag_More']
            extra = [[identifier, target] for identifier in identifiers for target in ('camel', 'snake', 'kebab')]
            extra.append(['fooBar', 'other'])
        oracle, reference = ORACLES[position]
        seen = {canonical_sha256(t['args']) for t in dev + heldout}
        for args in extra:
            digest = canonical_sha256(args)
            if digest in seen:
                continue
            seen.add(digest)
            expected = oracle(*copy.deepcopy(args))
            require(expected == reference(*copy.deepcopy(args)), 'heldout oracle disagreement')
            heldout.append({'id': 'sealed_%03d' % len(heldout), 'args': args, 'expected': expected})
        for test in dev + heldout:
            require(test['expected'] == oracle(*copy.deepcopy(test['args']))
                    == reference(*copy.deepcopy(test['args'])), 'case oracle disagreement')
        require(not ({canonical_sha256(t['args']) for t in dev}
                     & {canonical_sha256(t['args']) for t in heldout}), 'development/heldout overlap')
        tasks.append({'position': position, 'function_name': task['function_name'],
                      'request': task['request'], 'original_response': old['result']['response'],
                      'source_result_file_sha256': sha256_file(old_path), 'dev': dev, 'heldout': heldout})
    return {'schema_version': 'p16_gemma_test_feedback_plan_v1', 'tasks': tasks,
            'source_manifest_file_sha256': sha256_file(SOURCE / 'manifest.json'),
            'runner_file_sha256': sha256_file(Path(__file__)),
            'oracle_source_file_sha256': {Path(m.__file__).name: sha256_file(Path(m.__file__)) for m in (b3, b6, b7, b8)},
            'decision': 'Check whether one tool-feedback repair fixes public failures and transfers to checks not sent to the model.',
            'limits': ['Sealed inputs are new/adapted cases on four already-reviewed tasks, not new independent source tasks.',
                       'Only failing public development evidence is fed back; sealed checks execute after generation.',
                       'One repair request maximum per task; skip when public suite already passes.',
                       'No training; no automatic admission; model-side repeated-generation variance not measured.']}


def run_case(code, name, test):
    import colab_a0_discovery as sandbox
    original = sandbox.subprocess.run
    captured = []

    def trace(*args, **kwargs):
        result = guard_infrastructure(original(*args, **kwargs))
        captured.append(result)
        return result

    sandbox.subprocess.run = trace
    try:
        observation = sandbox_execute(code, {'function_name': name,
            'test_inputs': [test['args']], 'test_outputs': [test['expected']]}, exact_expected=True)
    finally:
        sandbox.subprocess.run = original
    result = {'case_id': test['id'], 'observation': observation}
    if captured:
        child = captured[-1]
        if child.returncode:
            result['error'] = '\n'.join(child.stderr.strip().splitlines()[-2:])[:600]
        else:
            marked = [line[len(RESULT_PREFIX):] for line in child.stdout.splitlines() if line.startswith(RESULT_PREFIX)]
            if len(marked) == 1:
                values = json.loads(marked[0])
                if isinstance(values, list) and len(values) == 1:
                    result['actual'] = values[0]
    return result


def check_response(response, task, tests):
    choice = response['choices'][0]
    code, recovery = extract_code(choice['message']['content'])
    if choice['finish_reason'] != 'stop' or recovery == 'rejected':
        return {'status': 'incomplete_generation_or_recovery', 'cases_executed': 0, 'pass_count': 0,
                'case_count': len(tests), 'rows': []}
    rows = [run_case(code, task['function_name'], t) for t in tests]
    require(rows == [run_case(code, task['function_name'], t) for t in tests], 'sandbox rerun differs')
    return {'status': 'tested', 'cases_executed': len(rows), 'case_count': len(tests),
            'pass_count': sum(r['observation'].get('all_correct') is True for r in rows), 'rows': rows}


def prepare(directory):
    value = read(directory / 'plan.json')
    require(value == make_plan(), 'frozen plan changed')
    sandbox_preflight()
    rows = []
    for task in value['tasks']:
        evaluation = check_response(task['original_response'], task, task['dev'])
        failures = []
        for test, observation in zip(task['dev'], evaluation['rows']):
            if observation['observation'].get('all_correct') is not True:
                failures.append({'input_arguments': test['args'], 'expected': test['expected'], **observation})
        if evaluation['status'] != 'tested':
            failures = [{'error': 'Previous output was truncated or did not complete its code fence; no executable final answer.',
                         'public_examples': task['dev']}]
        rows.append({'position': task['position'], 'evaluation': evaluation, 'feedback': failures,
                     'repair_needed': bool(failures)})
    result = {'schema_version': 'p16_gemma_public_dev_feedback_v1',
              'plan_file_sha256': sha256_file(directory / 'plan.json'), 'rows': rows,
              'sealed_cases_executed': False}
    result['feedback_sha256'] = canonical_sha256(result)
    return result


def repair_request(task, feedback):
    request = copy.deepcopy(task['request'])
    request['messages'].append(task['original_response']['choices'][0]['message'])
    request['messages'].append({'role': 'user', 'content':
        'The previous answer was checked against public examples from the task. Fix the reported failures '
        'and return a complete final Python solution. Preserve every task requirement. Do not print tests '
        'or explanations. Public-example execution feedback:\n' + json.dumps(feedback, ensure_ascii=True)})
    return request


def generate(directory):
    import paramiko
    from run_a0_vps_one_turn import HOST, PinnedHostKey, REMOTE
    value = read(directory / 'plan.json')
    require(value == make_plan(), 'plan changed')
    dev_path = directory / 'dev_feedback_v1.json'
    dev = checked(dev_path, 'feedback_sha256')
    require(dev['plan_file_sha256'] == sha256_file(directory / 'plan.json')
            and dev['sealed_cases_executed'] is False, 'feedback provenance changed')
    pending = []
    for task in value['tasks']:
        row = next(r for r in dev['rows'] if r['position'] == task['position'])
        if not row['repair_needed']:
            print('SKIP: public development suite passes', task['position'], flush=True)
            continue
        target = directory / ('position_%03d.json' % task['position'])
        if target.exists():
            require(read(target)['remote_exit_status'] == 0, 'previous failure needs inspection')
            continue
        require(not target.with_suffix('.attempt.json').exists(), 'ambiguous prior attempt; refusing retry')
        pending.append((task, repair_request(task, row['feedback']), target))
    if not pending:
        return
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(PinnedHostKey())
    password = getpass.getpass('VPS password: ')
    try:
        client.connect(HOST, username='root', password=password, timeout=15, auth_timeout=20,
                       look_for_keys=False, allow_agent=False)
        del password
        for task, request, target in pending:
            attempt = target.with_suffix('.attempt.json')
            write_new_json(attempt, {'plan_file_sha256': sha256_file(directory / 'plan.json'),
                'dev_feedback_file_sha256': sha256_file(dev_path), 'request': request, 'maximum_inference_requests': 1})
            print('REPAIR', task['position'], 'max_tokens', request['max_tokens'], flush=True)
            command = "python3 -c \"import base64; exec(base64.b64decode('" + base64.b64encode(REMOTE.encode()).decode() + "'))\""
            stdin, stdout, stderr = client.exec_command(command, timeout=210)
            stdin.write(json.dumps(request))
            stdin.channel.shutdown_write()
            raw, diagnostic = stdout.read().decode(), stderr.read().decode()
            status = stdout.channel.recv_exit_status()
            result = {'position': task['position'], 'remote_exit_status': status,
                      'attempt_file_sha256': sha256_file(attempt), 'result': json.loads(raw), 'diagnostic': diagnostic}
            write_new_json(target, result)
            require(status == 0, 'request failed; stopping without retry')
            response = result['result']['response']
            require(response['model'] == task['original_response']['model']
                    and response.get('system_fingerprint') == task['original_response'].get('system_fingerprint'), 'model/server drift')
            print('SAVED', task['position'], response['choices'][0]['finish_reason'], flush=True)
    finally:
        client.close()


def evaluate(directory):
    value = read(directory / 'plan.json')
    require(value == make_plan(), 'plan changed')
    dev_path = directory / 'dev_feedback_v1.json'
    dev = checked(dev_path, 'feedback_sha256')
    sandbox_preflight()
    rows = []
    for task in value['tasks']:
        before = task['original_response']
        feedback = next(r for r in dev['rows'] if r['position'] == task['position'])
        if feedback['repair_needed']:
            path = directory / ('position_%03d.json' % task['position'])
            saved = read(path)
            attempt = path.with_suffix('.attempt.json')
            require(saved['attempt_file_sha256'] == sha256_file(attempt) and saved['remote_exit_status'] == 0
                    and read(attempt)['dev_feedback_file_sha256'] == sha256_file(dev_path)
                    and read(attempt)['request'] == repair_request(task, feedback['feedback']), 'repair provenance changed')
            after = saved['result']['response']
        else:
            after = before
        rows.append({'position': task['position'], 'function_name': task['function_name'],
                     'repair_requested': feedback['repair_needed'],
                     'before_dev': feedback['evaluation'], 'after_dev': check_response(after, task, task['dev']),
                     'before_sealed': check_response(before, task, task['heldout']),
                     'after_sealed': check_response(after, task, task['heldout'])})
    result = {'schema_version': 'p16_gemma_test_feedback_evaluation_v1',
              'plan_file_sha256': sha256_file(directory / 'plan.json'),
              'dev_feedback_file_sha256': sha256_file(dev_path), 'rows': rows,
              'limits': value['limits'], 'additional_inference_requests': 0, 'weights_changed': False}
    result['evaluation_sha256'] = canonical_sha256(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--stage', choices=('prepare', 'generate', 'evaluate'), required=True)
    parser.add_argument('--in-sandbox', action='store_true')
    args = parser.parse_args()
    if args.stage == 'generate':
        generate(args.directory)
        return
    if args.in_sandbox:
        print(json.dumps((prepare if args.stage == 'prepare' else evaluate)(args.directory)))
        return
    plan_path = args.directory / 'plan.json'
    if not plan_path.exists():
        require(args.stage == 'prepare', 'prepare the frozen plan first')
        write_new_json(plan_path, make_plan())
    target = args.directory / ('dev_feedback_v1.json' if args.stage == 'prepare' else 'evaluation_v1.json')
    require(not target.exists(), 'refusing to overwrite artifact')
    command = ['docker', 'run', '--rm', '--init', '--network', 'none', '--read-only',
        '--cpus', '2', '--memory', '1g', '--pids-limit', '64', '--cap-add', 'SYS_ADMIN', '--cap-add', 'NET_ADMIN',
        '--security-opt', 'seccomp=unconfined', '--tmpfs', '/tmp:rw,exec,nosuid,size=256m',
        '-e', 'P16_A0_SANDBOX_BACKEND=docker', '--mount', f'type=bind,source={ROOT.parent},target=/repo,readonly',
        runner.pilot.IMAGE, 'python', '-B', 'phase16/scripts/run_gemma_test_feedback.py', '--in-sandbox',
        '--directory', '/repo/' + args.directory.resolve().relative_to(ROOT.parent).as_posix(), '--stage', args.stage]
    result = subprocess.run(command, capture_output=True, text=True, timeout=300)
    require(result.returncode == 0, 'sandbox stage failed: ' + result.stderr)
    report = json.loads(result.stdout)
    write_new_json(target, report)
    if args.stage == 'prepare':
        print(json.dumps([{'position': r['position'], 'repair_needed': r['repair_needed'],
                          'dev_pass': r['evaluation']['pass_count'], 'dev_count': r['evaluation']['case_count']} for r in report['rows']]))
    else:
        print(json.dumps([{'position': r['position'], 'repair_requested': r['repair_requested'],
            **{k: {field: r[k][field] for field in ('status', 'pass_count', 'case_count')}
               for k in ('before_dev', 'after_dev', 'before_sealed', 'after_sealed')}} for r in report['rows']]))


if __name__ == '__main__':
    main()
