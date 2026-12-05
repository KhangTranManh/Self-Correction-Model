"""Score frozen axes outputs in a module-aware CPU sandbox; no model calls."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

from axes_sandbox import IMAGE, evaluate, extract, typed_equal
from prepare_difficulty_axes import dataset, digest
from qwen_run_support import guard, scoring_mode, verify_record
from run_axes import COMPLETIONS

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, sort_keys=True, ensure_ascii=False, indent=2)
        stream.write('\n')


def prepare(directory, *, for_generation=False):
    frozen = ROOT / 'outputs/phase18/difficulty_axes_v1/coordinator/contracts_v1.json'
    data = read(frozen)
    if data != dataset():
        raise ValueError('frozen data changed')
    plan = {'manifest_file_sha256': sha(frozen), 'tasks': [{k: t[k] for k in
        ('task_id', 'baseline_group_id', 'contract_A', 'contract_B_delta', 'required_files', 'proposed_seed')}
        for t in data['tasks']]}
    target = directory / 'axes_plan.json'
    if for_generation:
        plan['sampling'] = guard.profile('axes_v1')
    if target.exists():
        existing = read(target)
        if not for_generation and 'sampling' in existing:
            plan['sampling'] = guard.plan_sampling(existing['sampling'])
        if existing != plan:
            raise ValueError('existing plan differs')
    else:
        if not for_generation:
            raise ValueError('frozen run plan is missing')
        write(target, plan)
    return data


def verify_response(directory, task, stage, *, legacy=False):
    key = (task['baseline_group_id'] + '_A') if stage == 'A' else task['task_id'] + '_B'
    raw = directory / 'raw'
    path, attempt_path = raw / (key + '.json'), raw / (key + '.attempt.json')
    saved, attempt, run = read(path), read(attempt_path), read(raw / 'run_manifest.json')
    scoring_mode(run, raw, COMPLETIONS, legacy=legacy)
    if saved['attempt_sha256'] != sha(attempt_path) or attempt['run_manifest_sha256'] != sha(raw / 'run_manifest.json'):
        raise ValueError('response provenance changed')
    if run['plan_sha256'] != sha(directory / 'axes_plan.json') or run['deployment_sha256'] != sha(directory / 'deployment.json'):
        raise ValueError('run binding differs')
    request = attempt['request']
    plan = read(directory / 'axes_plan.json')
    if legacy:
        if 'sampling' in plan:
            raise ValueError('guarded axes plan cannot be scored as legacy')
        sampling = {'temperature': 0, 'top_p': 1, 'max_tokens': 4096, 'seed': task['proposed_seed']}
    else:
        sampling = guard.item_sampling(guard.plan_sampling(plan.get('sampling')), task, 'proposed_seed')
    if any(request[k] != v for k, v in dict(sampling, model='p18-qwen-coder7b', stream=False).items()):
        raise ValueError('decoding settings differ')
    verify_record(saved, request, legacy=legacy)
    messages = [{'role': 'system', 'content': run['system']}, {'role': 'user', 'content': task['contract_A']}]
    if stage == 'B':
        original = read(raw / (task['baseline_group_id'] + '_A.json'))['response']['choices'][0]['message']['content']
        messages += [{'role': 'assistant', 'content': original}, {'role': 'user', 'content': task['contract_B_delta'] +
            '\nReturn the complete revised source for every required file as the same JSON filename-to-source object.'}]
    if request['messages'] != messages:
        raise ValueError('A/B context differs')
    response = saved['response']
    if response['model'] != 'p18-qwen-coder7b' or len(response['choices']) != 1:
        raise ValueError('unexpected completion')
    return key, path, response


def score(directory, task, stage, *, legacy=False):
    key, raw_path, response = verify_response(directory, task, stage, legacy=legacy)
    choice = response['choices'][0]
    status, recovery, files, error = 'not_executed', 'none', {}, None
    observations = []
    if choice['finish_reason'] != 'stop':
        status = 'generation_incomplete'
    else:
        try:
            files, recovery = extract(choice['message']['content'], task['required_files'])
        except (ValueError, TypeError) as failure:
            status, error = 'output_format_error', str(failure)
        else:
            code_dir = directory / 'candidates' / stage / (task['baseline_group_id'] if stage == 'A' else task['task_id'])
            code_dir.mkdir(parents=True, exist_ok=True)
            for name, source in files.items():
                path = code_dir / name
                if path.exists():
                    if path.read_text(encoding='utf-8') != source:
                        raise ValueError('candidate source changed')
                else:
                    with path.open('x', encoding='utf-8', newline='') as stream:
                        stream.write(source)
            result = evaluate(files, task['cases'])
            repeated = evaluate(files, task['cases'])
            if result != repeated:
                raise ValueError('sandbox replay differs: ' + key)
            status, observations = result['status'], result['observations']
    actual = {r['case_id']: r for r in observations}
    rows = []
    for case in task['cases']:
        value = actual.get(case['case_id'], {'status': 'unexecuted', 'reason': status})
        passed = value['status'] == 'returned' and value['input_unchanged'] is True and typed_equal(value['value'], case[stage])
        witness = {}
        if stage == 'B':
            for rule, ablation in case['B_rule_ablations'].items():
                if ablation['distinguishes_rule']:
                    witness[rule] = {'passed': passed, 'matches_without_rule': value['status'] == 'returned'
                        and typed_equal(value['value'], ablation['expected_without_rule'])}
        rows.append({'case_id': case['case_id'], 'entrypoint': case['entrypoint'],
            'group': case['group'], 'fee_component_group': case['fee_component_group'],
            'expected': case[stage], 'actual': value, 'passed': passed, 'rule_witnesses': witness})
    return {'response_file_sha256': sha(raw_path), 'response_id': response['id'],
        'finish_reason': choice['finish_reason'], 'status': status, 'format_error': error, 'recovery': recovery,
        'source_sha256': {name: hashlib.sha256(source.encode()).hexdigest() for name, source in files.items()},
        'case_count': len(rows), 'pass_count': sum(r['passed'] for r in rows), 'cases': rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--legacy-superseded', action='store_true', help='Replay historical records without guarded provenance')
    args = parser.parse_args()
    data = prepare(args.directory, for_generation=args.prepare_only)
    if args.prepare_only:
        print(json.dumps({'tasks': len(data['tasks']), 'future_calls': 100, 'new_model_calls': 0}))
        return
    raw = args.directory / 'raw'
    mode = scoring_mode(read(raw / 'run_manifest.json'), raw, COMPLETIONS, legacy=args.legacy_superseded)
    print(json.dumps({'sampling_provenance': mode}), flush=True)
    from cpu_sandbox import preflight
    isolation = preflight(IMAGE)
    if not isolation['passed']:
        raise ValueError('sandbox preflight failed')
    end = time.monotonic() + 4200
    for index, task in enumerate(data['tasks']):
        path = args.directory / 'assessments' / (task['task_id'] + '.json')
        if path.exists():
            saved = read(path)
            body = dict(saved)
            checksum = body.pop('assessment_sha256')
            if digest(body) != checksum or saved['task_sha256'] != task['task_sha256']:
                raise ValueError('invalid checkpoint')
            if saved.get('sampling_provenance') != mode and not (
                    args.legacy_superseded and 'sampling_provenance' not in saved):
                raise ValueError('checkpoint lacks the selected sampling provenance label')
            for stage in ('A', 'B'):
                verify_response(args.directory, task, stage, legacy=args.legacy_superseded)
            continue
        required = [args.directory / 'raw' / (task['baseline_group_id'] + '_A.json'),
                    args.directory / 'raw' / (task['task_id'] + '_B.json')]
        while not all(p.exists() for p in required):
            if (args.directory / 'raw/failed.json').exists() or time.monotonic() > end:
                raise RuntimeError('generation incomplete; preserve existing scores')
            time.sleep(3)
        result = {'task_id': task['task_id'], 'axis': task['axis'], 'level': task['level'],
            'baseline_group_id': task['baseline_group_id'], 'task_sha256': task['task_sha256'],
            'manifest_sha256': data['manifest_sha256'], 'evaluator_sha256': sha(Path(__file__)),
            'sandbox_sha256': sha(Path(__file__).with_name('axes_sandbox.py')), 'isolation': isolation,
            'sampling_provenance': mode,
            'A': score(args.directory, task, 'A', legacy=args.legacy_superseded),
            'B': score(args.directory, task, 'B', legacy=args.legacy_superseded),
            'new_model_calls': 0, 'gpu_used': False}
        result['assessment_sha256'] = digest(result)
        write(path, result)
        print(json.dumps({'branches_scored': index + 1, 'task_id': task['task_id'],
            'A_pass': result['A']['pass_count'], 'B_pass': result['B']['pass_count'],
            'cases': result['B']['case_count']}), flush=True)


if __name__ == '__main__':
    main()
