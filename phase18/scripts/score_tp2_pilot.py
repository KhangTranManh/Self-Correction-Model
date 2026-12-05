"""CPU-only sandbox scoring of downloaded Qwen TP2 responses, not generation."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from score_pilot_batch import IMAGE, score_task
from prepare_pilot100 import dataset, canonical
from cpu_sandbox import preflight
from qwen_run_support import guard, scoring_mode, tp2_prompt_plan, verify_record
from run_tp2_pilot import COMPLETIONS

ROOT = Path(__file__).resolve().parents[2]


def extract(text):
    stripped = text.strip()
    if not stripped.startswith('```'):
        return stripped, 'unchanged'
    lines = stripped.splitlines()
    if len(lines) >= 3 and lines[0].strip().lower() in ('```', '```python', '```py') and lines[-1].strip() == '```':
        return '\n'.join(lines[1:-1]).strip(), 'outer_fence_removed'
    return stripped, 'rejected'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify_plan(plan, frozen, source_sha, *, legacy=False):
    if legacy:
        if 'sampling' in plan or any('seed' in task for task in plan['tasks']):
            raise ValueError('guarded prompt plan cannot be scored as legacy')
    elif plan != tp2_prompt_plan(frozen, source_sha):
        raise ValueError('TP2 plan differs from the frozen cohort, sampling profile or seed schedule')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--batch', type=int, help='Score one ten-task checkpoint while later inference continues')
    parser.add_argument('--legacy-superseded', action='store_true', help='Replay historical records without guarded provenance')
    args = parser.parse_args()
    directory = args.directory
    raw = directory / 'pilot_results'
    if args.batch is None:
        completed = read(raw / 'completed.json')
        if completed['completed_tasks'] != 100 or completed['completed_calls'] != 200:
            raise ValueError('GPU pilot incomplete; do not claim 100-pair results')
    elif not 0 <= args.batch < 10:
        raise ValueError('invalid checkpoint batch')
    manifest_path = ROOT / 'outputs/phase18/pilot100_v1/coordinator/contracts_v1.json'
    frozen = read(manifest_path)
    if frozen != dataset():
        raise ValueError('frozen source changed')
    plan = read(directory / 'pilot_prompts.json')
    run = read(raw / 'run_manifest.json')
    mode = scoring_mode(run, raw, COMPLETIONS, legacy=args.legacy_superseded)
    if run['prompt_plan_sha256'] != sha(directory / 'pilot_prompts.json') or plan['source_manifest_sha256'] != sha(manifest_path):
        raise ValueError('prompt source mismatch')
    verify_plan(plan, frozen, sha(manifest_path), legacy=args.legacy_superseded)
    print(json.dumps({'sampling_provenance': mode}), flush=True)
    report_path = directory / ('assessment_v1.json' if args.batch is None else 'assessment_batch_%02d.json' % args.batch)
    if report_path.exists():
        raise ValueError('assessment already exists')
    isolation = preflight(IMAGE)
    if not isolation['passed']:
        raise ValueError('sandbox preflight failed')
    code_root = directory / 'code'
    code_root.mkdir(exist_ok=True)
    rows, totals, usage = [], Counter(), Counter()
    ids = set()
    selected = list(enumerate(frozen['tasks']))
    if args.batch is not None:
        selected = selected[args.batch * 10:(args.batch + 1) * 10]
    for index, task in selected:
        scored = {}
        for stage in ('A', 'B'):
            name = task['task_id'] + '_' + stage
            response_path = raw / (name + '.json')
            saved = read(response_path)
            attempt_path = raw / (name + '.attempt.json')
            if saved['attempt_file_sha256'] != sha(attempt_path):
                raise ValueError('attempt/result mismatch')
            attempt = read(attempt_path)
            if attempt['run_manifest_sha256'] != sha(raw / 'run_manifest.json'):
                raise ValueError('run manifest changed')
            response = saved['response']
            if response['id'] in ids:
                raise ValueError('duplicate model response')
            ids.add(response['id'])
            if response['model'] != 'p18-qwen-coder7b' or len(response['choices']) != 1:
                raise ValueError('unexpected model response')
            if attempt['request']['messages'][1]['content'] != task['contract_A']:
                raise ValueError('original task changed')
            request = attempt['request']
            if not args.legacy_superseded:
                plan_task = plan['tasks'][index]
                if plan_task['task_id'] != task['task_id']:
                    raise ValueError('prompt plan order changed')
                sampling = guard.item_sampling(guard.plan_sampling(plan.get('sampling')), plan_task)
            else:
                sampling = {'temperature': 0, 'top_p': 1, 'max_tokens': 2048, 'seed': 180000 + index}
            if (request['model'] != 'p18-qwen-coder7b' or request['stream'] is not False
                    or any(request[k] != v for k, v in sampling.items())):
                raise ValueError('generation settings changed')
            verify_record(saved, request, legacy=args.legacy_superseded)
            if stage == 'A' and len(request['messages']) != 2:
                raise ValueError('unexpected baseline context')
            if stage == 'B':
                original = read(raw / (task['task_id'] + '_A.json'))['response']['choices'][0]['message']['content']
                expected_amendment = 'Change the previous implementation according to this requirement amendment only: ' + task['contract_B_delta'] + '\nReturn the complete revised Python solution code, preserving all unchanged requirements.'
                if (len(request['messages']) != 4 or request['messages'][2] != {'role': 'assistant', 'content': original}
                        or request['messages'][3] != {'role': 'user', 'content': expected_amendment}):
                    raise ValueError('B context differs from original A and requirement-only amendment')
            choice = response['choices'][0]
            code, recovery = extract(choice['message']['content'])
            path = code_root / (name + '.py')
            if path.exists():
                if path.read_text(encoding='utf-8') != code + '\n':
                    raise ValueError('candidate code changed')
            else:
                with path.open('x', encoding='utf-8', newline='\n') as stream:
                    stream.write(code + '\n')
            if choice['finish_reason'] == 'stop' and recovery != 'rejected':
                observed = score_task(task, path, stage)
            else:
                observed = {'task_id': task['task_id'], 'family': task['family'], 'version': stage,
                    'file_sha256': sha(path), 'status': 'generation_incomplete',
                    'case_count': len(task['cases']), 'pass_count': 0, 'cases': []}
            observed.update(response_file_sha256=sha(response_path), finish_reason=choice['finish_reason'], recovery=recovery)
            scored[stage] = observed
            for field in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                usage[field] += response['usage'][field]
        totals['pairs'] += 1
        for stage in ('A', 'B'):
            totals[stage + '_all_pass_tasks'] += int(scored[stage]['pass_count'] == scored[stage]['case_count'])
            totals[stage + '_pass_cases'] += scored[stage]['pass_count']
            totals[stage + '_total_cases'] += scored[stage]['case_count']
        before = {c['case_id']: c for c in scored['A']['cases']}
        for case in scored['B']['cases']:
            group = case['group']
            totals[group + '_B_cases_executed'] += 1
            totals[group + '_B_pass'] += int(case['passed'])
            if group == 'preserved' and case['case_id'] in before:
                totals['lost_previous_passes'] += int(before[case['case_id']]['passed'] and not case['passed'])
        rows.append({'task_id': task['task_id'], 'family': task['family'], 'A': scored['A'], 'B': scored['B']})
        if (index + 1) % 10 == 0:
            print(json.dumps({'pairs_scored': index + 1}), flush=True)
    report = {'schema_version': 'p18_qwen_tp2_pilot_assessment_v1', 'model': run['model_id'],
        'sampling_provenance': mode,
        'checkpoint_batch': args.batch, 'evaluator_sha256': sha(Path(__file__)),
        'model_revision': run['model_revision'], 'run_manifest_sha256': sha(raw / 'run_manifest.json'),
        'model_calls': len(ids), 'usage': dict(usage), 'totals': dict(totals), 'rows': rows,
        'cpu_sandbox': isolation, 'training_performed': False,
        'limits': ['Same four-family 100-instance engineering cohort already inspected with a different CLI learner.',
                   'No controlled GPT-versus-Qwen causal comparison or cross-family generalization claim.',
                   'Direct localhost serving and CLI workers have different context/instruction/decoding environments.']}
    report['assessment_sha256'] = canonical(report)
    with report_path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, sort_keys=True, indent=2)
        stream.write('\n')
    print(json.dumps({'totals': dict(totals), 'usage': dict(usage)}))


if __name__ == '__main__':
    main()
