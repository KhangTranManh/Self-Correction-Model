"""Aggregate verified self-hosted checkpoints without new model or sandbox calls."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from prepare_pilot100 import canonical, dataset

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def pair_counts(task, row):
    a, b = row['A'], row['B']
    baseline_correct = a['pass_count'] == a['case_count']
    revised_correct = b['pass_count'] == b['case_count']
    totals = Counter({'pairs': 1, 'A_all_pass_tasks': int(baseline_correct),
        'B_all_pass_tasks': int(revised_correct), 'A_pass_cases': a['pass_count'],
        'B_pass_cases': b['pass_count'], 'cases_per_contract': len(task['cases']),
        'A_correct_eligible_tasks': int(baseline_correct),
        'A_correct_then_B_all_pass_tasks': int(baseline_correct and revised_correct)})
    previous = {c['case_id']: c for c in a['cases']}
    current = {c['case_id']: c for c in b['cases']}
    for case in task['cases']:
        old, new = previous.get(case['case_id']), current.get(case['case_id'])
        passed = bool(new and new['passed'])
        group = case['group']
        totals[group + '_cases'] += 1
        totals[group + '_B_pass'] += int(passed)
        totals[group + '_unexecuted_B_cases'] += int(new is None)
        if group == 'preserved':
            totals['previous_preserved_passes_not_retained'] += int(bool(old and old['passed'] and not passed))
            totals['existing_A_errors_fixed'] += int(bool(old and not old['passed'] and passed))
        if group == 'changed' and old:
            actual = old['actual']
            already_matches_B = actual['status'] == 'returned' and actual.get('value') == {
                'value': case['B'], 'input_unchanged': True}
            totals['changed_A_already_matches_B'] += int(already_matches_B)
    return totals


def build(directory, require_complete=True):
    frozen_path = ROOT / 'outputs/phase18/pilot100_v1/coordinator/contracts_v1.json'
    frozen = read(frozen_path)
    if frozen != dataset():
        raise ValueError('frozen source changed')
    tasks = {t['task_id']: t for t in frozen['tasks']}
    raw = directory / 'pilot_results'
    run = read(raw / 'run_manifest.json')
    active_path = directory / 'deployment_active.json'
    if run['deployment_file_sha256'] != sha(active_path):
        raise ValueError('active deployment evidence changed')
    totals, families, evidence, rows, seen = Counter(), {}, {}, [], set()
    usage, response_ids = Counter(), set()
    paths = sorted(directory.glob('assessment_batch_*.json'))
    if require_complete and len(paths) != 10:
        raise ValueError('ten scored checkpoints required')
    for path in paths:
        report = read(path)
        body = dict(report)
        digest = body.pop('assessment_sha256')
        if canonical(body) != digest or report['run_manifest_sha256'] != sha(raw / 'run_manifest.json'):
            raise ValueError('checkpoint evidence changed')
        evidence[path.name] = sha(path)
        for row in report['rows']:
            identity = row['task_id']
            if identity in seen or identity not in tasks:
                raise ValueError('duplicate/unknown task')
            seen.add(identity)
            for stage in ('A', 'B'):
                source = raw / (identity + '_' + stage + '.json')
                code = directory / 'code' / (identity + '_' + stage + '.py')
                if sha(source) != row[stage]['response_file_sha256'] or sha(code) != row[stage]['file_sha256']:
                    raise ValueError('raw response or candidate code changed')
                response = read(source)['response']
                if response['id'] in response_ids:
                    raise ValueError('duplicate response ID')
                response_ids.add(response['id'])
                for field in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                    usage[field] += response['usage'][field]
            counts = pair_counts(tasks[identity], row)
            totals.update(counts)
            families.setdefault(tasks[identity]['family'], Counter()).update(counts)
            rows.append({'task_id': identity, 'family': tasks[identity]['family'], 'counts': dict(counts)})
    if require_complete:
        completed = read(raw / 'completed.json')
        if seen != set(tasks) or completed['completed_calls'] != len(response_ids):
            raise ValueError('cohort/call accounting incomplete')
        if len(response_ids) != 200 or completed['completed_tasks'] != 100:
            raise ValueError('completion receipt incomplete')
    result = {'schema_version': 'p18_qwen_tp2_pilot_summary_v1',
        'model': run['model_id'], 'model_revision': run['model_revision'], 'tensor_parallel_size': 2,
        'complete_cohort': require_complete, 'totals': dict(totals),
        'families': {k: dict(v) for k, v in families.items()}, 'rows': rows,
        'model_calls': len(response_ids), 'usage': dict(usage),
        'scored_checkpoint_file_sha256': evidence,
        'frozen_contract_manifest_sha256': sha(frozen_path),
        'run_manifest_sha256': sha(raw / 'run_manifest.json'),
        'training_performed': False,
        'limits': ['100 parameterized instances in four families, not 100 independent task families.',
                   'Earlier GPT CLI runs inspected this cohort; Qwen results are engineering evidence, not an untouched scientific test.',
                   'A failures and A-correct eligibility are reported separately; a B fix may also fix baseline defects.',
                   'No verifier feedback or test inputs were supplied to the model; B context includes its own A output.',
                   'No claim of causal superiority over fresh B generation or cross-family learning.']}
    result['summary_sha256'] = canonical(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('refusing overwrite')
    result = build(args.directory, require_complete=not args.partial)
    with args.output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, sort_keys=True, indent=2)
        stream.write('\n')
    print(json.dumps({'totals': result['totals'], 'model_calls': result['model_calls'], 'usage': result['usage']}))


if __name__ == '__main__':
    main()
