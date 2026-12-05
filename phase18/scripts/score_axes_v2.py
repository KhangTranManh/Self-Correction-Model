"""Score axes v2 samples in the module-aware CPU sandbox and aggregate; no model calls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random

from axes_sandbox import IMAGE, evaluate, extract, typed_equal
from prepare_axes_v2 import dataset, digest
from qwen_run_support import guard, scoring_mode, verify_record

ROOT = Path(__file__).resolve().parents[2]
PREPARED = ROOT / 'outputs/phase18/axes_v2'
RUN = ROOT / 'outputs/phase18/axes_v2_run'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, sort_keys=True, ensure_ascii=False, indent=2)
        stream.write('\n')


def expected_messages(item, plan_items, raw):
    if 'depends_on' not in item:
        return item['messages']
    a = read(raw / (item['depends_on'] + '.json'))['response']['choices'][0]['message']['content']
    return plan_items[item['depends_on']]['messages'] + [
        {'role': 'assistant', 'content': a}, {'role': 'user', 'content': item['b_user']}]


def verify(item, plan, plan_items, raw, *, legacy=False):
    saved, attempt_path = read(raw / (item['key'] + '.json')), raw / (item['key'] + '.attempt.json')
    attempt = read(attempt_path)
    if saved['attempt_sha256'] != sha(attempt_path):
        raise ValueError('attempt provenance changed: ' + item['key'])
    manifest = raw / 'run_manifest.json'
    if attempt['run_manifest_sha256'] != sha(manifest):
        raise ValueError('run manifest changed')
    run = read(manifest)
    scoring_mode(run, raw, plan['endpoint'], legacy=legacy)
    request = attempt['request']
    if legacy:
        sampling = dict(plan['sampling'], seed=item['seed'])
    else:
        sampling = guard.item_sampling(guard.plan_sampling(plan.get('sampling')), item)
    wanted = dict(sampling, model=plan['model'], stream=False, n=1,
                  messages=expected_messages(item, plan_items, raw))
    if request != wanted:
        raise ValueError('request differs from frozen plan: ' + item['key'])
    verify_record(saved, request, legacy=legacy)
    response = saved['response']
    if response['model'] != plan['model'] or len(response['choices']) != 1:
        raise ValueError('unexpected completion')
    return response


def cases_for(item, tasks, groups):
    if item['stage'] == 'B':
        task = tasks[item['task_id']]
        return task, task['cases'], 'B'
    task = groups[item['baseline_group_id']]
    return task, task['cases'], 'A'


def score_item(item, plan, plan_items, raw, tasks, groups, *, legacy=False):
    response = verify(item, plan, plan_items, raw, legacy=legacy)
    task, cases, stage = cases_for(item, tasks, groups)
    choice = response['choices'][0]
    status, error, files, observations = 'not_executed', None, {}, []
    if choice['finish_reason'] != 'stop':
        status = 'generation_incomplete'
    else:
        try:
            files, _ = extract(choice['message']['content'], task['required_files'])
        except (ValueError, TypeError) as failure:
            status, error = 'output_format_error', str(failure)
        else:
            result = evaluate(files, cases)
            status, observations = result['status'], result['observations']
    actual = {r['case_id']: r for r in observations}
    rows = []
    for case in cases:
        value = actual.get(case['case_id'], {'status': 'unexecuted'})
        passed = (value['status'] == 'returned' and value.get('input_unchanged') is True
                  and typed_equal(value['value'], case[stage]))
        rows.append({'case_id': case['case_id'], 'group': case['group'], 'passed': passed,
                     'witness_rules': [r for r, a in case['B_rule_ablations'].items() if a['distinguishes_rule']]
                     if stage == 'B' else [],
                     'exception': value.get('exception')})
    return {'key': item['key'], 'arm': item['arm'], 'stage': stage, 'sample': item['sample'],
            'task_id': item.get('task_id'), 'baseline_group_id': task['baseline_group_id'],
            'axis': task['axis'], 'level': task['level'], 'configuration': task['configuration'],
            'status': status, 'format_error': error, 'finish_reason': choice['finish_reason'],
            'usage': response.get('usage'), 'files': files,
            'case_count': len(rows), 'pass_count': sum(r['passed'] for r in rows), 'cases': rows}


def cluster_interval(values_by_cluster, reps=2000, seed=18):
    """95% bootstrap interval of a pooled rate, resampling clusters (configurations)."""
    clusters = [v for v in values_by_cluster.values() if v]
    if not clusters:
        return None
    rng = random.Random(seed)
    stats = []
    for _ in range(reps):
        pick = [rng.choice(clusters) for _ in clusters]
        total = sum(len(c) for c in pick)
        stats.append(sum(sum(c) for c in pick) / total)
    stats.sort()
    return [stats[int(0.025 * reps)], stats[int(0.975 * reps) - 1]]


def rate(rows, predicate=lambda r: True):
    chosen = [r for r in rows if predicate(r)]
    return {'passed': sum(r['passed'] for r in chosen), 'total': len(chosen)}


def aggregate(assessments):
    summary = []
    by_a = {(a['baseline_group_id'], a['sample']): a for a in assessments if a['stage'] == 'A'}
    for arm in ('given_A', 'self_A'):
        for axis in ('distance', 'scope', 'edge_reminders', 'baseline_complexity'):
            for level in range(3):
                items = [a for a in assessments if a['arm'] == arm and a['stage'] == 'B'
                         and a['axis'] == axis and a['level'] == level]
                if not items:
                    continue
                clusters = {}
                for a in items:
                    clusters.setdefault(a['configuration'], []).append(a['pass_count'] == a['case_count'])
                cases = [c for a in items for c in a['cases']]
                row = {'arm': arm, 'axis': axis, 'level': level, 'samples': len(items),
                       'B_all_pass': sum(a['pass_count'] == a['case_count'] for a in items),
                       'B_all_pass_ci95': cluster_interval(clusters),
                       'changed': rate(cases, lambda c: c['group'] == 'changed'),
                       'preserved': rate(cases, lambda c: c['group'] == 'preserved'),
                       'format_or_incomplete': sum(a['status'] != 'completed' for a in items)}
                rules = sorted({r for c in cases for r in c['witness_rules']})
                row['rule_witnesses'] = {r: rate(cases, lambda c, r=r: r in c['witness_rules']) for r in rules}
                if arm == 'self_A':
                    pairs = [(by_a.get((a['baseline_group_id'], a['sample'])), a) for a in items]
                    correct = [b for a, b in pairs if a and a['pass_count'] == a['case_count']]
                    row['A_all_pass'] = sum(1 for a, _ in pairs if a and a['pass_count'] == a['case_count'])
                    row['B_all_pass_given_A_correct'] = {'passed': sum(b['pass_count'] == b['case_count'] for b in correct),
                                                         'total': len(correct)}
                summary.append(row)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--legacy-superseded', action='store_true', help='Replay historical records without guarded provenance')
    args = parser.parse_args()
    raw = args.run / 'raw'
    run = read(raw / 'run_manifest.json')
    data, plan = dataset(legacy=args.legacy_superseded)
    mode = scoring_mode(run, raw, plan['endpoint'], legacy=args.legacy_superseded)
    if read(args.prepared / 'coordinator/contracts_v2.json') != data or read(args.prepared / 'axes_plan_v2.json') != plan:
        raise ValueError('frozen v2 preparation differs from source')
    if run['plan_sha256'] != sha(args.prepared / 'axes_plan_v2.json'):
        raise ValueError('run used a different plan file')
    print(json.dumps({'sampling_provenance': mode}), flush=True)
    from cpu_sandbox import preflight
    if not preflight(IMAGE)['passed']:
        raise ValueError('sandbox preflight failed')
    tasks = {t['task_id']: t for t in data['tasks']}
    groups = {}
    for t in data['tasks']:
        groups.setdefault(t['baseline_group_id'], t)
    plan_items = {i['key']: i for i in plan['items']}
    present = [i for i in plan['items'] if (raw / (i['key'] + '.json')).exists()]
    out = args.run / 'assessments'

    def one(item):
        path = out / (item['key'] + '.json')
        if path.exists():
            result = read(path)
            if result.get('sampling_provenance') != mode and not (
                    args.legacy_superseded and 'sampling_provenance' not in result):
                raise ValueError('checkpoint lacks the selected sampling provenance label')
            verify(item, plan, plan_items, raw, legacy=args.legacy_superseded)
            return result
        result = score_item(item, plan, plan_items, raw, tasks, groups, legacy=args.legacy_superseded)
        result['sampling_provenance'] = mode
        result['manifest_sha256'] = data['manifest_sha256']
        result['evaluator_sha256'] = sha(Path(__file__))
        write_new(path, result)
        return result

    with ThreadPoolExecutor(args.workers) as pool:
        assessments = list(pool.map(one, present))
    summary = {'schema_version': 'p18_axes_v2_summary', 'planned_items': len(plan['items']),
               'sampling_provenance': mode,
               'scored_items': len(assessments), 'missing_items': len(plan['items']) - len(assessments),
               'rows': aggregate(assessments), 'new_model_calls': 0, 'gpu_used': False}
    target = args.run / 'summary_v2.json'
    if target.exists():
        raise ValueError('summary exists; inspect before replacing')
    write_new(target, summary)
    print(json.dumps({k: summary[k] for k in ('planned_items', 'scored_items', 'missing_items')}))


if __name__ == '__main__':
    main()
