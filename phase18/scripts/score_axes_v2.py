"""Score axes v2 samples in the module-aware CPU sandbox and aggregate; no model calls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random

from axes_sandbox import EXTRACTOR_VERSION, IMAGE, evaluate, extract, typed_equal
from prepare_axes_v2 import dataset, digest

ROOT = Path(__file__).resolve().parents[2]
PREPARED = ROOT / 'outputs/phase18/axes_v2'
RUN = ROOT / 'outputs/phase18/axes_v2_run'


class ArtifactError(ValueError):
    """An unreadable or inconsistent run artifact, with a content-free diagnostic."""


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


SCORER_PROVENANCE = {
    'evaluator_sha256': sha(Path(__file__)),
    'sandbox_sha256': sha(Path(__file__).with_name('axes_sandbox.py')),
    'extractor_version': EXTRACTOR_VERSION,
}


def read_record(path, label):
    def unique(pairs):
        value = dict(pairs)
        if len(value) != len(pairs):
            raise ValueError('duplicate record key')
        return value

    try:
        payload = path.read_bytes()
        value = json.loads(payload.decode('utf-8'), object_pairs_hook=unique)
        if not isinstance(value, dict):
            raise ValueError('expected object')
    except FileNotFoundError:
        raise ArtifactError(f'missing {label}') from None
    except (OSError, ValueError, RecursionError):
        raise ArtifactError(f'unreadable {label}') from None
    return value, hashlib.sha256(payload).hexdigest()


def frozen_preparation(prepared):
    plan, plan_sha = read_record(prepared / 'axes_plan_v2.json', 'frozen plan')
    contracts, _ = read_record(prepared / 'coordinator/contracts_v2.json', 'frozen contracts')
    data, source_plan = dataset()
    if digest(contracts) != digest(data) or digest(plan) != digest(source_plan):
        raise ArtifactError('frozen v2 preparation differs from source dataset')
    return data, plan, plan_sha


def read_cached_assessments(out, items, manifest_sha):
    cached = {}
    for item in items:
        key = item['key']
        path = out / (key + '.json')
        if path.exists():
            row, _ = read_record(path, f'assessment {key}')
            expected = dict(SCORER_PROVENANCE, manifest_sha256=manifest_sha, key=key,
                            arm=item['arm'], stage=item['stage'])
            if any(row.get(field) != value for field, value in expected.items()) or 'recovery' not in row:
                raise ArtifactError(f'{key}: stale assessment; use a separate assessment directory')
            cached[key] = row
    return cached


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, sort_keys=True, ensure_ascii=False, indent=2)
        stream.write('\n')


def expected_messages(item, plan_items, raw):
    if 'depends_on' not in item:
        return item['messages']
    depends_on = item['depends_on']
    previous, _ = read_record(raw / (depends_on + '.json'), f'dependency response {depends_on}')
    try:
        a = previous['response']['choices'][0]['message']['content']
    except (KeyError, TypeError, IndexError):
        raise ArtifactError(f'invalid dependency response {depends_on}') from None
    return plan_items[item['depends_on']]['messages'] + [
        {'role': 'assistant', 'content': a}, {'role': 'user', 'content': item['b_user']}]


def verify(item, plan, plan_items, raw):
    key = item['key']
    saved, _ = read_record(raw / (key + '.json'), 'raw response')
    attempt, attempt_sha = read_record(raw / (key + '.attempt.json'), 'raw attempt')
    _, manifest_sha = read_record(raw / 'run_manifest.json', 'raw run manifest')
    if saved.get('key') != key:
        raise ArtifactError('raw response key differs from plan')
    if saved.get('attempt_sha256') != attempt_sha or type(attempt.get('maximum_dispatches')) is not int or (
            attempt['maximum_dispatches'] != 1):
        raise ArtifactError('attempt provenance differs from response')
    if attempt.get('run_manifest_sha256') != manifest_sha:
        raise ArtifactError('attempt refers to a different run manifest')
    wanted = dict(plan['sampling'], model=plan['model'], seed=item['seed'], stream=False, n=1,
                  messages=expected_messages(item, plan_items, raw))
    if digest(attempt.get('request')) != digest(wanted):
        raise ArtifactError('request differs from frozen plan')
    try:
        response = saved['response']
        choices = response['choices']
        if response['model'] != plan['model'] or not isinstance(choices, list) or len(choices) != 1:
            raise ValueError('unexpected model or choice count')
        choice = choices[0]
        if not isinstance(choice['finish_reason'], str) or not choice['finish_reason']:
            raise ValueError('missing finish reason')
        if choice['finish_reason'] == 'stop' and (
                not isinstance(choice['message'], dict) or 'content' not in choice['message']):
            raise ValueError('missing stopped content')
    except (KeyError, TypeError, ValueError):
        raise ArtifactError('invalid model response envelope') from None
    return response


def cases_for(item, tasks, groups):
    if item['stage'] == 'B':
        task = tasks[item['task_id']]
        return task, task['cases'], 'B'
    task = groups[item['baseline_group_id']]
    return task, task['cases'], 'A'


def score_item(item, plan, plan_items, raw, tasks, groups):
    response = verify(item, plan, plan_items, raw)
    task, cases, stage = cases_for(item, tasks, groups)
    choice = response['choices'][0]
    status, error, recovery, files, observations = 'not_executed', None, None, {}, []
    if choice['finish_reason'] != 'stop':
        status = 'generation_incomplete'
    else:
        try:
            files, recovery = extract(choice['message']['content'], task['required_files'])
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
    return {**SCORER_PROVENANCE, 'key': item['key'], 'arm': item['arm'], 'stage': stage, 'sample': item['sample'],
            'task_id': item.get('task_id'), 'baseline_group_id': task['baseline_group_id'],
            'axis': task['axis'], 'level': task['level'], 'configuration': task['configuration'],
            'status': status, 'format_error': error, 'finish_reason': choice['finish_reason'], 'recovery': recovery,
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
    args = parser.parse_args()
    data, plan, plan_sha = frozen_preparation(PREPARED)
    raw = RUN / 'raw'
    if read(raw / 'run_manifest.json')['plan_sha256'] != plan_sha:
        raise ValueError('run used a different plan file')
    out = RUN / 'assessments'
    cached = read_cached_assessments(out, plan['items'], data['manifest_sha256'])
    from cpu_sandbox import preflight
    if not preflight(IMAGE)['passed']:
        raise ValueError('sandbox preflight failed')
    tasks = {t['task_id']: t for t in data['tasks']}
    groups = {}
    for t in data['tasks']:
        groups.setdefault(t['baseline_group_id'], t)
    plan_items = {i['key']: i for i in plan['items']}
    present = [i for i in plan['items'] if (raw / (i['key'] + '.json')).exists()]

    def one(item):
        key = item['key']
        if key in cached:
            return cached[key]
        result = score_item(item, plan, plan_items, raw, tasks, groups)
        result['manifest_sha256'] = data['manifest_sha256']
        write_new(out / (key + '.json'), result)
        return result

    with ThreadPoolExecutor(args.workers) as pool:
        assessments = list(pool.map(one, present))
    summary = {'schema_version': 'p18_axes_v2_summary', 'planned_items': len(plan['items']),
               'scored_items': len(assessments), 'missing_items': len(plan['items']) - len(assessments),
               'rows': aggregate(assessments), 'new_model_calls': 0, 'gpu_used': False}
    target = RUN / 'summary_v2.json'
    if target.exists():
        raise ValueError('summary exists; inspect before replacing')
    write_new(target, summary)
    print(json.dumps({k: summary[k] for k in ('planned_items', 'scored_items', 'missing_items')}))


if __name__ == '__main__':
    main()
