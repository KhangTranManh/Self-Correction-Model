"""Score the scope temperature sweep in the pinned CPU sandbox and aggregate (no model calls).

Reuses score_axes_v2.score_item (same provenance checks, extraction and sandbox) and the
analyze_scope_v2 failure taxonomy. Writes assessments/<temperature>/ and summary_v1.json.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from analyze_scope_v2 import classify
from score_axes_v2 import IMAGE, cluster_interval, rate, read, read_cached_assessments, score_item, sha, write_new
from prepare_axes_v2 import dataset

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'outputs/phase18/scope_temp_v1'
ORDER = ('t000', 't070', 't100')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--labels', nargs='+', default=list(ORDER))
    parser.add_argument('--summary', default='summary_v1.json')
    args = parser.parse_args()
    from cpu_sandbox import preflight
    if not preflight(IMAGE)['passed']:
        raise ValueError('sandbox preflight failed')
    data, _ = dataset()
    tasks = {t['task_id']: t for t in data['tasks']}
    groups = {t['baseline_group_id']: t for t in data['tasks']}
    rows = []
    for name in args.labels:
        plan = read(RUN / 'plans' / name / 'axes_plan_v2.json')
        raw = RUN / name / 'raw'
        if read(raw / 'run_manifest.json')['plan_sha256'] != sha(RUN / 'plans' / name / 'axes_plan_v2.json'):
            raise ValueError('run used a different plan: ' + name)
        plan_items = {i['key']: i for i in plan['items']}
        present = [i for i in plan['items'] if (raw / (i['key'] + '.json')).exists()]
        out = RUN / 'assessments' / name
        cached = read_cached_assessments(out, plan['items'], data['manifest_sha256'])

        def one(item):
            key = item['key']
            if key in cached:
                return cached[key]
            result = score_item(item, plan, plan_items, raw, tasks, groups)
            result['manifest_sha256'] = data['manifest_sha256']
            result['temperature_label'] = name
            label, detail = classify(result, raw)
            result['failure_class'], result['refund_precedence_bug'] = label, detail.get('refund_precedence_bug')
            write_new(out / (key + '.json'), result)
            return result

        with ThreadPoolExecutor(args.workers) as pool:
            assessments = list(pool.map(one, present))
        for level in range(3):
            items = [a for a in assessments if a['level'] == level]
            clusters = {}
            for a in items:
                clusters.setdefault(a['configuration'], []).append(a['pass_count'] == a['case_count'])
            cases = [c for a in items for c in a['cases']]
            distinct = Counter(json.dumps(a['files'], sort_keys=True) for a in items if a['files'])
            rows.append({'temperature': plan['sampling']['temperature'], 'label': name, 'level': level,
                         'samples': len(items), 'planned': sum(1 for i in plan['items'] if i['task_id'].endswith('L%d' % level)),
                         'B_all_pass': sum(a['pass_count'] == a['case_count'] for a in items),
                         'B_all_pass_ci95': cluster_interval(clusters),
                         'changed': rate(cases, lambda c: c['group'] == 'changed'),
                         'preserved': rate(cases, lambda c: c['group'] == 'preserved'),
                         'failure_classes': dict(Counter(a['failure_class'] for a in items)),
                         'precedence_bug_samples': sum(bool(a['refund_precedence_bug']) for a in items),
                         'distinct_outputs_per_configuration': {
                             str(k): len({json.dumps(a['files'], sort_keys=True) for a in items if a['configuration'] == k})
                             for k in sorted({a['configuration'] for a in items})},
                         'distinct_outputs_total': len(distinct)})
    summary = {'schema_version': 'p18_scope_temp_summary_v1', 'rows': rows, 'new_model_calls': 0,
               'gpu_used': False, 'sampling': {n: read(RUN / 'plans' / n / 'axes_plan_v2.json')['sampling'] for n in args.labels}}
    write_new(RUN / args.summary, summary)
    for r in rows:
        print(r['label'], 'L%d' % r['level'], '%d/%d' % (r['B_all_pass'], r['samples']), r['failure_classes'])


if __name__ == '__main__':
    main()
