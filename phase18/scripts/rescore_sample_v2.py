"""Re-score a seeded sample of stored axes v2 items and compare with the stored assessments.

Read-only with respect to the run directory: fresh assessments are kept in memory and only
the comparison report is written, to a new file outside outputs/. No model calls, CPU only.
Exit status 0 means every sampled item matched and every plan item has a stored assessment;
1 means a mismatch, a missing assessment, or an error (the report is still written).

    python phase18/scripts/rescore_sample_v2.py --n 50 --seed 18 --report <new file>.json
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import platform
import random
import subprocess

import score_axes_v2 as scorer
from axes_sandbox import IMAGE, sandbox_status

# Fields that describe the scoring environment rather than the assessment itself.
VOLATILE = ('evaluator_sha256',)


def sample_keys(keys, n, seed):
    keys = sorted(keys)
    if n > len(keys):
        raise ValueError('sample size %d exceeds %d stored assessments' % (n, len(keys)))
    return sorted(random.Random(seed).sample(keys, n))


def differences(stored, fresh, path=''):
    """Return a list of JSON paths at which two decoded JSON values differ (type-exact)."""
    if type(stored) is not type(fresh):
        return [path or '$']
    if isinstance(stored, dict):
        out = []
        for key in sorted(set(stored) | set(fresh)):
            sub = path + '.' + str(key)
            if key not in stored or key not in fresh:
                out.append(sub)
            else:
                out.extend(differences(stored[key], fresh[key], sub))
        return out
    if isinstance(stored, list):
        if len(stored) != len(fresh):
            return [(path or '$') + '[len]']
        out = []
        for index, (a, b) in enumerate(zip(stored, fresh)):
            out.extend(differences(a, b, '%s[%d]' % (path, index)))
        return out
    return [] if stored == fresh else [path or '$']


def compare(stored, fresh):
    stripped = [{k: v for k, v in a.items() if k not in VOLATILE} for a in (stored, fresh)]
    return differences(*stripped)


def docker_server():
    try:
        return subprocess.run(['docker', 'version', '--format', '{{.Server.Version}} {{.Server.Os}}/{{.Server.Arch}}'],
                              capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


def check_report_path(report, run):
    """The report must be a new file and must not be written into the stored run."""
    if report.exists():
        raise ValueError('report exists; choose a new path')
    if report.resolve().is_relative_to(run.resolve()):
        raise ValueError('report path is inside the run directory; write it elsewhere')


def coverage(plan_keys, stored_keys):
    """Plan items without a stored assessment, and stored files that are not plan items."""
    plan_keys, stored_keys = set(plan_keys), set(stored_keys)
    return sorted(plan_keys - stored_keys), sorted(stored_keys - plan_keys)


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write('\n')


def run_check(args):
    status = sandbox_status()
    if not status['ready']:
        raise ValueError('sandbox not ready: ' + status['reason'])
    from cpu_sandbox import preflight
    if not preflight(IMAGE)['passed']:
        raise ValueError('sandbox preflight failed')

    data, plan = scorer.dataset()
    if (scorer.read(args.prepared / 'coordinator/contracts_v2.json') != data
            or scorer.read(args.prepared / 'axes_plan_v2.json') != plan):
        raise ValueError('frozen v2 preparation differs from source')
    raw, stored_dir = args.run / 'raw', args.run / 'assessments'
    if scorer.read(raw / 'run_manifest.json')['plan_sha256'] != scorer.sha(args.prepared / 'axes_plan_v2.json'):
        raise ValueError('run used a different plan file')
    tasks = {t['task_id']: t for t in data['tasks']}
    groups = {}
    for t in data['tasks']:
        groups.setdefault(t['baseline_group_id'], t)
    plan_items = {i['key']: i for i in plan['items']}
    missing, unexpected = coverage(plan_items, [p.stem for p in stored_dir.glob('*.json')])
    # Sample from the plan, not from what happens to be stored, so a missing assessment can be drawn.
    keys = sample_keys(plan_items, args.n, args.seed)
    current_evaluator = scorer.sha(Path(scorer.__file__))

    def one(key):
        path = stored_dir / (key + '.json')
        if not path.exists():
            return {'key': key, 'match': False, 'error': 'no stored assessment'}
        stored = scorer.read(path)
        try:
            fresh = scorer.score_item(plan_items[key], plan, plan_items, raw, tasks, groups)
        except (RuntimeError, OSError, ValueError) as failure:
            return {'key': key, 'match': False, 'error': type(failure).__name__ + ': ' + str(failure)[:300]}
        fresh['manifest_sha256'] = data['manifest_sha256']
        diff = compare(stored, fresh)
        return {'key': key, 'match': not diff, 'differences': diff[:20], 'status': fresh['status'],
                'pass_count': fresh['pass_count'], 'case_count': fresh['case_count'],
                'stored_evaluator_sha256_equal': stored.get('evaluator_sha256') == current_evaluator}

    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(one, keys))
    matched = sum(r['match'] for r in rows)
    return {'planned_items': len(plan_items), 'missing_assessments': missing,
            'unexpected_assessments': unexpected, 'matched': matched,
            'mismatched': [r['key'] for r in rows if not r['match']], 'items': rows,
            'passed': matched == args.n and not missing and not unexpected}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=scorer.RUN)
    parser.add_argument('--prepared', type=Path, default=scorer.PREPARED)
    parser.add_argument('--n', type=int, default=50)
    parser.add_argument('--seed', type=int, default=18)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--report', type=Path, required=True,
                        help='new JSON file outside the run directory; must not exist')
    args = parser.parse_args(argv)
    try:
        check_report_path(args.report, args.run)
    except ValueError as refused:
        raise SystemExit(str(refused))
    report = {'schema_version': 'p18_rescore_sample_v2', 'run': args.run.name, 'image': IMAGE,
              'docker_server': docker_server(), 'host_os': platform.system(),
              'n': args.n, 'seed': args.seed, 'ignored_fields': list(VOLATILE),
              'new_model_calls': 0, 'gpu_used': False}
    try:
        report.update(run_check(args))
    except Exception as failure:  # noqa: BLE001 - any failure must still leave a report
        report.update({'passed': False, 'error': type(failure).__name__ + ': ' + str(failure)})
    write_report(args.report, report)
    print(json.dumps({k: report.get(k) for k in ('n', 'seed', 'passed', 'matched', 'mismatched',
                                                 'missing_assessments', 'error')}))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
