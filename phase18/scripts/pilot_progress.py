"""Verify completed assessment hashes and summarize only scored A/B pairs."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from prepare_pilot100 import canonical


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(directory):
    manifest = directory / 'coordinator/contracts_v1.json'
    tasks = {t['task_id']: t for t in read(manifest)['tasks']}
    totals = Counter()
    family_totals = {}
    evidence = {}
    for path in sorted((directory / 'assessments').glob('batch_*_B.json')):
        after = read(path)
        before_path = path.with_name(path.name.replace('_B.json', '_A.json'))
        before = read(before_path)
        for source_path, report in ((path, after), (before_path, before)):
            body = dict(report)
            digest = body.pop('assessment_sha256')
            if canonical(body) != digest or report['manifest_sha256'] != sha(manifest):
                raise ValueError('assessment hash/manifest mismatch')
            evidence[source_path.name] = sha(source_path)
        if [r['task_id'] for r in before['rows']] != [r['task_id'] for r in after['rows']]:
            raise ValueError('pairing mismatch')
        for old, new in zip(before['rows'], after['rows']):
            task = tasks[new['task_id']]
            if any(sha(directory / 'code' / (row['task_id'] + '_' + row['version'] + '.py')) != row['file_sha256']
                   for row in (old, new)):
                raise ValueError('candidate code changed')
            counts = Counter({'completed_pairs': 1,
                              'A_all_pass_tasks': int(old['pass_count'] == old['case_count']),
                              'B_all_pass_tasks': int(new['pass_count'] == new['case_count'])})
            previous = {c['case_id']: c for c in old['cases']}
            counts['unexecuted_B_cases'] = new['case_count'] - len(new['cases'])
            counts['B_pass_cases'] = new['pass_count']
            counts['B_total_cases'] = new['case_count']
            for test, case in zip(task['cases'], new['cases']):
                if case['case_id'] != test['case_id']:
                    raise ValueError('case ordering changed')
                group = test['group']
                counts[group + '_cases_executed'] += 1
                counts[group + '_B_pass'] += int(case['passed'])
                old_case = previous.get(case['case_id'])
                if group == 'preserved':
                    counts['lost_preserved_previous_passes'] += int(bool(old_case and old_case['passed'] and not case['passed']))
                if group == 'changed' and old_case:
                    observation = old_case['actual']
                    a_passes_b = observation['status'] == 'returned' and observation.get('value') == {
                        'value': test['B'], 'input_unchanged': True}
                    counts['changed_A_against_B_pass'] += int(a_passes_b)
            totals.update(counts)
            family_totals.setdefault(task['family'], Counter()).update(counts)
    result = {'schema_version': 'p18_pilot100_progress_v1', 'manifest_file_sha256': sha(manifest),
              'totals': dict(totals), 'families': {k: dict(v) for k, v in family_totals.items()},
              'assessment_file_sha256': evidence, 'target_pairs': 100,
              'limit': 'Counts refer to scored instances in four related families, not independent model calls or independent task families.'}
    result['progress_sha256'] = canonical(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = summarize(args.directory)
    if args.output:
        with args.output.open('x', encoding='utf-8', newline='\n') as stream:
            json.dump(report, stream, sort_keys=True, indent=2)
            stream.write('\n')
    print(json.dumps(report['totals']))


if __name__ == '__main__':
    main()
