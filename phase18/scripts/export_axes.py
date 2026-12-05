"""Verify evidence and export aggregate and per-axis results without model calls."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from axes_sandbox import extract, typed_equal
from prepare_difficulty_axes import dataset, digest
from score_axes import ROOT, read, sha, verify_response, write


def counts(row):
    a, b = row['A'], row['B']
    ac = a['pass_count'] == a['case_count']
    bc = b['pass_count'] == b['case_count']
    out = Counter({'B_branches': 1, 'A_correct_branches': int(ac), 'B_all_pass_branches': int(bc),
        'A_correct_then_B_correct': int(ac and bc), 'A_pass_cases': a['pass_count'],
        'B_pass_cases': b['pass_count'], 'cases_per_stage': b['case_count']})
    for before, after in zip(a['cases'], b['cases']):
        group = after['group']
        out[group + '_cases'] += 1
        out[group + '_B_pass'] += int(after['passed'])
        validity = 'invalid' if after['expected'] is None else 'valid'
        out[validity + '_B_cases'] += 1
        out[validity + '_B_pass'] += int(after['passed'])
        if group == 'preserved':
            out['previous_preserved_passes_lost'] += int(before['passed'] and not after['passed'])
        if after.get('fee_component_group', group) == 'preserved':
            def component(value):
                return value.get('fee_cents') if type(value) is dict else value
            actual = after.get('actual', {})
            semantic_pass = (actual.get('status') == 'returned' and actual.get('input_unchanged') is True
                             and typed_equal(component(actual.get('value')), component(after['expected'])))
            if after['expected'] is None:
                semantic_pass = after['passed']
            out['fee_component_preserved_cases'] += 1
            out['fee_component_preserved_B_pass'] += int(semantic_pass)
            out['previous_fee_component_passes_lost'] += int(before['passed'] and not semantic_pass)
        for rule, witness in after['rule_witnesses'].items():
            out[rule + '_witness_cases'] += 1
            out[rule + '_witness_B_pass'] += int(witness['passed'])
            out[rule + '_matches_without_rule'] += int(witness['matches_without_rule'])
    return out


def build(directory):
    frozen = ROOT / 'outputs/phase18/difficulty_axes_v1/coordinator/contracts_v1.json'
    data = read(frozen)
    if data != dataset():
        raise ValueError('frozen manifest changed')
    raw = directory / 'raw'
    completed = read(raw / 'completed.json')
    if completed['calls'] != 100 or completed['B_branches'] != 60 or completed['unique_A'] != 40:
        raise ValueError('incomplete inference receipt')
    totals, groups, ids, usage = Counter(), defaultdict(Counter), {}, Counter()
    baselines, rows, call_table, failures = {}, [], {}, []
    for task in data['tasks']:
        path = directory / 'assessments' / (task['task_id'] + '.json')
        row = read(path)
        body = dict(row)
        checksum = body.pop('assessment_sha256')
        if digest(body) != checksum or row['task_sha256'] != task['task_sha256']:
            raise ValueError('assessment changed')
        for stage in ('A', 'B'):
            key, raw_path, response = verify_response(directory, task, stage)
            observed = row[stage]
            if observed['response_file_sha256'] != sha(raw_path) or observed['response_id'] != response['id']:
                raise ValueError('response/assessment binding differs')
            if response['id'] in ids and ids[response['id']] != key:
                raise ValueError('response ID reused across calls')
            ids[response['id']] = key
            if key not in call_table:
                call_usage = response['usage']
                usage.update({k: call_usage[k] for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')})
                call_table[key] = {'key': key, 'axis': task['axis'], 'stage': stage,
                    **{k: call_usage[k] for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')},
                    'finish_reason': response['choices'][0]['finish_reason'], 'wall_seconds': read(raw_path)['wall_seconds']}
            if observed['source_sha256']:
                files, recovery = extract(response['choices'][0]['message']['content'], task['required_files'])
                code = directory / 'candidates' / stage / (task['baseline_group_id'] if stage == 'A' else task['task_id'])
                for name, source in files.items():
                    import hashlib
                    expected_hash = hashlib.sha256(source.encode()).hexdigest()
                    if sha(code / name) != expected_hash or observed['source_sha256'][name] != expected_hash:
                        raise ValueError('candidate source changed')
            if len(observed['cases']) != len(task['cases']):
                raise ValueError('case accounting incomplete')
            for c, frozen_case in zip(observed['cases'], task['cases']):
                if (c['case_id'] != frozen_case['case_id'] or not typed_equal(c['expected'], frozen_case[stage])
                        or c['entrypoint'] != frozen_case['entrypoint'] or c['group'] != frozen_case['group']):
                    raise ValueError('case definition differs')
                value = c['actual']
                passed = value['status'] == 'returned' and value['input_unchanged'] is True and typed_equal(value['value'], c['expected'])
                if passed != c['passed']:
                    raise ValueError('saved case score differs')
                if not passed:
                    failures.append({'axis': task['axis'], 'level': task['level'], 'task_id': task['task_id'],
                        'candidate_key': key, 'stage': stage, 'case_id': c['case_id'], 'entrypoint': c['entrypoint'],
                        'group': c['group'], 'expected': json.dumps(c['expected'], ensure_ascii=False),
                        'actual': json.dumps(c['actual'], ensure_ascii=False),
                        'reason': value.get('exception', value.get('reason', 'value_type_or_mutation_mismatch'))})
            if observed['pass_count'] != sum(c['passed'] for c in observed['cases']):
                raise ValueError('pass accounting differs')
        baseline = {'all_pass': row['A']['pass_count'] == row['A']['case_count'],
                    'pass_count': row['A']['pass_count'], 'case_count': row['A']['case_count']}
        group = task['baseline_group_id']
        if group in baselines and baseline != baselines[group]:
            raise ValueError('shared A baseline outcomes differ')
        baselines[group] = baseline
        count = counts(row)
        totals.update(count)
        groups[(task['axis'], task['level'])].update(count)
        rows.append({'task_id': task['task_id'], 'axis': task['axis'], 'level': task['level'],
                     'configuration': task['configuration'], 'baseline_group_id': group,
                     'counts': dict(count), 'assessment_file_sha256': sha(path)})
    if len(ids) != 100 or len(baselines) != 40:
        raise ValueError('call/cohort accounting differs')
    summary = {'schema_version': 'p18_axes_summary_v1', 'model': read(directory / 'deployment.json'),
        'completed': completed, 'totals': dict(totals), 'usage': dict(usage), 'distinct_model_calls': len(ids),
        'unique_A_baselines': len(baselines), 'unique_A_correct': sum(b['all_pass'] for b in baselines.values()),
        'distinct_A_contract_texts': len({t['contract_A'] for t in data['tasks']}),
        'by_axis_level': [{'axis': axis, 'level': level, **dict(c)} for (axis, level), c in sorted(groups.items())],
        'rows': rows, 'frozen_manifest_file_sha256': sha(frozen),
        'run_manifest_file_sha256': sha(raw / 'run_manifest.json'),
        'limits': data['limits'] + ['Five parameter configurations per level; no broad benchmark or independent-family accuracy claim.',
            'A baselines shared across B branches are counted once in call/usage totals; branch correctness counts repeat shared A where appropriate.',
            'Comparison within axes only. JSON filename-to-source transport differs from the earlier plain-code pilot.'],
        'training_performed': False}
    summary['summary_sha256'] = digest(summary)
    return summary, list(call_table.values()), failures


def table(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def failure_category(case):
    actual = case['actual']
    if actual['status'] != 'returned':
        return actual.get('exception', actual.get('reason', actual['status']))
    if actual.get('input_unchanged') is not True:
        return 'input_mutation'
    if case['expected'] is None:
        return 'invalid_input_accepted'
    if type(actual.get('value')) is not type(case['expected']):
        return 'wrong_output_type'
    return 'wrong_value_or_shape'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    summary, calls, failures = build(args.directory)
    export = args.directory / 'export'
    if args.verify_only:
        if read(export / 'summary.json') != summary:
            raise ValueError('export summary differs')
        print(json.dumps({'verified': True, 'summary_sha256': summary['summary_sha256'], 'new_model_calls': 0}))
        return
    export.mkdir(exist_ok=False)
    write(export / 'summary.json', summary)
    table(export / 'overview.csv', summary['by_axis_level'])
    table(export / 'model_calls.csv', calls)
    table(export / 'failures.csv', failures)
    failure_groups = Counter()
    for task in dataset()['tasks']:
        assessment = read(args.directory / 'assessments' / (task['task_id'] + '.json'))
        for stage in ('A', 'B'):
            for case in assessment[stage]['cases']:
                if not case['passed']:
                    failure_groups[(task['axis'], stage, failure_category(case))] += 1
    write(export / 'failure_categories.json', {'unit': 'failed case rows; shared A repeats across B branches',
        'groups': [{'axis': axis, 'stage': stage, 'category': category, 'cases': n}
                   for (axis, stage, category), n in sorted(failure_groups.items())]})
    paired = []
    for axis in ('distance', 'scope', 'edge_reminders', 'baseline_complexity'):
        axis_dir = export / 'by_axis' / axis
        axis_dir.mkdir(parents=True)
        for level in range(3):
            selected = [r for r in summary['rows'] if r['axis'] == axis and r['level'] == level]
            write(axis_dir / ('level_%d.json' % level), {
                'metrics': next(r for r in summary['by_axis_level'] if r['axis'] == axis and r['level'] == level),
                'assessments': [read(args.directory / 'assessments' / (r['task_id'] + '.json')) for r in selected]})
        for configuration in range(5):
            row = {'axis': axis, 'configuration': configuration}
            for level in range(3):
                item = next(r for r in summary['rows'] if r['axis'] == axis and r['configuration'] == configuration and r['level'] == level)
                row['L%d_A_correct' % level] = item['counts']['A_correct_branches']
                row['L%d_B_correct' % level] = item['counts']['B_all_pass_branches']
            paired.append(row)
    table(export / 'paired_levels.csv', paired)
    lines = ['Phase 18 difficulty axes results',
             'Model: ' + summary['model']['model_id'],
             'Actual calls: 40 A generations and 60 independent B branches.',
             'A generation groups: 40; distinct A contract texts: ' + str(summary['distinct_A_contract_texts']),
             'A groups passing every case: ' + str(summary['unique_A_correct']) + '/40',
             'Each level has only five parameter configurations in one fee family.',
             'Compare within axes only; do not attribute differences from the earlier pilot solely to difficulty.',
             'The earlier pilot used different prompt/response framing and a different case cohort.',
             '', 'axis | level | A-correct branches | B-correct branches | B passing cases']
    for row in summary['by_axis_level']:
        lines.append('%s | %d | %d/5 | %d/5 | %d/%d' % (row['axis'], row['level'],
            row['A_correct_branches'], row['B_all_pass_branches'], row['B_pass_cases'], row['cases_per_stage']))
    lines += ['', 'See overview.csv for per-rule witness and preservation metrics.',
              'See paired_levels.csv for comparisons sharing the same configuration.',
              'Raw responses, source code and case-level assessments are included.',
              'No feedback, repair generations or training occurred. SSH credentials are excluded.']
    if not summary['unique_A_correct']:
        lines += ['', 'No A baseline passed all cases. A-correct adaptation success is undefined, not zero.',
                  'Baseline failures prevent this run from establishing a reliable difficulty threshold.']
    with (export / 'RESULTS.txt').open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(lines) + '\n')
    print(json.dumps({'totals': summary['totals'], 'by_axis_level': summary['by_axis_level'],
                      'unique_A_correct': summary['unique_A_correct'], 'usage': summary['usage']}))


if __name__ == '__main__':
    main()
