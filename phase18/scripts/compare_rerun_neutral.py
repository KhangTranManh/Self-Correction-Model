"""Compare the neutral-default rerun with the original Qwen results (CPU only, no model calls).

Original runs inherited repetition_penalty 1.1 and top_k 20 from the model's generation
config; the rerun used identical requests on a `--generation-config vllm` server.
Writes outputs/phase18/rerun_neutral_v1/comparison_v1.json.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD, NEW = ROOT / 'outputs/phase18', ROOT / 'outputs/phase18/rerun_neutral_v1'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def v2_rows(summary):
    return {'%s|%s|L%d' % (r['arm'], r['axis'], r['level']): r for r in summary['rows']}


def v1_totals(directory):
    totals = {'A_all_pass_groups': set(), 'B_all_pass': 0, 'B_pass': 0, 'B_cases': 0, 'changed_pass': 0,
              'changed_total': 0, 'branches': 0, 'by_axis_level': {}}
    for path in sorted((directory / 'assessments').glob('*.json')):
        a = read(path)
        b = a['B']
        totals['branches'] += 1
        totals['B_pass'] += b['pass_count']
        totals['B_cases'] += b['case_count']
        full = b['pass_count'] == b['case_count']
        totals['B_all_pass'] += full
        if a['A']['pass_count'] == a['A']['case_count']:
            totals['A_all_pass_groups'].add(a['baseline_group_id'])
        changed = [c for c in b.get('cases', []) if c.get('group') == 'changed']
        totals['changed_total'] += len(changed)
        totals['changed_pass'] += sum(bool(c.get('passed')) for c in changed)
        key = '%s|L%d' % (a['axis'], a['level'])
        cell = totals['by_axis_level'].setdefault(key, [0, 0, 0])
        cell[0] += b['pass_count']
        cell[1] += b['case_count']
        cell[2] += full
    totals['A_all_pass_groups'] = len(totals['A_all_pass_groups'])
    return totals


def main():
    old2, new2 = v2_rows(read(OLD / 'axes_v2_run/summary_v2.json')), v2_rows(read(NEW / 'summary_v2.json'))
    v2 = []
    for key in old2:
        o, n = old2[key], new2[key]
        v2.append({'row': key, 'B_all_pass_old': o['B_all_pass'], 'B_all_pass_new': n['B_all_pass'], 'samples': n['samples'],
                   'changed_old': [o['changed']['passed'], o['changed']['total']],
                   'changed_new': [n['changed']['passed'], n['changed']['total']],
                   'preserved_old': [o['preserved']['passed'], o['preserved']['total']],
                   'preserved_new': [n['preserved']['passed'], n['preserved']['total']],
                   'format_old': o['format_or_incomplete'], 'format_new': n['format_or_incomplete'],
                   'A_all_pass_old': o.get('A_all_pass'), 'A_all_pass_new': n.get('A_all_pass'),
                   'B_given_A_correct_new': n.get('B_all_pass_given_A_correct')})
    result = {'schema_version': 'p18_rerun_neutral_comparison_v1', 'new_model_calls': 0, 'axes_v2': v2,
              'axes_v1': {'old': v1_totals(OLD / 'axes_run_v1'), 'new': v1_totals(NEW / 'v1')},
              'tp2': {'old': read(OLD / 'gpu_serving_tp2_v1/summary_v1.json')['totals'],
                      'new': read(NEW / 'tp2/assessment_v1.json')['totals']}}
    target = NEW / 'comparison_v1.json'
    target.write_text(json.dumps(result, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    for r in v2:
        print('%-36s B_all %2d -> %2d /%d  changed %4d/%d -> %4d/%d  preserved %4d -> %4d  fmt %d -> %d  A_all %s -> %s %s' % (
            r['row'], r['B_all_pass_old'], r['B_all_pass_new'], r['samples'], r['changed_old'][0], r['changed_old'][1],
            r['changed_new'][0], r['changed_new'][1], r['preserved_old'][0], r['preserved_new'][0], r['format_old'],
            r['format_new'], r['A_all_pass_old'], r['A_all_pass_new'], r['B_given_A_correct_new'] or ''))
    for name in ('axes_v1', 'tp2'):
        print(name, 'OLD', json.dumps({k: v for k, v in result[name]['old'].items() if k != 'by_axis_level'}))
        print(name, 'NEW', json.dumps({k: v for k, v in result[name]['new'].items() if k != 'by_axis_level'}))
    for key in sorted(result['axes_v1']['new']['by_axis_level']):
        o, n = result['axes_v1']['old']['by_axis_level'][key], result['axes_v1']['new']['by_axis_level'][key]
        print('v1 %-24s B cases %3d/%d -> %3d/%d   B all-pass %d -> %d' % (key, o[0], o[1], n[0], n[1], o[2], n[2]))


if __name__ == '__main__':
    main()
