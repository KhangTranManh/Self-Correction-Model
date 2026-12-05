"""Replay saved Qwen code in the CPU sandbox, preserving original evidence."""

import argparse
from collections import Counter
import json
from pathlib import Path

from prepare_pilot100 import canonical, dataset
from score_pilot_batch import IMAGE, read, score_task, sha
from cpu_sandbox import preflight
from summarize_tp2_pilot import build


def typed_equal(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(typed_equal(a, b) for a, b in zip(actual, expected))
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(typed_equal(actual[k], v) for k, v in expected.items())
    return actual == expected


def write_new(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--output-directory', type=Path, required=True)
    args = parser.parse_args()
    summary = build(args.directory)
    if summary != read(args.directory / 'summary_v1.json'):
        raise ValueError('original summary differs')
    tasks = {t['task_id']: t for t in dataset()['tasks']}
    if not preflight(IMAGE)['passed']:
        raise ValueError('CPU sandbox unavailable or isolation failed')
    args.output_directory.mkdir(parents=True, exist_ok=True)
    binding = {'source_summary_sha256': summary['summary_sha256'],
               'replay_script_sha256': sha(Path(__file__)), 'sandbox_image': IMAGE}
    totals = Counter()
    for batch in range(10):
        target = args.output_directory / ('batch_%02d.json' % batch)
        if target.exists():
            checkpoint = read(target)
            body = dict(checkpoint)
            digest = body.pop('checkpoint_sha256')
            if digest != canonical(body) or checkpoint['binding'] != binding:
                raise ValueError('invalid replay checkpoint')
        else:
            saved = read(args.directory / ('assessment_batch_%02d.json' % batch))
            counts, rows = Counter(), []
            for row in saved['rows']:
                for stage in ('A', 'B'):
                    task = tasks[row['task_id']]
                    path = args.directory / 'code' / (row['task_id'] + '_' + stage + '.py')
                    observed = score_task(task, path, stage)
                    expected = {k: v for k, v in row[stage].items()
                                if k not in ('response_file_sha256', 'finish_reason', 'recovery')}
                    if observed != expected:
                        raise ValueError('live replay differs: ' + path.name)
                    strict_pass = sum(c['actual']['status'] == 'returned' and
                        typed_equal(c['actual'].get('value'), {'value': c['expected'], 'input_unchanged': True})
                        for c in observed['cases'])
                    counts['code_files_verified'] += 1
                    counts[stage + '_pass_cases'] += observed['pass_count']
                    counts[stage + '_all_pass_tasks'] += int(observed['pass_count'] == observed['case_count'])
                    counts[stage + '_strict_type_pass_cases'] += strict_pass
                    counts[stage + '_strict_type_all_pass_tasks'] += int(strict_pass == observed['case_count'])
                    rows.append({'task_id': row['task_id'], 'stage': stage,
                                 'live_observation_sha256': canonical(observed),
                                 'strict_type_pass_count': strict_pass})
            checkpoint = {'binding': binding, 'batch': batch, 'counts': dict(counts), 'rows': rows}
            checkpoint['checkpoint_sha256'] = canonical(checkpoint)
            write_new(target, checkpoint)
        totals.update(checkpoint['counts'])
        print(json.dumps({'batch_verified': batch, 'counts': dict(totals)}), flush=True)
    # Confirm the original artifacts stayed unchanged throughout replay.
    if build(args.directory) != summary:
        raise ValueError('source evidence changed during replay')
    result = {'schema_version': 'p18_tp2_live_replay_v1', 'binding': binding,
              'counts': dict(totals), 'saved_outcomes_equal_live_sandbox': True,
              'new_model_calls': 0, 'gpu_used': False, 'training_performed': False,
              'strict_type_audit': 'Post hoc audit of the same saved cases, separate from the original frozen scorer.'}
    result['replay_sha256'] = canonical(result)
    final = args.output_directory / 'replay_summary.json'
    if final.exists():
        if read(final) != result:
            raise ValueError('existing replay summary differs')
    else:
        write_new(final, result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
