"""Replay a saved complete pilot in Docker without overwriting its evidence."""

import argparse
import json
from pathlib import Path

from pilot_progress import summarize
from score_pilot_batch import IMAGE, read, score_task
from cpu_sandbox import preflight


def recheck(directory):
    progress = summarize(directory)
    if progress['totals'].get('completed_pairs') != 100:
        raise ValueError('pilot is not complete')
    if not preflight(IMAGE)['passed']:
        raise ValueError('sandbox preflight failed')
    tasks = {t['task_id']: t for t in read(directory / 'coordinator/contracts_v1.json')['tasks']}
    verified = 0
    for batch in range(10):
        for stage in ('A', 'B'):
            saved = read(directory / 'assessments' / ('batch_%02d_%s.json' % (batch, stage)))
            for row in saved['rows']:
                path = directory / 'code' / (row['task_id'] + '_' + stage + '.py')
                if score_task(tasks[row['task_id']], path, stage) != row:
                    raise ValueError('live replay differs for ' + row['task_id'] + '_' + stage)
                verified += 1
        print(json.dumps({'batch_verified': batch, 'code_files_verified': verified}), flush=True)
    return {'schema_version': 'p18_pilot100_live_replay_v1', 'code_files_verified': verified,
            'saved_progress_sha256': progress['progress_sha256'],
            'saved_outcomes_equal_live_sandbox': True, 'model_calls': 0, 'gpu_used': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('refusing overwrite')
    result = recheck(args.directory)
    with args.output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, sort_keys=True, indent=2)
        stream.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    # Imports use the same source paths in the exported repository-shaped ZIP.
    main()
