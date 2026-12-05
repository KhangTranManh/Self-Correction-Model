"""Score one frozen pilot batch and release B only after durable A evidence."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'phase17/scripts'))
from cpu_sandbox import evaluate, preflight
from evaluate_probe import no_mutation_wrapper
from prepare_pilot100 import canonical, dataset, stage_spec


IMAGE = 'sha256:ecc56b2fc3d60f568616d658c95125ec793a9ee6a9a2d5e20a87085e35cbed58'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write('\n')


def score_task(task, path, version):
    code = path.read_text(encoding='utf-8')
    payload = [{'case_id': c['case_id'], 'args': c['args']} for c in task['cases']]
    # Syntax failures are an outcome; infrastructure failure stops the batch.
    try:
        code = no_mutation_wrapper(code, task['function_name'])
    except SyntaxError:
        return {'task_id': task['task_id'], 'family': task['family'], 'version': version,
                'file_sha256': sha(path), 'status': 'syntax_error', 'case_count': len(payload),
                'pass_count': 0, 'cases': []}
    observation = evaluate(IMAGE, code, '_p18_observe', payload)
    repeated = evaluate(IMAGE, code, '_p18_observe', payload)
    if repeated != observation:
        raise ValueError('sandbox rerun differs')
    if observation['status'] == 'execution_or_infrastructure_error':
        raise ValueError('execution/setup failure needs diagnosis before scoring')
    cases = []
    if observation['status'] == 'completed':
        for test, actual in zip(task['cases'], observation['observations']):
            correct = actual['status'] == 'returned' and actual.get('value') == {
                'value': test[version], 'input_unchanged': True}
            cases.append({'case_id': test['case_id'], 'group': test['group'],
                          'expected': test[version], 'actual': actual, 'passed': correct})
    return {'task_id': task['task_id'], 'family': task['family'], 'version': version,
            'file_sha256': sha(path), 'status': observation['status'],
            'case_count': len(payload), 'pass_count': sum(c['passed'] for c in cases), 'cases': cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--batch', type=int, required=True)
    parser.add_argument('--stage', choices=['A', 'B'], required=True)
    args = parser.parse_args()
    if not 0 <= args.batch < 10:
        raise ValueError('invalid batch')
    directory = args.directory
    manifest = directory / 'coordinator/contracts_v1.json'
    value = read(manifest)
    if value != dataset():
        raise ValueError('frozen dataset or generator source changed')
    tasks = value['tasks'][args.batch * 10:(args.batch + 1) * 10]
    target = directory / 'assessments' / ('batch_%02d_%s.json' % (args.batch, args.stage))
    if target.exists():
        raise ValueError('assessment already exists; inspect rather than regenerate')
    prior_path = directory / 'assessments' / ('batch_%02d_A.json' % args.batch)
    if args.stage == 'B':
        prior = read(prior_path)
        for row in prior['rows']:
            if sha(directory / 'code' / (row['task_id'] + '_A.py')) != row['file_sha256']:
                raise ValueError('A baseline modified after release')
    isolation = preflight(IMAGE)
    if not isolation['passed']:
        raise ValueError('sandbox isolation failed')
    rows = [score_task(task, directory / 'code' / (task['task_id'] + '_' + args.stage + '.py'), args.stage)
            for task in tasks]
    report = {'schema_version': 'p18_pilot_batch_assessment_v1', 'batch': args.batch,
              'stage': args.stage, 'manifest_sha256': sha(manifest),
              'evaluator_sha256': sha(Path(__file__)), 'sandbox_image': IMAGE,
              'isolation': isolation, 'rows': rows, 'reruns_agree': True,
              'new_model_calls': 0, 'training_performed': False}
    report['assessment_sha256'] = canonical(report)
    write_new(target, report)
    if args.stage == 'A':
        prompt = directory / 'worker_specs' / ('batch_%02d_B.txt' % args.batch)
        release = directory / 'coordinator' / ('batch_%02d_B_release.json' % args.batch)
        if prompt.exists() or release.exists():
            raise ValueError('B already released')
        with prompt.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(stage_spec(tasks, 'B', args.batch))
        write_new(release, {'source_A_assessment_sha256': sha(target),
                           'worker_prompt_sha256': sha(prompt), 'test_feedback_included': False})
    print(json.dumps({'batch': args.batch, 'stage': args.stage,
        'all_cases_pass_tasks': sum(r['pass_count'] == r['case_count'] for r in rows),
        'task_count': len(rows), 'pass_cases': sum(r['pass_count'] for r in rows),
        'total_cases': sum(r['case_count'] for r in rows)}))


if __name__ == '__main__':
    main()
