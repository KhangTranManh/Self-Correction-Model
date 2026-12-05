"""Portable engineering scorer. Candidate code runs only in the Docker sandbox."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'phase17/scripts'))
from cpu_sandbox import evaluate, preflight
from contracts import fixtures


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write('\n')


def bundle(directory):
    source_files = {
        'contracts.py': Path(__file__).with_name('contracts.py'),
        'cpu_sandbox.py': ROOT / 'phase17/scripts/cpu_sandbox.py',
        'engineering_v1.json': ROOT / 'phase18/configs/engineering_v1.json',
    }
    receipt = {}
    for name, path in source_files.items():
        target = directory / 'verification' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if target.read_bytes() != path.read_bytes():
                raise ValueError('portable verification source changed')
        else:
            with target.open('xb') as stream:
                stream.write(path.read_bytes())
        receipt[name] = digest(target)
    # The evaluator can be run directly from verification/ on another machine.
    target = directory / 'verification/evaluate_probe.py'
    if not target.exists():
        with target.open('xb') as stream:
            stream.write(Path(__file__).read_bytes())
    if target.read_bytes() != Path(__file__).read_bytes():
        raise ValueError('portable evaluator changed')
    receipt['evaluate_probe.py'] = digest(target)
    return receipt


def no_mutation_wrapper(code, function_name):
    # Verify the observable no-mutation contract inside the sandbox, not on host.
    ast.parse(code)
    return code + '\n\n' + '''
_p18_original_callable = ''' + function_name + '''
def _p18_observe(*args):
    import copy
    original = copy.deepcopy(args)
    value = _p18_original_callable(*args)
    return {'value': value, 'input_unchanged': args == original}
'''


def build(directory, stage, image):
    isolation = preflight(image)
    if not isolation['passed']:
        raise ValueError('sandbox isolation preflight failed')
    cases = fixtures()
    rows = []
    for task, name in [('lookup', 'lookup_code'), ('ordering', 'order_records')]:
        stages = ['A'] if stage == 'A' else ['A', 'B']
        for version in stages:
            path = directory / (task + '_' + version + '.py')
            code = path.read_text(encoding='utf-8')
            selected = [c for c in cases if c['task'] == task]
            payload = [{'case_id': c['case_id'], 'args': c['args']} for c in selected]
            wrapped = no_mutation_wrapper(code, name)
            observation = evaluate(image, wrapped, '_p18_observe', payload)
            if evaluate(image, wrapped, '_p18_observe', payload) != observation:
                raise ValueError('sandbox rerun differs')
            if observation['status'] != 'completed':
                raise ValueError('candidate evaluation incomplete: ' + observation['status'])
            scored = []
            for case, actual in zip(selected, observation['observations']):
                returned = actual['status'] == 'returned'
                value = actual.get('value')
                expected = case[version]
                passed = returned and value == {'value': expected, 'input_unchanged': True}
                scored.append({'case_id': case['case_id'], 'group': case['group'],
                               'expected': expected, 'actual': actual, 'passed': passed,
                               'A_code_against_B_expected': case['B'] if version == 'A' else None})
            rows.append({'task': task, 'version': version, 'file': path.name,
                         'file_sha256': digest(path), 'pass_count': sum(r['passed'] for r in scored),
                         'case_count': len(scored), 'cases': scored})
    config = json.loads((directory / 'verification/engineering_v1.json').read_text(encoding='utf-8'))
    return {'schema_version': 'p18_engineering_assessment_v1', 'stage': stage,
            'requested_model': config['requested_model'], 'transport': config['transport'],
            'isolation': isolation, 'rows': rows, 'sandbox_deterministic_reruns': True,
            'training_performed': False, 'model_called_by_evaluator': False,
            'limitations': ['Two engineering tasks; no population accuracy or causal-effect claim.',
                           'Shared repository; test secrecy is instruction-based, not enforced isolation.',
                           'CLI sampler defaults and model revision are not an immutable scientific execution lock.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--stage', choices=['A', 'B'], required=True)
    parser.add_argument('--image', required=True)
    args = parser.parse_args()
    target = args.directory / ('assessment_' + args.stage + '.json')
    if target.exists():
        raise ValueError('assessment already exists; do not overwrite')
    verification = bundle(args.directory) if (ROOT / 'phase18').is_dir() else {
        p.name: digest(p) for p in Path(__file__).parent.iterdir() if p.is_file() and p.suffix in ('.py', '.json')}
    report = build(args.directory, args.stage, args.image)
    report['verification_file_sha256'] = verification
    write_new(target, report)
    print(json.dumps([{'task': r['task'], 'version': r['version'],
                       'pass_count': r['pass_count'], 'case_count': r['case_count']} for r in report['rows']]))


if __name__ == '__main__':
    main()
