"""Freeze 100 parameterized A/B instances in four families before generation.

These are clustered engineering data, not 100 independent reasoning problems.
"""

import argparse
from collections import Counter
import copy
from fractions import Fraction
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = ('lookup', 'ordering', 'parser', 'fee')


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def oracle(task, value, version):
    p, family = task['parameters'], task['family']
    if family == 'lookup':
        if not isinstance(value, str):
            return p['missing']
        key = value.casefold() if version == 'B' else value
        return p['mapping'].get(key, p['missing'])
    if family == 'ordering':
        return [r[p['id']] for r in sorted(value, key=lambda r:
            (-r[p['score']], r[p['time']]) if version == 'B' else (-r[p['score']],))]
    if family == 'parser':
        if not isinstance(value, dict) or p['required'] not in value:
            return None
        if version == 'A' and set(value) - {p['required'], p['optional']}:
            return None
        quantity, enabled = value[p['required']], value.get(p['optional'], True)
        if type(quantity) is not int or quantity < 0 or type(enabled) is not bool:
            return None
        return [quantity, enabled]
    rate = p['basis_points']
    if version == 'A':
        return sum((amount * rate + 9999) // 10000 for amount in value)
    return (sum(value) * rate + 9999) // 10000


def reference(task, value, version):
    p, family = task['parameters'], task['family']
    if family == 'lookup':
        if isinstance(value, str):
            for key, answer in p['mapping'].items():
                if key == (value.casefold() if version == 'B' else value):
                    return answer
        return p['missing']
    if family == 'ordering':
        # Independent insertion ordering preserves complete ties.
        output = []
        for row in value:
            index = 0
            while index < len(output):
                other = output[index]
                ahead = row[p['score']] > other[p['score']]
                ahead |= version == 'B' and row[p['score']] == other[p['score']] and row[p['time']] < other[p['time']]
                if ahead:
                    break
                index += 1
            output.insert(index, row)
        return [r[p['id']] for r in output]
    if family == 'parser':
        if type(value) is not dict:
            return None
        required = False
        quantity, enabled = None, True
        for key, item in value.items():
            if key == p['required']:
                if isinstance(item, bool) or not isinstance(item, int) or item < 0:
                    return None
                required, quantity = True, item
            elif key == p['optional']:
                if item is not True and item is not False:
                    return None
                enabled = item
            elif version == 'A':
                return None
        return [quantity, enabled] if required else None
    def ceil_fraction(x):
        return -(-x.numerator // x.denominator)
    amounts = [Fraction(amount * p['basis_points'], 10000) for amount in value]
    return sum(map(ceil_fraction, amounts)) if version == 'A' else ceil_fraction(sum(amounts, Fraction(0)))


def instance(index, family):
    identifier = '%s_%02d' % (family, index)
    name = 'solve_' + identifier
    if family == 'lookup':
        keys = ['amber%d' % index, 'cobalt%d' % index, 'jade%d' % index]
        parameters = {'mapping': {key: '%s_%d' % (key[:2].upper(), index + 3) for key in keys},
                      'missing': 'MISSING_%02d' % index}
        a = ('Input is any JSON value. Exact case-sensitive lookup using mapping %s. '
             'Unknown strings and all non-strings return %s. Do not trim whitespace.' %
             (json.dumps(parameters['mapping']), json.dumps(parameters['missing'])))
        delta = 'Change only matching of strings to use str.casefold(); preserve mapping, missing response, no trimming and non-string handling.'
        values = keys + [key.upper() for key in keys] + [keys[0].capitalize(), ' ' + keys[0], keys[1] + ' ',
                  '', 'unregistered', None, True, 3, [], {}, [keys[0]]]
    elif family == 'ordering':
        parameters = {'id': 'key%d' % index, 'score': 'rank%d' % index, 'time': 'clock%d' % index}
        a = ('Input is a list of dicts with unique string %s, integer %s and integer %s. '
             'Return IDs from %s sorted by descending %s; equal scores retain input order. Do not mutate input.' %
             (parameters['id'], parameters['score'], parameters['time'], parameters['id'], parameters['score']))
        delta = ('Change only equal-score ordering to ascending %s; ties in both score and time remain stable. '
                 'Keep descending score, ID output and no mutation.' % parameters['time'])
        def records(pairs):
            return [{parameters['id']: 'r%d' % k, parameters['score']: score,
                     parameters['time']: time} for k, (score, time) in enumerate(pairs)]
        values = [records(pairs) for pairs in [[], [(3, 2)], [(2, 9), (2, 1)], [(2, 1), (2, 1)],
            [(1, 0), (9, 99)], [(-2, 3), (0, 0), (-2, -1)],
            [(2, 5), (1, -1), (2, 0), (2, 5)], [(4, 8), (4, 3), (4, 7), (4, 3)]]]
    elif family == 'parser':
        parameters = {'required': 'quantity%d' % index, 'optional': 'enabled%d' % index}
        q, e = parameters['required'], parameters['optional']
        a = ('Input is any JSON value. Return None for non-dicts, missing %s, any unknown key, '
             'or invalid known field. %s must be a nonnegative Python int excluding bool. '
             '%s is optional, defaults to True, and if present must be a bool. '
             'On success return [quantity, enabled]. Do not mutate input.' % (q, q, e))
        delta = 'Change only unknown-field handling: ignore unknown keys and their values. Keep required-field validation, strict types, defaults, output and no mutation.'
        values = [{q: 0}, {q: index, e: False}, {q: 2, 'extra': 9}, {q: 2, 'extra': {}},
            {q: True}, {q: -1}, {q: '2'}, {q: 2, e: 1}, {q: 2, e: None}, {}, [], None,
            {q: -1, 'extra': 1}, {q: 2, e: True, 'extra': []}]
    else:
        parameters = {'basis_points': 125 + index * 37}
        a = ('Input is a list of nonnegative integer cent amounts. For rate %d basis points '
             '(denominator 10000), return the sum of the fees, rounding each individual '
             'amount*rate/10000 upward to an integer cent before summation. Empty list returns 0. '
             'Use exact integer arithmetic and do not mutate input.' % parameters['basis_points'])
        delta = 'Change only rounding placement: first sum the cent amounts, then compute the rate and round upward once. Keep rate, domain, integer output, empty behavior and no mutation.'
        values = [[], [0], [1], [1, 1], [1, 1, 1], [10000, 20000], [0, 10000],
                  [3, 7, 11], [10000000000000003, 17], [0, 0, 0]]
    task = {'task_id': identifier, 'family': family, 'function_name': name,
            'parameters': parameters, 'contract_A': 'Implement %s(value). %s Return only Python solution code.' % (name, a),
            'contract_B_delta': delta}
    cases = []
    for i, value in enumerate(values):
        expected = {v: oracle(task, copy.deepcopy(value), v) for v in ('A', 'B')}
        if any(expected[v] != reference(task, copy.deepcopy(value), v) for v in ('A', 'B')):
            raise ValueError('independent oracle mismatch')
        cases.append({'case_id': identifier + '_%02d' % i, 'args': [value], **expected,
                      'group': 'changed' if expected['A'] != expected['B'] else 'preserved'})
    if {c['group'] for c in cases} != {'changed', 'preserved'}:
        raise ValueError('task lacks changed or preserved evidence')
    task['cases'] = cases
    task['task_sha256'] = canonical(task)
    return task


def dataset():
    # Interleave families so every batch has multiple families.
    tasks = [instance(i, family) for i in range(25) for family in FAMILIES]
    return {'schema_version': 'p18_pilot100_contracts_v1', 'model_requested': 'gpt-6-luna',
            'transport': 'Codex CLI Orca worker', 'tasks': tasks,
            'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'families': dict(Counter(t['family'] for t in tasks)),
            'budget': {'tasks': 100, 'stages_per_task': 2, 'extra_repair_assignments': 0, 'tasks_per_batch': 10},
            'limits': ['100 parameterized instances in 4 related change families, not 100 independent task families.',
                       'Observed agent behavior, not a scientifically isolated model API experiment.',
                       'Existing two-pair worker has prior exposure to lookup/ordering changes; no claim of first exposure.',
                       'No test scores or cases fed back between A and B; no weight training.',
                       'Batching multiple tasks per CLI assignment creates shared-context dependence.',
                       'No cross-task learning or pretraining-contamination-free claim.']}


def stage_spec(tasks, stage, batch):
    header = ('Phase18 pilot100 batch %02d stage %s. Use your existing GPT-6 Luna Codex CLI context, '
        'no nested model calls or helpers. You are a code generator only. Do not read tests, oracles, '
        'configs, assessment files, contracts manifests or earlier-phase files; do not run code or tests. '
        'Only use apply_patch to create the listed new Python files. If any target exists, report and stop; '
        'do not overwrite. No commits. Report exact created files and finish via worker_done. '
        'No extra repair attempts are authorized.\n\n' % (batch, stage))
    blocks = []
    for task in tasks:
        path = 'outputs/phase18/pilot100_v1/code/' + task['task_id'] + '_' + stage + '.py'
        content = task['contract_A']
        if stage == 'B':
            content += '\nApply this one requirement change: ' + task['contract_B_delta']
            content += '\nYou may read only your saved A file for this task, not any scores or tests. Do not change A.'
        blocks.append('TASK %s\n%s\nSave only code to %s\n' % (task['task_id'], content, path))
    return header + '\n'.join(blocks) + '\nPlacement: this machine (local), retained CLI worker selected by user. No local/VPS model loading.\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.output
    manifest_path = root / 'coordinator/contracts_v1.json'
    if manifest_path.exists():
        raise ValueError('frozen pilot already exists; refusing regeneration')
    value = dataset()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write('\n')
    specs = root / 'worker_specs'
    specs.mkdir(parents=True, exist_ok=True)
    for start in range(0, 100, 10):
        # Write only A prompts now; B is released in a later step after A is saved.
        target = specs / ('batch_%02d_A.txt' % (start // 10))
        with target.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(stage_spec(value['tasks'][start:start + 10], 'A', start // 10))
    print(json.dumps({'tasks': len(value['tasks']), 'families': value['families'],
                      'cases': sum(len(t['cases']) for t in value['tasks']),
                      'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest()}))


if __name__ == '__main__':
    main()
