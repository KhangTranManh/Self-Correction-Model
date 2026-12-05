"""Prepare synthetic adaptation data along four separate axes; no model calls."""

import argparse
from collections import Counter
import copy
from fractions import Fraction
import hashlib
import json
from pathlib import Path

AXES = ('distance', 'scope', 'edge_reminders', 'baseline_complexity')
ROOT = Path(__file__).resolve().parents[2]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def integer(value):
    return type(value) is int and value >= 0


def units(value, complexity):
    if type(value) is not list:
        return None
    result = []
    for row in value:
        if complexity == 0:
            if not integer(row):
                return None
            result.append(row)
        elif complexity == 1:
            if (type(row) is not dict or not integer(row.get('amount'))
                    or type(row.get('active')) is not bool):
                return None
            if row['active']:
                result.append(row['amount'])
        else:
            if (type(row) is not dict or type(row.get('items')) is not list
                    or not integer(row.get('discount'))):
                return None
            total = 0
            for item in row['items']:
                if (type(item) is not dict or not integer(item.get('amount'))
                        or not integer(item.get('quantity')) or type(item.get('active')) is not bool):
                    return None
                if item['active']:
                    total += item['amount'] * item['quantity']
            result.append(max(0, total - row['discount']))
    return result


def reference_units(value, complexity):
    # Separate validation and computation, rather than the oracle's single loop.
    def natural(x):
        return isinstance(x, int) and not isinstance(x, bool) and x >= 0
    if not isinstance(value, list):
        return None
    if complexity == 0:
        return list(value) if all(natural(x) for x in value) else None
    if complexity == 1:
        if not all(isinstance(x, dict) and 'amount' in x and natural(x['amount'])
                   and 'active' in x and isinstance(x['active'], bool) for x in value):
            return None
        return [x['amount'] for x in value if x['active']]
    if not all(isinstance(g, dict) and 'items' in g and isinstance(g['items'], list)
               and 'discount' in g and natural(g['discount']) for g in value):
        return None
    if not all(isinstance(x, dict) and 'amount' in x and natural(x['amount'])
               and 'quantity' in x and natural(x['quantity']) and 'active' in x
               and isinstance(x['active'], bool) for g in value for x in g['items']):
        return None
    return [max(sum(x['amount'] * x['quantity'] for x in g['items'] if x['active'])
                - g['discount'], 0) for g in value]


def policy(task, stage):
    return {'aggregate': stage == 'B',
            'wrapped': stage == 'B' and task['axis'] == 'distance' and task['level'] >= 1,
            'capped': stage == 'B' and task['axis'] == 'distance' and task['level'] == 2}


def oracle(task, value, stage, entrypoint='solution.solve', override=None):
    amounts = units(value, task['complexity'])
    if amounts is None:
        return None
    options = policy(task, stage) if override is None else override
    rate = task['rate_basis_points']
    fee = ((sum(amounts) * rate + 9999) // 10000 if options['aggregate']
           else sum((x * rate + 9999) // 10000 for x in amounts))
    if options['capped']:
        fee = min(fee, task['fee_cap'])
    if entrypoint.endswith('.refund'):
        fee = -fee
    return {'fee_cents': fee} if options['wrapped'] else fee


def reference(task, value, stage, entrypoint='solution.solve', override=None):
    amounts = reference_units(value, task['complexity'])
    if amounts is None:
        return None
    options = policy(task, stage) if override is None else override
    fractions = [Fraction(x * task['rate_basis_points'], 10000) for x in amounts]
    def upward(x):
        return -(-x.numerator // x.denominator)
    fee = upward(sum(fractions, Fraction(0))) if options['aggregate'] else sum(upward(x) for x in fractions)
    if options['capped'] and fee > task['fee_cap']:
        fee = task['fee_cap']
    if entrypoint.rsplit('.', 1)[1] == 'refund':
        fee *= -1
    return dict(fee_cents=fee) if options['wrapped'] else fee


def values(complexity, index):
    vectors = [[], [0], [1], [1, 1], [1, 1, 1], [3, 7, 11], [10000],
               [10000, 20000], [0, 10000], [0, 0, 0], [10**16 + 3, 17],
               [index + 1, 99, 0, 1], [9999, 1], [2] * 17]
    if complexity == 0:
        return vectors + [None, True, 7, '12', {}, [True], [False], [-1], [1.0],
                          ['2'], ['１２'], ['١'], ['1\u200b'], [None], [[]], [{}], [1, -1], [1, True]]
    if complexity == 1:
        valid = [[{'amount': x, 'active': True} for x in xs] for xs in vectors]
        return valid + [None, True, {}, [None], [1], [{}],
            [{'amount': 1, 'active': 1}], [{'amount': True, 'active': True}],
            [{'amount': -1, 'active': False}], [{'amount': 3, 'active': False}],
            [{'amount': 1, 'active': True}, {'amount': 99999, 'active': False}],
            [{'amount': 1, 'active': True, 'extra': {'anything': None}}]]
    valid = [[{'items': [{'amount': x + 2, 'quantity': 1, 'active': True},
                         {'amount': 7, 'quantity': 0, 'active': True},
                         {'amount': 9999, 'quantity': 2, 'active': False}],
               'discount': 2} for x in xs] for xs in vectors]
    return valid + [None, True, {}, [None], [{}], [{'items': [], 'discount': True}],
        [{'items': [], 'discount': -1}], [{'items': [], 'discount': 0}],
        [{'items': [{'amount': 2, 'quantity': 3, 'active': True}], 'discount': 1}],
        [{'items': [{'amount': 2, 'quantity': 3, 'active': True}], 'discount': 100}],
        [{'items': [{'amount': 1, 'quantity': True, 'active': True}], 'discount': 0}],
        [{'items': [{'amount': -1, 'quantity': 1, 'active': False}], 'discount': 0}],
        [{'items': [{'amount': 1, 'quantity': 1, 'active': None}], 'discount': 0}],
        [{'items': [{'amount': 1.0, 'quantity': 1, 'active': True}], 'discount': 0}],
        [{'items': [{'amount': 1, 'quantity': 1, 'active': True, 'extra': []}], 'discount': 0, 'extra': {}}]]


def contract_domain(complexity):
    general = ('Input may be any JSON value. Invalid input returns None. An amount or count must be a '
        'nonnegative Python int excluding bool; floats and numeric strings are invalid. Validate ALL '
        'records, including inactive ones. Do not mutate any input. Use exact integer arithmetic. ')
    if complexity == 0:
        return general + 'Valid input is a list of cent amounts. Each amount is one fee unit. '
    if complexity == 1:
        return general + ('Valid input is a list of dicts, each with required amount and active fields. '
            'active must be a bool. Ignore unknown fields. Each active amount is one fee unit; inactive '
            'records contribute no fee units. ')
    return general + ('Valid input is a list of group dicts with required items (list) and discount '
        '(nonnegative integer cents). Each item requires amount, quantity (a nonnegative integer count), '
        'and active (bool). Ignore unknown fields on groups and items. For each group, sum '
        'amount*quantity over active items, subtract discount, and clamp at zero. '
        'Each resulting group net amount is one fee unit. ')


def task_for(axis, index, level):
    identity = '%s_%02d_L%d' % (axis, index, level)
    complexity = level if axis == 'baseline_complexity' else 0
    rate = 701 + index * 37
    cap = 5 + index
    files = {'solution.py': ['solve']}
    if axis == 'scope' and level == 1:
        files = {'solution.py': ['solve', 'quote', 'refund']}
    elif axis == 'scope' and level == 2:
        files = {'solution.py': ['solve'], 'pricing.py': ['quote'], 'refunds.py': ['refund']}
    entrypoints = [Path(file).stem + '.' + name for file, names in files.items() for name in names]
    api = 'Implement these public Python functions, each accepting one argument value: ' + json.dumps(files) + '. '
    if axis == 'scope' and level:
        api += ('solve and quote both return the fee. refund returns the NEGATIVE of that same fee. '
                'All public functions return None on invalid input. Keep these public names and files. '
                'You may share helpers; the number of edited lines/functions is not prescribed. ')
    a = api + contract_domain(complexity) + (
        'The rate is %d basis points with denominator 10000. Round each fee unit*rate/10000 '
        'UP to an integer cent, then sum those fees. Empty input returns integer 0. '
        'For non-refund functions return an int on valid input. Return only the required Python files.' % rate)
    changes = ['rounding_placement']
    delta = ('Aggregate all fee unit amounts first, then round sum(units)*%d/10000 UP exactly once. '
             'Apply this fee policy consistently to every public function, preserving its role. '
             'Keep every other requirement from A.' % rate)
    if axis == 'distance' and level >= 1:
        changes.append('valid_output_format')
        delta += (' Also change valid-input output from an int to a dict with exactly one key '
                  'fee_cents holding that int. Invalid input still returns None, not a dict.')
    if axis == 'distance' and level == 2:
        changes.append('final_fee_cap')
        delta += ' Also cap the final nonnegative fee at %d cents, after rounding and before wrapping.' % cap
    if axis == 'edge_reminders':
        if level == 0:
            delta += (' Reminder: None, non-list input, bool amounts, floats, strings and negative '
                      'amounts are invalid and return None. Empty list returns integer 0. '
                      'Large integers require exact arithmetic. Do not mutate input.')
        elif level == 2:
            delta = ('Combine all fee units into one base, then apply the same upward rounding '
                     'exactly once. Preserve every other A requirement, including public API and validity rules.')
    # Shared A only where the actual A contract and API are identical.
    a_group = axis + '_%02d' % index
    if axis in ('scope', 'baseline_complexity'):
        a_group += '_L%d' % level
    task = {'task_id': identity, 'axis': axis, 'level': level, 'configuration': index,
            'baseline_group_id': a_group, 'complexity': complexity, 'rate_basis_points': rate,
            'fee_cap': cap, 'required_files': files, 'entrypoints': entrypoints,
            'contract_A': a, 'contract_B_delta': delta, 'changed_rules': changes,
            'proposed_seed': 181000 + index, 'cases': []}
    for n, value in enumerate(values(complexity, index)):
        for entrypoint in entrypoints:
            before = copy.deepcopy(value)
            expected = {stage: oracle(task, value, stage, entrypoint) for stage in ('A', 'B')}
            for stage in ('A', 'B'):
                if digest(expected[stage]) != digest(reference(task, value, stage, entrypoint)):
                    raise ValueError('independent oracle mismatch')
            if value != before:
                raise ValueError('oracle mutated input')
            ablations = {}
            for rule, option in [('rounding_placement', 'aggregate'),
                                 ('valid_output_format', 'wrapped'), ('final_fee_cap', 'capped')]:
                if rule not in changes:
                    continue
                settings = policy(task, 'B')
                settings[option] = False
                outcome = oracle(task, value, 'B', entrypoint, settings)
                if digest(outcome) != digest(reference(task, value, 'B', entrypoint, settings)):
                    raise ValueError('ablation oracle mismatch')
                ablations[rule] = {'expected_without_rule': outcome,
                                   'distinguishes_rule': digest(outcome) != digest(expected['B'])}
            def fee_component(x):
                return x['fee_cents'] if type(x) is dict else x
            task['cases'].append({'case_id': '%s_%03d_%s' % (identity, n, entrypoint.replace('.', '_')),
                'entrypoint': entrypoint, 'args': [value], **expected,
                'group': 'preserved' if digest(expected['A']) == digest(expected['B']) else 'changed',
                'fee_component_group': ('preserved' if digest(fee_component(expected['A'])) ==
                                         digest(fee_component(expected['B'])) else 'changed'),
                'B_rule_ablations': ablations})
    if not any(c['group'] == 'changed' for c in task['cases']):
        raise ValueError('A is not discriminated from B')
    for rule in changes:
        if not any(c['B_rule_ablations'][rule]['distinguishes_rule'] for c in task['cases']):
            raise ValueError('changed rule has no distinguishing witness')
    task['task_sha256'] = digest(task)
    return task


def dataset():
    tasks = [task_for(axis, index, level) for axis in AXES for index in range(5) for level in range(3)]
    baselines = {}
    for task in tasks:
        group = task['baseline_group_id']
        if group in baselines and baselines[group] != task['contract_A']:
            raise ValueError('shared A contracts differ')
        baselines[group] = task['contract_A']
    result = {'schema_version': 'p18_difficulty_axes_contracts_v1', 'status': 'prepared_not_run',
        'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'tasks': tasks, 'axis_task_counts': dict(Counter(t['axis'] for t in tasks)),
        'budget_if_run_once': {'unique_A_generations': len(baselines), 'B_generations': len(tasks),
                               'total_model_calls': len(baselines) + len(tasks), 'repairs': 0},
        'protocol': {
            'isolation': 'Compare levels WITHIN an axis only. Do not combine highest levels of different axes.',
            'distance_levels': ['1 rule: rounding', '2 rules: rounding and valid output format',
                                '3 rules: rounding, valid output format and cap'],
            'scope_levels': ['1 public function, 1 file', '3 public functions, 1 file',
                             '3 public functions, 3 files'],
            'edge_reminder_levels': ['B formula and explicit edge reminders', 'B formula without reminders',
                                     'B conceptual aggregation amendment without reminders'],
            'baseline_complexity_levels': ['integer list', 'validated active records',
                                            'nested groups with quantities, activity and discounts'],
            'A_then_independent_B_branches': True,
            'no_sequential_B1_to_B3': True,
            'same_A_output_shared_only_within_baseline_group': True,
            'tests_or_feedback_visible_to_model': False,
            'retain_incorrect_A_and_report_A_correct_subset_separately': True,
            'scoring': 'Strict JSON value/type equality, all public entrypoints, and deep input nonmutation.',
            'metrics': ['A correctness', 'B task all-pass', 'changed/preserved case accuracy',
                        'previous passes lost', 'A-correct-to-B-correct', 'per-rule ablation witnesses'],
            'format_changes': 'Exact output equality can change on every valid case; test preservation of business semantics and input mutation separately. Invalid None cases remain preserved.',
            'scope_note': 'Measures public API consistency; shared helpers may legitimately propagate a change without editing every function.',
            'ambiguous_requirements': 'Do not score behavior that is neither stated nor derivable from A and B. No arbitrary hidden edge policy.',
            'execution_gate': 'Data preparation only. Do not start model serving or generation without a subsequent user request.',
        },
        'limits': ['Synthetic monetary-fee family with five parameter configurations; not independent task families.',
                   'Complexity levels are constructed examples, not MBPP/HumanEval/APPS/LiveCodeBench samples.',
                   'Edge reminder axis tests reliance on restated requirements, not arbitrary inference of unstated intent.',
                   'No causal or benchmark accuracy claim before a controlled model run.',
                   'Multiple-file candidates require an isolated module-aware evaluator; the old single-function scorer is insufficient.']}
    result['manifest_sha256'] = digest(result)
    return result


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, sort_keys=True, ensure_ascii=False, indent=2)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    data = dataset()
    manifest = args.output / 'coordinator/contracts_v1.json'
    if args.verify:
        if json.loads(manifest.read_text(encoding='utf-8')) != data:
            raise ValueError('frozen manifest/source mismatch')
        expected = worker_documents(data)
        for name, document in expected.items():
            if json.loads((args.output / name).read_text(encoding='utf-8')) != document:
                raise ValueError('worker prompt changed: ' + name)
    else:
        if args.output.exists():
            raise ValueError('output exists; inspect instead of overwriting')
        write_new(manifest, data)
        for name, document in worker_documents(data).items():
            write_new(args.output / name, document)
    print(json.dumps({'status': data['status'], 'tasks': len(data['tasks']),
        'cases_across_B_branches': sum(len(t['cases']) for t in data['tasks']),
        'axes': data['axis_task_counts'], 'future_call_budget': data['budget_if_run_once'],
        'manifest_sha256': data['manifest_sha256'], 'new_model_calls': 0, 'gpu_used': False}))


def worker_documents(data):
    documents = {}
    for task in data['tasks']:
        documents['worker/A/' + task['baseline_group_id'] + '.json'] = {
            'baseline_group_id': task['baseline_group_id'], 'contract_A': task['contract_A'],
            'required_files': task['required_files']}
        documents['worker/B/' + task['task_id'] + '.json'] = {
            'task_id': task['task_id'], 'baseline_group_id': task['baseline_group_id'],
            'contract_B_delta': task['contract_B_delta'], 'required_files': task['required_files']}
    return documents


if __name__ == '__main__':
    main()
