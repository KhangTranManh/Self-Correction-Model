"""Prepare the axes v2 cohort on CPU; no model calls and no GPU.

Changes from v1, all motivated by the v1 evaluation:
  * Primary arm ``given_A``: B starts from a canonical, verified-correct A implementation,
    so adaptation is measured independently of A generation errors.
  * Secondary arm ``self_A``: the model writes A then revises its own A (v1 design),
    with a clarified input contract.
  * Contract states that arguments are already-parsed Python values and that imports
    must be included (v1 A failures were dominated by json.loads + missing imports).
  * Fee logic is written inline in every public function of the canonical A, so the
    scope axis really requires editing 1, 3 or 3-in-3-files sites.
  * Several sampled completions per item (temperature > 0) instead of one greedy call.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_difficulty_axes as v1  # noqa: E402
from qwen_run_support import guard  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
GPU_CONFIG = ROOT / 'phase18/configs/axes_v2_gpu.json'
SYSTEM = ('Return exactly one JSON object mapping each required filename to its complete Python '
          'source string. No markdown fences or commentary. Include all required files and no extra files.')
B_SUFFIX = '\nReturn the complete revised source for every required file as the same JSON filename-to-source object.'
V1_INPUT = 'Input may be any JSON value. '
V2_INPUT = ('Each function receives one already-parsed Python value as produced by json.loads (None, bool, '
            'int, float, str, list or dict); it is never a JSON string, so do not parse it. Any such value may '
            'be passed. Include every import your code needs. ')
SEED_BASE = 182000


digest = v1.digest


def _validator(complexity):
    head = 'def _validated_units(value):\n    if type(value) is not list:\n        return None\n    units = []\n'
    if complexity == 0:
        body = ('    for amount in value:\n'
                '        if type(amount) is not int or amount < 0:\n'
                '            return None\n'
                '        units.append(amount)\n')
    elif complexity == 1:
        body = ('    for record in value:\n'
                '        if type(record) is not dict or \'amount\' not in record or \'active\' not in record:\n'
                '            return None\n'
                '        amount, active = record[\'amount\'], record[\'active\']\n'
                '        if type(amount) is not int or amount < 0 or type(active) is not bool:\n'
                '            return None\n'
                '        if active:\n'
                '            units.append(amount)\n')
    else:
        body = ('    for group in value:\n'
                '        if type(group) is not dict or \'items\' not in group or \'discount\' not in group:\n'
                '            return None\n'
                '        items, discount = group[\'items\'], group[\'discount\']\n'
                '        if type(items) is not list or type(discount) is not int or discount < 0:\n'
                '            return None\n'
                '        net = 0\n'
                '        for item in items:\n'
                '            if type(item) is not dict:\n'
                '                return None\n'
                '            if any(key not in item for key in (\'amount\', \'quantity\', \'active\')):\n'
                '                return None\n'
                '            amount, quantity, active = item[\'amount\'], item[\'quantity\'], item[\'active\']\n'
                '            if type(amount) is not int or amount < 0:\n'
                '                return None\n'
                '            if type(quantity) is not int or quantity < 0 or type(active) is not bool:\n'
                '                return None\n'
                '            if active:\n'
                '                net += amount * quantity\n'
                '        units.append(max(0, net - discount))\n')
    return head + body + '    return units\n'


def _public(name, sign):
    result = 'fee' if sign > 0 else '-fee'
    return ('\n\ndef %s(value):\n'
            '    units = _validated_units(value)\n'
            '    if units is None:\n'
            '        return None\n'
            '    fee = 0\n'
            '    for unit in units:\n'
            '        fee += (unit * RATE_BASIS_POINTS + DENOMINATOR - 1) // DENOMINATOR\n'
            '    return %s\n' % (name, result))


def canonical_A(task):
    """Hand-written correct A; every public function carries its own fee loop."""
    header = ('RATE_BASIS_POINTS = %d\nDENOMINATOR = 10000\n\n\n' % task['rate_basis_points']
              + _validator(task['complexity']))
    files = {}
    for filename, names in task['required_files'].items():
        source = header
        for name in names:
            source += _public(name, -1 if name == 'refund' else 1)
        files[filename] = source
    return files


def run_in_process(files, entrypoint, args):
    """Run trusted canonical sources only (never candidate output)."""
    namespaces = {}
    for filename, source in files.items():
        namespace = {'__name__': filename[:-3]}
        exec(compile(source, filename, 'exec'), namespace)
        namespaces[filename[:-3]] = namespace
    module, name = entrypoint.split('.')
    return namespaces[module][name](*copy.deepcopy(args))


def build_task(axis, index, level):
    base = v1.task_for(axis, index, level)
    if V1_INPUT not in base['contract_A']:
        raise ValueError('v1 contract wording changed')
    task = {k: v for k, v in base.items() if k not in ('task_sha256', 'proposed_seed')}
    task['contract_A'] = base['contract_A'].replace(V1_INPUT, V2_INPUT)
    task['v1_task_sha256'] = base['task_sha256']
    task['canonical_A'] = canonical_A(task)
    for case in task['cases']:
        actual = run_in_process(task['canonical_A'], case['entrypoint'], case['args'])
        if digest(actual) != digest(case['A']) or type(actual) is not type(case['A']):
            raise ValueError('canonical A disagrees with oracle: ' + case['case_id'])
        if case['group'] == 'changed' and digest(actual) == digest(case['B']):
            raise ValueError('changed case does not discriminate canonical A')
    task['task_sha256'] = digest(task)
    return task


def given_messages(task):
    current = json.dumps(task['canonical_A'], ensure_ascii=False, sort_keys=True)
    user = ('Contract A (current requirements):\n' + task['contract_A'] +
            '\n\nCurrent implementation, which satisfies contract A, as a JSON filename-to-source object:\n'
            + current + '\n\nRequested change:\n' + task['contract_B_delta'] + B_SUFFIX)
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]


def plan(tasks, config, *, legacy=False):
    k = config['generation']['samples_per_item']
    if legacy:
        sampling = {key: config['generation'][key] for key in ('temperature', 'top_p', 'max_tokens')}
    else:
        sampling = guard.profile('axes_v2')
    items, groups = [], {}
    for task in tasks:
        groups.setdefault(task['baseline_group_id'], task)
    for task in tasks:  # primary arm first so it completes even if the run is cut short
        for s in range(k):
            items.append({'key': 'given_%s_s%d' % (task['task_id'], s), 'arm': 'given_A', 'stage': 'B',
                          'task_id': task['task_id'], 'sample': s, 'seed': SEED_BASE + 100 * task['configuration'] + s,
                          'messages': given_messages(task)})
    for group, task in groups.items():
        for s in range(k):
            items.append({'key': 'self_%s_A_s%d' % (group, s), 'arm': 'self_A', 'stage': 'A',
                          'baseline_group_id': group, 'sample': s,
                          'seed': SEED_BASE + 50 + 100 * task['configuration'] + s,
                          'messages': [{'role': 'system', 'content': SYSTEM},
                                       {'role': 'user', 'content': task['contract_A']}]})
    for task in tasks:
        for s in range(k):
            items.append({'key': 'self_%s_B_s%d' % (task['task_id'], s), 'arm': 'self_A', 'stage': 'B',
                          'task_id': task['task_id'], 'sample': s,
                          'seed': SEED_BASE + 75 + 100 * task['configuration'] + s,
                          'depends_on': 'self_%s_A_s%d' % (task['baseline_group_id'], s),
                          'b_user': task['contract_B_delta'] + B_SUFFIX})
    if len(items) > config['budget']['max_model_calls']:
        raise ValueError('plan exceeds call budget')
    if len({i['key'] for i in items}) != len(items):
        raise ValueError('duplicate item key')
    if not legacy:
        for item in items:
            guard.item_sampling(sampling, item)
    return {'schema_version': 'p18_axes_v2_plan', 'model': config['model']['served_model_name'],
            'sampling': sampling, 'samples_per_item': k, 'system': SYSTEM,
            'budget': config['budget'], 'concurrency': config['generation']['client_concurrency'],
            'request_timeout_seconds': config['generation']['request_timeout_seconds'],
            'max_response_bytes': config['generation']['max_response_bytes'],
            'endpoint': 'http://%s:%d/v1/chat/completions' % (config['serving']['host'], config['serving']['port']),
            'items': items}


def dataset(*, legacy=False):
    config = json.loads(GPU_CONFIG.read_text(encoding='utf-8'))
    tasks = [build_task(axis, i, level) for axis in v1.AXES for i in range(5) for level in range(3)]
    run_plan = plan(tasks, config, legacy=legacy)
    counts = {}
    for item in run_plan['items']:
        name = item['arm'] + '_' + item['stage']
        counts[name] = counts.get(name, 0) + 1
    result = {
        'schema_version': 'p18_axes_v2_contracts', 'status': 'prepared_not_run',
        'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'v1_generator_sha256': hashlib.sha256(Path(v1.__file__).read_bytes()).hexdigest(),
        'gpu_config_sha256': hashlib.sha256(GPU_CONFIG.read_bytes()).hexdigest(),
        'tasks': tasks, 'call_counts': counts, 'total_model_calls': len(run_plan['items']),
        'plan_sha256': digest(run_plan),
        'protocol': {
            'primary_arm': 'given_A: B revises a canonical, verified-correct A. Every changed case is failed by A by construction, and every preserved case is passed by A.',
            'secondary_arm': 'self_A: model writes A, then revises its own A in the same conversation (v1 design, clarified contract).',
            'samples': 'Independent samples per item at the configured temperature; no selection, repair, retry or feedback.',
            'primary_metric': 'Per axis and level: share of given_A samples passing every B case, with a 95% bootstrap interval resampling the 5 configurations (clusters).',
            'secondary_metrics': ['changed-case pass rate', 'preserved-case pass rate (canonical A passes all, so any failure is a lost behavior)',
                                  'per-rule witness pass rates', 'self_A: A all-pass rate, B all-pass rate conditional on A all-pass, changed cases A already passed'],
            'comparisons': 'Within an axis only. v2 is not directly comparable with v1 (contract wording, sampling and A source differ).',
            'scope_design': 'Canonical A repeats the fee loop in each public function; level 2 has no cross-file imports.',
            'execution_gate': 'Preparation only. GPU deployment and generation require a separate explicit owner request.'},
        'limits': ['One synthetic fee family; five parameter configurations per level are clustered, not independent.',
                   'given_A presents code the model did not write; it measures revising supplied code, not self-consistency.',
                   'One 7B model; results do not generalize to other models or task families.']}
    result['manifest_sha256'] = digest(result)
    return result, run_plan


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
    data, run_plan = dataset()
    targets = {'coordinator/contracts_v2.json': data, 'axes_plan_v2.json': run_plan}
    if args.verify:
        for name, value in targets.items():
            if json.loads((args.output / name).read_text(encoding='utf-8')) != value:
                raise ValueError('frozen file differs from source: ' + name)
    else:
        if args.output.exists():
            raise ValueError('output exists; inspect instead of overwriting')
        for name, value in targets.items():
            write_new(args.output / name, value)
    print(json.dumps({'status': data['status'], 'tasks': len(data['tasks']),
                      'cases_per_B_sample_total': sum(len(t['cases']) for t in data['tasks']),
                      'calls': data['call_counts'], 'total_model_calls': data['total_model_calls'],
                      'manifest_sha256': data['manifest_sha256'], 'plan_sha256': data['plan_sha256'],
                      'new_model_calls': 0, 'gpu_used': False}))


if __name__ == '__main__':
    main()
