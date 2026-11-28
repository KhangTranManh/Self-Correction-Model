"""Trusted bounded oracle cross-checks on contracts; no dataset code execution."""
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path

from prepare_source_registry import ROOT, canonical, write_new_or_identical


def anagram_oracle(a, b):
    return Counter(a.lower()) == Counter(b.lower())


def anagram_crosscheck(a, b):
    return sorted(a.lower()) == sorted(b.lower())


def total_oracle(values):
    row = list(values)
    while len(row) > 1:
        row = [a + b for a, b in zip(row, row[1:])]
    return row[0]


def total_crosscheck(values):
    n = len(values) - 1
    return sum(math.comb(n, i) * x for i, x in enumerate(values))


def faro_oracle(n):
    original = list(range(n))
    deck, rounds = original[:], 0
    while True:
        deck = [x for pair in zip(deck[:n // 2], deck[n // 2:]) for x in pair]
        rounds += 1
        if deck == original:
            return rounds


def faro_crosscheck(n):
    # Follow individual card positions; combine cycle periods, without shuffling decks.
    mapping = [2 * i if i < n // 2 else 2 * (i - n // 2) + 1 for i in range(n)]
    seen, period = set(), 1
    for start in range(n):
        if start in seen:
            continue
        position, length = start, 0
        while position not in seen:
            seen.add(position)
            length += 1
            position = mapping[position]
        period = math.lcm(period, length)
    return period


def likes_oracle(names):
    n = len(names)
    if n == 0:
        return 'no one likes this'
    if n == 1:
        return names[0] + ' likes this'
    if n == 2:
        return names[0] + ' and ' + names[1] + ' like this'
    if n == 3:
        return names[0] + ', ' + names[1] + ' and ' + names[2] + ' like this'
    return names[0] + ', ' + names[1] + ' and ' + str(n - 2) + ' others like this'


def likes_crosscheck(names):
    forms = ['no one likes this', '{} likes this', '{} and {} like this',
             '{}, {} and {} like this', '{}, {} and {} others like this']
    values = list(names) if len(names) < 4 else [names[0], names[1], len(names) - 2]
    return forms[min(4, len(names))].format(*values)


SPECS = {
    'taco_train_00008': (anagram_oracle, anagram_crosscheck,
        'ASCII-letter strings, including repetitions and case variants; no punctuation or Unicode normalization claim'),
    'taco_train_00043': (total_oracle, total_crosscheck,
        'Nonempty integer arrays of length 1 through 6 in bounded verification'),
    'taco_train_00044': (faro_oracle, faro_crosscheck,
        'Even integer deck sizes 2 through 2000; bounded sampled cross-check, not exhaustive source-domain proof'),
    'taco_train_00062': (likes_oracle, likes_crosscheck,
        'Arrays of nonempty ASCII names, preserving order and repeated names'),
}


def inputs(item):
    if item.endswith('00008'):
        words = [''.join(p) for n in (1, 2, 3) for p in itertools.product('aAb', repeat=n)]
        return [(a, b) for a in words for b in words]
    if item.endswith('00043'):
        return [(list(p),) for n in range(1, 7) for p in itertools.product((-2, 0, 3), repeat=n)]
    if item.endswith('00044'):
        return [(n,) for n in [*range(2, 130, 2), 256, 512, 1000, 1024, 1998, 2000]]
    return [(list(p),) for n in range(9) for p in itertools.product(('Ada', 'Bo'), repeat=n)]


def build():
    registry = json.loads((ROOT / 'phase17/data/source_registry_v1.json').read_text(encoding='utf-8'))
    bank = json.loads((ROOT / 'phase16/data/a0_discovery_v1/candidate_bank.json').read_text(encoding='utf-8'))
    tasks = {t['item_id']: t for t in bank['tasks']}
    rows = []
    for candidate in registry['candidates'][:5]:
        item = candidate['item_id']
        row = dict(candidate)
        row['history_and_semantic_lineage'] = 'pending_fresh_review'
        row['scientific_eligible'] = False
        if item == 'taco_train_00042':
            row.update(status='contract_hold', reason='Expression grammar, unique-solution requirements and behavior for non-unique/unsatisfiable equations are not specified sufficiently for full-domain certification.')
        else:
            oracle, crosscheck, scope = SPECS[item]
            cases = []
            for index, args in enumerate(inputs(item)):
                a = oracle(*args)
                b = crosscheck(*args)
                if type(a) is not type(b) or a != b:
                    raise ValueError(f'oracle disagreement: {item}/{index}')
                cases.append({'args': args, 'expected': a})
            row.update(status='bounded_oracle_crosscheck_passed',
                       contract_sha256=hashlib.sha256(tasks[item]['question'].encode()).hexdigest(),
                       scope=scope, checked_cases=len(cases),
                       input_expected_sha256=canonical(cases),
                       oracle_function=oracle.__name__, crosscheck_function=crosscheck.__name__,
                       remaining_gates=['development_heldout_case_split', 'mutation_checks',
                                        'fresh_history_and_semantic_lineage_review',
                                        'sandbox_execution_evidence', 'final_task_manifest_freeze'])
        rows.append(row)
    value = {'schema_version': 'p17_source_review_batch1_v1',
             'registry_sha256': registry['registry_sha256'],
             'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'source_solutions_or_published_tests_used_as_oracle': False,
             'counts': {'reviewed': 5, 'bounded_oracle_ready': 4, 'contract_held': 1,
                        'scientific_eligible': 0}, 'records': rows,
             'model_inference_run': False}
    value['review_sha256'] = canonical(value)
    return value


if __name__ == '__main__':
    value = build()
    write_new_or_identical(ROOT / 'phase17/results/source_review_batch1_v1.json', value)
    print(json.dumps({'counts': value['counts'], 'review_sha256': value['review_sha256']}))
