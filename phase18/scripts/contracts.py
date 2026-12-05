"""Trusted finite contract fixtures; no model generation or candidate execution."""

PAIRS = {'amber': 'A7', 'cobalt': 'B9', 'jade': 'J2'}


def lookup(value, version):
    if not isinstance(value, str):
        return 'UNKNOWN'
    key = value.casefold() if version == 'B' else value
    return PAIRS.get(key, 'UNKNOWN')


def lookup_reference(value, version):
    if not isinstance(value, str):
        return 'UNKNOWN'
    for name, code in PAIRS.items():
        if (value.casefold() if version == 'B' else value) == name:
            return code
    return 'UNKNOWN'


def ordering(records, version):
    return [r['id'] for r in sorted(records,
            key=(lambda r: (-r['score'], r['time'])) if version == 'B' else (lambda r: -r['score']))]


def ordering_reference(records, version):
    indexed = list(enumerate(records))
    indexed.sort(key=lambda pair: (-pair[1]['score'], pair[1]['time'], pair[0])
                 if version == 'B' else (-pair[1]['score'], pair[0]))
    return [record['id'] for _, record in indexed]


def fixtures():
    rows = []
    for i, value in enumerate(['amber', 'cobalt', 'jade', 'Amber', 'COBALT', 'JaDe',
                               ' amber', 'jade ', 'unknown', '', None, 2, [], {}]):
        a, b = lookup(value, 'A'), lookup(value, 'B')
        assert a == lookup_reference(value, 'A') and b == lookup_reference(value, 'B')
        rows.append({'case_id': 'lookup_%02d' % i, 'task': 'lookup', 'args': [value],
                     'A': a, 'B': b, 'group': 'changed' if a != b else 'preserved'})
    examples = [[], [{'id': 'only', 'score': 1, 'time': 9}],
        [{'id': 'x', 'score': 4, 'time': 9}, {'id': 'y', 'score': 4, 'time': 1}],
        [{'id': 'x', 'score': 4, 'time': 1}, {'id': 'y', 'score': 4, 'time': 1}],
        [{'id': 'x', 'score': -2, 'time': 0}, {'id': 'y', 'score': 9, 'time': 50}],
        [{'id': 'a', 'score': 2, 'time': 3}, {'id': 'b', 'score': 1, 'time': 0},
         {'id': 'c', 'score': 2, 'time': -1}, {'id': 'd', 'score': 2, 'time': 3}]]
    for i, records in enumerate(examples):
        a, b = ordering(records, 'A'), ordering(records, 'B')
        assert a == ordering_reference(records, 'A') and b == ordering_reference(records, 'B')
        rows.append({'case_id': 'ordering_%02d' % i, 'task': 'ordering', 'args': [records],
                     'A': a, 'B': b, 'group': 'changed' if a != b else 'preserved'})
    return rows
