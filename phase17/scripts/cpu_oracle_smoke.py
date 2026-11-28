"""Cross-platform CPU verification of all proposed cases in pinned isolation."""
import argparse
import ast
import hashlib
import inspect
import json
from pathlib import Path

import pilot_oracles
import review_source_batch1 as first
from cpu_sandbox import evaluate
from experiment_core import equivalent


def trusted_source(index):
    text = Path(pilot_oracles.__file__).read_text(encoding='utf-8')
    lines = text.splitlines(keepends=True)
    for node in reversed(ast.parse(text).body):
        if isinstance(node, ast.ImportFrom) and node.module == 'review_source_batch1':
            lines[node.lineno - 1:node.end_lineno] = []
    helpers = '\n'.join(inspect.getsource(getattr(first, name)) for name in (
        'anagram_oracle', 'anagram_crosscheck', 'total_oracle', 'total_crosscheck',
        'faro_oracle', 'faro_crosscheck', 'likes_oracle', 'likes_crosscheck'))
    return ('from collections import Counter\nimport math\n' + helpers + '\n' + ''.join(lines)
            + f'\ndef p17_trusted(key, args):\n    return PAIRS[key][{index}](*args)\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', required=True)
    parser.add_argument('--preparation', type=Path, required=True)
    parser.add_argument('--heldout', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prep = json.loads(args.preparation.read_text(encoding='utf-8'))
    private = {t['item_id']: t['cases'] for t in json.loads(args.heldout.read_text(encoding='utf-8'))['tasks']}
    cases = []
    for task in prep['tasks']:
        key = int(task['item_id'].rsplit('_', 1)[1])
        for case in task['development_cases'] + private[task['item_id']]:
            cases.append({'case_id': task['item_id'] + '/' + case['case_id'],
                          'args': [key, case['args']], 'expected': case['expected']})
    summaries = []
    for index in (0, 1):
        code = trusted_source(index)
        result = evaluate(args.image, code, 'p17_trusted', cases)
        matches = 0
        if result['status'] == 'completed':
            matches = sum(row.get('status') == 'returned' and equivalent(row.get('value'), case['expected'])
                          for row, case in zip(result['observations'], cases))
        summaries.append({'implementation': index, 'status': result['status'],
                          'checked': len(cases), 'matched': matches,
                          'trusted_code_sha256': hashlib.sha256(code.encode()).hexdigest()})
    report = {'schema_version': 'p17_cpu_oracle_smoke_v1',
              'case_preparation_sha256': prep['preparation_sha256'],
              'image_id': args.image, 'summaries': summaries,
              'passed': all(s['matched'] == len(cases) for s in summaries),
              'model_calls': 0, 'gpu_used': False,
              'history_clearance_granted': False}
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps(report))
    if not report['passed']: raise SystemExit(1)


if __name__ == '__main__':
    main()
