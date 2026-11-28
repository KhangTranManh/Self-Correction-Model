"""Excluded CPU-only fixtures for the Docker evaluator; no model calls."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from cpu_sandbox import evaluate, preflight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    isolation = preflight(args.image)
    if not isolation['passed']: raise RuntimeError('isolation preflight failed')
    cases = [{'case_id': 'positive', 'args': [2]}, {'case_id': 'zero', 'args': [0]}]
    correct = evaluate(args.image, 'def fixture(x): return x * 2', 'fixture', cases)
    mutant = evaluate(args.image, 'def fixture(x): return x', 'fixture', cases)
    raised = evaluate(args.image, 'def fixture(x): raise ValueError()', 'fixture', cases)
    require_correct = correct == {'status': 'completed', 'observations': [
        {'case_id': 'positive', 'status': 'returned', 'value': 4},
        {'case_id': 'zero', 'status': 'returned', 'value': 0}]}
    require_mutant = mutant.get('status') == 'completed' and mutant['observations'][0]['value'] == 2
    require_raised = raised.get('status') == 'completed' and all(
        r['status'] == 'raised' and r['exception'] == 'ValueError' for r in raised['observations'])
    result = {'schema_version': 'p17_cpu_engineering_smoke_v1',
              'recorded_at_utc': datetime.now(timezone.utc).isoformat(),
              'image_id': args.image,
              'evaluator_sha256': hashlib.sha256(Path(__file__).with_name('cpu_sandbox.py').read_bytes()).hexdigest(),
              'isolation': isolation, 'correct': correct, 'mutant': mutant, 'raised': raised,
              'passed': require_correct and require_mutant and require_raised,
              'model_calls': 0, 'gpu_used': False, 'scientific_tasks': 0}
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps({'passed': result['passed'], 'model_calls': 0, 'gpu_used': False}))
    if not result['passed']: raise SystemExit(1)


if __name__ == '__main__':
    main()
