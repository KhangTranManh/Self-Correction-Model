"""Offline aggregate scorer for verified Phase 17 evidence archives."""
import argparse
import json
import math
import random
from pathlib import PurePosixPath

from evidence_bundle import verify, require
from experiment_core import ARMS, CHECKPOINT_SCHEMA
from prepare_source_registry import canonical

STAGES = ('baseline', *ARMS)


def number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _score(archive, seed=17, samples=10000):
    require(type(samples) is int and samples > 0, 'positive bootstrap samples required')
    manifest, payload = verify(archive)
    def read(name):
        require(name in manifest['files'], 'required evidence missing')
        return json.loads(payload['evidence/' + name])
    checkpoints = [name for name in manifest['files']
                   if PurePosixPath(name).parent == PurePosixPath('.')
                   and name.startswith('checkpoint_') and name.endswith('.json')]
    require(bool(checkpoints), 'completed checkpoint missing')
    checkpoints = sorted(checkpoints, key=lambda name: int(name[11:-5]))
    versions = [read(name).get('schema_version') for name in checkpoints]
    require(all(version in (None, CHECKPOINT_SCHEMA) for version in versions),
            'unsupported checkpoint schema')
    if CHECKPOINT_SCHEMA in versions or 'run_manifest.json' in manifest['files']:
        # Reuse A4 validation rather than define a second provenance protocol.
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from evidence_bundle import restore
        from run_manifest import verify_snapshots
        from batch_runner import verify_checkpoint
        require(all(version == CHECKPOINT_SCHEMA for version in versions),
                'checkpoint schema/provenance mismatch')
        with TemporaryDirectory() as directory:
            root = Path(directory) / 'evidence'
            restore(archive, root)
            provenance = read('run_manifest.json')
            verify_snapshots(root, provenance)
            for name in checkpoints:
                tasks = [{'item_id': item} for item in read(name)['summary_hashes']]
                verify_checkpoint(root, root / name, provenance, tasks)
    checkpoint = read(checkpoints[-1])
    count = checkpoint['completed_tasks']
    require(type(count) is int and count >= 0 and count == int(checkpoints[-1][11:-5]),
            'checkpoint count mismatch')
    require(len(checkpoint['summary_hashes']) == count, 'checkpoint task count mismatch')
    rows = []
    costs = {stage: [] for stage in STAGES}
    for item, digest in checkpoint['summary_hashes'].items():
        require(isinstance(item, str) and item.replace('_', '').isalnum(), 'unsafe task ID')
        summary = read(item + '/summary.json')
        require(canonical(summary) == digest and summary['item_id'] == item, 'summary mismatch')
        require(type(summary['enrolled']) is bool, 'invalid enrollment')
        expected = set(STAGES if summary['enrolled'] else ('baseline',))
        require(set(summary['heldout_verdicts']) == expected
                and set(summary['saved_result_hashes']) == expected, 'stage set mismatch')
        dev = summary['development_evaluation']
        if summary['enrolled']:
            require(dev.get('status') == 'completed' and bool(dev.get('observations'))
                    and all(o.get('status') == 'returned' for o in dev['observations']),
                    'inconsistent enrollment evidence')
        for stage in expected:
            record = read(item + '/' + stage + '.json')
            intent = read(item + '/' + stage + '.intent.json')
            require(record['item_id'] == item and record['stage'] == stage, 'stage identity mismatch')
            require(canonical({k: v for k, v in record.items() if k != 'result_sha256'})
                    == record['result_sha256'] == summary['saved_result_hashes'][stage], 'result hash mismatch')
            require(canonical(intent['request']) == intent['request_sha256']
                    == record['request_sha256'], 'request hash mismatch')
            verdict = summary['heldout_verdicts'][stage]
            require(type(verdict['all_correct']) is bool, 'invalid verdict')
            evaluation = verdict['evaluation']
            if verdict['all_correct']:
                require(record['finish_reason'] == 'stop' and evaluation.get('status') == 'completed'
                        and bool(evaluation.get('observations'))
                        and all(o.get('status') == 'returned' for o in evaluation['observations']),
                        'inconsistent successful verdict')
            costs[stage].append(record)
        rows.append(summary)
    enrolled = [r for r in rows if r['enrolled']]
    def correct(row, stage):
        return int(row['heldout_verdicts'][stage]['all_correct'])
    def accuracy(stage):
        population = rows if stage == 'baseline' else enrolled
        successes = sum(correct(r, stage) for r in population)
        return {'attempted': len(population), 'full_heldout_correct': successes,
                'rate': successes / len(population) if population else None}
    def contrast(other):
        differences = [correct(r, 'counterexample') - correct(r, other) for r in enrolled]
        n = len(differences)
        rng = random.Random(seed)
        boot = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(samples)) if n else []
        return {'paired_tasks': n, 'difference': sum(differences) / n if n else None,
                'wins': differences.count(1), 'losses': differences.count(-1), 'ties': differences.count(0),
                'paired_bootstrap_95': [boot[int((samples-1)*q)] for q in (.025, .975)] if n else None,
                'seed': seed, 'samples': samples}
    def usage(records):
        result = {}
        for label, getter in (
            ('input_tokens', lambda r: (r['response'].get('usage') or {}).get('prompt_tokens')),
            ('output_tokens', lambda r: (r['response'].get('usage') or {}).get('completion_tokens')),
            ('wall_seconds', lambda r: r.get('wall_seconds'))):
            values = [getter(r) for r in records]
            known = [v for v in values if number(v)]
            result[label] = {'recorded_total': sum(known) if known else None,
                             'known': len(known), 'missing': len(values)-len(known)}
        result['billing'] = {'recorded_total': None, 'known': 0, 'missing': len(records),
                             'reason': 'No billing field defined by the persisted runner schema; no price inference.'}
        return result
    return {'screened': len(rows), 'enrolled': len(enrolled), 'non_enrolled': len(rows)-len(enrolled),
            'arms': {s: accuracy(s) for s in STAGES},
            'primary': contrast('blind_retry'), 'secondary': contrast('wrong_only'),
            'baseline_task_regressions': {s: sum(correct(r, 'baseline') and not correct(r, s)
                                                  for r in enrolled) for s in ARMS},
            'evaluation_status_counts': {s: {status: sum(r['heldout_verdicts'][s]['evaluation'].get('status') == status
                 for r in rows if s in r['heldout_verdicts']) for status in sorted({
                     r['heldout_verdicts'][s]['evaluation'].get('status', 'missing')
                     for r in rows if s in r['heldout_verdicts']})} for s in STAGES},
            'cost': {**{s: usage(costs[s]) for s in STAGES},
                     'overall': usage([r for records in costs.values() for r in records])},
            'unavailable': {'per_case_correctness_and_baseline_passed_case_losses':
                            'Held-out expected values are absent; persisted observations are not correctness labels.',
                            'development_fixes': 'Branch development evaluations are not persisted.',
                            'enrollment_reasons': 'Expected development values are absent; enrollment uses persisted flag.',
                            'syntax_runtime_timeout_rates': 'Only recorded evaluation status counts are reported; no inferred classifications.'}}


def score(archive, seed=17, samples=10000):
    try:
        return _score(archive, seed, samples)
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError('malformed required evidence') from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--samples', type=int, default=10000)
    args = parser.parse_args()
    try:
        result = score(args.archive, args.seed, args.samples)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(2, 'Snapshot rejected: ' + type(error).__name__ + '\n')
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
