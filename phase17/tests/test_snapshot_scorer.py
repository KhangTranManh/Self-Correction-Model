from pathlib import Path
import json
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from evidence_bundle import create, restore
from snapshot_scorer import score

FIXTURE = Path(__file__).parent / 'fixtures' / 'scorer'


class ScorerTests(unittest.TestCase):
    def test_hand_computed_metrics(self):
        expected = json.loads((FIXTURE / 'expected.json').read_text())
        result = score(FIXTURE / 'snapshot.tar.gz', samples=1000)
        for key in ('screened', 'enrolled', 'non_enrolled'):
            self.assertEqual(result[key], expected[key])
        for arm, count in expected['correct'].items():
            n = expected['attempted'][arm]
            self.assertEqual(result['arms'][arm], {'attempted': n, 'full_heldout_correct': count, 'rate': count/n})
            self.assertEqual(result['baseline_task_regressions'].get(arm, 0), 0)
            cost = result['cost'][arm]
            for metric, per_call in [('input_tokens', 10), ('output_tokens', 2), ('wall_seconds', 1)]:
                self.assertEqual(cost[metric], {'recorded_total': n*per_call, 'known': n, 'missing': 0})
        for key in ('primary', 'secondary'):
            wins, losses, ties, difference = expected[key]
            self.assertEqual(result[key], dict(wins=wins, losses=losses, ties=ties, difference=difference,
                paired_tasks=3, paired_bootstrap_95=expected['bootstrap_95'], samples=1000, seed=17))
        for metric in ('input_tokens', 'output_tokens', 'wall_seconds'):
            self.assertEqual(result['cost']['overall'][metric],
                             {'recorded_total': expected[metric], 'known':13, 'missing':0})
        self.assertEqual(result['cost']['overall']['billing']['missing'], 13)
        self.assertIsNone(result['cost']['overall']['billing']['recorded_total'])
        self.assertEqual(len(result['unavailable']), 4)
        self.assertEqual(result['evaluation_status_counts']['baseline'], {'completed':4})

    def test_fixture_builder_uses_manifest_and_scores(self):
        from fixture_builder import build
        from run_manifest import verify_snapshots
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'run'
            tasks = build(root)
            manifest = json.loads((root / 'run_manifest.json').read_text())
            verify_snapshots(root, manifest)
            from batch_runner import verify_checkpoint
            for checkpoint in root.glob('checkpoint_*.json'):
                verify_checkpoint(root, checkpoint, manifest, tasks)
            archive = Path(directory) / 'snapshot.tar.gz'
            create(root, archive)
            result = score(archive, samples=1000)
            expected = score(FIXTURE / 'snapshot.tar.gz', samples=1000)
            for key in ('screened', 'enrolled', 'non_enrolled', 'arms', 'primary', 'secondary', 'cost'):
                self.assertEqual(result[key], expected[key])

    def test_v2_inner_integrity_rejected_after_archive_rehash(self):
        from fixture_builder import build
        from evidence_bundle import verify
        mutations = [('checkpoint_004.json', 'results_sha256'),
                     ('checkpoint_001.json', 'results_sha256'),
                     ('checkpoint_004.json', 'run_id'),
                     ('checkpoint_004.json', 'manifest_sha256'),
                     ('run_manifest.json', 'manifest_sha256'),
                     ('execution_lock.json', 'lock_sha256'),
                     ('config.json', 'tampered'),
                     ('checkpoint_004.json', 'schema_version')]
        for name, field in mutations:
            with self.subTest(name=name, field=field), tempfile.TemporaryDirectory() as directory:
                root = Path(directory) / 'run'
                build(root)
                path = root / name
                value = json.loads(path.read_text())
                value[field] = 'stale'
                path.write_text(json.dumps(value))
                archive = Path(directory) / 'stale.tar.gz'
                create(root, archive)
                verify(archive)  # Outer hashes are valid; inner integrity must still fail.
                with self.assertRaises(ValueError):
                    score(archive, samples=10)

    def modified(self, change):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'run'
            restore(FIXTURE / 'snapshot.tar.gz', root)
            (root / 'snapshot_manifest.json').unlink()
            change(root)
            archive = Path(directory) / 'changed.tar.gz'
            create(root, archive)
            return score(archive, samples=1000)

    def test_missing_or_inconsistent_evidence(self):
        for name in ('fixture_0/summary.json', 'fixture_0/baseline.json',
                     'fixture_0/baseline.intent.json', 'fixture_0/counterexample.json'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.modified(lambda root: (root / name).unlink())
        with self.assertRaises(ValueError):
            self.modified(lambda root: (root / 'fixture_0/baseline.json').write_text('{}'))

    def test_persisted_baseline_task_regression(self):
        from prepare_source_registry import canonical
        def change(root):
            path = root / 'fixture_0/summary.json'
            summary = json.loads(path.read_text())
            summary['heldout_verdicts']['baseline']['all_correct'] = True
            path.write_text(json.dumps(summary))
            checkpoint_path = root / 'checkpoint_004.json'
            checkpoint = json.loads(checkpoint_path.read_text())
            checkpoint['summary_hashes']['fixture_0'] = canonical(summary)
            checkpoint_path.write_text(json.dumps(checkpoint))
        result = self.modified(change)
        self.assertEqual(result['baseline_task_regressions'],
                         {'blind_retry':1, 'wrong_only':0, 'counterexample':0})

    def test_archive_tampering(self):
        import tarfile
        import io
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / 'tampered.tar.gz'
            with tarfile.open(FIXTURE / 'snapshot.tar.gz') as source, tarfile.open(archive, 'w:gz') as target:
                for member in source:
                    data = source.extractfile(member).read()
                    if member.name.endswith('summary.json'):
                        data += b' '
                        member.size = len(data)
                    target.addfile(member, io.BytesIO(data))
            with self.assertRaises(ValueError):
                score(archive)

    def test_empty_pairing_and_absent_usage(self):
        from prepare_source_registry import canonical
        def change(root):
            item = 'fixture_3'
            record_path = root / item / 'baseline.json'
            record = json.loads(record_path.read_text())
            record['response'].pop('usage')
            record.pop('wall_seconds')
            record['result_sha256'] = canonical({k:v for k,v in record.items() if k != 'result_sha256'})
            record_path.write_text(json.dumps(record))
            path = root / item / 'summary.json'
            summary = json.loads(path.read_text())
            summary['saved_result_hashes']['baseline'] = record['result_sha256']
            path.write_text(json.dumps(summary))
            for checkpoint in root.glob('checkpoint_*.json'):
                checkpoint.unlink()
            (root / 'checkpoint_001.json').write_text(json.dumps(
                {'completed_tasks':1, 'summary_hashes':{item:canonical(summary)}}))
        result = self.modified(change)
        self.assertEqual(result['enrolled'], 0)
        self.assertIsNone(result['primary']['difference'])
        self.assertIsNone(result['primary']['paired_bootstrap_95'])
        self.assertIsNone(result['arms']['counterexample']['rate'])
        self.assertEqual(result['cost']['overall']['input_tokens'], {'recorded_total':None, 'known':0, 'missing':1})


if __name__ == '__main__':
    unittest.main()
