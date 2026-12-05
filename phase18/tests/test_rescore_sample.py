"""Comparison and sampling logic of the re-score check. No Docker, no stored outputs."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import rescore_sample_v2 as rescore  # noqa: E402
from rescore_sample_v2 import check_report_path, compare, coverage, differences, sample_keys  # noqa: E402


def assessment(**changes):
    base = {'key': 'k1', 'status': 'completed', 'pass_count': 2, 'case_count': 2,
            'files': {'solution.py': 'x=1\n'}, 'evaluator_sha256': 'a' * 64,
            'cases': [{'case_id': 'c1', 'passed': True, 'exception': None},
                      {'case_id': 'c2', 'passed': True, 'exception': None}]}
    base.update(changes)
    return base


class SampleTests(unittest.TestCase):
    def test_seeded_sample_is_deterministic_and_order_independent(self):
        keys = ['item_%03d' % i for i in range(800)]
        first = sample_keys(keys, 50, 18)
        self.assertEqual(first, sample_keys(list(reversed(keys)), 50, 18))
        self.assertEqual(len(set(first)), 50)
        self.assertEqual(first, sorted(first))
        self.assertNotEqual(first, sample_keys(keys, 50, 19))

    def test_sample_larger_than_store_is_refused(self):
        with self.assertRaises(ValueError):
            sample_keys(['a', 'b'], 3, 18)


class CompareTests(unittest.TestCase):
    def test_identical_assessments_match(self):
        self.assertEqual(compare(assessment(), assessment()), [])

    def test_evaluator_hash_is_ignored(self):
        self.assertEqual(compare(assessment(), assessment(evaluator_sha256='b' * 64)), [])

    def test_case_flip_is_reported_with_path(self):
        fresh = assessment(pass_count=1)
        fresh['cases'][1]['passed'] = False
        self.assertEqual(compare(assessment(), fresh), ['.cases[1].passed', '.pass_count'])

    def test_type_exact(self):
        self.assertEqual(differences({'v': 1}, {'v': 1.0}), ['.v'])
        self.assertEqual(differences({'v': True}, {'v': 1}), ['.v'])
        self.assertEqual(differences([1, 2], [1]), ['$[len]'])

    def test_missing_and_extra_fields(self):
        stored = assessment()
        fresh = assessment(extra=1)
        del fresh['files']
        self.assertEqual(compare(stored, fresh), ['.extra', '.files'])

    def test_timeout_versus_completed_is_a_mismatch(self):
        fresh = assessment(status='timeout', pass_count=0)
        self.assertIn('.status', compare(assessment(), fresh))



def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


class RunFixture:
    """A three-item plan with stored assessments for the given keys; no Docker, no real data."""

    def __init__(self, root, stored_keys):
        self.root = Path(root)
        self.run, self.prepared = self.root / 'run', self.root / 'prepared'
        self.data = {'tasks': [{'task_id': 't', 'baseline_group_id': 'g'}], 'manifest_sha256': 'm'}
        self.plan = {'items': [{'key': k} for k in ('i1', 'i2', 'i3')]}
        dump(self.prepared / 'coordinator/contracts_v2.json', self.data)
        dump(self.prepared / 'axes_plan_v2.json', self.plan)
        plan_sha = hashlib.sha256((self.prepared / 'axes_plan_v2.json').read_bytes()).hexdigest()
        dump(self.run / 'raw/run_manifest.json', {'plan_sha256': plan_sha})
        for key in stored_keys:
            dump(self.run / 'assessments' / (key + '.json'), assessment(key=key, manifest_sha256='m'))

    def main(self, report, n=3, ready=True):
        status = {'state': 'ready' if ready else 'unavailable', 'ready': ready, 'reason': 'fixture'}
        fresh = lambda item, *_: assessment(key=item['key'])  # noqa: E731
        with mock.patch.object(rescore, 'sandbox_status', return_value=status), \
                mock.patch('cpu_sandbox.preflight', return_value={'passed': True}), \
                mock.patch.object(rescore.scorer, 'dataset', return_value=(self.data, self.plan)), \
                mock.patch.object(rescore.scorer, 'score_item', side_effect=fresh), \
                mock.patch.object(rescore, 'docker_server', return_value=None):
            with self.test.assertRaises(SystemExit) as exit_:
                rescore.main(['--run', str(self.run), '--prepared', str(self.prepared), '--n', str(n),
                              '--workers', '1', '--report', str(report)])
        return exit_.exception.code


class MainTests(unittest.TestCase):
    def fixture(self, temporary, stored):
        fixture = RunFixture(temporary, stored)
        fixture.test = self
        return fixture

    def test_all_stored_and_identical_passes(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = self.fixture(temporary, ['i1', 'i2', 'i3'])
            report = Path(temporary) / 'report.json'
            self.assertEqual(fixture.main(report), 0)
            written = json.loads(report.read_text(encoding='utf-8'))
            self.assertEqual((written['passed'], written['matched'], written['missing_assessments']), (True, 3, []))

    def test_missing_stored_assessment_fails_even_when_not_sampled(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = self.fixture(temporary, ['i1', 'i2'])
            report = Path(temporary) / 'report.json'
            self.assertEqual(fixture.main(report, n=3), 1)
            written = json.loads(report.read_text(encoding='utf-8'))
            self.assertFalse(written['passed'])
            self.assertEqual(written['missing_assessments'], ['i3'])
            self.assertEqual(written['mismatched'], ['i3'])
            report2 = Path(temporary) / 'report2.json'
            with mock.patch.object(rescore, 'sample_keys', return_value=['i1']):
                self.assertEqual(fixture.main(report2, n=1), 1)
            written = json.loads(report2.read_text(encoding='utf-8'))
            self.assertEqual((written['matched'], written['missing_assessments'], written['passed']), (1, ['i3'], False))

    def test_error_still_writes_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = self.fixture(temporary, ['i1', 'i2', 'i3'])
            report = Path(temporary) / 'report.json'
            self.assertEqual(fixture.main(report, ready=False), 1)
            written = json.loads(report.read_text(encoding='utf-8'))
            self.assertFalse(written['passed'])
            self.assertIn('sandbox not ready', written['error'])

    def test_any_exception_still_writes_report(self):
        for failure in (FileNotFoundError('raw/run_manifest.json'), KeyError('plan_sha256')):
            with tempfile.TemporaryDirectory() as temporary:
                fixture = self.fixture(temporary, ['i1', 'i2', 'i3'])
                report = Path(temporary) / 'report.json'
                with mock.patch.object(rescore, 'run_check', side_effect=failure):
                    self.assertEqual(fixture.main(report), 1)
                written = json.loads(report.read_text(encoding='utf-8'))
                self.assertFalse(written['passed'])
                self.assertTrue(written['error'].startswith(type(failure).__name__ + ': '))

    def test_report_inside_run_dir_is_refused_and_nothing_written(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = self.fixture(temporary, ['i1', 'i2', 'i3'])
            report = fixture.run / 'assessments' / 'report.json'
            self.assertIn('inside the run directory', str(fixture.main(report)))
            self.assertFalse(report.exists())


class ReportPathTests(unittest.TestCase):
    def test_existing_report_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            report = Path(temporary) / 'r.json'
            report.write_text('{}', encoding='utf-8')
            with self.assertRaises(ValueError):
                check_report_path(report, Path(temporary) / 'run')

    def test_inside_run_refused_including_relative_spelling(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary) / 'run'
            with self.assertRaises(ValueError):
                check_report_path(run / 'sub' / '..' / 'r.json', run)
            check_report_path(Path(temporary) / 'r.json', run)

    def test_coverage(self):
        self.assertEqual(coverage(['a', 'b', 'c'], ['a', 'c', 'x']), (['b'], ['x']))


if __name__ == '__main__':
    unittest.main()
