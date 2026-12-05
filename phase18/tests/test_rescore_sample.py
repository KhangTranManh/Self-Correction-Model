"""Comparison and sampling logic of the re-score check. No Docker, no stored outputs."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rescore_sample_v2 import compare, differences, sample_keys  # noqa: E402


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


if __name__ == '__main__':
    unittest.main()
