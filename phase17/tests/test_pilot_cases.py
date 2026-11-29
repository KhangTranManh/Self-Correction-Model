import json
from pathlib import Path
import sys
import unittest
from local_source_fixture import public_pilot_bank

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from prepare_pilot_cases import build
from prepare_source_registry import ROOT, canonical
import pilot_oracles as oracle
import cpu_sandbox
from experiment_core import equivalent


class CaseTests(unittest.TestCase):
    def test_prepared_artifacts_reproduce_and_have_disjoint_cases(self):
        with public_pilot_bank():
            report, heldout = build()
        expected = json.loads((ROOT / 'phase17/data/pilot_case_preparation_v1.json').read_text(encoding='utf-8'))
        self.assertEqual(report, expected)
        self.assertEqual(heldout, json.loads((ROOT / 'phase17/data/pilot_heldout_v1.json').read_text(encoding='utf-8')))
        self.assertEqual(len(report['tasks']), 30)
        private = {t['item_id']: t['cases'] for t in heldout['tasks']}
        for task in report['tasks']:
            dev = {canonical(c['args']) for c in task['development_cases']}
            test = {canonical(c['args']) for c in private[task['item_id']]}
            self.assertFalse(dev.intersection(test))
            self.assertEqual((len(dev), len(test)), (8, 16))

    def test_rotation_oracle_handles_three_element_descending_rotation(self):
        self.assertEqual(oracle.rotated([2, 1, 3]), 'RD')
        self.assertEqual(oracle.rotated([3, 1, 2]), 'RA')

    def test_mixed_zero_types_and_other_boundaries(self):
        self.assertEqual(oracle.zeros([False, 0, '0', 1]), [False, '0', 1, 0])
        self.assertEqual(oracle.charcheck('A B', 2, False), [True, 'AB'])
        self.assertEqual(oracle.tickets([2, 5, 3, 4, 6], 2), 12)
        self.assertEqual(oracle.swap('Hello world!', 11), 'heLLO wORLd!')
        self.assertEqual(oracle.parse_runs('aaaabbcdefffffffg'), 'aa[aa]bbcdeff[fffff]g')
        self.assertTrue(equivalent(1, 1.0))
        self.assertFalse(equivalent(True, 1))

    def test_sandbox_requires_pinned_image_and_never_exposes_gpu(self):
        with self.assertRaises(ValueError): cpu_sandbox.command('python:latest', '/tmp/work')
        command = cpu_sandbox.command('sha256:' + 'a' * 64, '/tmp/work')
        self.assertIn('none', command)
        self.assertIn('--read-only', command)
        self.assertNotIn('--gpus', command)
        self.assertIn('65534:65534', command)
