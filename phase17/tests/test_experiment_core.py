import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import experiment_core as core
from build_readiness_report import build


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.task = {'item_id': 'excluded_fixture', 'prompt': 'Return x unchanged.',
                     'development_cases': [{'case_id': 'd0', 'args': [1], 'expected': 1},
                                           {'case_id': 'd1', 'args': [2], 'expected': 2}]}

    def test_counterexample_is_first_failure_not_cherry_picked(self):
        observed = [{'case_id': 'd0', 'status': 'returned', 'value': 8},
                    {'case_id': 'd1', 'status': 'returned', 'value': 9}]
        self.assertEqual(core.first_failure(self.task, observed)['case_id'], 'd0')
        observed[1]['status'] = 'timeout'
        self.assertIsNone(core.first_failure(self.task, observed))

    def test_blind_retry_is_fresh_and_uses_independent_baseline_seed(self):
        baseline = core.request(self.task, 'baseline')
        blind = core.request(self.task, 'blind_retry')
        self.assertEqual(baseline['messages'], blind['messages'])
        self.assertNotEqual(baseline['seed'], blind['seed'])

    def test_wrong_only_cannot_see_witness_values_or_heldout(self):
        witness = {'case_id': 'd0', 'input': [1], 'actual': 8, 'expected': 1}
        wrong = core.request(self.task, 'wrong_only', 'old code', witness)
        concrete = core.request(self.task, 'counterexample', 'old code', witness)
        self.assertNotIn('Counterexample', wrong['messages'][-1]['content'])
        self.assertIn('Counterexample', concrete['messages'][-1]['content'])
        self.assertEqual(wrong['seed'], concrete['seed'])
        self.assertEqual(wrong['seed'], core.request(self.task, 'blind_retry')['seed'])

    def test_arm_order_balances_positions(self):
        for position in range(3):
            self.assertEqual({core.arm_order(i)[position] for i in range(3)}, set(core.ARMS))

    def test_incomplete_execution_lock_refused(self):
        with self.assertRaises(ValueError): core.validate_execution_lock({})
        self.assertFalse(build()['inference_ready'])

    def test_recovery_is_reference_free(self):
        self.assertEqual(core.recovered_code('```python\ndef f(): return 1\n```'), 'def f(): return 1')


if __name__ == '__main__':
    unittest.main()
