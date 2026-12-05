import importlib.util
from pathlib import Path
import unittest

SOURCE = Path(__file__).resolve().parents[1] / 'scripts/prepare_difficulty_axes.py'
spec = importlib.util.spec_from_file_location('difficulty_axes', SOURCE)
axes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(axes)


class DifficultyAxesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = axes.dataset()

    def test_cohort_and_no_execution(self):
        self.assertEqual(len(self.data['tasks']), 60)
        self.assertEqual(self.data['budget_if_run_once']['unique_A_generations'], 40)
        self.assertEqual(self.data['budget_if_run_once']['total_model_calls'], 100)
        self.assertEqual(self.data['status'], 'prepared_not_run')

    def test_axis_isolation(self):
        for task in self.data['tasks']:
            if task['axis'] != 'distance':
                self.assertEqual(task['changed_rules'], ['rounding_placement'])
            if task['axis'] != 'scope':
                self.assertEqual(task['required_files'], {'solution.py': ['solve']})
            if task['axis'] != 'baseline_complexity':
                self.assertEqual(task['complexity'], 0)

    def test_every_change_has_an_ablation_witness(self):
        for task in self.data['tasks']:
            for rule in task['changed_rules']:
                self.assertTrue(any(c['B_rule_ablations'][rule]['distinguishes_rule'] for c in task['cases']))
            self.assertTrue(any(c['group'] == 'changed' for c in task['cases']))
            self.assertTrue(any(c['group'] == 'preserved' for c in task['cases']))

    def test_domain_edges_and_exact_large_arithmetic(self):
        task = axes.task_for('distance', 0, 0)
        for value in (None, True, {}, [True], [1.0], ['1'], [-1]):
            self.assertIsNone(axes.oracle(task, value, 'B'))
        self.assertEqual(axes.oracle(task, [], 'B'), 0)
        huge = [10**30 + 3, 17]
        self.assertEqual(axes.oracle(task, huge, 'B'), axes.reference(task, huge, 'B'))

    def test_format_and_cap_are_separate_from_invalid_behavior(self):
        task = axes.task_for('distance', 0, 2)
        self.assertEqual(axes.oracle(task, [10000], 'B'), {'fee_cents': 5})
        self.assertEqual(axes.oracle(task, [], 'B'), {'fee_cents': 0})
        self.assertIsNone(axes.oracle(task, None, 'B'))

    def test_nested_validation_includes_inactive_records(self):
        task = axes.task_for('baseline_complexity', 0, 2)
        invalid = [{'items': [{'amount': -1, 'quantity': 1, 'active': False}], 'discount': 0}]
        self.assertIsNone(axes.oracle(task, invalid, 'B'))
        self.assertIsNone(axes.reference(task, invalid, 'B'))

    def test_refund_and_multifile_entrypoints(self):
        task = axes.task_for('scope', 0, 2)
        self.assertEqual(task['entrypoints'], ['solution.solve', 'pricing.quote', 'refunds.refund'])
        self.assertEqual(axes.oracle(task, [1, 1], 'A', 'refunds.refund'), -2)
        self.assertEqual(axes.oracle(task, [1, 1], 'B', 'refunds.refund'), -1)

    def test_prompts_do_not_export_oracles_or_other_B_branches_into_A(self):
        documents = axes.worker_documents(self.data)
        self.assertEqual(len(documents), 100)
        for name, document in documents.items():
            self.assertNotIn('cases', document)
            self.assertNotIn('expected', document)
            if '/A/' in name:
                self.assertNotIn('contract_B_delta', document)


if __name__ == '__main__':
    unittest.main()
