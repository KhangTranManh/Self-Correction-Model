import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from summarize_tp2_pilot import pair_counts


def result(cases, expected, correct):
    return {'case_count': len(cases), 'pass_count': sum(correct),
        'cases': [{'case_id': c['case_id'], 'passed': passed,
                   'actual': {'status': 'returned', 'value': {'value': c[expected] if passed else 'wrong',
                                                            'input_unchanged': True}}}
                  for c, passed in zip(cases, correct)]}


class TP2SummaryTests(unittest.TestCase):
    def setUp(self):
        self.task = {'cases': [{'case_id': 'changed', 'group': 'changed', 'A': 1, 'B': 2},
                               {'case_id': 'preserved', 'group': 'preserved', 'A': 3, 'B': 3}]}

    def test_A_correct_eligibility_not_inflated_by_baseline_errors(self):
        row = {'A': result(self.task['cases'], 'A', [False, True]),
               'B': result(self.task['cases'], 'B', [True, True])}
        counts = pair_counts(self.task, row)
        self.assertEqual(counts['B_all_pass_tasks'], 1)
        self.assertEqual(counts['A_correct_eligible_tasks'], 0)
        self.assertEqual(counts['A_correct_then_B_all_pass_tasks'], 0)

    def test_preservation_loss_counts_missing_execution_as_not_retained(self):
        row = {'A': result(self.task['cases'], 'A', [True, True]),
               'B': {'case_count': 2, 'pass_count': 0, 'cases': []}}
        counts = pair_counts(self.task, row)
        self.assertEqual(counts['previous_preserved_passes_not_retained'], 1)
        self.assertEqual(counts['preserved_unexecuted_B_cases'], 1)


if __name__ == '__main__':
    unittest.main()
