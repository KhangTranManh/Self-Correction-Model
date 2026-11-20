import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import gate_gemma_feedback_repair as gate


def evaluation(values):
    return {'status': 'tested', 'case_count': len(values), 'cases_executed': len(values),
            'pass_count': sum(values), 'rows': [
                {'case_id': str(i), 'observation': {'status': 'completed', 'test_count': 1,
                    'match_count': int(passed), 'all_correct': passed}} for i, passed in enumerate(values)]}


class RepairGateTests(unittest.TestCase):
    def test_equal_total_does_not_hide_lost_pass(self):
        result = gate.decide(evaluation([True, False]), evaluation([False, True]), True)
        self.assertEqual(result['decision'], 'keep_previous')
        self.assertEqual(result['lost_case_ids'], ['0'])

    def test_partial_improvement_is_not_accepted(self):
        result = gate.decide(evaluation([False, False]), evaluation([True, False]), True)
        self.assertEqual(result['reason'], 'development_suite_not_all_passed')

    def test_complete_improvement_selected_for_review_only(self):
        result = gate.decide(evaluation([True, False]), evaluation([True, True]), True)
        self.assertEqual(result['decision'], 'select_repair_for_further_review')

    def test_changed_case_identity_rejected(self):
        after = evaluation([True, True])
        after['rows'][1]['case_id'] = 'different'
        with self.assertRaisesRegex(ValueError, 'identities changed'):
            gate.decide(evaluation([True, False]), after, True)

    def test_inconsistent_pass_count_rejected(self):
        before = evaluation([True, False])
        before['pass_count'] = 2
        with self.assertRaisesRegex(ValueError, 'count mismatch'):
            gate.decide(before, evaluation([True, True]), True)

    def test_live_historical_repairs(self):
        path = Path(__file__).resolve().parents[1] / 'results/gemma_test_feedback_v1/evaluation_v1.json'
        report = gate.build(path)
        decisions = {r['position']: r for r in report['rows']}
        self.assertEqual(decisions[42]['reason'], 'regression_on_previous_passes')
        self.assertEqual(decisions[51]['reason'], 'development_suite_not_all_passed')
        self.assertEqual(decisions[56]['decision'], 'select_repair_for_further_review')
        self.assertFalse(report['correction_admitted'])
        source = gate.checked(path, 'evaluation_sha256')
        for row in source['rows']:
            expected = gate.decide(row['before_dev'], row['after_dev'], row['repair_requested'])
            changed = copy.deepcopy(row)
            changed['after_sealed'] = {'arbitrary': 'must not affect policy'}
            self.assertEqual(expected, gate.decide(changed['before_dev'], changed['after_dev'], changed['repair_requested']))


if __name__ == '__main__':
    unittest.main()
