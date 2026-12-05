import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from export_axes import counts


class AxesExportTests(unittest.TestCase):
    def test_bad_A_fixed_by_B_is_not_counted_as_A_correct_adaptation(self):
        base = {'case_id': 'x', 'expected': 1, 'group': 'changed', 'rule_witnesses': {}}
        a = {'pass_count': 0, 'case_count': 1, 'cases': [dict(base, passed=False)]}
        b = {'pass_count': 1, 'case_count': 1, 'cases': [dict(base, passed=True)]}
        result = counts({'A': a, 'B': b})
        self.assertEqual(result['B_all_pass_branches'], 1)
        self.assertEqual(result['A_correct_then_B_correct'], 0)

    def test_unexecuted_B_still_loses_a_previously_correct_preservation_case(self):
        base = {'case_id': 'x', 'expected': None, 'group': 'preserved', 'rule_witnesses': {}}
        a = {'pass_count': 1, 'case_count': 1, 'cases': [dict(base, passed=True)]}
        b = {'pass_count': 0, 'case_count': 1, 'cases': [dict(base, passed=False)]}
        result = counts({'A': a, 'B': b})
        self.assertEqual(result['previous_preserved_passes_lost'], 1)
        self.assertEqual(result['invalid_B_cases'], 1)

    def test_output_format_change_keeps_fee_semantics_separate(self):
        base = {'case_id': 'empty', 'group': 'changed', 'fee_component_group': 'preserved', 'rule_witnesses': {}}
        a = {'pass_count': 1, 'case_count': 1, 'cases': [dict(base, passed=True, expected=0)]}
        b = {'pass_count': 1, 'case_count': 1, 'cases': [dict(base, passed=True, expected={'fee_cents': 0},
            actual={'status': 'returned', 'input_unchanged': True, 'value': {'fee_cents': 0}})]}
        result = counts({'A': a, 'B': b})
        self.assertEqual(result['changed_cases'], 1)
        self.assertEqual(result['fee_component_preserved_B_pass'], 1)
        self.assertEqual(result['previous_fee_component_passes_lost'], 0)


if __name__ == '__main__':
    unittest.main()
