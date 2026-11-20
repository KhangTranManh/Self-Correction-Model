import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import compare_a0_vps_arms as comparison


class ArmComparisonTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1] / 'results/a0_correction_technical_v1'
        self.paths = [root / name for name in (
            'position_010_vps_one_turn_v1.json', 'position_010_vps_with_rule_evaluation_v2.json',
            'position_010_vps_without_rule_v1.json', 'position_010_vps_without_rule_evaluation_v1.json')]

    def test_live_comparison(self):
        result = comparison.compare(*self.paths)
        self.assertEqual(result['primary_pass_delta_with_minus_without'], 0)
        self.assertEqual(result['with_rule']['primary_pass_count'], 3130)
        self.assertEqual(result['without_rule']['primary_pass_count'], 3130)

    def mutated(self, change):
        arms = [comparison.load_arm(*self.paths[:2]), comparison.load_arm(*self.paths[2:])]
        arms = copy.deepcopy(arms)
        change(arms)
        return patch.object(comparison, 'load_arm', side_effect=arms)

    def test_decoding_drift_rejected(self):
        with self.mutated(lambda a: a[1][1]['request'].update(temperature=1)):
            with self.assertRaisesRegex(ValueError, 'more than rule patch'):
                comparison.compare(*self.paths)

    def test_model_drift_rejected(self):
        with self.mutated(lambda a: a[1][0]['result']['response'].update(model='other')):
            with self.assertRaisesRegex(ValueError, 'models differ'):
                comparison.compare(*self.paths)

    def test_evaluator_drift_rejected(self):
        with self.mutated(lambda a: a[1][2].update(evaluator_sha256='other')):
            with self.assertRaisesRegex(ValueError, 'implementation differs'):
                comparison.compare(*self.paths)


if __name__ == '__main__':
    unittest.main()
