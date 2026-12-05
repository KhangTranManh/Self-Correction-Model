import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'phase18/scripts'))
from pilot_progress import summarize


class CompletedPilotTests(unittest.TestCase):
    def test_full_frozen_cohort_and_paired_outcomes(self):
        result = summarize(ROOT / 'outputs/phase18/pilot100_v1')
        totals = result['totals']
        self.assertEqual(totals['completed_pairs'], 100)
        self.assertEqual(totals['A_all_pass_tasks'], 100)
        self.assertEqual(totals['B_all_pass_tasks'], 100)
        self.assertEqual(totals['B_pass_cases'], 1225)
        self.assertEqual(totals['changed_B_pass'], 372)
        self.assertEqual(totals['preserved_B_pass'], 853)
        self.assertEqual(totals['lost_preserved_previous_passes'], 0)
        self.assertEqual(totals['changed_A_against_B_pass'], 0)
        self.assertEqual(len(result['assessment_file_sha256']), 20)
        self.assertEqual({k: v['completed_pairs'] for k, v in result['families'].items()},
                         dict.fromkeys(('lookup', 'ordering', 'parser', 'fee'), 25))


if __name__ == '__main__':
    unittest.main()
