import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('p18_pilot100', ROOT / 'phase18/scripts/prepare_pilot100.py')
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


class Pilot100Tests(unittest.TestCase):
    def test_counts_unique_contracts_and_verified_cases(self):
        data = pilot.dataset()
        self.assertEqual(len(data['tasks']), 100)
        self.assertEqual(data['families'], dict.fromkeys(pilot.FAMILIES, 25))
        self.assertEqual(len({t['task_id'] for t in data['tasks']}), 100)
        self.assertEqual(len({t['contract_A'] for t in data['tasks']}), 100)
        for task in data['tasks']:
            self.assertEqual({c['group'] for c in task['cases']}, {'changed', 'preserved'})
            for case in task['cases']:
                self.assertEqual(case['A'], pilot.reference(task, case['args'][0], 'A'))
                self.assertEqual(case['B'], pilot.reference(task, case['args'][0], 'B'))

    def test_stage_A_does_not_reveal_B_or_cases(self):
        tasks = pilot.dataset()['tasks'][:10]
        text = pilot.stage_spec(tasks, 'A', 0)
        for task in tasks:
            self.assertIn(task['contract_A'], text)
            self.assertNotIn(task['contract_B_delta'], text)
        self.assertNotIn('"expected"', text)

    def test_required_changes_discriminated(self):
        for family in pilot.FAMILIES:
            task = pilot.instance(0, family)
            self.assertTrue(any(c['A'] != c['B'] for c in task['cases']))
            self.assertTrue(any(c['A'] == c['B'] for c in task['cases']))


if __name__ == '__main__':
    unittest.main()
