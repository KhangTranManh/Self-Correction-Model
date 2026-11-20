import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_gemma_test_feedback as trial


class TestFeedbackTests(unittest.TestCase):
    def test_development_and_sealed_inputs_disjoint(self):
        plan = trial.make_plan()
        self.assertEqual(len(plan['tasks']), 4)
        for task in plan['tasks']:
            dev = {trial.canonical_sha256(t['args']) for t in task['dev']}
            sealed = {trial.canonical_sha256(t['args']) for t in task['heldout']}
            self.assertTrue(dev)
            self.assertTrue(sealed)
            self.assertFalse(dev & sealed)

    def test_repair_request_cannot_serialize_sealed_tests(self):
        task = trial.make_plan()['tasks'][0]
        request = trial.repair_request(task, [{'error': 'synthetic public failure'}])
        changed = copy.deepcopy(task)
        changed['heldout'] = [{'secret': 'must not appear in request'}]
        self.assertEqual(request, trial.repair_request(changed, [{'error': 'synthetic public failure'}]))
        self.assertEqual(request['temperature'], task['request']['temperature'])
        self.assertEqual(request['max_tokens'], task['request']['max_tokens'])
        self.assertEqual(len(request['messages']), 4)


if __name__ == '__main__':
    unittest.main()
