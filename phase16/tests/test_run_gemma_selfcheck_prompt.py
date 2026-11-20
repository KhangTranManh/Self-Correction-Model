import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_gemma_selfcheck_prompt as trial


class SelfcheckPromptTests(unittest.TestCase):
    def test_only_generic_selfcheck_added(self):
        value = trial.manifest()
        self.assertEqual([t['position'] for t in value['tasks']], [21, 51, 56, 42])
        for task, (position, directory, _) in zip(value['tasks'], trial.SOURCES):
            prior = next(t for t in trial.read(trial.ROOT / 'results' / directory / 'manifest.json')['tasks']
                         if t['position'] == position)
            request = copy.deepcopy(task['request'])
            self.assertEqual(request['temperature'], 0)
            self.assertTrue(request['messages'][0]['content'].endswith(trial.INSTRUCTION))
            request['messages'][0]['content'] = 'Return only Python solution code.\n\n'
            self.assertEqual(request, prior['request'])
            self.assertEqual(task['tests'], prior['tests'])
            self.assertEqual(trial.canonical_sha256(request), task['baseline_request_sha256'])


if __name__ == '__main__':
    unittest.main()
