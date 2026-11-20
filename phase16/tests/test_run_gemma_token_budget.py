import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_gemma_token_budget as budget


class TokenBudgetTests(unittest.TestCase):
    def test_only_budget_changed(self):
        manifest = budget.manifest()
        self.assertEqual([t['position'] for t in manifest['tasks']], [6, 42])
        for task, (position, directory) in zip(manifest['tasks'], budget.SOURCES):
            prior = next(t for t in budget.read(directory / 'manifest.json')['tasks'] if t['position'] == position)
            request = dict(task['request'])
            self.assertEqual(request['max_tokens'], 2048)
            self.assertEqual(request['temperature'], 0)
            request['max_tokens'] = 768
            self.assertEqual(request, prior['request'])
            self.assertEqual(task['tests'], prior['tests'])
            self.assertEqual(budget.canonical_sha256(request), task['prior_request_sha256'])


if __name__ == '__main__':
    unittest.main()
