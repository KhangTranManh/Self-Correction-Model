"""Integration checks for the module-aware evaluator; Docker required."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from axes_sandbox import evaluate, extract, typed_equal


class AxesSandboxTests(unittest.TestCase):
    def test_cross_file_import_and_mutation_detection(self):
        files = {'solution.py': 'from pricing import quote\ndef solve(v):\n return quote(v)\n',
                 'pricing.py': 'def quote(v):\n v.append(1)\n return sum(v)\n'}
        result = evaluate(files, [{'case_id': 'mutates', 'entrypoint': 'solution.solve', 'args': [[2]]}])
        self.assertEqual(result['observations'], [{'case_id': 'mutates', 'status': 'returned',
                                                  'value': 3, 'input_unchanged': False}])

    def test_missing_function_is_candidate_failure(self):
        result = evaluate({'solution.py': 'x=1\n'}, [{'case_id': 'missing', 'entrypoint': 'solution.solve', 'args': [[]]}])
        self.assertEqual(result['observations'][0]['exception'], 'AttributeError')

    def test_module_isolation(self):
        code = ('def solve(v):\n import os, socket\n writable=False\n'
                ' try:\n  open("/work/escape", "w").close()\n  writable=True\n except OSError:\n  pass\n'
                ' s=socket.socket(); s.settimeout(0.2); connected=False\n'
                ' try:\n  s.connect(("1.1.1.1",443)); connected=True\n except OSError:\n  pass\n'
                ' return [os.getuid(),writable,connected]\n')
        result = evaluate({'solution.py': code}, [{'case_id': 'isolation', 'entrypoint': 'solution.solve', 'args': [[]]}])
        self.assertEqual(result['observations'][0]['value'], [65534, False, False])

    def test_exact_types_and_no_path_traversal(self):
        self.assertFalse(typed_equal(True, 1))
        self.assertFalse(typed_equal({'fee_cents': 1.0}, {'fee_cents': 1}))
        with self.assertRaises(ValueError):
            extract('{"../escape.py":"pass"}', {'solution.py': ['solve']})
        with self.assertRaises(ValueError):
            extract('{"solution.py":"pass","solution.py":"x=1"}', {'solution.py': ['solve']})


if __name__ == '__main__':
    unittest.main()
