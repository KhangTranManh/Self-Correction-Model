"""Checks for the module-aware evaluator.

AxesSandboxTests needs Docker and the pinned CPU image (phase18/docs/SANDBOX.md). Without
them the three Docker tests are skipped with the reason; set P18_REQUIRE_SANDBOX=1 to make
a missing sandbox a failure instead (use this when collecting acceptance evidence).
"""
import os
import subprocess
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from axes_sandbox import IMAGE, evaluate, extract, sandbox_status, typed_equal

REQUIRE = os.environ.get('P18_REQUIRE_SANDBOX') == '1'


class AxesSandboxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        status = sandbox_status()
        if not status['ready']:
            if REQUIRE:
                raise RuntimeError('P18_REQUIRE_SANDBOX=1 but sandbox not ready: ' + status['reason'])
            raise unittest.SkipTest(status['reason'])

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


class PureEvaluatorTests(unittest.TestCase):
    def test_exact_types_and_no_path_traversal(self):
        self.assertFalse(typed_equal(True, 1))
        self.assertFalse(typed_equal({'fee_cents': 1.0}, {'fee_cents': 1}))
        with self.assertRaises(ValueError):
            extract('{"../escape.py":"pass"}', {'solution.py': ['solve']})
        with self.assertRaises(ValueError):
            extract('{"solution.py":"pass","solution.py":"x=1"}', {'solution.py': ['solve']})



class Completed:
    def __init__(self, returncode, stdout=''):
        self.returncode, self.stdout = returncode, stdout


def fake_run(*results):
    calls = []

    def run(args, **_):
        calls.append(args)
        result = results[len(calls) - 1]
        if isinstance(result, BaseException):
            raise result
        return result
    run.calls = calls
    return run


class SandboxStatusTests(unittest.TestCase):
    def test_ready_when_daemon_and_pinned_image_present(self):
        run = fake_run(Completed(0, '27.5.1\n'), Completed(0, IMAGE + '\n'))
        self.assertEqual(sandbox_status(run=run), {'ready': True, 'reason': 'docker 27.5.1, image present'})
        self.assertEqual(run.calls[1][-1], IMAGE)

    def test_missing_cli(self):
        status = sandbox_status(run=fake_run(FileNotFoundError()))
        self.assertFalse(status['ready'])
        self.assertIn('not found', status['reason'])

    def test_daemon_down(self):
        status = sandbox_status(run=fake_run(Completed(1, '')))
        self.assertFalse(status['ready'])
        self.assertIn('daemon not reachable', status['reason'])

    def test_daemon_hang(self):
        status = sandbox_status(run=fake_run(subprocess.TimeoutExpired('docker', 30)))
        self.assertFalse(status['ready'])
        self.assertIn('did not answer', status['reason'])

    def test_pinned_image_missing_never_pulls_or_builds(self):
        run = fake_run(Completed(0, '27.5.1'), Completed(1, ''))
        status = sandbox_status(run=run)
        self.assertFalse(status['ready'])
        self.assertIn('not loaded', status['reason'])
        self.assertEqual([c[1] for c in run.calls], ['version', 'image'])


if __name__ == '__main__':
    unittest.main()
