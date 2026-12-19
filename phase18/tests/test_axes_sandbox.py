"""Checks for the module-aware evaluator.

AxesSandboxTests needs Docker and the pinned CPU image (phase18/docs/SANDBOX.md). Without
Docker, or with no sandbox image at all, the three Docker tests are skipped with the reason;
set P18_REQUIRE_SANDBOX=1 to make that a failure (use it when collecting acceptance evidence).
A sandbox image whose ID differs from the pin is always a failure, never a skip.
"""
import subprocess
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from axes_sandbox import IMAGE, evaluate, extract, require_sandbox_for_tests, sandbox_status, typed_equal


class AxesSandboxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_sandbox_for_tests()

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


IMAGES_OUT = ('p16-a0-cpu-sandbox:local sha256:' + '4' * 64 + '\n'
              'mysql:8.4 sha256:' + 'a' * 64 + '\n')


class SandboxStatusTests(unittest.TestCase):
    def test_ready_when_inspect_returns_exactly_the_pin(self):
        run = fake_run(Completed(0, '27.5.1\n'), Completed(0, IMAGE + '\n'), Completed(0, ''))
        status = sandbox_status(run=run)
        self.assertEqual((status['state'], status['ready']), ('ready', True))
        self.assertEqual(run.calls[1][-1], IMAGE)

    def test_inspect_resolving_to_another_id_is_wrong_image(self):
        other = 'sha256:' + 'b' * 64
        status = sandbox_status(run=fake_run(Completed(0, '27.5.1'), Completed(0, other), Completed(0, '')))
        self.assertEqual((status['state'], status['ready']), ('wrong_image', False))
        self.assertIn(other, status['reason'])

    def test_sandbox_tag_with_other_digest_is_wrong_image_not_skip(self):
        status = sandbox_status(run=fake_run(Completed(0, '27.5.1'), Completed(1, ''), Completed(0, IMAGES_OUT)))
        self.assertEqual(status['state'], 'wrong_image')
        self.assertIn('p16-a0-cpu-sandbox:local sha256:' + '4' * 64, status['reason'])
        self.assertNotIn('mysql', status['reason'])

    def test_canonical_and_registry_prefixed_names_are_candidates(self):
        out = 'docker.io/library/phase16-a0-cpu-sandbox:local sha256:' + 'c' * 64
        status = sandbox_status(run=fake_run(Completed(0, '27.5.1'), Completed(1, ''), Completed(0, out)))
        self.assertEqual(status['state'], 'wrong_image')

    def test_missing_cli(self):
        status = sandbox_status(run=fake_run(FileNotFoundError()))
        self.assertEqual((status['state'], status['ready']), ('unavailable', False))
        self.assertIn('not found', status['reason'])

    def test_daemon_down(self):
        status = sandbox_status(run=fake_run(Completed(1, '')))
        self.assertEqual(status['state'], 'unavailable')
        self.assertIn('daemon not reachable', status['reason'])

    def test_daemon_hang(self):
        status = sandbox_status(run=fake_run(subprocess.TimeoutExpired('docker', 30)))
        self.assertEqual(status['state'], 'unavailable')
        self.assertIn('did not answer', status['reason'])

    def test_no_sandbox_image_at_all_is_unavailable_and_never_pulls_or_builds(self):
        run = fake_run(Completed(0, '27.5.1'), Completed(1, ''), Completed(0, 'mysql:8.4 sha256:' + 'a' * 64))
        status = sandbox_status(run=run)
        self.assertEqual(status['state'], 'unavailable')
        self.assertIn('not loaded', status['reason'])
        self.assertEqual([c[1] for c in run.calls], ['version', 'image', 'images'])


class SandboxGateTests(unittest.TestCase):
    def status(self, state):
        return {'state': state, 'ready': state == 'ready', 'reason': 'r-' + state}

    def test_ready_returns(self):
        self.assertEqual(require_sandbox_for_tests(self.status('ready'), {})['state'], 'ready')

    def test_unavailable_skips(self):
        with self.assertRaises(unittest.SkipTest):
            require_sandbox_for_tests(self.status('unavailable'), {})

    def test_unavailable_fails_when_required(self):
        with self.assertRaises(RuntimeError):
            require_sandbox_for_tests(self.status('unavailable'), {'P18_REQUIRE_SANDBOX': '1'})

    def test_wrong_image_fails_even_without_require(self):
        with self.assertRaisesRegex(RuntimeError, 'r-wrong_image'):
            require_sandbox_for_tests(self.status('wrong_image'), {})


if __name__ == '__main__':
    unittest.main()
