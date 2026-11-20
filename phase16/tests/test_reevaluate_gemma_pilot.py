import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from reevaluate_gemma_pilot import guard_infrastructure


class SandboxGuardTests(unittest.TestCase):
    def test_real_reproduced_fork_error_is_not_a_model_error(self):
        result = subprocess.CompletedProcess(['bwrap'], 1, '', "bwrap: Can't fork for pid 1: Resource temporarily unavailable\n")
        with self.assertRaisesRegex(RuntimeError, 'infrastructure failed'):
            guard_infrastructure(result)

    def test_candidate_exception_stays_an_observation(self):
        result = subprocess.CompletedProcess(['bwrap'], 1, '', 'Traceback (most recent call last):\nTypeError: unhashable type')
        self.assertIs(guard_infrastructure(result), result)

    def test_completed_sandbox_is_preserved(self):
        result = subprocess.CompletedProcess(['bwrap'], 0, '__P16_A0_RESULT__=[]', '')
        self.assertIs(guard_infrastructure(result), result)


if __name__ == '__main__':
    unittest.main()
