"""Exercise Git checkout conversion, including immutable cross-phase evidence."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class CheckoutLFTests(unittest.TestCase):
    def test_autocrlf_checkout_preserves_locked_blobs_and_shell_lf(self):
        def git(*args, cwd=ROOT):
            return subprocess.check_output(["git", *args], cwd=cwd, stderr=subprocess.PIPE)

        with tempfile.TemporaryDirectory() as temporary:
            checkout = Path(temporary) / "checkout"
            git("clone", "--shared", "--no-checkout", str(ROOT), str(checkout))
            git("config", "core.autocrlf", "true", cwd=checkout)
            git("checkout", "--detach", "HEAD", cwd=checkout)
            self.assertEqual(git("config", "--get", "core.autocrlf", cwd=checkout).strip(), b"true")
            paths = git("ls-files", "phase16", "phase17", "phase1/data/problems/code.jsonl").decode().splitlines()
            self.assertTrue(paths)
            for path in paths:
                with self.subTest(path=path):
                    self.assertEqual((checkout / path).read_bytes(), git("show", "HEAD:" + path))
            shells = git("ls-files", "*.sh").decode().splitlines()
            self.assertTrue(shells)
            for path in shells:
                with self.subTest(shell=path):
                    self.assertNotIn(b"\r\n", (checkout / path).read_bytes())
