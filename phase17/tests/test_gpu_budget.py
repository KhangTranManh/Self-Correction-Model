"""CPU process-restart, replacement-observation and concurrent budget regressions."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
import gpu_budget
from test_gpu_bootstrap import Process, Pipe
import gpu_runtime
import gpu_bootstrap

LOCK = {k: str(i)*64 for i,k in enumerate(gpu_budget.FIELDS, 1)}


class BudgetTests(unittest.TestCase):
    def test_unbound_and_corrupt_storage_refuse_dispatch(self):
        identity = {'model_id':'fixture'}
        rt = gpu_runtime.Runtime(Process(), Pipe(), identity, gpu_bootstrap.deployment())
        payload = dict(model='fixture', messages=[], seed=1, **gpu_runtime.DECODE)
        with patch.object(gpu_runtime.os,'killpg',create=True), patch.object(rt.pipe,'send_bytes') as send:
            with self.assertRaisesRegex(ValueError,'locked cohort budget required'):
                rt.generate(payload,expected_identity=identity,timeout_seconds=1,max_response_bytes=10)
            send.assert_not_called()
        with tempfile.TemporaryDirectory() as d, patch.object(gpu_budget,'ROOT',Path(d)):
            budget = gpu_budget.Budget(LOCK)
            budget.path.write_bytes(b'corrupt')
            import sqlite3
            with self.assertRaises(sqlite3.DatabaseError): budget.reserve()

    def test_restart_new_directory_replacement_observation(self):
        code = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import gpu_budget, gpu_runtime, gpu_bootstrap
sys.path.insert(0, sys.argv[2])
from test_gpu_bootstrap import Process, Pipe
import json
root = Path(sys.argv[3]); gpu_budget.ROOT = root
run = root / sys.argv[4]; run.mkdir()
lock = json.loads(sys.argv[5])
identity = {'model_id':'fixture', 'serving_identity_sha256':sys.argv[4]}
rt = gpu_runtime.Runtime(Process(), Pipe(), identity, gpu_bootstrap.deployment())
rt.bind_budget(lock)
for _ in range(60):
    rt.generate(dict(model='fixture',messages=[],seed=1,**gpu_runtime.DECODE), expected_identity=identity,timeout_seconds=1,max_response_bytes=10)
# Abrupt termination after committed dispatches, without runtime cleanup.
import os
os._exit(0)
"""
        with tempfile.TemporaryDirectory() as d:
            for run in ('first-run', 'replacement-new-run'):
                subprocess.run([sys.executable,'-B','-c',code,str(SCRIPTS),str(Path(__file__).parent),d,run,json.dumps(LOCK)],check=True)
            with patch.object(gpu_budget,'ROOT',Path(d)):
                with self.assertRaisesRegex(ValueError,'budget exhausted'): gpu_budget.Budget(LOCK).reserve()

    def test_concurrent_reservations_and_crash_before_send(self):
        with tempfile.TemporaryDirectory() as d, patch.object(gpu_budget,'ROOT',Path(d)):
            budget = gpu_budget.Budget(LOCK)
            def reserve(_):
                try: budget.reserve(); return 1
                except ValueError: return 0
            with ThreadPoolExecutor(max_workers=8) as pool:
                self.assertEqual(sum(pool.map(reserve,range(130))),120)
        with tempfile.TemporaryDirectory() as d, patch.object(gpu_budget,'ROOT',Path(d)), patch.object(gpu_runtime.os,'killpg',create=True):
            identity={'model_id':'fixture'}
            rt=gpu_runtime.Runtime(Process(),Pipe(),identity,gpu_bootstrap.deployment())
            rt.bind_budget(LOCK)
            with patch.object(rt.pipe,'send_bytes',side_effect=OSError('crash')):
                with self.assertRaises(OSError):
                    rt.generate(dict(model='fixture',messages=[],seed=1,**gpu_runtime.DECODE),expected_identity=identity,timeout_seconds=1,max_response_bytes=10)
            budget=gpu_budget.Budget(LOCK)
            for _ in range(119): budget.reserve()
            with self.assertRaises(ValueError): budget.reserve()


if __name__ == '__main__': unittest.main()
