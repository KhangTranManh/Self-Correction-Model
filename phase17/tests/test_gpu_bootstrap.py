"""CPU-only negative fixtures, never model/GPU imports."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import gpu_bootstrap as b
import gpu_runtime as r


class Process:
    pid = 99999999
    def __init__(self): self.alive = True
    def is_alive(self): return self.alive
    def kill(self): self.alive = False
    def join(self, timeout=None): pass


class Pipe:
    ready = True
    response = b'{}'
    def send_bytes(self, raw): pass
    def poll(self, timeout): return self.ready
    def recv_bytes(self, cap):
        if len(self.response) > cap: raise OSError('bad message length')
        return self.response
    def close(self): pass


class BootstrapTests(unittest.TestCase):
    def test_pins(self):
        pin = json.loads((b.BOOT / 'model-artifacts.json').read_text())
        self.assertEqual(pin['revision'], 'a09a35458c702b33eeacc393d103063234e8bc28')
        import inference_driver as driver
        self.assertEqual(pin['model_id'], driver.APPROVED_MODEL_ID)
        self.assertEqual(pin['revision'], driver.APPROVED_MODEL_REVISION)
        self.assertEqual(len(pin['files']), 11)
        self.assertTrue(all(len(v) == 64 for v in pin['files'].values()))
        self.assertEqual(b.digest(b.deployment()), b.digest(b.deployment()))

    def test_model_absent(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError): b.verify_model(d)

    def test_runtime_bounds(self):
        ident = {'model_id': 'fixture', 'decoding': r.DECODE, 'transport_scope': 'same_host'}
        payload = dict(model='fixture', messages=[], seed=1, **r.DECODE)
        def runtime():
            rt = r.Runtime(Process(), Pipe(), ident, b.deployment())
            rt.excluded_smoke = True
            return rt
        with patch.object(r.os, 'killpg', create=True):
            rt = runtime()
            self.assertEqual(rt.generate(payload, expected_identity=ident, timeout_seconds=1, max_response_bytes=10), b'{}')
            for key, value in [('model', 'other'), ('stream', 0), ('max_tokens', 2048.0), ('seed', True)]:
                bad = dict(payload); bad[key] = value
                with self.assertRaises(ValueError): runtime().generate(bad, expected_identity=ident, timeout_seconds=1, max_response_bytes=10)
            with self.assertRaises(ValueError): runtime().generate(payload, expected_identity={}, timeout_seconds=1, max_response_bytes=10)
            rt = runtime(); rt.pipe.ready = False
            with self.assertRaises(TimeoutError): rt.generate(payload, expected_identity=ident, timeout_seconds=0.001, max_response_bytes=10)
            self.assertFalse(rt.process.alive)
            rt = runtime(); rt.pipe.response = b'12345678901'
            with self.assertRaises(OSError): rt.generate(payload, expected_identity=ident, timeout_seconds=1, max_response_bytes=10)
            rt = runtime(); rt.calls = 120
            with self.assertRaises(ValueError): rt.generate(payload, expected_identity=ident, timeout_seconds=1, max_response_bytes=10)


if __name__ == '__main__': unittest.main()
