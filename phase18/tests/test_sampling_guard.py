"""CPU-only fixtures for the Qwen sampling contract."""

import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'deployment'))
import sampling_guard as guard


FIXTURE = {'temperature': 0.7, 'top_p': 0.95, 'top_k': -1,
           'repetition_penalty': 1.0, 'max_tokens': 64, 'seed': 42}
ENDPOINT = 'http://model.invalid/v1/chat/completions'


class GuardTests(unittest.TestCase):
    def test_each_missing_field_blocks_http(self):
        for field in FIXTURE:
            with self.subTest(field=field), patch('urllib.request.urlopen') as http:
                payload = dict(FIXTURE)
                del payload[field]
                with self.assertRaisesRegex(ValueError, field):
                    request, _ = guard.completion_request(ENDPOINT, payload)
                    guard.read_completion(request, 1)
                http.assert_not_called()

    def test_each_invalid_field_blocks_http(self):
        invalid = {
            'temperature': (-0.1, float('inf'), float('nan')),
            'top_p': (0, 1.1),
            'top_k': (-2, 0, 1.5),
            'repetition_penalty': (0, -0.1),
            'max_tokens': (0, 1.5),
            'seed': (-1, 2**63, -(2**63) - 1, 1.5),
        }
        for field, values in invalid.items():
            for value in (*values, None, True, '1'):
                with self.subTest(field=field, value=value), patch('urllib.request.urlopen') as http:
                    with self.assertRaisesRegex(ValueError, field):
                        request, _ = guard.completion_request(ENDPOINT, dict(FIXTURE, **{field: value}))
                        guard.read_completion(request, 1)
                    http.assert_not_called()

    def test_wire_and_raw_provenance(self):
        expected = dict(FIXTURE, seed=73, min_p=0.0)
        reported = {'sampling_params': {'seed': None, 'top_k': 20}, 'sampling_parameters': {}}
        with patch('urllib.request.urlopen', return_value=io.BytesIO(json.dumps(reported).encode())) as http:
            request, sent = guard.completion_request(ENDPOINT, dict(expected, model='fixture'))
            response = guard.read_completion(request, 1, 4096)
        wire = json.loads(http.call_args.args[0].data)
        record = guard.sampling_record(sent, response)
        self.assertEqual({key: wire[key] for key in expected}, expected)
        self.assertEqual(record, {'sampling_params_sent': expected, 'sampling_params_reported': reported})
        self.assertEqual(guard.sampling_record(sent, {}), {'sampling_params_sent': expected})


if __name__ == '__main__':
    unittest.main()
