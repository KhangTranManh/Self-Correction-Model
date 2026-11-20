import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_gemma_discovery_pilot as pilot


class DiscoveryPilotTests(unittest.TestCase):
    def test_five_unique_tasks_and_reference_agreement(self):
        manifest = pilot.manifest()
        tasks = manifest['tasks']
        self.assertEqual([t['position'] for t in tasks], [6, 12, 21, 22, 23])
        self.assertEqual(len({t['item_id'] for t in tasks}), 5)
        self.assertEqual(len({t['family_id'] for t in tasks}), 5)
        self.assertEqual(sum(len(t['tests']) for t in tasks), 46)

    def test_requests_do_not_receive_verifier_answers(self):
        for task in pilot.manifest()['tasks']:
            request = task['request']
            self.assertEqual(set(request), {'_expected_model', 'messages', 'temperature',
                                           'max_tokens', 'stream', 'chat_template_kwargs'})
            self.assertEqual(request['messages'][0]['content'], 'Return only Python solution code.\n\n')
            self.assertEqual(len(request['messages']), 2)
            self.assertNotIn('prompt_patch', request)

    def test_tuple_result_normalized_before_json_comparison(self):
        pair_task = next(t for t in pilot.manifest()['tasks'] if t['position'] == 12)
        self.assertEqual(pair_task['tests'][0]['expected'], [5, 4])

    def test_oracle_disagreement_stops_before_inference(self):
        cases, oracle, reference, multiple = pilot.SPECS[22]
        changed = dict(pilot.SPECS)
        changed[22] = (cases, oracle, lambda value: 'wrong', multiple)
        with patch.object(pilot, 'SPECS', changed):
            with self.assertRaisesRegex(ValueError, 'oracle disagreement'):
                pilot.manifest()


if __name__ == '__main__':
    unittest.main()
