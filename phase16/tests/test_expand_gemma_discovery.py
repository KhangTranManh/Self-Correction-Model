import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import expand_gemma_discovery as expansion


class ExpansionTests(unittest.TestCase):
    def test_fifteen_new_tasks_not_prior_tasks(self):
        tasks = expansion.manifest()['tasks']
        self.assertEqual(len(tasks), 15)
        self.assertEqual(len({t['item_id'] for t in tasks}), 15)
        self.assertEqual(len({t['family_id'] for t in tasks}), 15)
        self.assertFalse({t['position'] for t in tasks} & {0, 6, 10, 12, 21, 22, 23, 392, 398})
        self.assertEqual(sum(len(t['tests']) for t in tasks), 98)

    def test_no_gold_or_rule_fields_in_inference_requests(self):
        for task in expansion.manifest()['tasks']:
            request = task['request']
            self.assertEqual(set(request), {'_expected_model', 'messages', 'temperature',
                                           'max_tokens', 'stream', 'chat_template_kwargs'})
            self.assertEqual(request['_expected_model'], expansion.pilot.MODEL)
            self.assertEqual(request['messages'][0]['content'], 'Return only Python solution code.\n\n')
            self.assertEqual(len(request['messages']), 2)
            self.assertEqual(request['max_tokens'], 768)

    def test_frozen_selection_order(self):
        with patch.object(expansion, 'POSITIONS', list(reversed(expansion.POSITIONS))):
            with self.assertRaisesRegex(ValueError, 'selection changed'):
                expansion.manifest()


if __name__ == '__main__':
    unittest.main()
