"""Synthetic axes v2 format fixtures. No Docker, generated code execution or model calls."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from axes_sandbox import extract, extract_json_files
from replay_axes_v2_format import replay
import score_axes_v2 as scorer


REQUIRED = {'solution.py': ['solve']}
PYTHON = 'def solve(x):\n    return x'
FILE_MAP = json.dumps({'solution.py': PYTHON})
PYTHON_FENCE = '```python\n' + PYTHON + '\n```'


class AxesFormatTests(unittest.TestCase):
    def test_preserves_legacy_payload_and_recovery(self):
        for response in (FILE_MAP, '  \n' + FILE_MAP, '```json\n' + FILE_MAP + '\n```'):
            with self.subTest(response=response):
                self.assertEqual(extract(response, REQUIRED), extract_json_files(response, REQUIRED))
        syntax_error = '{"solution.py":"def solve("}'
        self.assertEqual(extract(syntax_error, REQUIRED), ({'solution.py': 'def solve('}, 'none'))

    def test_recovers_complete_fences_without_editing_source(self):
        files = {'solution.py': PYTHON, 'pricing.py': 'def price(x):\n    return x'}
        required = {**REQUIRED, 'pricing.py': ['price']}
        for tag in ('JSON', ''):
            with self.subTest(tag=tag):
                fenced = f'```{tag}\r\n{json.dumps(files)}\r\n```'
                with self.assertRaises(ValueError):
                    extract_json_files(fenced, required)
                self.assertEqual(extract(fenced, required), (files, 'single_json_fence_removed'))
        self.assertEqual(extract(PYTHON_FENCE, REQUIRED), ({'solution.py': PYTHON}, 'single_python_fence_removed'))

    def test_rejects_ambiguous_incomplete_and_unsafe_payloads(self):
        for response in (
            '````json\n' + FILE_MAP + '\n````',
            '```JSON\n```json\n' + FILE_MAP + '\n```\n```',
            'Answer:\n' + PYTHON_FENCE,
            PYTHON_FENCE + '\n' + PYTHON_FENCE,
            PYTHON_FENCE.removesuffix('```'),
            '```python\n# no code\n```',
            '```python\ndef solve(\n```',
            '```python\ndef different(x):\n    return x\n```',
            '```JSON\n{"solution.py":"pass","solution.py":"x=1"}\n```',
            '```JSON\n{"solution.py":"pass","extra.py":"pass"}\n```',
            '```JSON\n{"solution.py":null}\n```',
        ):
            with self.subTest(response=response), self.assertRaises(ValueError):
                extract(response, REQUIRED)
        for required in ({'../solution.py': ['solve']}, {'pricing.py': ['price'], **REQUIRED}):
            with self.subTest(required=required), self.assertRaises(ValueError):
                extract(PYTHON_FENCE, required)
        with self.assertRaises(TypeError):
            extract(None, REQUIRED)

    def test_normal_scorer_uses_recovery_only_for_stopped_completions(self):
        item = {'key': 'a', 'arm': 'self_A', 'stage': 'A', 'sample': 0, 'baseline_group_id': 'a'}
        task = {'required_files': REQUIRED, 'cases': [], 'baseline_group_id': 'a', 'axis': 'scope',
                'level': 0, 'configuration': 0}
        choice = {'finish_reason': 'stop', 'message': {'content': PYTHON_FENCE}}
        with patch.object(scorer, 'verify', return_value={'choices': [choice]}), patch.object(
                scorer, 'evaluate', return_value={'status': 'completed', 'observations': []}) as evaluate:
            result = scorer.score_item(item, {}, {}, None, {}, {'a': task})
            self.assertEqual(result['status'], 'completed')
            evaluate.assert_called_once_with({'solution.py': PYTHON}, [])
            evaluate.reset_mock()
            choice['finish_reason'] = 'length'
            result = scorer.score_item(item, {}, {}, None, {}, {'a': task})
            self.assertEqual(result['status'], 'generation_incomplete')
            evaluate.assert_not_called()

    def test_replay_uses_same_frozen_responses_and_separates_coverage(self):
        responses = [
            ('stop', FILE_MAP), ('stop', PYTHON_FENCE), ('stop', 'unstructured response'),
            ('stop', '{"solution.py":"# empty"}'), ('stop', '{"solution.py":"def solve("}'),
            ('stop', None), ('length', PYTHON_FENCE), ('other', PYTHON_FENCE),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw, prepared = root / 'raw', root / 'prepared'
            items = [{'key': f'a{i}', 'arm': 'self_A', 'stage': 'A', 'baseline_group_id': 'a',
                      'messages': [], 'seed': i} for i in range(len(responses) + 3)]
            plan = {'model': 'fixture', 'sampling': {}, 'items': items}
            plan_path = prepared / 'axes_plan_v2.json'
            scorer.write_new(plan_path, plan)
            task = {'task_id': 'b', 'baseline_group_id': 'a', 'required_files': REQUIRED, 'cases': []}
            contracts = {'tasks': [task], 'plan_sha256': scorer.digest(plan)}
            contracts['manifest_sha256'] = scorer.digest(contracts)
            scorer.write_new(prepared / 'coordinator/contracts_v2.json', contracts)
            manifest = raw / 'run_manifest.json'
            scorer.write_new(manifest, {'plan_sha256': scorer.sha(plan_path)})
            for item in items[:-1]:
                attempt = raw / (item['key'] + '.attempt.json')
                request = {'model': 'fixture', 'seed': item['seed'], 'stream': False, 'n': 1, 'messages': []}
                scorer.write_new(attempt, {'request': request, 'run_manifest_sha256': scorer.sha(manifest)})
            for item, (finish, content) in zip(items, responses):
                response = {'model': 'fixture', 'choices': [{'finish_reason': finish, 'message': {'content': content}}]}
                attempt_sha = scorer.sha(raw / (item['key'] + '.attempt.json'))
                scorer.write_new(raw / (item['key'] + '.json'), {'response': response, 'attempt_sha256': attempt_sha})
            scorer.write_new(raw / (items[-3]['key'] + '.json'), {'attempt_sha256': 'invalid'})
            before = {path: path.read_bytes() for path in root.rglob('*.json')}
            cohort = replay(prepared, raw)['cohorts']['self_A_A']
            self.assertEqual({path: path.read_bytes() for path in root.rglob('*.json')}, before)

        self.assertEqual(cohort['planned'], 11)
        self.assertEqual(cohort['format_rate_denominator'], 6)
        self.assertEqual(cohort['completion_coverage'], {'stop': 6, 'completion_length': 1,
                         'other_non_stop_completion': 1, 'attempt_without_response': 1,
                         'unverifiable_response': 1, 'missing_attempt_and_response': 1})
        self.assertEqual(cohort['old_format_errors'], 2)
        self.assertEqual(cohort['new_format_errors'], 2)
        self.assertEqual(cohort['extraction_transitions']['malformed_json -> accepted'], 1)
        self.assertEqual(cohort['extraction_transitions']['extractor_exception -> non_text_content'], 1)
        self.assertEqual(cohort['new_python'], {'ast_parseable': 2, 'empty_python_file': 1,
                         'invalid_python': 1, 'no_extracted_code': 2})
        self.assertEqual(cohort['valid_to_invalid'], 0)
        self.assertEqual(cohort['source_changes_when_both_accept'], 0)


if __name__ == '__main__':
    unittest.main()
