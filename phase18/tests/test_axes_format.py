"""Synthetic axes v2 format fixtures. No Docker, generated code execution or model calls."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from axes_sandbox import extract, extract_json_files
import replay_axes_v2_format as replay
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
        files = {'solution.py': PYTHON, 'pricing.py': 'def quote(x):\n    return x',
                 'refunds.py': 'def refund(x):\n    return -x'}
        required = {**REQUIRED, 'pricing.py': ['quote'], 'refunds.py': ['refund']}
        for tag in ('JSON', ''):
            with self.subTest(tag=tag):
                fenced = f'```{tag}\r\n{json.dumps(files)}\r\n```'
                with self.assertRaises(ValueError):
                    extract_json_files(fenced, required)
                self.assertEqual(extract(fenced, required), (files, 'standalone_json_fence_removed'))
        self.assertEqual(extract(f'```json\n{json.dumps(files)}\n```', required), (files, 'single_json_fence_removed'))
        with self.assertRaises(ValueError):
            extract(f'```python\n{json.dumps(files)}\n```', required)
        self.assertEqual(extract(PYTHON_FENCE, REQUIRED), ({'solution.py': PYTHON}, 'single_python_fence_removed'))

    def test_one_file_can_supply_the_three_scope_l1_entrypoints(self):
        required = {'solution.py': ['solve', 'quote', 'refund']}
        source = PYTHON + '\n\ndef quote(x):\n    return x\n\ndef refund(x):\n    return -x'
        self.assertEqual(extract(f'```python\n{source}\n```', required),
                         ({'solution.py': source}, 'single_python_fence_removed'))
        with self.assertRaisesRegex(ValueError, 'lacks the required top-level functions'):
            extract(PYTHON_FENCE, required)

    def test_rejects_inner_fence_lines_outside_python_strings(self):
        literal = 'DOC = """\n```\n```python\n"""\n' + PYTHON
        self.assertEqual(extract(f'```python\n{literal}\n```', REQUIRED),
                         ({'solution.py': literal}, 'single_python_fence_removed'))
        for response in (PYTHON_FENCE + '\n' + PYTHON_FENCE, '```JSON\n```json\n' + FILE_MAP + '\n```\n```'):
            with self.subTest(response=response), self.assertRaisesRegex(ValueError, 'multiple completion fences'):
                extract(response, REQUIRED)

    def test_rejects_ambiguous_incomplete_and_unsafe_payloads(self):
        for response in (
            '````json\n' + FILE_MAP + '\n````',
            '```JSON\n```json\n' + FILE_MAP + '\n```\n```',
            'Answer:\n' + PYTHON_FENCE,
            PYTHON_FENCE + '\nExplanation follows.',
            '```javascript\n' + PYTHON + '\n```',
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
            self.assertEqual(result['recovery'], 'single_python_fence_removed')
            self.assertEqual({k: result[k] for k in scorer.SCORER_PROVENANCE}, scorer.SCORER_PROVENANCE)
            evaluate.assert_called_once_with({'solution.py': PYTHON}, [])
            evaluate.reset_mock()
            choice['finish_reason'] = 'length'
            result = scorer.score_item(item, {}, {}, None, {}, {'a': task})
            self.assertEqual(result['status'], 'generation_incomplete')
            self.assertIsNone(result['recovery'])
            evaluate.assert_not_called()


class FrozenReplayTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.raw, self.prepared, self.assessments = (self.root / name for name in ('raw', 'prepared', 'legacy'))
        responses = [
            ('stop', FILE_MAP, 'completed', {'solution.py': PYTHON}),
            ('stop', PYTHON_FENCE, 'output_format_error', {}),
            ('stop', 'private fixture marker', 'output_format_error', {}),
            ('stop', '{"solution.py":"# empty"}', 'invalid_result', {'solution.py': '# empty'}),
            ('stop', '{"solution.py":"def solve("}', 'timeout', {'solution.py': 'def solve('}),
            ('length', PYTHON_FENCE, 'generation_incomplete', {}),
            ('stop', FILE_MAP, 'completed', {'solution.py': PYTHON}),
        ]
        self.items = [{'key': f'a{i}', 'arm': 'self_A', 'stage': 'A', 'baseline_group_id': 'a',
                       'messages': [], 'sample': i, 'seed': i} for i in range(5)]
        self.items += [{'key': f'b{i}', 'arm': 'given_A', 'stage': 'B', 'task_id': 'b',
                        'messages': [], 'sample': i, 'seed': i + 5} for i in range(2)]
        self.plan = {'model': 'fixture', 'sampling': {}, 'items': self.items}
        plan_path = self.prepared / 'axes_plan_v2.json'
        scorer.write_new(plan_path, self.plan)
        task = {'task_id': 'b', 'baseline_group_id': 'a', 'axis': 'scope', 'level': 0, 'configuration': 0,
                'required_files': REQUIRED, 'cases': []}
        self.contracts = {'tasks': [task], 'plan_sha256': scorer.digest(self.plan)}
        self.contracts['manifest_sha256'] = scorer.digest(self.contracts)
        scorer.write_new(self.prepared / 'coordinator/contracts_v2.json', self.contracts)
        manifest = self.raw / 'run_manifest.json'
        scorer.write_new(manifest, {'schema_version': 'p18_axes_v2_run', 'plan_sha256': scorer.sha(plan_path)})
        for item, (finish, content, status, files) in zip(self.items, responses):
            key = item['key']
            attempt = self.raw / (key + '.attempt.json')
            request = {'model': 'fixture', 'seed': item['seed'], 'stream': False, 'n': 1, 'messages': []}
            scorer.write_new(attempt, {'request': request, 'run_manifest_sha256': scorer.sha(manifest),
                                       'maximum_dispatches': 1})
            response = {'model': 'fixture', 'choices': [{'finish_reason': finish, 'message': {'content': content}}]}
            scorer.write_new(self.raw / (key + '.json'), {'key': key, 'response': response,
                                                          'attempt_sha256': scorer.sha(attempt)})
            scorer.write_new(self.assessments / (key + '.json'), {
                'key': key, 'arm': item['arm'], 'stage': item['stage'], 'sample': item['sample'],
                'task_id': item.get('task_id'), 'baseline_group_id': 'a', 'axis': 'scope', 'level': 0,
                'configuration': 0, 'manifest_sha256': self.contracts['manifest_sha256'],
                'evaluator_sha256': replay.LEGACY_EVALUATOR_SHA256, 'usage': None, 'finish_reason': finish,
                'status': status, 'files': files,
                'format_error': 'Expecting value: line 1 column 1 (char 0)' if status == 'output_format_error' else None,
            })
        dataset = patch.object(scorer, 'dataset', return_value=(self.contracts, self.plan))
        dataset.start()
        self.addCleanup(dataset.stop)
        baseline = patch.object(replay, 'HISTORICAL_SELF_A_BASELINE', (5, 2))
        baseline.start()
        self.addCleanup(baseline.stop)

    def test_reproduces_saved_baseline_and_reports_source_hashes_without_raw(self):
        before = {path: path.read_bytes() for path in self.root.rglob('*.json')}
        report = replay.replay(self.prepared, self.raw, self.assessments)
        self.assertEqual({path: path.read_bytes() for path in self.root.rglob('*.json')}, before)
        self.assertNotIn('private fixture marker', json.dumps(report))
        self.assertNotIn(PYTHON, json.dumps(report))
        self.assertEqual(report['verified_legacy_self_A_A'], {'format_errors': 2, 'stopped_completions': 5})
        cohort = report['cohorts']['self_A_A']
        self.assertEqual(cohort['format_rate_denominator'], 5)
        self.assertEqual(cohort['old_format_errors'], 2)
        self.assertEqual(cohort['new_format_errors'], 1)
        self.assertEqual(cohort['format_error_delta_percentage_points'], -20)
        self.assertEqual(cohort['extraction_transitions']['output_format_error -> accepted'], 1)
        self.assertEqual(cohort['new_python'], {'ast_parseable': 2, 'empty_python_file': 1,
                         'invalid_python': 1, 'no_extracted_code': 1})
        self.assertEqual(cohort['valid_to_invalid'], 0)
        self.assertEqual(cohort['source_changes_when_both_accept'], 0)
        self.assertEqual(report['cohorts']['given_A_B']['completion_coverage'], {'stop': 1, 'completion_length': 1})
        rows = {item['key']: item for item in report['items']}
        self.assertEqual(rows['b0']['old']['status'], 'generation_incomplete')
        self.assertEqual(rows['b0']['new']['status'], 'generation_incomplete')
        self.assertEqual(rows['a4']['legacy_assessment_status'], 'timeout')
        self.assertEqual(rows['a4']['old']['status'], 'accepted')
        self.assertEqual(rows['a1']['old']['source_sha256'], {})
        self.assertEqual(rows['a1']['new']['source_sha256'], {'solution.py': hashlib.sha256(PYTHON.encode()).hexdigest()})
        self.assertEqual(rows['a1']['new']['recovery'], 'single_python_fence_removed')

    def test_historical_count_mismatch_precedes_all_new_extraction(self):
        with patch.object(replay, 'HISTORICAL_SELF_A_BASELINE', (5, 3)), patch.object(replay, 'extract') as new:
            with self.assertRaisesRegex(scorer.ArtifactError, 'legacy baseline is 2/5.*expected 3/5'):
                replay.replay(self.prepared, self.raw, self.assessments)
            new.assert_not_called()

    def test_cli_returns_nonzero_without_report_if_response_is_missing(self):
        (self.raw / 'a1.json').unlink()
        args = ['replay_axes_v2_format.py', '--prepared', str(self.prepared), '--raw', str(self.raw),
                '--assessments', str(self.assessments)]
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.object(sys, 'argv', args), redirect_stdout(stdout), redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as exit_status:
                replay.main()
        self.assertEqual(exit_status.exception.code, 1)
        self.assertEqual(stdout.getvalue(), '')
        self.assertEqual(stderr.getvalue(), 'replay_axes_v2_format.py: a1: missing raw response\n')

    def test_artifact_mismatches_precede_all_new_extraction(self):
        cases = [
            (self.raw / 'a1.json', None, 'a1: missing raw response'),
            (self.raw / 'a1.attempt.json', None, 'a1: missing raw attempt'),
            (self.raw / 'a1.attempt.json', {'maximum_dispatches': 2}, 'a1: attempt provenance'),
            (self.raw / 'a1.json', {'key': 'wrong'}, 'a1: raw response key'),
            (self.raw / 'a0.json', {'response': {'model': 'fixture', 'choices': [{'finish_reason': 'stop',
                'message': {'content': '{"solution.py":"private fixture marker"}'}}]}},
             'a0: saved legacy assessment files differs'),
            (self.assessments / 'a1.json', None, 'a1: missing saved legacy assessment'),
            (self.assessments / 'a1.json', {'status': 'completed'}, 'a1: saved legacy assessment status differs'),
            (self.assessments / 'a1.json', {'format_error': 'private fixture marker'},
             'a1: saved legacy assessment format_error differs'),
            (self.prepared / 'axes_plan_v2.json', {'model': 'modified'}, 'frozen v2 preparation differs'),
            (self.prepared / 'coordinator/contracts_v2.json', {'tasks': []}, 'frozen v2 preparation differs'),
            (self.raw / 'run_manifest.json', {'plan_sha256': 'invalid'}, 'raw run manifest does not bind'),
        ]
        for path, changes, diagnostic in cases:
            with self.subTest(diagnostic=diagnostic), patch.object(replay, 'extract') as new:
                original = path.read_bytes()
                try:
                    if changes is None:
                        path.unlink()
                    else:
                        path.write_text(json.dumps(scorer.read(path) | changes), encoding='utf-8')
                    with self.assertRaisesRegex(scorer.ArtifactError, diagnostic) as error:
                        replay.replay(self.prepared, self.raw, self.assessments)
                    self.assertNotIn('private fixture marker', str(error.exception))
                    new.assert_not_called()
                finally:
                    path.write_bytes(original)

    def test_normal_scorer_rejects_stale_cache_before_writing(self):
        cached = self.root / 'assessments' / 'a1.json'
        current = {**scorer.SCORER_PROVENANCE, 'recovery': 'none', 'key': 'a1', 'arm': 'self_A', 'stage': 'A',
                   'manifest_sha256': self.contracts['manifest_sha256']}
        for field in (*scorer.SCORER_PROVENANCE, 'recovery'):
            with self.subTest(field=field):
                wrong = current.copy()
                del wrong[field]
                cached.parent.mkdir(exist_ok=True)
                cached.write_text(json.dumps(wrong), encoding='utf-8')
                with patch.object(scorer, 'PREPARED', self.prepared), patch.object(scorer, 'RUN', self.root), \
                        patch.object(sys, 'argv', ['score_axes_v2.py']), patch('cpu_sandbox.preflight') as preflight:
                    with self.assertRaisesRegex(scorer.ArtifactError, 'a1: stale assessment'):
                        scorer.main()
                    preflight.assert_not_called()
                self.assertEqual(scorer.read(cached), wrong)
        cached.write_text(json.dumps(current), encoding='utf-8')
        self.assertEqual(scorer.read_cached_assessments(cached.parent, self.items, self.contracts['manifest_sha256']),
                         {'a1': current})


if __name__ == '__main__':
    unittest.main()
