"""Axes v2 preparation, runner and aggregation checks. No GPU or model calls.

The sandbox test needs the local pinned Docker CPU image; it is skipped when Docker is absent.
"""
import http.server
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / 'scripts'))
sys.path.insert(0, str(HERE / 'deployment'))
import prepare_axes_v2 as v2  # noqa: E402
import run_axes_v2  # noqa: E402
import score_axes_v2  # noqa: E402


def docker_ready():
    if not shutil.which('docker'):
        return False
    probe = subprocess.run(['docker', 'image', 'inspect', score_axes_v2.IMAGE], capture_output=True)
    return probe.returncode == 0


class PreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.plan = v2.dataset()

    def test_budget_and_arm_order(self):
        self.assertEqual(len(self.data['tasks']), 60)
        self.assertEqual(self.data['call_counts'], {'given_A_B': 300, 'self_A_A': 200, 'self_A_B': 300})
        self.assertEqual(self.data['total_model_calls'], 800)
        self.assertTrue(all(i['arm'] == 'given_A' for i in self.plan['items'][:300]))
        self.assertEqual(self.data['status'], 'prepared_not_run')

    def test_clarified_contract(self):
        for task in self.data['tasks']:
            self.assertNotIn('Input may be any JSON value.', task['contract_A'])
            self.assertIn('never a JSON string', task['contract_A'])
            self.assertIn('Include every import', task['contract_A'])

    def test_prompts_hide_cases_and_b_from_a(self):
        text = json.dumps(self.plan)
        self.assertNotIn('"cases"', text)
        self.assertNotIn('expected_without_rule', text)
        deltas = {t['contract_B_delta'] for t in self.data['tasks']}
        for item in self.plan['items']:
            if item['stage'] == 'A':
                self.assertFalse(any(d in item['messages'][1]['content'] for d in deltas))
            if item['arm'] == 'given_A':
                self.assertIn('RATE_BASIS_POINTS', item['messages'][1]['content'])

    def test_samples_have_distinct_seeds(self):
        seen = {}
        for item in self.plan['items']:
            prompt = item.get('task_id') or item.get('baseline_group_id')
            seen.setdefault((item['arm'], item['stage'], prompt), set()).add(item['seed'])
        self.assertTrue(all(len(s) == 5 for s in seen.values()))

    def test_scope_sites_are_independent(self):
        for task in self.data['tasks']:
            if task['axis'] == 'scope' and task['level'] == 2:
                for source in task['canonical_A'].values():
                    self.assertNotIn('import', source)
                    self.assertEqual(source.count('// DENOMINATOR'), 1)
            if task['axis'] == 'scope' and task['level'] == 1:
                self.assertEqual(task['canonical_A']['solution.py'].count('// DENOMINATOR'), 3)

    def test_gpu_config_matches_previous_verified_weights(self):
        config = json.loads(v2.GPU_CONFIG.read_text(encoding='utf-8'))
        previous = v2.ROOT / 'outputs/phase18/axes_run_v1/model_files.json'
        if previous.exists():
            files = json.loads(previous.read_text(encoding='utf-8'))
            self.assertEqual(files['files'], config['model']['expected_file_sha256'])
            self.assertEqual(files['revision'], config['model']['revision'])
        self.assertEqual(config['serving']['tensor_parallel_size'], config['hardware']['gpu_count'])
        self.assertEqual(config['budget']['repairs'], 0)
        self.assertEqual(config['budget']['automatic_retries'], 0)


@unittest.skipUnless(docker_ready(), 'pinned Docker CPU sandbox unavailable')
class CanonicalSandboxTests(unittest.TestCase):
    def test_canonical_A_in_isolated_sandbox(self):
        data, _ = v2.dataset()
        picks = ['distance_00_L2', 'scope_03_L1', 'scope_04_L2', 'baseline_complexity_02_L2']
        for task in [t for t in data['tasks'] if t['task_id'] in picks]:
            result = score_axes_v2.evaluate(task['canonical_A'], task['cases'])
            self.assertEqual(result['status'], 'completed')
            for case, row in zip(task['cases'], result['observations']):
                self.assertTrue(row['input_unchanged'], case['case_id'])
                self.assertTrue(score_axes_v2.typed_equal(row['value'], case['A']), case['case_id'])
                if case['group'] == 'changed':
                    self.assertFalse(score_axes_v2.typed_equal(row['value'], case['B']))


class FakeModel(http.server.BaseHTTPRequestHandler):
    requests = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        FakeModel.requests.append(body)
        reply = json.dumps({'id': 'x', 'model': 'm', 'choices': [{'finish_reason': 'stop',
                            'message': {'role': 'assistant', 'content': '{"solution.py":"x=%d"}' % body['seed']}}]})
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(reply.encode())

    def log_message(self, *args):
        pass


class RunnerTests(unittest.TestCase):
    def test_dispatch_once_dependency_and_abandoned_attempts(self):
        server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), FakeModel)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'A'}]
        plan = {'model': 'm', 'sampling': {'temperature': 0.7, 'top_p': 0.95, 'max_tokens': 64},
                'budget': {'max_model_calls': 10, 'max_wall_seconds': 600}, 'concurrency': 2,
                'request_timeout_seconds': 10, 'max_response_bytes': 4096,
                'endpoint': 'http://127.0.0.1:%d/v1/chat/completions' % server.server_port,
                'items': [{'key': 'a0', 'seed': 1, 'messages': base},
                          {'key': 'g0', 'seed': 2, 'messages': base},
                          {'key': 'lost', 'seed': 3, 'messages': base},
                          {'key': 'b0', 'seed': 4, 'depends_on': 'a0', 'b_user': 'B'}]}
        try:
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                (root / 'axes_plan_v2.json').write_text(json.dumps(plan))
                (root / 'deployment.json').write_text('{}')
                (root / 'raw').mkdir()
                (root / 'raw/lost.attempt.json').write_text('{}')  # dispatched earlier, result lost
                run_axes_v2.Runner(root).run()
                self.assertFalse((root / 'raw/completed.json').exists())
                self.assertFalse((root / 'raw/lost.json').exists())
                b = json.loads((root / 'raw/b0.attempt.json').read_text())['request']
                self.assertEqual(b['messages'][2], {'role': 'assistant', 'content': '{"solution.py":"x=1"}'})
                self.assertEqual(b['messages'][3], {'role': 'user', 'content': 'B'})
                self.assertEqual(len(FakeModel.requests), 3)
                session = json.loads(next((root / 'raw').glob('session_*.json')).read_text())
                self.assertEqual(session['outcomes'], {'done': 3, 'abandoned': 1})
                run_axes_v2.Runner(root).run()  # a rerun never re-sends anything
                self.assertEqual(len(FakeModel.requests), 3)
        finally:
            server.shutdown()


class AggregateTests(unittest.TestCase):
    def test_conditional_and_cluster_interval(self):
        def item(arm, stage, config, sample, ok, group='g'):
            return {'arm': arm, 'stage': stage, 'axis': 'distance', 'level': 0, 'configuration': config,
                    'baseline_group_id': group + str(config), 'sample': sample, 'status': 'completed',
                    'case_count': 1, 'pass_count': int(ok),
                    'cases': [{'group': 'changed', 'passed': ok, 'witness_rules': ['rounding_placement']}]}
        rows = [item('self_A', 'A', 0, 0, True), item('self_A', 'A', 0, 1, False),
                item('self_A', 'B', 0, 0, True), item('self_A', 'B', 0, 1, True),
                item('given_A', 'B', 0, 0, True), item('given_A', 'B', 1, 0, False)]
        summary = {(r['arm']): r for r in score_axes_v2.aggregate(rows)}
        self.assertEqual(summary['self_A']['A_all_pass'], 1)
        self.assertEqual(summary['self_A']['B_all_pass_given_A_correct'], {'passed': 1, 'total': 1})
        self.assertEqual(summary['given_A']['B_all_pass'], 1)
        low, high = summary['given_A']['B_all_pass_ci95']
        self.assertTrue(0 <= low <= 0.5 <= high <= 1)


if __name__ == '__main__':
    unittest.main()
