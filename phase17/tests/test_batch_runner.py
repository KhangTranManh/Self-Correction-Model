from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import batch_runner as runner
from experiment_core import ARMS
from prepare_source_registry import canonical, write_new_or_identical


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.tasks = [{'item_id': f'fixture_{i}', 'function_name': 'fixture',
                       'prompt': 'Excluded engineering fixture',
                       'development_cases': [{'case_id': 'd', 'args': [i], 'expected': i}]}
                      for i in range(6)]

    def test_all_arms_saved_before_heldout_and_resume_does_not_call(self):
        with tempfile.TemporaryDirectory() as directory:
            calls = []
            def transport(payload):
                calls.append(payload)
                return {'choices': [{'message': {'content': 'wrong'}, 'finish_reason': 'stop'}]}
            def evaluator(code, name, cases):
                return {'status': 'completed', 'observations': [
                    {'case_id': c['case_id'], 'status': 'returned', 'value': -1} for c in cases]}
            def heldout(item):
                self.assertTrue(all((Path(directory) / item / (a + '.json')).exists() for a in ARMS))
                return [{'case_id': 'h', 'args': [100], 'expected': 100}]
            checkpoint = runner.run_batch(self.tasks, heldout, directory, transport, evaluator, 'fixture-model')
            self.assertEqual(len(calls), 20)
            self.assertEqual(checkpoint['completed_tasks'], 5)
            runner.run_batch(self.tasks, heldout, directory, transport, evaluator, 'fixture-model')
            self.assertEqual(len(calls), 20)
            with self.assertRaises(FileNotFoundError):
                runner.run_batch(self.tasks, heldout, directory, transport, evaluator, 'fixture-model', start=5)
            write_new_or_identical(Path(directory) / 'local_receipt_005.json',
                                   {'verified_checkpoint_sha256': canonical(checkpoint)})
            runner.run_batch(self.tasks, heldout, directory, transport, evaluator, 'fixture-model', start=5)
            self.assertEqual(len(calls), 24)

    def test_uncertain_request_is_not_silently_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'fixture_0'
            root.mkdir()
            calls = []
            def fail(payload):
                calls.append(payload)
                raise TimeoutError('simulated uncertain request')
            with self.assertRaises(TimeoutError):
                runner.call_once(root, self.tasks[0], 'baseline', fail, 'fixture-model')
            with self.assertRaises(ValueError):
                runner.call_once(root, self.tasks[0], 'baseline', fail, 'fixture-model')
            self.assertEqual(len(calls), 1)
