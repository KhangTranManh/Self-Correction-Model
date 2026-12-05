"""Offline validation of the Phase 18 registry and synthetic output snapshots."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_registry import (  # noqa: E402
    REGISTRY, RegistryError, SAMPLING, load_registry, parse_json, pending_report, validate_registry,
)


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/run_registry.py'


class HistoricalRegistryTests(unittest.TestCase):
    def setUp(self):
        self.registry = parse_json(REGISTRY.read_text(encoding='utf-8'))

    def test_known_pre_control_qwen_runs_are_excluded(self):
        runs = {run['id']: run for run in self.registry['runs']}
        for run_id in (
            'gpu_serving_tp2_v1', 'axes_run_v1', 'axes_v2_run',
            'scope_temp_v1_t000', 'scope_temp_v1_t070', 'scope_temp_v1_t100',
            'scope_temp_v1_logprobs',
        ):
            with self.subTest(run_id=run_id):
                run = runs[run_id]
                self.assertEqual(run['qwen_phase'], 'pre_control')
                self.assertEqual(run['status'], 'superseded_hidden_penalty')
                self.assertEqual(run['sampling']['repetition_penalty'], 1.1)
                self.assertEqual(run['sampling']['top_k'], 20)
        self.assertIn('quarantine_infra_timeout', runs['axes_v2_run']['status_details'])

    def test_controls_have_explicit_neutral_settings(self):
        runs = {run['id']: run for run in self.registry['runs']}
        for run_id, count in [('scope_temp_v1_t000_rp100', 15), ('scope_temp_v1_t070_rp100', 75)]:
            with self.subTest(run_id=run_id):
                run = runs[run_id]
                self.assertEqual(run['qwen_phase'], 'control')
                self.assertEqual(run['status'], 'valid')
                self.assertEqual(run['sampling']['repetition_penalty'], 1.0)
                self.assertEqual(run['sampling']['top_k'], -1)
                self.assertEqual(run['call_count'], count)

    def test_validator_rejects_relabelled_historical_runs(self):
        for run_id, phase in [('axes_v2_run', 'control'), ('gpu_serving_tp2_v1', 'post_control')]:
            with self.subTest(run_id=run_id):
                # This mutation checks provenance independently of the private source.
                registry = deepcopy(self.registry)
                registry['source_inventory'] = 'pending_source'
                run = next(run for run in registry['runs'] if run['id'] == run_id)
                run.update(qwen_phase=phase, status='valid')
                with self.assertRaisesRegex(RegistryError, 'identifies pre-control Qwen'):
                    validate_registry(registry)
                run['sampling']['penalty_source'] = 'explicit'
                with self.assertRaisesRegex(RegistryError, 'pre-control Qwen|does not match'):
                    validate_registry(registry)

    def test_documented_attempts_can_be_queried_by_outcome(self):
        runs = self.registry['runs']
        self.assertEqual({run['id']: run['folder_state'] for run in runs if run['status'] == 'failed'}, {
            'worker_probe_v1_gpt54_mini_refused': 'none',
            'gpu_serving_tp2_v1_initial_startup_failed': 'none',
            'layer_scope_v1_failed_fp16_nan': 'off_root',
            'layer_scope_v1_failed_oom_1': 'off_root',
            'layer_scope_v1_failed_oom_2': 'off_root',
        })
        quarantined = [run for run in runs if run['status'] == 'quarantined']
        self.assertEqual([run['folder'] for run in quarantined], ['axes_v2_run/quarantine_infra_timeout'])


class RegistryFixtureTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / 'private'
        self.run_folder = self.root / 'batch' / 'attempt'
        self.run_folder.mkdir(parents=True)
        self.manifest = self.run_folder / 'manifest.json'
        self.manifest.write_bytes(b'{"budget":1}\n')
        self.ref = {'root': 'run_root', 'path': 'batch/attempt/manifest.json'}
        self.config = dict(self.ref, basis='file_bytes', omit_field=None,
                           sha256=hashlib.sha256(self.manifest.read_bytes()).hexdigest())
        self.run = {
            'id': 'test_attempt',
            'folder': 'batch/attempt',
            'folder_state': 'observed',
            'date': '2026-12-04',
            'purpose': 'Synthetic runner result.',
            'model': {'id': 'fixture-model', 'revision': None},
            'serving': {'engine': 'fixture-runtime', 'version': None, 'alias': None, 'image': None},
            'configs': [self.config],
            'config_note': 'Fixture manifest.',
            'call_count': 1,
            'call_count_basis': 'Synthetic request receipt.',
            'sampling': dict.fromkeys(SAMPLING) | {'penalty_source': 'unknown', 'basis': 'No recorded parameters.'},
            'status': 'valid',
            'execution_outcome': 'complete',
            'status_details': 'Synthetic completed run.',
            'qwen_phase': 'not_applicable',
            'evidence': [self.ref],
        }
        self.registry = {
            'schema_version': 1,
            'source_inventory': 'pending_source',
            'runs': [self.run],
            'administrative': [{
                'folder': 'batch', 'folder_state': 'observed',
                'purpose': 'Groups run attempts.', 'evidence': [self.ref],
            }],
            'scan_children': ['batch'],
        }

    def test_load_without_private_root_and_verify_with_configurable_root(self):
        path = self.root.parent / 'fixture-registry.json'
        path.write_text(json.dumps(self.registry), encoding='utf-8')
        self.assertEqual(load_registry(path), self.registry)
        self.registry['source_inventory'] = 'verified'
        path.write_text(json.dumps(self.registry), encoding='utf-8')
        self.assertEqual(load_registry(path, self.root), self.registry)

    def test_schema_rejects_missing_fields_invalid_date_and_count(self):
        for key, bad in [('call_count', True), ('date', '2026-02-30')]:
            with self.subTest(key=key):
                original = self.run[key]
                self.run[key] = bad
                with self.assertRaisesRegex(RegistryError, 'invalid'):
                    validate_registry(self.registry)
                self.run[key] = original
        del self.run['sampling']['seed']
        with self.assertRaisesRegex(RegistryError, 'expected fields'):
            validate_registry(self.registry)

    def test_duplicate_json_keys_and_ids_are_rejected(self):
        path = self.root.parent / 'fixture-registry.json'
        path.write_text('{"schema_version":1,"schema_version":1}', encoding='utf-8')
        with self.assertRaisesRegex(RegistryError, 'duplicate JSON key'):
            load_registry(path)
        self.registry['runs'].append(self.run.copy())
        with self.assertRaisesRegex(RegistryError, 'duplicate run id'):
            validate_registry(self.registry)

    def test_missing_root_folder_and_evidence_fail_independently(self):
        with self.assertRaisesRegex(RegistryError, 'run root missing'):
            validate_registry(self.registry, self.root / 'missing')
        self.manifest.unlink()
        with self.assertRaisesRegex(RegistryError, 'evidence file missing'):
            validate_registry(self.registry, self.root)
        self.run_folder.rmdir()
        with self.assertRaisesRegex(RegistryError, r"Missing: .*batch/attempt"):
            validate_registry(self.registry, self.root)

    def test_coverage_rejects_unclassified_root_and_group_folders(self):
        (self.root / 'unclassified').mkdir()
        (self.root / 'batch' / 'unclassified_nested').mkdir()
        (self.root / 'archive.zip').touch()
        with self.assertRaisesRegex(RegistryError, r'Unclassified: .*batch/unclassified_nested.*unclassified'):
            validate_registry(self.registry, self.root)

    def test_admin_and_run_cannot_classify_same_folder(self):
        self.run['folder'] = 'batch'
        with self.assertRaisesRegex(RegistryError, 'conflicting classification'):
            validate_registry(self.registry)

    def test_rejects_pending_inventory_as_local_verification(self):
        self.registry['source_inventory'] = 'pending_source'
        self.run['folder_state'] = 'pending_source'
        self.config['sha256'] = None
        validate_registry(self.registry)
        with self.assertRaisesRegex(RegistryError, 'inventory pending source verification'):
            validate_registry(self.registry, self.root)

    def test_fabricated_verified_digest_is_never_reported_as_verified(self):
        self.registry['source_inventory'] = 'verified'
        self.config['sha256'] = 'a' * 64
        path = self.root.parent / 'fixture-registry.json'
        path.write_text(json.dumps(self.registry), encoding='utf-8')
        command = [sys.executable, '-B', str(SCRIPT), '--registry', str(path)]
        with self.assertRaisesRegex(RegistryError, 'verified inventory requires --run-root'):
            load_registry(path)
        for args in (command, [*command, '--report-pending']):
            with self.subTest(args=args):
                schema = subprocess.run(args, capture_output=True, text=True)
                self.assertEqual(schema.returncode, 1)
                self.assertIn('verified inventory requires --run-root', schema.stderr)
                self.assertEqual(schema.stdout, '')
        checked = subprocess.run([*command, '--run-root', str(self.root)], capture_output=True, text=True)
        self.assertEqual(checked.returncode, 1)
        self.assertIn('SHA-256 mismatch', checked.stderr)
        self.assertEqual(checked.stdout, '')

    def test_off_root_attempts_are_outside_local_coverage(self):
        self.registry['source_inventory'] = 'verified'
        attempt = self.run | {
            'id': 'off_root_failure', 'folder': None, 'folder_state': 'off_root',
            'status': 'failed', 'execution_outcome': 'failed',
        }
        self.registry['runs'].append(attempt)
        validate_registry(self.registry, self.root)
        attempt['folder'] = 'batch/attempt'
        with self.assertRaisesRegex(RegistryError, 'must use null'):
            validate_registry(self.registry, self.root)

    def test_pending_report_lists_folders_and_digests_without_writing(self):
        content = self.manifest.read_bytes()
        self.run['folder_state'] = 'pending_source'
        self.config['sha256'] = None
        unseen_config = self.config | {'path': 'batch/attempt/missing.json'}
        self.run['configs'].append(unseen_config)
        score_info = {'root': 'run_root', 'path': 'batch/attempt/scoring_provenance.json'}
        admin_info = {'root': 'run_root', 'path': 'batch/admin_receipt.json'}
        (self.root / score_info['path']).touch()
        self.run['evidence'].append(score_info)
        self.registry['administrative'][0]['evidence'].append(admin_info)
        evidence = [self.ref, score_info, admin_info]
        self.assertEqual(pending_report(self.registry), {
            'coverage': None,
            'pending_folders': ['batch/attempt'],
            'pending_digests': [dict(ref, file_present=None) for ref in self.run['configs']],
            'evidence_files': [dict(ref, file_present=None) for ref in evidence],
        })
        (self.root / 'new_folder').mkdir()
        report = pending_report(self.registry, self.root)
        self.assertEqual(report['coverage'], {'missing_folders': [], 'unclassified_folders': ['new_folder']})
        self.assertEqual(report['pending_digests'], [
            dict(self.config, sha256=hashlib.sha256(content).hexdigest(), file_present=True),
            dict(unseen_config, file_present=False),
        ])
        self.assertEqual(report['evidence_files'], [
            dict(self.ref, file_present=True), dict(score_info, file_present=True),
            dict(admin_info, file_present=False),
        ])
        self.assertEqual(self.manifest.read_bytes(), content)
        self.assertIsNone(self.config['sha256'])

    def test_pending_report_keeps_other_results_after_malformed_manifests(self):
        self.config.update(basis='canonical_json', omit_field='manifest_sha256', sha256=None)
        self.manifest.write_bytes(b'{')
        bad_embedded = self.config | {'path': 'batch/attempt/wrong_embedded_digest.json'}
        (self.root / bad_embedded['path']).write_text(json.dumps({'manifest_sha256': 'a' * 64}),
                                                      encoding='utf-8')
        valid = self.config | {'path': 'batch/attempt/valid.json', 'omit_field': None}
        (self.root / valid['path']).write_bytes(b'{"budget": 1}')
        self.run['configs'].extend([bad_embedded, valid])

        malformed, mismatch, good = pending_report(self.registry, self.root)['pending_digests']
        self.assertTrue(malformed['file_present'])
        self.assertIsNone(malformed['sha256'])
        self.assertIn('Expecting property name', malformed['error'])
        self.assertTrue(mismatch['file_present'])
        self.assertIsNone(mismatch['sha256'])
        self.assertIn('embedded SHA-256 mismatch', mismatch['error'])
        self.assertEqual(good, dict(valid, file_present=True, sha256=hashlib.sha256(b'{"budget":1}').hexdigest()))

    def test_path_traversal_rejected_in_all_reference_positions(self):
        for unsafe in ('../other', 'batch/../other', '/absolute', 'Z:/absolute',
                       r'\\server\share', r'batch\..\other', 'batch/NUL.json', 'batch/alias.'):
            for record, key in ((self.run, 'folder'), (self.ref, 'path'), (self.config, 'path')):
                with self.subTest(unsafe=unsafe, key=key):
                    original = record[key]
                    record[key] = unsafe
                    with self.assertRaisesRegex(RegistryError, 'portable relative path'):
                        validate_registry(self.registry)
                    record[key] = original

    def test_link_escape_is_rejected(self):
        outside = self.root.parent / 'external.json'
        outside.touch()
        self.manifest.unlink()
        try:
            self.manifest.symlink_to(outside)
        except OSError as exc:
            self.skipTest(f'creating symbolic links is unavailable: {exc}')
        with self.assertRaisesRegex(RegistryError, 'escapes its root'):
            validate_registry(self.registry, self.root)

    def test_file_byte_hash_detects_change(self):
        self.manifest.write_bytes(b'{"budget":1}')
        with self.assertRaisesRegex(RegistryError, 'SHA-256 mismatch'):
            validate_registry(self.registry, self.root)

    def test_canonical_hash_omits_embedded_digest_and_ignores_formatting(self):
        self.registry['source_inventory'] = 'verified'
        digest = hashlib.sha256('{"name":"Δ"}'.encode()).hexdigest()
        self.config.update(basis='canonical_json', omit_field='manifest_sha256', sha256=digest)
        self.manifest.write_text(json.dumps({'manifest_sha256': digest, 'name': 'Δ'}, indent=2),
                                 encoding='utf-8')
        validate_registry(self.registry, self.root)
        self.registry['source_inventory'] = 'pending_source'
        self.config['sha256'] = None
        self.assertEqual(pending_report(self.registry, self.root)['pending_digests'][0]['sha256'], digest)
        self.registry['source_inventory'] = 'verified'
        self.config['sha256'] = digest
        self.manifest.write_text(json.dumps({'manifest_sha256': digest, 'name': 'changed'}),
                                 encoding='utf-8')
        with self.assertRaisesRegex(RegistryError, 'SHA-256 mismatch'):
            validate_registry(self.registry, self.root)

    def test_pre_control_failures_and_quarantine_keep_scientific_exclusion(self):
        self.run['model']['id'] = 'Qwen/Test'
        self.run['serving']['engine'] = 'vLLM'
        self.run['qwen_phase'] = 'pre_control'
        self.run['sampling'].update(repetition_penalty=1.1, top_k=20, penalty_source='inherited')
        for outcome in ('complete', 'failed', 'quarantined'):
            with self.subTest(outcome=outcome):
                self.run.update(execution_outcome=outcome, status='superseded_hidden_penalty')
                validate_registry(self.registry)
                self.run['status'] = 'valid' if outcome == 'complete' else outcome
                with self.assertRaisesRegex(RegistryError, 'pre-control Qwen must be superseded'):
                    validate_registry(self.registry)
        self.run.update(execution_outcome='complete', status='superseded_hidden_penalty')
        self.run['sampling']['top_k'] = -1
        with self.assertRaisesRegex(RegistryError, 'inherited'):
            validate_registry(self.registry)

    def test_penalty_control_can_be_valid_with_explicit_settings(self):
        self.run['model']['id'] = 'Qwen/Test'
        self.run['serving']['engine'] = 'vLLM'
        self.run['qwen_phase'] = 'control'
        self.run['sampling'].update(repetition_penalty=1.0, top_k=-1, penalty_source='explicit')
        validate_registry(self.registry)
        self.run['sampling']['top_k'] = None
        with self.assertRaisesRegex(RegistryError, 'penalty source requires both sampling values'):
            validate_registry(self.registry)

    def test_pre_control_startup_failure_does_not_invent_sampling(self):
        self.run['model']['id'] = 'Qwen/Test'
        self.run['serving']['engine'] = 'vLLM'
        self.run.update(qwen_phase='pre_control', status='failed', execution_outcome='failed', call_count=0)
        self.run['sampling']['penalty_source'] = 'not_applicable'
        validate_registry(self.registry)

    def test_earlier_qwen_date_enforces_phase_for_new_ids(self):
        self.run['model']['id'] = 'Qwen/Test'
        self.run['serving']['engine'] = 'vLLM'
        self.run.update(date='2026-12-03', qwen_phase='post_control')
        self.run['sampling'].update(repetition_penalty=1.0, top_k=-1, penalty_source='explicit')
        with self.assertRaisesRegex(RegistryError, 'identifies pre-control Qwen'):
            validate_registry(self.registry)


if __name__ == '__main__':
    unittest.main()
