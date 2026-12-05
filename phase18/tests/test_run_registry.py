"""Offline validation of the Phase 18 registry and synthetic output snapshots."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_registry import RegistryError, SAMPLING, load_registry, validate_registry  # noqa: E402


class HistoricalRegistryTests(unittest.TestCase):
    def test_known_pre_control_qwen_runs_are_excluded(self):
        runs = {run['id']: run for run in load_registry()['runs']}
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
        runs = {run['id']: run for run in load_registry()['runs']}
        for run_id, count in [('scope_temp_v1_t000_rp100', 15), ('scope_temp_v1_t070_rp100', 75)]:
            with self.subTest(run_id=run_id):
                run = runs[run_id]
                self.assertEqual(run['qwen_phase'], 'control')
                self.assertEqual(run['status'], 'valid')
                self.assertEqual(run['sampling']['repetition_penalty'], 1.0)
                self.assertEqual(run['sampling']['top_k'], -1)
                self.assertEqual(run['call_count'], count)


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
            'sampling': dict.fromkeys(SAMPLING) | {'basis': 'No recorded parameters.'},
            'status': 'valid',
            'execution_outcome': 'complete',
            'status_details': 'Synthetic completed run.',
            'qwen_phase': 'not_applicable',
            'evidence': [self.ref],
        }
        self.registry = {
            'schema_version': 1,
            'source_inventory': 'verified',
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
        digest = hashlib.sha256('{"name":"Δ"}'.encode()).hexdigest()
        self.config.update(basis='canonical_json', omit_field='manifest_sha256', sha256=digest)
        self.manifest.write_text(json.dumps({'manifest_sha256': digest, 'name': 'Δ'}, indent=2),
                                 encoding='utf-8')
        validate_registry(self.registry, self.root)
        self.manifest.write_text(json.dumps({'manifest_sha256': digest, 'name': 'changed'}),
                                 encoding='utf-8')
        with self.assertRaisesRegex(RegistryError, 'SHA-256 mismatch'):
            validate_registry(self.registry, self.root)

    def test_pre_control_failures_and_quarantine_keep_scientific_exclusion(self):
        self.run['model']['id'] = 'Qwen/Test'
        self.run['serving']['engine'] = 'vLLM'
        self.run['qwen_phase'] = 'pre_control'
        self.run['sampling'].update(repetition_penalty=1.1, top_k=20)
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
        self.run['sampling'].update(repetition_penalty=1.0, top_k=-1)
        validate_registry(self.registry)
        self.run['sampling']['top_k'] = None
        with self.assertRaisesRegex(RegistryError, 'sampling evidence'):
            validate_registry(self.registry)

    def test_pre_control_startup_failure_does_not_invent_sampling(self):
        self.run['model']['id'] = 'Qwen/Test'
        self.run['serving']['engine'] = 'vLLM'
        self.run.update(qwen_phase='pre_control', status='superseded_hidden_penalty',
                        execution_outcome='failed', call_count=0)
        validate_registry(self.registry)


if __name__ == '__main__':
    unittest.main()
