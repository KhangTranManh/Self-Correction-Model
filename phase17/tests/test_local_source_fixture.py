"""Exercise both local source input paths without an ignored corpus dependency."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import prepare_source_registry as registry
import prepare_pilot_cases as pilot
import review_source_batch1 as review
from local_source_fixture import public_pilot_bank


class LocalSourceTests(unittest.TestCase):
    def test_absent_bank_rejects_each_prompt_drifting_from_registry(self):
        report = json.loads((registry.ROOT / 'phase17/data/pilot_case_preparation_v1.json').read_text(encoding='utf-8'))
        registered = (registry.ROOT / 'phase17/data/source_registry_v1.json').read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / 'phase17/data'
            data.mkdir(parents=True)
            (data / 'source_registry_v1.json').write_bytes(registered)
            for index in range(len(report['tasks'])):
                with self.subTest(item=report['tasks'][index]['item_id']):
                    bad = copy.deepcopy(report)
                    bad['tasks'][index]['prompt'] += ' drift'
                    # Even updating the report's own hash must not fool the independent registry check.
                    bad['tasks'][index]['prompt_sha256'] = hashlib.sha256(bad['tasks'][index]['prompt'].encode()).hexdigest()
                    (data / 'pilot_case_preparation_v1.json').write_text(json.dumps(bad), encoding='utf-8')
                    with patch.object(registry, 'ROOT', root):
                        with self.assertRaisesRegex(ValueError, 'registered prompt hash'):
                            with public_pilot_bank():
                                self.fail('drifting prompt accepted')

    def test_present_verified_public_fixture_uses_real_builders_and_bad_bank_fails(self):
        # Generated local material, not a copy of the ignored genuine bank.
        # Only committed public prompts/metadata are used; no solutions or source tests.
        root = registry.ROOT
        expected_pilot = json.loads((root / 'phase17/data/pilot_case_preparation_v1.json').read_text(encoding='utf-8'))
        expected_heldout = json.loads((root / 'phase17/data/pilot_heldout_v1.json').read_text(encoding='utf-8'))
        expected_review = json.loads((root / 'phase17/results/source_review_batch1_v1.json').read_text(encoding='utf-8'))
        rows = {r['item_id']: r for r in json.loads((root / 'phase17/data/source_registry_v1.json').read_text(encoding='utf-8'))['candidates']}
        tasks = []
        for row in expected_pilot['tasks']:
            question = row['prompt'].split('Problem:\n', 1)[1].split('\n\nRequired callable name:', 1)[0]
            tasks.append(dict(rows[row['item_id']], prompt=row['prompt'], question=question))
        for row in expected_pilot['review_order']:
            if row['status'] == 'hold_or_exclude':
                hold = dict(rows[row['item_id']], prompt='Synthetic contract hold ' + row['item_id'])
                hold['prompt_sha256'] = hashlib.sha256(hold['prompt'].encode()).hexdigest()
                tasks.append(hold)
        def seal(value, field):
            value[field] = registry.canonical({k: v for k, v in value.items() if k != field})
        bank = dict(dataset_id='public-test-fixture', source_revision='fixture-v1', tasks=tasks)
        seal(bank, 'bank_sha256')
        lock = dict(bank_sha256=bank['bank_sha256'], selected=[])
        seal(lock, 'lock_sha256')
        with tempfile.TemporaryDirectory() as directory:
            local = Path(directory)
            bank_path = local / 'phase16/data/a0_discovery_v1/candidate_bank.json'
            lock_path = local / 'phase16/results/a0_discovery_run_v2/a0_lock.json'
            registry_path = local / 'phase17/data/source_registry_v1.json'
            for path in (bank_path, lock_path, registry_path):
                path.parent.mkdir(parents=True, exist_ok=True)
            bank_path.write_text(json.dumps(bank), encoding='utf-8')
            lock_path.write_text(json.dumps(lock), encoding='utf-8')
            with patch.object(registry, 'ROOT', local), patch.object(pilot, 'ROOT', local), patch.object(review, 'ROOT', local):
                real_registry = registry.build()
                registry_path.write_text(json.dumps(real_registry))
                # A present bank must not read the fallback's expected pilot report (absent here).
                with public_pilot_bank():
                    self.assertEqual(registry.build(), real_registry)
                    actual_pilot, heldout = pilot.build()
                    actual_review = review.build()
                expected_pilot['registry_sha256'] = real_registry['registry_sha256']
                seal(expected_pilot, 'preparation_sha256')
                self.assertEqual(actual_pilot, expected_pilot)
                self.assertEqual(heldout, expected_heldout)
                self.assertEqual(actual_review['counts'], expected_review['counts'])
                for actual, expected in zip(actual_review['records'], expected_review['records']):
                    if actual['item_id'] != 'taco_train_00042':
                        self.assertEqual(actual, expected)
                for corruption in ('canonical', 'binding', 'prompt'):
                    with self.subTest(corruption=corruption):
                        bad = copy.deepcopy(bank)
                        if corruption == 'canonical':
                            bad['dataset_id'] = 'tampered'
                        elif corruption == 'binding':
                            bad['dataset_id'] = 'another-valid-bank'
                            seal(bad, 'bank_sha256')
                        else:
                            bad['tasks'][0]['prompt'] += ' tampered'
                            seal(bad, 'bank_sha256')
                            lock['bank_sha256'] = bad['bank_sha256']
                            seal(lock, 'lock_sha256')
                            lock_path.write_text(json.dumps(lock), encoding='utf-8')
                        bank_path.write_text(json.dumps(bad), encoding='utf-8')
                        with self.assertRaises(ValueError):
                            with public_pilot_bank():
                                self.fail('bad present bank accepted')
