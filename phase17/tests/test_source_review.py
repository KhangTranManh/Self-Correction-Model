import json
from pathlib import Path
import sys
import unittest
import tempfile
import hashlib
from unittest.mock import patch
from local_source_fixture import public_pilot_bank

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import prepare_source_registry as registry
import review_source_batch1 as review


class SourceReviewTests(unittest.TestCase):
    def test_order_and_previous_generation_exclusion(self):
        value = json.loads((registry.ROOT / 'phase17/data/source_registry_v1.json').read_text(encoding='utf-8'))
        self.assertEqual(value['registry_sha256'], registry.canonical({k: v for k, v in value.items() if k != 'registry_sha256'}))
        if (registry.ROOT / 'phase16/data/a0_discovery_v1/candidate_bank.json').exists():
            self.assertEqual(registry.build(), value)
        lock = json.loads((registry.ROOT / 'phase16/results/a0_discovery_run_v2/a0_lock.json').read_text(encoding='utf-8'))
        current = [r['item_id'] for r in value['candidates']]
        self.assertFalse({r['item_id'] for r in lock['selected']}.intersection(current))
        self.assertFalse({r['family_id'] for r in lock['selected']}.intersection(r['family_id'] for r in value['candidates']))
        self.assertEqual(value['candidate_count'], 923)
        self.assertEqual(current, sorted(set(current)))

    def test_synthetic_registry_filters_items_and_families_and_checks_hashes(self):
        def seal(value, field):
            value[field] = registry.canonical({k: v for k, v in value.items() if k != field})
        def task(item, family):
            prompt = 'Synthetic contract ' + item
            return dict(item_id=item, family_id=family, function_name='f', prompt=prompt,
                        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                        source_id_sha256='a' * 64, source_revision='synthetic-v1',
                        source_site='synthetic', source_split='test', row_index=0)
        bank = dict(dataset_id='synthetic', source_revision='synthetic-v1',
                    tasks=[task('z', 'new-z'), task('old', 'old-family'),
                           task('sibling', 'old-family'), task('a', 'new-a')])
        seal(bank, 'bank_sha256')
        lock = dict(bank_sha256=bank['bank_sha256'],
                    selected=[dict(item_id='old', family_id='old-family')])
        seal(lock, 'lock_sha256')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bank_path = root / 'phase16/data/a0_discovery_v1/candidate_bank.json'
            lock_path = root / 'phase16/results/a0_discovery_run_v2/a0_lock.json'
            for path in (bank_path, lock_path):
                path.parent.mkdir(parents=True, exist_ok=True)
            def save():
                bank_path.write_text(json.dumps(bank), encoding='utf-8')
                lock_path.write_text(json.dumps(lock), encoding='utf-8')
            save()
            with patch.object(registry, 'ROOT', root):
                value = registry.build()
                self.assertEqual([r['item_id'] for r in value['candidates']], ['a', 'z'])
                self.assertFalse(value['model_generation_permitted'])
                for error in ('bank canonical hash', 'lock canonical hash',
                              'lock points to another bank', 'source prompt hash'):
                    with self.subTest(error=error):
                        original_bank = json.loads(json.dumps(bank))
                        original_lock = json.loads(json.dumps(lock))
                        if error == 'bank canonical hash': bank['dataset_id'] = 'tampered'
                        elif error == 'lock canonical hash': lock['selected'] = []
                        elif error == 'lock points to another bank':
                            lock['bank_sha256'] = 'b' * 64
                            seal(lock, 'lock_sha256')
                        else:
                            bank['tasks'][0]['prompt'] = 'tampered'
                            seal(bank, 'bank_sha256')
                            lock['bank_sha256'] = bank['bank_sha256']
                            seal(lock, 'lock_sha256')
                        save()
                        with self.assertRaisesRegex(ValueError, error): registry.build()
                        bank, lock = original_bank, original_lock
                        save()

    def test_contract_boundaries(self):
        self.assertTrue(review.anagram_oracle('Buckethead', 'DeathCubeK'))
        self.assertFalse(review.anagram_oracle('abb', 'aab'))
        self.assertEqual(review.total_oracle([-1, -1, -1]), -4)
        self.assertEqual(review.total_crosscheck([1, 2, 3, 4, 5]), 48)
        self.assertEqual(review.faro_oracle(2), 1)
        self.assertEqual(review.faro_crosscheck(52), 8)
        self.assertEqual(review.likes_oracle([]), 'no one likes this')

    def test_mutants_caught(self):
        mutants = {
            'taco_train_00008': lambda a, b: set(a.lower()) == set(b.lower()),
            'taco_train_00043': lambda values: sum(values),
            'taco_train_00044': lambda n: 1,
            'taco_train_00062': lambda names: str(len(names)) + ' likes this',
        }
        for item, mutant in mutants.items():
            with self.subTest(item=item):
                self.assertTrue(any(mutant(*args) != review.SPECS[item][0](*args)
                                    for args in review.inputs(item)))

    def test_evidence_reproduces_and_keeps_history_gate(self):
        expected = json.loads((registry.ROOT / 'phase17/results/source_review_batch1_v1.json').read_text(encoding='utf-8'))
        with public_pilot_bank():
            self.assertEqual(review.build(), expected)
        self.assertEqual(expected['counts']['scientific_eligible'], 0)


if __name__ == '__main__':
    unittest.main()
