import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import prepare_source_registry as registry
import review_source_batch1 as review


class SourceReviewTests(unittest.TestCase):
    def test_order_and_previous_generation_exclusion(self):
        value = registry.build()
        lock = json.loads((registry.ROOT / 'phase16/results/a0_discovery_run_v2/a0_lock.json').read_text(encoding='utf-8'))
        current = [r['item_id'] for r in value['candidates']]
        self.assertFalse({r['item_id'] for r in lock['selected']}.intersection(current))
        self.assertEqual(current, sorted(set(current)))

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
        self.assertEqual(review.build(), expected)
        self.assertEqual(expected['counts']['scientific_eligible'], 0)


if __name__ == '__main__':
    unittest.main()
