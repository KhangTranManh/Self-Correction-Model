import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('p18_contracts', Path(__file__).resolve().parents[1] / 'scripts/contracts.py')
contracts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contracts)


class ContractTests(unittest.TestCase):
    def test_oracles_and_changed_preserved_groups(self):
        cases = contracts.fixtures()
        self.assertEqual(len(cases), 20)
        for task in ('lookup', 'ordering'):
            self.assertEqual({c['group'] for c in cases if c['task'] == task}, {'changed', 'preserved'})

    def test_lookup_no_trimming_or_nonstring_aliases(self):
        self.assertEqual(contracts.lookup('Amber', 'A'), 'UNKNOWN')
        self.assertEqual(contracts.lookup('Amber', 'B'), 'A7')
        for value in (' amber', 'jade ', None, [], {}):
            self.assertEqual(contracts.lookup(value, 'B'), 'UNKNOWN')

    def test_ordering_stability_and_no_mutation(self):
        records = [{'id': 'a', 'score': 2, 'time': 2}, {'id': 'b', 'score': 2, 'time': 1},
                   {'id': 'c', 'score': 2, 'time': 1}]
        self.assertEqual(contracts.ordering(records, 'A'), ['a', 'b', 'c'])
        self.assertEqual(contracts.ordering(records, 'B'), ['b', 'c', 'a'])
        self.assertEqual([r['id'] for r in records], ['a', 'b', 'c'])


if __name__ == '__main__':
    unittest.main()
