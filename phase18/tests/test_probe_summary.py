import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('p18_package', ROOT / 'phase18/scripts/package_probe.py')
package = importlib.util.module_from_spec(spec)
spec.loader.exec_module(package)


class SavedProbeTests(unittest.TestCase):
    def test_real_saved_engineering_results(self):
        result = package.summarize(ROOT / 'outputs/phase18/worker_probe_v1')
        lookup = next(r for r in result['pairs'] if r['task'] == 'lookup')
        ordering = next(r for r in result['pairs'] if r['task'] == 'ordering')
        self.assertEqual((lookup['A_pass_count'], lookup['B_pass_count']), (12, 14))
        self.assertEqual(lookup['changed_B_pass'], lookup['changed_cases'])
        self.assertEqual(lookup['existing_baseline_errors_fixed'], 2)
        self.assertEqual(ordering['B_pass_count'], 6)
        for row in result['pairs']:
            self.assertEqual(row['changed_A_against_B_pass'], 0)
            self.assertEqual(row['lost_previous_passes'], 0)
        self.assertIsNone(result['model_provenance']['token_usage'])
        self.assertFalse(result['scientific_study_certified'])


if __name__ == '__main__':
    unittest.main()
