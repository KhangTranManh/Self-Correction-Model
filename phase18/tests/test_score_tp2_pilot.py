import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from score_tp2_pilot import extract


class GPUExtractionTests(unittest.TestCase):
    def test_plain_code_preserved(self):
        self.assertEqual(extract('def x(): return 1'), ('def x(): return 1', 'unchanged'))

    def test_one_complete_fence_removed(self):
        self.assertEqual(extract('```python\ndef x(): return 1\n```'),
                         ('def x(): return 1', 'outer_fence_removed'))

    def test_incomplete_fence_rejected(self):
        self.assertEqual(extract('```python\ndef x():')[1], 'rejected')


if __name__ == '__main__':
    unittest.main()
