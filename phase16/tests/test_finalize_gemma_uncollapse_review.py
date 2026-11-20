import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import finalize_gemma_uncollapse_review as finalizer


class FinalReviewTests(unittest.TestCase):
    def test_live_approval_is_single_item_not_training(self):
        record = finalizer.build()
        self.assertTrue(record['correction_admitted'])
        self.assertFalse(record['study_pool_certified'])
        self.assertFalse(record['training_authorized'])
        self.assertEqual(record['approval']['manual_semantic_and_cross_history'], 'passed')

    def modified_review(self, change):
        original = finalizer.read
        value = copy.deepcopy(original(finalizer.REVIEW))
        change(value)
        return patch.object(finalizer, 'read', side_effect=lambda p: value if p == finalizer.REVIEW else original(p))

    def test_pending_manual_review_refused(self):
        with self.modified_review(lambda r: r.update(full_manual_semantic_and_cross_history_review='pending')):
            with self.assertRaisesRegex(ValueError, 'not approved'):
                finalizer.build()

    def test_unrecognized_manual_review_refused(self):
        with self.modified_review(lambda r: r.update(full_manual_semantic_and_cross_history_review='maybe')):
            with self.assertRaisesRegex(ValueError, 'not approved'):
                finalizer.build()

    def test_review_cannot_transfer_to_changed_packet(self):
        with self.modified_review(lambda r: r['reviewed_packet'].update(packet_sha256='0' * 64)):
            with self.assertRaisesRegex(ValueError, 'changed packet'):
                finalizer.build()


if __name__ == '__main__':
    unittest.main()
