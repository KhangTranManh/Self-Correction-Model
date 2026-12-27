"""CPU unit tests for Stage 28A sign-flip classification and decomposition."""
import unittest
import numpy as np

from .audit_28a import classify_sense_pair, decompose_sense_masks


class Audit28ATests(unittest.TestCase):
    def test_classify_partition_and_native_branches(self):
        # 1 pair x 5 neurons covering all categories
        s_a = np.array([[0.0, 0.02, 0.03, 0.04, -0.05]])
        s_b = np.array([[0.0, 0.00, 0.01, -0.04, 0.05]])
        nat_a = np.array([[0.0, 0.5, 0.5, -0.1, 0.5]])
        nat_b = np.array([[0.0, 0.5, 0.5, 0.2, 0.3]])
        out = classify_sense_pair(s_a, s_b, nat_a, nat_b, threshold=0.0)
        self.assertEqual(out["both_zero"], 1)
        self.assertEqual(out["one_zero"], 1)
        self.assertEqual(out["same_sign"], 1)
        self.assertEqual(out["opposite_sign"], 2)
        self.assertEqual(out["opp_any_neg_native"], 1)
        self.assertEqual(out["opp_straddle_zero_native"], 1)
        self.assertEqual(out["opp_both_pos_native"], 1)
        # Total |s_a - s_b| = 0 + 0.02 + 0.02 + 0.08 + 0.10 = 0.22
        self.assertAlmostEqual(out["diff_share_opposite"], 0.18 / 0.22, places=10)
        self.assertAlmostEqual(out["diff_share_same_sign"], 0.02 / 0.22, places=10)
        self.assertAlmostEqual(out["diff_share_one_zero"], 0.02 / 0.22, places=10)

    def test_mask_decomposition_sums_exactly(self):
        rng = np.random.default_rng(2801)
        scores = rng.normal(0.0, 0.01, size=(16, 2, 2, 12))
        nat = rng.normal(-0.05, 0.2, size=(16, 2, 2, 12))
        masks = [dict(A=[0, 1, 2], B=[3, 4, 5]) for _ in range(16)]
        res = decompose_sense_masks(scores, masks, nat, threshold=0.0)
        self.assertEqual(res["total_units"], 16 * 6)
        reconstructed = sum(v["mean_contribution"] for v in res["by_category"].values())
        self.assertAlmostEqual(reconstructed, res["mean_local_advantage"], places=12)
        self.assertAlmostEqual(sum(v["slot_fraction"] for v in res["by_category"].values()), 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
