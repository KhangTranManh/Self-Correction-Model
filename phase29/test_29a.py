"""CPU unit tests for Stage 29A B12 Gate fitting and threshold selection."""
import unittest
import numpy as np

from .audit_29a import fit_linear_gate, score_gate


class Stage29ATests(unittest.TestCase):
    def test_gate_separates_clusters_cleanly(self):
        rng = np.random.default_rng(2901)
        w_true = rng.normal(0.0, 1.0, size=64)
        x_pos = rng.normal(0.0, 0.5, size=(40, 64)) + w_true
        x_neg = rng.normal(0.0, 0.5, size=(40, 64)) - w_true
        gate = fit_linear_gate(x_pos, x_neg, lam=10.0)
        self.assertTrue(gate["linearly_separable"])
        s_pos = score_gate(x_pos, gate)
        s_neg = score_gate(x_neg, gate)
        self.assertTrue((s_pos > gate["tau"]).all())
        self.assertTrue((s_neg < gate["tau"]).all())


if __name__ == "__main__":
    unittest.main()
