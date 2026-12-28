"""CPU unit tests for Stage 29E 1D projection ablation and 2-sided steering hooks."""
import unittest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from .importance_29e import build_plan
from .importance_29e_gpu import capture_pair_layers, run_with_hook


class Stage29ETests(unittest.TestCase):
    def test_plan_has_four_families(self):
        plan = build_plan()
        self.assertEqual(len(plan["model_specs"]), 4)
        self.assertEqual(len(plan["cases"]), 64)

    @torch.inference_mode()
    def test_ablate_1d_and_sham_exact(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2950)
            cfg = LlamaConfig(
                vocab_size=64, hidden_size=64, intermediate_size=128,
                num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
            )
            m = LlamaForCausalLM(cfg).eval().float()
            ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
            logits, h1, h2 = capture_pair_layers(m, ids, 2, 4)
            self.assertEqual(h1.shape, (64,))
            self.assertEqual(h2.shape, (64,))
            self.assertTrue(torch.equal(run_with_hook(m, ids, 4, "none"), logits))
            u = torch.zeros(64, dtype=torch.float64)
            u[0] = 1.0
            c = torch.zeros(64, dtype=torch.float64)
            ab = run_with_hook(m, ids, 4, "ablate_1d", vec=u, center=c)
            self.assertFalse(torch.equal(ab, logits))


if __name__ == "__main__":
    unittest.main()
