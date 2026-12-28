"""CPU unit tests for Stage 29D cross-family dial localization."""
import unittest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from .cross_family import build_plan
from .cross_family_gpu import capture_all_layers, forward_with_b_steer


class Stage29DTests(unittest.TestCase):
    def test_plan_structure_and_traps(self):
        plan = build_plan()
        self.assertEqual(len(plan["models"]), 3)
        self.assertEqual(plan["discovery_cases"], 32)
        self.assertEqual(plan["confirmatory_cases"], 32)
        self.assertEqual(len(plan["cases"]), 64)
        c0 = plan["cases"][0]
        self.assertNotEqual(c0["prompts"]["inf_mis"], c0["prompts"]["unm_invocab"])
        self.assertNotEqual(c0["prompts"]["inf_mis"], c0["prompts"]["unm_wrong_code"])

    @torch.inference_mode()
    def test_llama_capture_and_steer_sham_exact(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2940)
            cfg = LlamaConfig(
                vocab_size=64, hidden_size=64, intermediate_size=128,
                num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
            )
            m = LlamaForCausalLM(cfg).eval().float()
            ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
            logits, hs = capture_all_layers(m, ids)
            self.assertEqual(hs.shape, (6, 64))
            sh = forward_with_b_steer(m, ids, 3, None)
            self.assertTrue(torch.equal(sh, logits))
            st = forward_with_b_steer(m, ids, 3, torch.ones(64, dtype=torch.float64) * 0.5)
            self.assertFalse(torch.equal(st, logits))


if __name__ == "__main__":
    unittest.main()
