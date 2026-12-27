"""CPU unit tests for Stage 28B (dual B30+B31 replay, mask locking, and decomposition)."""
import unittest
import numpy as np
import torch

from .gelu_scope import scorer
from .gelu_scope_gpu import lock_gelu_masks


class Stage28BTests(unittest.TestCase):
    def test_lock_pools_are_disjoint(self):
        rng = np.random.default_rng(2802)
        scores = rng.normal(0.0, 0.01, size=(16, 2, 2, 512))
        dz = rng.normal(0.0, 0.1, size=(16, 2, 2, 512))
        locked = lock_gelu_masks(scores, dz, seed=123, width=16)
        self.assertEqual(len(locked), 16)
        for item in locked:
            m = item["masks"]
            self.assertEqual(len(m["all_A"]), 16)
            self.assertEqual(len(m["all_B"]), 16)
            self.assertEqual(len(set(m["dip_A"]) & set(m["same_A"])), 0)
            self.assertEqual(len(set(m["dip_A"]) & set(m["pre_A"])), 0)
            self.assertEqual(len(set(m["same_A"]) & set(m["pre_A"])), 0)
            self.assertEqual(len(m["same_match_A"]), len(m["dip_A"]))
            self.assertEqual(len(m["same_match_B"]), len(m["dip_B"]))

    @torch.inference_mode()
    def test_dual_b30_b31_replay_exact(self):
        from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
        env = {"__name__": "fixture"}
        exec(scorer(), env)
        env["forward"] = lambda m, row: m(torch.tensor([row["ids"]]), use_cache=False, logits_to_keep=1).logits[0, -1].float()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(28020)
            cfg = GPTNeoXConfig(
                vocab_size=64, hidden_size=256, num_attention_heads=32, num_hidden_layers=32,
                intermediate_size=384, max_position_embeddings=32, use_parallel_residual=True,
            )
            m = GPTNeoXForCausalLM(cfg).eval().float()
            if not hasattr(m, "embed_out"):
                m.embed_out = m.get_output_embeddings()
            w = m.gpt_neox.layers[17].attention.dense.weight[:, 21 * 8:22 * 8]
            q, r = torch.linalg.qr(w.double())
            row = dict(ids=[1, 2, 3, 4, 5], candidates=[6, 7])
            dummy_masks = {
                str(b): dict(masks=dict(all_A=[0, 1, 2], all_B=[3, 4, 5], dip_A=[0], dip_B=[3]))
                for b in (30, 31)
            }
            rec, arrays = env["gelu_case"](m, row, q, r, dummy_masks, check_full=True)
            for b in (30, 31):
                pr, ac, co = arrays[b]
                self.assertEqual(pr.shape, (3, 384))
                self.assertEqual(ac.shape, (3, 384))
                self.assertEqual(co.shape, (384,))
                # Verify post-GELU matches torch.nn.functional.gelu(pre-GELU) closely
                np.testing.assert_allclose(
                    ac.astype(np.float32),
                    torch.nn.functional.gelu(torch.tensor(pr.astype(np.float32))).numpy(),
                    atol=1e-2, rtol=1e-2,
                )
            self.assertIn("30", rec["pos"]["layers"])
            self.assertIn("31", rec["pos"]["layers"])


if __name__ == "__main__":
    unittest.main()
