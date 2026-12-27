"""CPU unit tests for Stage 28C upstream budget (direct vs live equivalence at B30, lock controls)."""
import unittest
import numpy as np
import torch

from .upstream_budget import scorer
from .upstream_budget_gpu import lock_budget_sets


class Stage28CTests(unittest.TestCase):
    def test_lock_controls_disjoint_and_same_block(self):
        rng = np.random.default_rng(2803)
        scans = [rng.normal(0.0, 0.1, size=(2, 990)) for _ in range(16 * 4)]
        disc_pre = rng.normal(0.0, 1.0, size=64)
        disc_sc = rng.normal(0.0, 0.01, size=64)
        same_pre = np.ones(64, dtype=bool)
        locked = lock_budget_sets(scans, disc_pre, disc_sc, same_pre, seed=7)
        for k in (3, 16, 64):
            top = locked["sets"][f"top{k}"]
            rnd = locked["sets"][f"rand{k}"]
            self.assertEqual(len(top), k)
            self.assertEqual(len(rnd), k)
            self.assertEqual(len(set(top) & set(rnd)), 0)
            # Same-block distribution check
            top_blks = sorted(ix // 32 if ix < 960 else 99 for ix in top)
            rnd_blks = sorted(ix // 32 if ix < 960 else 99 for ix in rnd)
            self.assertEqual(top_blks, rnd_blks)

    @torch.inference_mode()
    def test_direct_equals_live_at_b30(self):
        from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
        env = {"__name__": "fixture"}
        exec(scorer(), env)
        env["N9046"] = 5
        env["forward"] = lambda m, row: m(torch.tensor([row["ids"]]), use_cache=False, logits_to_keep=1).logits[0, -1].float()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(28030)
            cfg = GPTNeoXConfig(
                vocab_size=64, hidden_size=256, num_attention_heads=32, num_hidden_layers=32,
                intermediate_size=384, max_position_embeddings=32, use_parallel_residual=True,
            )
            m = GPTNeoXForCausalLM(cfg).eval().float()
            if not hasattr(m, "embed_out"):
                m.embed_out = m.get_output_embeddings()
            w = m.gpt_neox.layers[17].attention.dense.weight[:, 21 * 8:22 * 8]
            q, r = torch.linalg.qr(w.double())
            a, b = [env["budget_trajectory"](m, dict(ids=ids, candidates=[6, 7]), q, r)
                    for ids in ([1, 2, 3, 4, 5], [3, 4, 5])]
            # For components strictly in B30 (heads 928..959 and MLP 989), direct == live for native z!
            b30_set = [929, 945, 989]
            live = env["live_subset_effect"](m, a, b, b30_set, [0, 1, 2])
            direct = env["direct_subset_effect"](m, a, b, b30_set, [0, 1, 2])
            self.assertAlmostEqual(live["z"], direct["z"], places=4)
            # Self-swap exact
            sham = env["live_subset_effect"](m, a, a, [10, 565, 989], [0, 1, 2])
            self.assertAlmostEqual(sham["z"], a["record"]["z"], places=5)


if __name__ == "__main__":
    unittest.main()
