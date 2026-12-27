"""CPU unit tests for Stage 28D (exact tail-layer replay, sham parity, orthogonal noise, probe solver)."""
import unittest
import numpy as np
import torch

from .trust_pass import scorer
from .trust_pass_report import fit_ridge_probe


class Stage28DTests(unittest.TestCase):
    def test_ridge_probe_separates_clean_signal(self):
        rng = np.random.default_rng(2804)
        y_tr = np.array([0, 1] * 32)
        y_te = np.array([0, 1] * 32)
        w = rng.normal(0.0, 1.0, size=128)
        x_tr = rng.normal(0.0, 1.0, size=(64, 128)) + (2 * y_tr - 1)[:, None] * w
        x_te = rng.normal(0.0, 1.0, size=(64, 128)) + (2 * y_te - 1)[:, None] * w
        preds, _ = fit_ridge_probe(x_tr, y_tr, x_te)
        self.assertGreater(float((preds == y_te).mean()), 0.95)

    @torch.inference_mode()
    def test_tail_replay_sham_and_orth_noise(self):
        from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
        env = {"__name__": "fixture"}
        exec(scorer(), env)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(28040)
            cfg = GPTNeoXConfig(
                vocab_size=64, hidden_size=256, num_attention_heads=32, num_hidden_layers=32,
                intermediate_size=384, max_position_embeddings=32, use_parallel_residual=True,
            )
            m = GPTNeoXForCausalLM(cfg).eval().float()
            if not hasattr(m, "embed_out"):
                m.embed_out = m.get_output_embeddings()
            r1 = dict(ids=[1, 2, 10, 4, 5], candidates=[6, 7])
            r2 = dict(ids=[1, 2, 11, 4, 5], candidates=[6, 7])
            s1 = env["trust_capture"](m, r1, save_all=True, save_probe=True, save_inputs=True)
            s2 = env["trust_capture"](m, r2, save_all=True, save_probe=True, save_inputs=True)

            # Bit-for-bit exact tail replay shams (residual and component)
            sh_r = env["trust_tail_replay"](m, s1, 17, init_pos_rep=[(4, s1["layer_in"][17][0, 4])])
            self.assertTrue(torch.equal(sh_r, s1["logits"]))

            sb, hr, mr = env["_split_ids"]([17 * 32 + 21, 1024 + 30], s1, 8, 1024)
            self.assertEqual(sb, 18)
            self.assertIn(18, hr)
            self.assertIn(31, mr)
            sh_c = env["trust_tail_replay"](m, s1, sb, head_rep=hr, mlp_rep=mr)
            self.assertTrue(torch.equal(sh_c, s1["logits"]))

            # Screen shape (2, 1056)
            sc = env["direct_component_screen"](m, s1, s2, 6, 7)
            self.assertEqual(sc.shape, (2, 1056))

            # Orthogonal noise preserves norm and is orthogonal to delta
            sb_n, hn = env["_orth_noise_heads"]([17 * 32 + 21], s1, s2, 8, 1024, 99)
            self.assertEqual(sb_n, 18)
            base = s1["heads"][18][21 * 8:22 * 8]
            delta = s2["heads"][18][21 * 8:22 * 8] - base
            ndelta = hn[18][21] - base
            self.assertAlmostEqual(float(ndelta.norm()), float(delta.norm()), places=5)
            self.assertAlmostEqual(float(ndelta @ delta), 0.0, places=4)


if __name__ == "__main__":
    unittest.main()
