"""CPU unit tests for Stage 28E (alpha=1.0 self-scaling sham & frozen probe evaluation)."""
import unittest
import numpy as np
import torch

from .controller_28e import scorer
from .controller_28e_report import eval_probe


class Stage28ETests(unittest.TestCase):
    @torch.inference_mode()
    def test_alpha_one_sham_exact(self):
        from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
        env = {"__name__": "fixture"}
        exec(scorer(), env)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(28050)
            cfg = GPTNeoXConfig(
                vocab_size=64, hidden_size=256, num_attention_heads=32, num_hidden_layers=32,
                intermediate_size=384, max_position_embeddings=32, use_parallel_residual=True,
            )
            m = GPTNeoXForCausalLM(cfg).eval().float()
            if not hasattr(m, "embed_out"):
                m.embed_out = m.get_output_embeddings()
            row = dict(ids=[1, 2, 3, 4, 5], candidates=[6, 7])
            heads = [17 * 32 + 21, 14 * 32 + 23, 20 * 32 + 23]
            base = env["capture_28e_base"](m, row, 15)
            sh = env["scale_heads_tail"](m, base, heads, 1.0)
            self.assertTrue(torch.equal(sh, base["logits"]))
            scaled = env["scale_heads_tail"](m, base, heads, 1.5)
            self.assertFalse(torch.equal(scaled, base["logits"]))
            self.assertEqual(base["b12"].shape, (256,))

    def test_eval_probe_shape(self):
        mu = np.zeros((1, 16))
        sd = np.ones((1, 16))
        w = np.ones(16)
        x = np.ones((4, 16)) * 2.0
        out = eval_probe(x, mu, sd, w)
        np.testing.assert_allclose(out, np.full(4, 32.0))


if __name__ == "__main__":
    unittest.main()
