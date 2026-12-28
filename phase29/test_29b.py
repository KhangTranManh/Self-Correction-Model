"""CPU unit tests for Stage 29B (B14 steering tail replay, top8 alpha=1 sham, and dial lock)."""
import unittest
import numpy as np
import torch

from .two_dial import scorer
from .two_dial_gpu import lock_dials_29b


class Stage29BTests(unittest.TestCase):
    def test_lock_dials_shapes_and_separability(self):
        rng = np.random.default_rng(2902)
        h = 64
        w_gate = rng.normal(0, 1, size=h)
        w_match = rng.normal(0, 1, size=h)
        w_pos = rng.normal(0, 1, size=h)
        disc_b12, disc_b14, meta = {}, {}, []
        for j in range(16):
            pos = j % 2
            meta.append(dict(case=j, trusted_is_first=pos))
            s = 1.0 if pos else -1.0
            for a in ("inf_mis", "inf_val", "agr_mis"):
                disc_b12[(j, a)] = w_gate + w_match + s * w_pos + rng.normal(0, 0.1, size=h)
                disc_b14[(j, a)] = s * w_pos + rng.normal(0, 0.1, size=h)
            for a in ("noa_mis", "sta_mis", "inf_mis_src"):
                disc_b12[(j, a)] = -w_gate - w_match + rng.normal(0, 0.1, size=h)
                disc_b14[(j, a)] = rng.normal(0, 0.1, size=h)
            disc_b12[(j, "unm_mis")] = w_gate - w_match + rng.normal(0, 0.1, size=h)
            disc_b14[(j, "unm_mis")] = rng.normal(0, 0.1, size=h)
        dials = lock_dials_29b(disc_b12, disc_b14, meta)
        self.assertTrue(dials["gate_std"]["separable"])
        self.assertTrue(dials["gate_strict"]["separable"])
        self.assertTrue(dials["selector"]["separable"])
        self.assertGreater(dials["v_b14_norm"], 0.1)

    @torch.inference_mode()
    def test_b14_steer_and_top8_shams_exact(self):
        from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
        env = {"__name__": "fixture"}
        exec(scorer(), env)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(29020)
            cfg = GPTNeoXConfig(
                vocab_size=64, hidden_size=256, num_attention_heads=32, num_hidden_layers=32,
                intermediate_size=384, max_position_embeddings=32, use_parallel_residual=True,
            )
            m = GPTNeoXForCausalLM(cfg).eval().float()
            if not hasattr(m, "embed_out"):
                m.embed_out = m.get_output_embeddings()
            row = dict(ids=[1, 2, 3, 4, 5], candidates=[6, 7])
            top8 = [17 * 32 + 21, 14 * 32 + 23, 14 * 32 + 0, 20 * 32 + 23]
            full_logits = m(torch.tensor([row["ids"]], dtype=torch.long), use_cache=False).logits[0, -1].float()
            base = env["capture_29b"](m, row, 11)
            self.assertTrue(torch.allclose(base["logits"], full_logits, atol=1e-5))
            self.assertTrue(torch.equal(env["b14_steer_tail"](m, base, None), base["logits"]))
            self.assertTrue(torch.equal(env["scale_heads_29b"](m, base, top8, 1.0), base["logits"]))
            # Verify repeated replays do not corrupt KV cache!
            delta = torch.ones(256, dtype=torch.float64) * 0.5
            steered1 = env["b14_steer_tail"](m, base, delta)
            steered2 = env["b14_steer_tail"](m, base, delta)
            self.assertFalse(torch.equal(steered1, base["logits"]))
            self.assertTrue(torch.equal(steered1, steered2))
            self.assertTrue(torch.equal(env["b14_steer_tail"](m, base, None), base["logits"]))
            self.assertTrue(torch.equal(env["scale_heads_29b"](m, base, top8, 1.0), base["logits"]))


if __name__ == "__main__":
    unittest.main()
