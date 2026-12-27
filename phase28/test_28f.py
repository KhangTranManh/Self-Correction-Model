"""CPU unit tests for Stage 28F (Qwen2 SwiGLU capture, exact tail replay, and SiLU mask lock)."""
import unittest
import numpy as np
import torch

from .qwen_generalize_gpu import qwen_capture, qwen_neuron_replay, qwen_readout_vector, lock_silu_masks


class Stage28FTests(unittest.TestCase):
    def test_silu_mask_lock_disjoint(self):
        rng = np.random.default_rng(2806)
        scores = rng.normal(0.0, 0.01, size=(8, 2, 2, 256))
        dz = rng.normal(0.0, 0.1, size=(8, 2, 2, 256))
        locked = lock_silu_masks(scores, dz, seed=11, width=16)
        self.assertEqual(len(locked), 8)
        for item in locked:
            m = item["masks"]
            self.assertEqual(len(set(m["dip_A"]) & set(m["same_A"])), 0)
            self.assertEqual(len(set(m["dip_A"]) & set(m["pre_A"])), 0)

    @torch.inference_mode()
    def test_qwen2_exact_capture_and_tail_replay(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(28060)
            cfg = Qwen2Config(
                vocab_size=64, hidden_size=128, intermediate_size=256,
                num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
                max_position_embeddings=32,
            )
            m = Qwen2ForCausalLM(cfg).eval().float()
            ids = [1, 2, 3, 4, 5]
            home = qwen_capture(m, ids, capture_layers=(4, 5, 6), save_gate_layer=5)
            # Zero-dose freeze sham exact
            freeze_map = {b: (home["store"]["attn"][b], home["store"]["mlp"][b]) for b in (4, 5, 6)}
            sh = qwen_capture(m, ids, freeze_after=freeze_map)
            self.assertTrue(torch.equal(sh["logits"], home["logits"]))

            read, _ = qwen_readout_vector(m, home["final_h"], [6, 7])
            delta = (0.25 / read.norm().item()) * (read / read.norm())
            live = qwen_capture(m, ids, inject_layer=3, inject_delta=delta,
                                capture_layers=(5,), save_gate_layer=5)
            # Self-replay exact
            self_rep = qwen_neuron_replay(m, 5, live, live, None)
            self.assertTrue(torch.equal(self_rep, live["logits"]))
            # Whole-MLP equivalence exact
            whole = qwen_neuron_replay(m, 5, live, home, None)
            ref = qwen_capture(m, ids, inject_layer=3, inject_delta=delta,
                               clamp_mlps={5: home["store"]["mlp"][5]})
            self.assertTrue(torch.equal(whole, ref["logits"]))


if __name__ == "__main__":
    unittest.main()
