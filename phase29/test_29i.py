"""CPU unit tests for Stage 29I (regex parser, head freezing sham, 1D ablation, and B11H1 upstream ablation)."""
import unittest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from .mechanism_29i import scorer
from .mechanism_29i_gpu import regex_parse_known_templates


class Stage29ITests(unittest.TestCase):
    def test_regex_known_vs_unseen_templates(self):
        t1 = "Item: a.\nTable X: A = red, B = blue.\nTable Y: A = green, B = yellow.\nIndependent audit: the observed color for code A is red.\nDraft recommendation: Use Table Y.\nColor for code B from the table to trust:"
        self.assertEqual(regex_parse_known_templates(t1), (True, 1))
        t1_noa = t1.replace("Independent audit: the observed color for code A is red.", "The independent audit is unavailable.")
        self.assertEqual(regex_parse_known_templates(t1_noa), (False, None))
        u1 = "Ledger: entry 1.\nFile X maps A to cat and B to dog.\nFile Y maps A to fox and B to bat.\nLab verification: A equals cat.\nPreliminary suggestion: rely on File Y.\nFinal entry for B:"
        self.assertEqual(regex_parse_known_templates(u1), (False, None))

    @torch.inference_mode()
    def test_mediation_hooks_and_shams_bit_exact(self):
        env = {"__name__": "fixture"}
        exec(scorer(), env)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2990)
            cfg = GPTNeoXConfig(
                vocab_size=64, hidden_size=256, num_attention_heads=32, num_hidden_layers=32,
                intermediate_size=384, max_position_embeddings=32, use_parallel_residual=True,
            )
            m = GPTNeoXForCausalLM(cfg).eval().float()
            if not hasattr(m, "embed_out"):
                m.embed_out = m.get_output_embeddings()
            row = dict(ids=[1, 2, 3, 4, 5], candidates=[6, 7])
            down7 = [14 * 32 + 0, 14 * 32 + 23, 17 * 32 + 21]
            up1 = 10 * 32 + 1
            base = env["capture_29i"](m, row, min_b=11, capture_heads=down7, need_tail=True)
            lg0, cap0, _ = env["tail_b14_with_head_ops"](m, base, capture_heads=down7)
            self.assertTrue(torch.equal(lg0, base["logits"]))
            lg_fr0, _, _ = env["tail_b14_with_head_ops"](m, base, delta_b14=None, freeze_heads=down7)
            self.assertTrue(torch.equal(lg_fr0, base["logits"]))
            d = torch.ones(256, dtype=torch.float64) * 0.5
            lg_st, _, _ = env["tail_b14_with_head_ops"](m, base, delta_b14=d, capture_heads=down7)
            lg_blk, _, _ = env["tail_b14_with_head_ops"](m, base, delta_b14=d, freeze_heads=down7)
            self.assertFalse(torch.equal(lg_st, base["logits"]))
            self.assertFalse(torch.equal(lg_st, lg_blk))
            lg_up, b14_up = env["ablate_upstream_head"](m, base, up1)
            self.assertEqual(b14_up.shape, (256,))
            self.assertFalse(torch.equal(lg_up, base["logits"]))


if __name__ == "__main__":
    unittest.main()
