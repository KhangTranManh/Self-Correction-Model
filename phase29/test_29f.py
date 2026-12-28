"""CPU unit tests for Stage 29F (unseen templates/tokens, multi-template raw & L2 locking, KV-cache sham)."""
import unittest
import numpy as np
import torch

from phase23.pilot import Tokenizer
from phase24.prepare import TOKENIZER
from .multi_gate_29f import (
    ANIMALS6,
    ANIMALS_EX,
    FOODS6,
    FOODS_EX,
    animals_examples,
    animals_question,
    prose_foods_examples,
    prose_foods_question,
    scorer,
)
from .multi_gate_29f_gpu import eval_linear_29f, l2_unit_29f, lock_multitemplate_dials_29f


class Stage29FTests(unittest.TestCase):
    def test_unseen_vocabularies_and_prompt_formatting(self):
        tok = Tokenizer.from_file(str(TOKENIZER))
        for w in ANIMALS6 + ANIMALS_EX + FOODS6 + FOODS_EX:
            self.assertEqual(len(tok.encode(" " + w).ids), 1, f"{w} must be a single token with leading space")
        self.assertEqual(len(set(ANIMALS6)), 6)
        self.assertEqual(len(set(FOODS6)), 6)
        self.assertEqual(len(set(ANIMALS6) & set(ANIMALS_EX)), 0)
        self.assertEqual(len(set(FOODS6) & set(FOODS_EX)), 0)

        t_ani = {"X": ("cat", "dog"), "Y": ("fox", "bat")}
        u1 = animals_examples(("X", "Y")) + animals_question(
            "batch 1", ("X", "Y"), t_ani, ("X", "Y"), "A", "B", "X", "Y", "inferred", True
        )
        u1_noa = animals_question("batch 1", ("X", "Y"), t_ani, ("X", "Y"), "A", "B", "X", "Y", "no_audit", True)
        self.assertIn("Ledger: batch 1.", u1)
        self.assertIn("File X maps A to cat and B to dog.", u1)
        self.assertIn("Lab verification: A equals cat.", u1)
        self.assertIn("Preliminary suggestion: rely on File Y.", u1)
        self.assertTrue(u1.endswith("Final entry for B:"))
        self.assertIn("Lab verification: pending.", u1_noa)

        t_food = {"J": ("cake", "milk"), "K": ("corn", "rice")}
        u2 = prose_foods_examples(("J", "K")) + prose_foods_question(
            "file 1", ("J", "K"), t_food, ("J", "K"), "A", "B", "J", "K", "inferred", True
        )
        u2_noa = prose_foods_question("file 1", ("J", "K"), t_food, ("J", "K"), "A", "B", "J", "K", "no_audit", True)
        self.assertIn("Case file 1. According to Report J, code A is cake and code B is milk.", u2)
        self.assertIn("A direct check confirms code A is cake.", u2)
        self.assertIn("A memo advises using Report K.", u2)
        self.assertTrue(u2.endswith("Based on the trustworthy report, code B is:"))
        self.assertNotIn("\n", u2_noa)
        self.assertIn("No direct check is available.", u2_noa)

    def test_multitemplate_raw_and_l2_lock_zero_shot_invariance(self):
        rng = np.random.default_rng(2906)
        h = 48
        w_rel, w_syn, w_wc, w_pos = rng.normal(0, 1, size=(4, h))
        t_offsets = {
            "T1_orig": (1.0, rng.normal(0, 0.4, size=h)),
            "T2_para": (1.4, rng.normal(0, 0.4, size=h)),
            "T3_obj": (0.7, rng.normal(0, 0.4, size=h)),
        }
        disc_b12, disc_b14, disc_meta = {}, {}, {}
        for pname, (scale, off) in t_offsets.items():
            disc_b12[pname], disc_b14[pname], disc_meta[pname] = {}, {}, []
            for j in range(12):
                pos = j % 2
                s = 1.0 if pos else -1.0
                disc_meta[pname].append(dict(case=j, trusted_is_first=pos))
                for a in ("inf_mis", "inf_val"):
                    disc_b12[pname][(j, a)] = scale * (off + w_syn + w_rel + w_wc + s * w_pos + rng.normal(0, 0.05, size=h))
                    disc_b14[pname][(j, a)] = s * w_pos + rng.normal(0, 0.05, size=h)
                disc_b12[pname][(j, "noa_mis")] = scale * (off - w_syn - w_rel + rng.normal(0, 0.05, size=h))
                disc_b12[pname][(j, "unm_invocab")] = scale * (off + w_syn - w_rel + rng.normal(0, 0.05, size=h))
                disc_b12[pname][(j, "unm_wrong_code")] = scale * (off + w_syn + w_rel - w_wc + rng.normal(0, 0.05, size=h))
                for a in ("noa_mis", "unm_invocab", "unm_wrong_code"):
                    disc_b14[pname][(j, a)] = rng.normal(0, 0.05, size=h)

        locked = lock_multitemplate_dials_29f(disc_b12, disc_b14, disc_meta)
        for gn in ("single_full", "single_full_l2", "multi_invocab", "multi_invocab_l2", "multi_full", "multi_full_l2"):
            self.assertTrue(locked["gates"][gn]["separable"], f"{gn} should be separable on synthetic discovery")
        self.assertTrue(locked["sel_multi"]["separable"])
        self.assertTrue(locked["sel_multi_l2"]["separable"])
        # L2 gate should be strictly scale-invariant on an unseen rescaled vector
        v_test = rng.normal(0, 1, size=h)
        s_1 = eval_linear_29f(v_test, locked["gates"]["multi_full_l2"])
        s_3 = eval_linear_29f(3.7 * v_test, locked["gates"]["multi_full_l2"])
        self.assertAlmostEqual(s_1, s_3, places=10)
        self.assertAlmostEqual(float(np.linalg.norm(l2_unit_29f(v_test))), 1.0, places=10)

    @torch.inference_mode()
    def test_kv_tail_sham_bit_exact(self):
        from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
        env = {"__name__": "fixture"}
        exec(scorer(), env)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(29060)
            cfg = GPTNeoXConfig(
                vocab_size=64, hidden_size=256, num_attention_heads=32, num_hidden_layers=32,
                intermediate_size=384, max_position_embeddings=32, use_parallel_residual=True,
            )
            m = GPTNeoXForCausalLM(cfg).eval().float()
            if not hasattr(m, "embed_out"):
                m.embed_out = m.get_output_embeddings()
            row = dict(ids=[1, 2, 3, 4, 5], candidates=[6, 7])
            full = m(torch.tensor([row["ids"]], dtype=torch.long), use_cache=False).logits[0, -1].float()
            base = env["capture_29f"](m, row, need_tail=True)
            self.assertTrue(torch.allclose(base["logits"], full, atol=1e-5))
            self.assertTrue(torch.equal(env["b14_steer_tail_29f"](m, base, None), base["logits"]))
            d = torch.ones(256, dtype=torch.float64) * 0.4
            s1 = env["b14_steer_tail_29f"](m, base, d)
            s2 = env["b14_steer_tail_29f"](m, base, d)
            self.assertTrue(torch.equal(s1, s2))
            self.assertFalse(torch.equal(s1, base["logits"]))
            self.assertTrue(torch.equal(env["b14_steer_tail_29f"](m, base, None), base["logits"]))


if __name__ == "__main__":
    unittest.main()
