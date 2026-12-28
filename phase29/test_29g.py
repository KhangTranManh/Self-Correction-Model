"""CPU unit tests for Stage 29G post-trained / instruct model transfer."""
import unittest
import torch
from transformers import (
    LlamaConfig, LlamaForCausalLM,
    Phi3Config, Phi3ForCausalLM,
    Qwen2Config, Qwen2ForCausalLM,
)

from .instruct_29g import SUBJECT_START, build_plan
from .instruct_29g_gpu import (
    apply_color_subst_text,
    capture_all_layers,
    resolve_color_tokens,
    run_with_hook,
    select_sweep_blocks,
)


class _DummyTok:
    def __init__(self, table):
        self.table = table

    def encode(self, text, add_special_tokens=False):
        return list(self.table[text])


class Stage29GTests(unittest.TestCase):
    def test_plan_structure_traps_and_disjoint_subjects(self):
        plan = build_plan()
        self.assertEqual(len(plan["model_groups"]), 3)
        n_conds = sum(len(g["conditions"]) for g in plan["model_groups"])
        self.assertEqual(n_conds, 4)
        self.assertEqual(plan["discovery_cases"], 32)
        self.assertEqual(plan["confirmatory_cases"], 32)
        self.assertEqual(len(plan["cases"]), 64)

        sids = {c["subject_id"] for c in plan["cases"]}
        self.assertEqual(sids, set(range(SUBJECT_START, SUBJECT_START + 32)))
        # Zero overlap with 29D (294100..294131) and 29E (295100..295131)
        self.assertTrue(sids.isdisjoint(range(294100, 294132)))
        self.assertTrue(sids.isdisjoint(range(295100, 295132)))

        c0 = plan["cases"][0]
        self.assertEqual(set(c0["prompts"].keys()), {"inf_mis", "inf_val", "noa_mis", "unm_invocab", "unm_wrong_code"})
        self.assertEqual(set(c0["chat_turns"].keys()), {"inf_mis", "inf_val", "noa_mis", "unm_invocab", "unm_wrong_code"})
        self.assertTrue(c0["assistant_prefix"].startswith("Color for code "))
        self.assertTrue(c0["assistant_prefix"].endswith(":"))
        self.assertNotEqual(c0["prompts"]["inf_mis"], c0["prompts"]["unm_invocab"])
        self.assertNotEqual(c0["prompts"]["inf_mis"], c0["prompts"]["unm_wrong_code"])
        # System + 4*(user+assistant) + final user = 10 messages
        self.assertEqual(len(c0["chat_turns"]["inf_mis"]), 10)
        self.assertEqual(c0["chat_turns"]["inf_mis"][0]["role"], "system")
        self.assertEqual(c0["chat_turns"]["inf_mis"][-1]["role"], "user")

    def test_color_subst_and_token_resolver(self):
        s = "Table X: A = purple, B = red."
        self.assertEqual(apply_color_subst_text(s, {"purple": "gray"}), "Table X: A = gray, B = red.")

        good_tok = _DummyTok({
            "trust:": [10, 20],
            "trust: red": [10, 20, 101],
            " red": [99, 101],
            "red": [101],
            "trust: gray": [10, 20, 102],
            " gray": [99, 102],
            "gray": [102],
        })
        tmap, _ = resolve_color_tokens(good_tok, ["red", "gray"])
        self.assertEqual(tmap, {"red": 101, "gray": 102})

        bad_tok = _DummyTok({
            "trust:": [10, 20],
            "trust: purple": [10, 20, 301, 302],
            " purple": [99, 301, 302],
            "purple": [301, 302],
        })
        with self.assertRaises(AssertionError):
            resolve_color_tokens(bad_tok, ["purple"])

    def test_sweep_block_grid(self):
        blocks = select_sweep_blocks(36, 18, n_pts=9)
        self.assertIn(18, blocks)
        self.assertGreaterEqual(len(blocks), 9)
        self.assertLessEqual(len(blocks), 10)
        self.assertGreaterEqual(min(blocks), 2)
        self.assertLess(max(blocks), 36)

    @torch.inference_mode()
    def test_hooks_exact_sham_and_ablation_across_three_architectures(self):
        specs = [
            ("Qwen2", Qwen2ForCausalLM, Qwen2Config(
                vocab_size=64, hidden_size=64, intermediate_size=128,
                num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
            )),
            ("Llama", LlamaForCausalLM, LlamaConfig(
                vocab_size=64, hidden_size=64, intermediate_size=128,
                num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
            )),
            ("Phi3", Phi3ForCausalLM, Phi3Config(
                vocab_size=64, hidden_size=64, intermediate_size=128,
                num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
                pad_token_id=0, eos_token_id=1,
            )),
        ]
        for name, Cls, cfg in specs:
            with self.subTest(arch=name):
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(2970)
                    m = Cls(cfg).eval().float()
                    ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
                    logits, hs = capture_all_layers(m, ids)
                    self.assertEqual(hs.shape, (6, 64))
                    sh = run_with_hook(m, ids, 3, "none")
                    self.assertTrue(torch.equal(sh, logits))
                    st = run_with_hook(m, ids, 3, "add", vec=torch.ones(64, dtype=torch.float64) * 0.5)
                    self.assertFalse(torch.equal(st, logits))
                    u = torch.zeros(64, dtype=torch.float64)
                    u[0] = 1.0
                    c = torch.zeros(64, dtype=torch.float64)
                    ab = run_with_hook(m, ids, 3, "ablate_1d", vec=u, center=c)
                    self.assertFalse(torch.equal(ab, logits))


if __name__ == "__main__":
    unittest.main()
