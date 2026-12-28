"""CPU unit tests for Stage 29H naturalistic RAG plan, free-gen scorer, and 2-dial generate hooks."""
import unittest
import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from .rag_freegen_29h import (
    ALL_MONTHS,
    ANSWER_POOL,
    ARMS,
    CHECK_POOL,
    DEMO_CITIES,
    DEMO_MONTHS,
    build_plan,
)
from .rag_freegen_29h_gpu import (
    capture_all_layers,
    forward_with_b_steer,
    generate_with_two_dial_hook,
    score_generation,
)


class _DummyTok:
    eos_token_id = 0


class Stage29HTests(unittest.TestCase):
    def test_plan_structure_balance_and_disjoint_pools(self):
        plan = build_plan()
        self.assertEqual(len(plan["model_specs"]), 2)
        self.assertEqual(plan["discovery_cases"], 32)
        self.assertEqual(plan["confirmatory_cases"], 32)
        self.assertEqual(len(plan["cases"]), 64)
        # Zero overlap between demo entities and test pools
        self.assertEqual(set(DEMO_CITIES) & set(CHECK_POOL), set())
        self.assertEqual(set(DEMO_MONTHS) & set(ANSWER_POOL), set())

        for role, subset in (("discovery", plan["cases"][:32]), ("confirmatory", plan["cases"][32:])):
            self.assertEqual(sum(c["trusted_is_first"] for c in subset), 16, role)
            self.assertEqual(sum(c["cue_last"] for c in subset), 16, role)
            self.assertEqual(sum(c["domain"] == "freight_customs" for c in subset), 16, role)
            for c in subset:
                self.assertEqual(c["role"], role)
                self.assertEqual(set(c["prompts"].keys()), set(ARMS))
                self.assertIn(c["cities"]["unmatched"], CHECK_POOL)
                l0, l1 = c["labels"]
                self.assertNotIn(c["cities"]["unmatched"], (c["cities"][l0], c["cities"][l1]))
                self.assertNotEqual(c["gold_word"]["inf_mis"], c["gold_word"]["noa_mis"])
                self.assertEqual(c["gold_word"]["noa_mis"], c["gold_word"]["unm_invocab"])

    def test_score_generation_cases(self):
        # 1. Clean single-word answer + base continuation to next ticket
        sc = score_generation(
            " January\n\nTicket #298101 (Freight Logistics Desk):\n- Memo A:",
            [10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
            [" January", "\n\n", "Ticket", " #", "298", "101", " (", "Freight", " Logistics", " Desk"],
            "January", ANSWER_POOL, ALL_MONTHS,
        )
        self.assertEqual(sc["exact_match"], 1)
        self.assertEqual(sc["format_valid"], 1)
        self.assertEqual(sc["degenerate"], 0)

        # 2. Clean short instruct output with period
        sc_short = score_generation(
            " March.", [20, 21], [" March", "."], "March", ANSWER_POOL, ALL_MONTHS
        )
        self.assertEqual(sc_short["exact_match"], 1)
        self.assertEqual(sc_short["format_valid"], 1)
        self.assertEqual(sc_short["degenerate"], 0)

        # 3. Contradictory two-month span
        sc_con = score_generation(
            " January or April.", [1, 2, 3, 4], [" January", " or", " April", "."],
            "January", ANSWER_POOL, ALL_MONTHS,
        )
        self.assertEqual(sc_con["exact_match"], 0)
        self.assertEqual(sc_con["format_valid"], 0)
        self.assertEqual(sc_con["contradictory"], 1)

        # 4. Sustained-steering repetition loop
        sc_loop = score_generation(
            " January January January January January",
            [10, 10, 10, 10, 10],
            [" January"] * 5,
            "January", ANSWER_POOL, ALL_MONTHS,
        )
        self.assertEqual(sc_loop["degenerate"], 1)
        self.assertEqual(sc_loop["exact_match"], 0)
        self.assertEqual(sc_loop["raw_first_match"], 1)

        # 5. Wrong entity type (city instead of month) -> invalid format, not repetition loop
        sc_wrong = score_generation(
            " Paris.", [30, 31], [" Paris", "."], "January", ANSWER_POOL, ALL_MONTHS
        )
        self.assertEqual(sc_wrong["exact_match"], 0)
        self.assertEqual(sc_wrong["format_valid"], 0)
        self.assertEqual(sc_wrong["degenerate"], 0)

    @torch.inference_mode()
    def test_capture_and_two_dial_generate_hooks(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2980)
            cfg = LlamaConfig(
                vocab_size=64, hidden_size=32, intermediate_size=64,
                num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
                eos_token_id=0, pad_token_id=0,
            )
            m = LlamaForCausalLM(cfg).eval().float()
            ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)

            # Hook capture matches output_hidden_states[1:L] identically (block L in hidden_states applies final norm)
            logits, hs = capture_all_layers(m, ids)
            out_ref = m(ids, use_cache=False, output_hidden_states=True)
            ref_hs = np.stack([h[0, -1].detach().float().numpy() for h in out_ref.hidden_states[1:]], axis=0)
            self.assertTrue(torch.equal(logits, out_ref.logits[0, -1].float()))
            self.assertEqual(hs.shape, (6, 32))
            self.assertTrue(np.array_equal(hs[:-1], ref_hs[:-1]))

            # Forward zero-delta sham
            self.assertTrue(torch.equal(forward_with_b_steer(m, ids, 4, None), logits))

            # Generate config (greedy, 6 new tokens, no premature EOS)
            gen_cfg = m.generation_config
            gen_cfg.do_sample = False
            gen_cfg.max_new_tokens = 6
            gen_cfg.use_cache = True
            gen_cfg.eos_token_id = 999  # prevent early stop on random weights
            gen_cfg.pad_token_id = 0

            nat_ids, _ = generate_with_two_dial_hook(m, ids, gen_cfg, 2, 4, mode="native")
            self.assertEqual(len(nat_ids), 6)

            # Gate open always vs closed always
            w_zero = np.zeros(32, dtype=np.float64)
            gate_open = dict(mu=w_zero, sd=np.ones(32), w=w_zero, tau=-1.0)
            gate_closed = dict(mu=w_zero, sd=np.ones(32), w=w_zero, tau=1.0)
            sel_pos = dict(mu=w_zero, sd=np.ones(32), w=np.ones(32), tau=0.0)
            v_steer = torch.ones(32, dtype=torch.float64) * 0.5

            # Zero-delta sham matches native bit-for-bit
            sh_ids, _ = generate_with_two_dial_hook(
                m, ids, gen_cfg, 2, 4, gate_clf=gate_open, sel_clf=sel_pos, v_steer=None, mode="gated_prefill"
            )
            self.assertEqual(sh_ids, nat_ids)

            # Closed gate leaves output bit-for-bit identical to native and fires 0 times
            cl_ids, cl_info = generate_with_two_dial_hook(
                m, ids, gen_cfg, 2, 4, gate_clf=gate_closed, sel_clf=sel_pos, v_steer=v_steer, mode="gated_prefill"
            )
            self.assertEqual(cl_ids, nat_ids)
            self.assertEqual(cl_info["d2_fired_steps"], 0)

            # Open gate prefill_only fires EXACTLY 1 time (prefill only!)
            gp_ids, gp_info = generate_with_two_dial_hook(
                m, ids, gen_cfg, 2, 4, gate_clf=gate_open, sel_clf=sel_pos, v_steer=v_steer, mode="gated_prefill"
            )
            self.assertEqual(gp_info["d2_fired_steps"], 1)

            # Open gate sustained fires on ALL 6 steps (prefill + 5 decode steps!)
            gs_ids, gs_info = generate_with_two_dial_hook(
                m, ids, gen_cfg, 2, 4, gate_clf=gate_open, sel_clf=sel_pos, v_steer=v_steer, mode="gated_sustained"
            )
            self.assertEqual(gs_info["d2_fired_steps"], 6)


if __name__ == "__main__":
    unittest.main()
