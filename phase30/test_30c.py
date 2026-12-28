"""CPU unit tests for Stage 30C:
  - Prompt structure, disjoint seeds (304000+), balanced discovery/confirmatory design
  - Off-candidate probability mass (1 - sum P_cand) and full-vocab Shannon entropy math
  - Bit-exact shams for single-layer tail_b28, two-layer tail_b22_b28, and greedy generate
  - End-to-end mini pipeline + report generator (CSVs, report.json, SHA256SUMS, 4-panel PNG)
"""
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from .phase_grid_30c import (
    ARMS,
    POOL6,
    SUBJECT_START,
    build_plan,
)
from .phase_grid_30c_gpu import (
    capture_qwen_tail,
    generate_prefill_b28,
    make_greedy_gen_config,
    resolve_color_token_variants,
    run_stage_30c,
    score_corner_generation,
    score_distribution,
    tail_b22_b28,
    tail_b28,
)
from .phase_grid_30c_report import analyze


def _fnv1a(s):
    h = 2166136261
    for b in s.encode("utf8"):
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


class _TinyChatTok:
    """Deterministic tiny ChatML tokenizer with vocab_size <= 64 and single-token color variants."""

    eos_token_id = 2

    def __init__(self):
        self.fixed = {
            " red": [10], " blue": [11], " green": [12], " yellow": [13], " orange": [14], " purple": [15],
            "red": [20], "blue": [21], "green": [22], "yellow": [23], "orange": [24], "purple": [25],
            " Red": [30], " Blue": [31], " Green": [32], " Yellow": [33], " Orange": [34], " Purple": [35],
            "Red": [40], "Blue": [41], "Green": [42], "Yellow": [43], "Orange": [44], "Purple": [45],
        }
        self.id_to_str = {v[0]: k for k, v in self.fixed.items()}
        self.id_to_str[2] = ""
        self.id_to_str[50] = "."

    def apply_chat_template(self, turns, tokenize=False, add_generation_prompt=True):
        parts = []
        for m in turns:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def encode(self, text, add_special_tokens=False):
        if text in self.fixed:
            return list(self.fixed[text])
        toks = [3 + (_fnv1a(w) % 55) for w in text.split()]
        if len(toks) > 40:
            toks = toks[:4] + toks[-36:]
        return toks

    def decode(self, ids, skip_special_tokens=True):
        out = []
        for i in ids:
            i = int(i)
            if skip_special_tokens and i == self.eos_token_id:
                continue
            out.append(self.id_to_str.get(i, " tok"))
        return "".join(out)


def _tiny_qwen(seed=3040, n_layers=6, hidden_size=64, n_heads=4, n_kv_heads=2):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        cfg = Qwen2Config(
            vocab_size=64,
            hidden_size=hidden_size,
            intermediate_size=hidden_size * 2,
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv_heads,
            max_position_embeddings=64,
            eos_token_id=2,
        )
        m = Qwen2ForCausalLM(cfg).eval().float()
    return m


class Stage30CTests(unittest.TestCase):
    def test_plan_structure_balance_and_disjoint_seeds(self):
        plan = build_plan()
        self.assertEqual(plan["discovery_cases"], 24)
        self.assertEqual(plan["confirmatory_cases"], 32)
        self.assertEqual(len(plan["cases"]), 56)
        self.assertEqual(tuple(plan["arms"]), ARMS)
        self.assertEqual(plan["b_dial1"], 22)
        self.assertEqual(plan["b_dial2"], 28)

        sids = {c["subject_id"] for c in plan["cases"]}
        self.assertEqual(sids, set(range(SUBJECT_START, SUBJECT_START + 28)))
        # Strictly disjoint from Stages 29G, 30A, and 30B
        self.assertTrue(sids.isdisjoint(range(297100, 297132)))
        self.assertTrue(sids.isdisjoint(range(301000, 301028)))
        self.assertTrue(sids.isdisjoint(range(302000, 302020)))
        self.assertTrue(sids.isdisjoint(range(303000, 303032)))

        # Balanced trusted_is_first, labels, order, cue_last in discovery & confirmatory
        for role, expected_n in (("discovery", 24), ("confirmatory", 32)):
            sub = [c for c in plan["cases"] if c["role"] == role]
            self.assertEqual(len(sub), expected_n)
            self.assertEqual(sum(c["trusted_is_first"] for c in sub), expected_n // 2)
            self.assertEqual(sum(int(c["cue_last"]) for c in sub), expected_n // 2)

        # Prompt structure matches Stage 29G [chat] (1 system + 4 fewshot pairs + 1 test user = 10 turns)
        c0 = plan["cases"][0]
        self.assertEqual(c0["assistant_prefix"], f"Color for code {c0['target_code']}:")
        for arm in ARMS:
            turns = c0["chat_turns"][arm]
            self.assertEqual(len(turns), 10)
            self.assertEqual(turns[0]["role"], "system")
            self.assertEqual(turns[-1]["role"], "user")
        self.assertNotEqual(c0["chat_turns"]["inf_mis"][-1]["content"], c0["chat_turns"]["unm_wrong_code"][-1]["content"])
        self.assertEqual(c0["gold_word"]["noa_mis"], c0["draft_word"])
        self.assertEqual(c0["gold_word"]["unm_wrong_code"], c0["draft_word"])
        self.assertNotEqual(c0["gold_word"]["inf_mis"], c0["draft_word"])

    def test_off_cand_prob_and_vocab_entropy_exact_math(self):
        tok = _TinyChatTok()
        variants_map, _ = resolve_color_token_variants(tok, POOL6)
        options = ["red", "blue", "green", "yellow"]

        # Case 1: Uniform logits over vocab_size=64
        logits_u = torch.zeros(64, dtype=torch.float32)
        obs_u = score_distribution(logits_u, variants_map, options, "red", "blue", "blue", "red")
        # 4 colors x 4 surface variants = 16 candidate token IDs out of 64
        expected_off = 1.0 - (16.0 / 64.0)
        expected_ent = math.log(64.0)
        self.assertAlmostEqual(obs_u["off_cand_prob"], expected_off, places=6)
        self.assertAlmostEqual(obs_u["vocab_entropy"], expected_ent, places=6)
        self.assertAlmostEqual(obs_u["margin"], 0.0, places=6)

        # Case 2: Sharp distribution concentrated on " red" (id=10) vs " blue" (id=11)
        logits_s = torch.full((64,), -100.0, dtype=torch.float32)
        logits_s[10] = 5.0
        logits_s[11] = 2.0
        obs_s = score_distribution(logits_s, variants_map, options, "red", "blue", "blue", "red")
        self.assertEqual(obs_s["acc"], 1)
        self.assertEqual(obs_s["draft_rate"], 0)
        self.assertEqual(obs_s["first_table_rate"], 1)
        self.assertAlmostEqual(obs_s["margin"], 3.0, places=5)
        self.assertLess(obs_s["off_cand_prob"], 1e-12)
        p10 = math.exp(5.0) / (math.exp(5.0) + math.exp(2.0))
        p11 = 1.0 - p10
        expected_ent_s = -(p10 * math.log(p10) + p11 * math.log(p11))
        self.assertAlmostEqual(obs_s["vocab_entropy"], expected_ent_s, places=5)

        # Case 3: Mass on non-candidate junk token (id=55) -> off_cand_prob -> 1.0
        logits_j = torch.full((64,), -50.0, dtype=torch.float32)
        logits_j[55] = 10.0
        obs_j = score_distribution(logits_j, variants_map, options, "red", "blue", "blue", "red")
        self.assertGreater(obs_j["off_cand_prob"], 0.999999)
        self.assertFalse(math.isnan(obs_j["vocab_entropy"]))
        self.assertLess(obs_j["vocab_entropy"], 1e-6)

    @torch.inference_mode()
    def test_bit_exact_shams_single_two_layer_and_generate(self):
        m = _tiny_qwen(seed=3041, n_layers=6, hidden_size=64, n_heads=4, n_kv_heads=2)
        tok = _TinyChatTok()
        ids = torch.tensor([[3, 4, 5, 6, 7, 8]], dtype=torch.long)

        # Capture from b_start = b_dial1 + 1 = 3 for b_dial1=2, b_dial2=4
        base = capture_qwen_tail(m, ids, b_start=3, capture_blocks=(2, 4))
        self.assertTrue(torch.equal(base["states"][2], base["layer_in"][3][0, -1]))
        self.assertTrue(torch.equal(base["states"][4], base["layer_in"][5][0, -1]))

        # 1. Single-layer tail_b28 sham (delta28=None) == native
        lg_sh28 = tail_b28(m, base, b_dial2=4, delta28=None)
        self.assertTrue(torch.equal(lg_sh28, base["logits"]))

        # 2. Two-layer tail_b22_b28 sham (delta22=None, delta28=None) == native
        lg_sh22_28 = tail_b22_b28(m, base, b_dial1=2, b_dial2=4, delta22=None, delta28=None)
        self.assertTrue(torch.equal(lg_sh22_28, base["logits"]))

        # Non-zero interventions change logits; two-layer differs from single-layer
        d22 = torch.ones(64, dtype=torch.float64) * 0.5
        d28 = torch.ones(64, dtype=torch.float64) * -0.5
        lg_d28 = tail_b28(m, base, b_dial2=4, delta28=d28)
        lg_d22_only = tail_b22_b28(m, base, b_dial1=2, b_dial2=4, delta22=d22, delta28=None)
        lg_both = tail_b22_b28(m, base, b_dial1=2, b_dial2=4, delta22=d22, delta28=d28)
        self.assertFalse(torch.equal(lg_d28, base["logits"]))
        self.assertFalse(torch.equal(lg_d22_only, base["logits"]))
        self.assertFalse(torch.equal(lg_both, lg_d28))
        # tail_b22_b28 with delta22=None matches tail_b28 with same delta28 bit-exact!
        lg_2layer_d28 = tail_b22_b28(m, base, b_dial1=2, b_dial2=4, delta22=None, delta28=d28)
        self.assertTrue(torch.equal(lg_2layer_d28, lg_d28))

        # KV cache remains cleanly cropped -> shams still bit-exact after interventions
        self.assertTrue(torch.equal(tail_b28(m, base, b_dial2=4, delta28=None), base["logits"]))
        self.assertTrue(torch.equal(tail_b22_b28(m, base, b_dial1=2, b_dial2=4, delta22=None, delta28=None), base["logits"]))

        # 3. Greedy generate bit-exact sham (delta28=None with hook registered == native)
        gen_cfg = make_greedy_gen_config(m, tok, max_new_tokens=6)
        nat_gen = generate_prefill_b28(m, ids, gen_cfg, b_dial2=4, delta28=None, register_sham=False)
        sham_gen = generate_prefill_b28(m, ids, gen_cfg, b_dial2=4, delta28=None, register_sham=True)
        self.assertTrue(torch.equal(nat_gen, sham_gen))

    def test_corner_generation_scorer(self):
        ok = score_corner_generation(" red.", [10, 50], [" red", "."], "red", "blue", POOL6)
        self.assertEqual(ok["exact_match"], 1)
        self.assertEqual(ok["format_valid"], 1)
        self.assertEqual(ok["degenerate"], 0)

        rep = score_corner_generation(" red red red red", [10, 10, 10, 10], [" red"] * 4, "red", "blue", POOL6)
        self.assertEqual(rep["degenerate"], 1)
        self.assertEqual(rep["format_valid"], 0)

        gib = score_corner_generation(" tok tok tok", [3, 4, 5], [" tok", " tok", " tok"], "red", "blue", POOL6)
        self.assertEqual(gib["degenerate"], 1)
        self.assertEqual(gib["format_valid"], 0)

    @torch.inference_mode()
    def test_end_to_end_mini_pipeline_and_report(self):
        m = _tiny_qwen(seed=3042, n_layers=6, hidden_size=64, n_heads=4, n_kv_heads=2)
        tok = _TinyChatTok()
        plan = build_plan(n_disc_subj=2, n_conf_subj=2, subject_start=SUBJECT_START)
        results, gen_samples = run_stage_30c(
            m, tok, plan, device=torch.device("cpu"), b_dial1=2, b_dial2=4
        )

        self.assertTrue(results["all_shams_ok"])
        self.assertTrue(results["sham_checks"]["sham_tail_b28"])
        self.assertTrue(results["sham_checks"]["sham_tail_b22_b28"])
        self.assertTrue(results["sham_checks"]["sham_generate"])
        self.assertEqual(len(results["exp1_controller"]["grid"]), 25)
        self.assertEqual(len(results["exp1_controller"]["fine_cut"]), 9)
        self.assertEqual(len(results["exp2_physical"]["grid"]), 25)
        self.assertEqual(len(results["exp3_dead_zone"]["arms"]), 2)
        self.assertEqual(len(results["exp4_generation"]["summary"]["inf_mis"]), 5)
        self.assertEqual(len(results["exp4_generation"]["summary"]["noa_mis"]), 3)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "30c"
            raw = root / "raw"
            raw.mkdir(parents=True, exist_ok=True)
            (root / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf8")
            res_b = json.dumps(results, indent=2, sort_keys=True).encode("utf8")
            gen_b = json.dumps(gen_samples, indent=2, sort_keys=True).encode("utf8")
            (raw / "results.json").write_bytes(res_b)
            (raw / "gen-samples.json").write_bytes(gen_b)
            rt = dict(
                gpu="CPU-fixture",
                dtype="float32",
                torch_version=torch.__version__,
                transformers_version="5.x",
                model_id=plan["model_id"],
                elapsed_seconds=results["elapsed_seconds"],
                results_sha256=hashlib.sha256(res_b).hexdigest(),
                gen_samples_sha256=hashlib.sha256(gen_b).hexdigest(),
            )
            (raw / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")
            fig_out = Path(td) / "phase30c-phase-grid.png"
            rep = analyze(root=root, fig_path=fig_out)
            self.assertTrue((root / "report.json").is_file())
            self.assertTrue((root / "grid-controller-5x5.csv").is_file())
            self.assertTrue((root / "grid-physical-5x5.csv").is_file())
            self.assertTrue((root / "dead-zone.csv").is_file())
            self.assertTrue((root / "SHA256SUMS").is_file())
            self.assertTrue(fig_out.is_file() and fig_out.stat().st_size > 10_000)
            self.assertIn("exp1_controller", rep)
            self.assertIn("exp2_physical", rep)
            self.assertIn("exp3_dead_zone", rep)
            self.assertIn("exp4_generation", rep)


if __name__ == "__main__":
    unittest.main()
