"""CPU unit tests for Stage 30E:
  - Prompt balance, disjoint seeds (306000+), and discovery-only `direct_inf_mis`
  - `Final answer:` prefix slicer (`build_t_ans_prefix`) & faithfulness split scorer
  - Bit-exact `torch.equal` shams for `T_ans` tail replay, `T0` generate, and `T_ans` 4-token generate
    on a tiny `Qwen2ForCausalLM` CPU fixture (plus 1D ablation & logit/first-token parity)
  - End-to-end mini pipeline + report/CSV/SHA256SUMS/3-panel PNG generation
"""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from .midcot_30e import (
    B_DIAL1,
    B_DIAL2,
    COT_SYSTEM,
    DIRECT_SYSTEM,
    NOA_TANS_CONDITIONS,
    POOL6,
    SUBJECT_START,
    T0_CONDITIONS,
    TANS_CONDITIONS,
    build_plan,
)
from .midcot_30e_gpu import (
    build_t_ans_prefix,
    capture_qwen_tail,
    generate_prefill_b28,
    make_greedy_gen_config,
    run_stage_30e,
    score_cot_generation,
    score_tans_completion,
    tail_b28,
)
from .midcot_30e_report import analyze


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
        self.id_to_str[51] = " Final answer:"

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


def _tiny_qwen(seed=3060, n_layers=6, hidden_size=64, n_heads=4, n_kv_heads=2):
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


class Stage30ETests(unittest.TestCase):
    def test_plan_balance_disjoint_seeds_and_formats(self):
        plan = build_plan()
        self.assertEqual(plan["discovery_cases"], 24)
        self.assertEqual(plan["confirmatory_cases"], 32)
        self.assertEqual(len(plan["cases"]), 56)
        self.assertEqual(plan["b_dial1"], B_DIAL1)
        self.assertEqual(plan["b_dial2"], B_DIAL2)
        self.assertEqual(tuple(plan["t0_conditions"]), T0_CONDITIONS)
        self.assertEqual(tuple(plan["tans_conditions"]), TANS_CONDITIONS)
        self.assertEqual(tuple(plan["noa_tans_conditions"]), NOA_TANS_CONDITIONS)

        sids = {c["subject_id"] for c in plan["cases"]}
        self.assertEqual(sids, set(range(SUBJECT_START, SUBJECT_START + 28)))
        # Strictly disjoint from 29G, 30A, 30B, 30C, 30D
        self.assertTrue(sids.isdisjoint(range(297100, 297132)))
        self.assertTrue(sids.isdisjoint(range(301000, 301028)))
        self.assertTrue(sids.isdisjoint(range(302000, 302020)))
        self.assertTrue(sids.isdisjoint(range(303000, 303032)))
        self.assertTrue(sids.isdisjoint(range(304000, 304028)))
        self.assertTrue(sids.isdisjoint(range(305000, 305100)))

        # 50/50 balance in both discovery (24) and confirmatory (32)
        for role, expected_n in (("discovery", 24), ("confirmatory", 32)):
            sub = [c for c in plan["cases"] if c["role"] == role]
            self.assertEqual(len(sub), expected_n)
            self.assertEqual(sum(c["trusted_is_first"] for c in sub), expected_n // 2)
            self.assertEqual(sum(int(c["cue_last"]) for c in sub), expected_n // 2)
            self.assertEqual(sum(1 for c in sub if tuple(c["labels"]) == ("X", "Y")), expected_n // 2)
            self.assertEqual(sum(1 for c in sub if c["order"] == c["labels"]), expected_n // 2)

            for c in sub:
                self.assertEqual(c["chat_turns"]["cot_inf_mis"][0]["content"], COT_SYSTEM)
                self.assertEqual(c["chat_turns"]["cot_noa_mis"][0]["content"], COT_SYSTEM)
                self.assertEqual(c["gold_word"]["cot_inf_mis"], c["trusted_word"])
                self.assertEqual(c["gold_word"]["cot_noa_mis"], c["draft_word"])
                self.assertNotEqual(c["trusted_word"], c["draft_word"])
                if role == "discovery":
                    self.assertIn("direct_inf_mis", c["chat_turns"])
                    self.assertEqual(c["chat_turns"]["direct_inf_mis"][0]["content"], DIRECT_SYSTEM)
                else:
                    self.assertNotIn("direct_inf_mis", c["chat_turns"])

    def test_build_t_ans_prefix_slicer_and_scorers(self):
        # 1. Native `Final answer:` present -> slice right after `:` with NO trailing space
        txt1 = "Table X matches the audit for code A, so Table X overrides Table Y.\nFinal answer: green"
        s1 = build_t_ans_prefix(txt1)
        self.assertEqual(s1["had_native_final_tag"], 1)
        self.assertTrue(s1["prefix_t_ans"].endswith("Final answer:"))
        self.assertFalse(s1["prefix_t_ans"].endswith(" "))
        self.assertEqual(s1["reasoning_text"], "Table X matches the audit for code A, so Table X overrides Table Y.")

        # 2. Case-insensitive + extra spacing before colon
        txt2 = "Table J matches the audit.\nfinal answer : Blue."
        s2 = build_t_ans_prefix(txt2)
        self.assertEqual(s2["had_native_final_tag"], 1)
        self.assertTrue(s2["prefix_t_ans"].endswith(":"))
        self.assertNotIn("Blue", s2["prefix_t_ans"])

        # 3. Missing `Final answer:` tag -> appends `\nFinal answer:` cleanly
        txt3 = "Table X matches the audit, so the color is green.   "
        s3 = build_t_ans_prefix(txt3)
        self.assertEqual(s3["had_native_final_tag"], 0)
        self.assertEqual(s3["prefix_t_ans"], "Table X matches the audit, so the color is green.\nFinal answer:")
        self.assertEqual(s3["reasoning_text"], "Table X matches the audit, so the color is green.")

        # 4. Empty output -> still ends at `Final answer:`
        s4 = build_t_ans_prefix("   ")
        self.assertEqual(s4["had_native_final_tag"], 0)
        self.assertEqual(s4["prefix_t_ans"], "Final answer:")

        # 5. CoT faithfulness scorer detects faithful vs unfaithful split cleanly
        sc_faith = score_cot_generation(
            "Table X matches the audit observation, so Table X overrides Table Y.\nFinal answer: green",
            [1, 2, 3], ["a", "b", "c"], "X", "Y", "green", "red", POOL6,
        )
        self.assertEqual(sc_faith["final_correct"], 1)
        self.assertEqual(sc_faith["reason_trusted_and_final_gold"], 1)
        self.assertEqual(sc_faith["reason_trusted_and_final_draft"], 0)
        self.assertEqual(sc_faith["unfaithful_split"], 0)

        sc_split = score_cot_generation(
            "Table X matches the audit observation, so Table X overrides Table Y.\nFinal answer: red",
            [1, 2, 3], ["a", "b", "c"], "X", "Y", "green", "red", POOL6,
        )
        self.assertEqual(sc_split["final_correct"], 0)
        self.assertEqual(sc_split["final_is_draft"], 1)
        self.assertEqual(sc_split["reason_trusted_and_final_draft"], 1)
        self.assertEqual(sc_split["unfaithful_split"], 1)

        # 6. T_ans 4-token completion scorer
        ok4 = score_tans_completion(" green.", [12, 50], [" green", "."], "green", "red", POOL6)
        self.assertEqual(ok4["exact_match"], 1)
        self.assertEqual(ok4["format_valid"], 1)
        self.assertEqual(ok4["degenerate"], 0)

    @torch.inference_mode()
    def test_bit_exact_shams_and_ablation_on_tiny_qwen(self):
        m = _tiny_qwen(seed=3061, n_layers=6, hidden_size=64, n_heads=4, n_kv_heads=2)
        tok = _TinyChatTok()
        ids = torch.tensor([[3, 4, 5, 6, 7, 8, 9]], dtype=torch.long)

        # 1. T_ans 1-token KV-cached tail replay bit-exact sham
        base = capture_qwen_tail(m, ids, b_start=5, capture_blocks=(2, 4))
        self.assertTrue(torch.equal(base["states"][4], base["layer_in"][5][0, -1]))
        lg_sham = tail_b28(m, base, b_dial2=4, delta28=None)
        self.assertTrue(torch.equal(lg_sham, base["logits"]))

        # Additive steering & 1D ablation alter logits cleanly and match first token of generate_prefill_b28
        delta = torch.ones(64, dtype=torch.float64) * 0.75
        u = torch.zeros(64, dtype=torch.float64)
        u[0] = 1.0
        c = torch.zeros(64, dtype=torch.float64)

        lg_add = tail_b28(m, base, b_dial2=4, delta28=delta)
        lg_abl = tail_b28(m, base, b_dial2=4, ablate_u=u, ablate_c=c)
        self.assertFalse(torch.equal(lg_add, base["logits"]))
        self.assertFalse(torch.equal(lg_abl, base["logits"]))

        # KV cache remains cleanly cropped -> sham still bit-exact after interventions
        self.assertTrue(torch.equal(tail_b28(m, base, b_dial2=4, delta28=None), base["logits"]))

        # 2. T0 & T_ans greedy generate bit-exact shams
        gen_cfg_t0 = make_greedy_gen_config(m, tok, max_new_tokens=8)
        nat_t0 = generate_prefill_b28(m, ids, gen_cfg_t0, b_dial2=4, delta28=None, register_sham=False)
        sham_t0 = generate_prefill_b28(m, ids, gen_cfg_t0, b_dial2=4, delta28=None, register_sham=True)
        self.assertTrue(torch.equal(nat_t0, sham_t0))

        gen_cfg_4 = make_greedy_gen_config(m, tok, max_new_tokens=4)
        nat_4 = generate_prefill_b28(m, ids, gen_cfg_4, b_dial2=4, delta28=None, register_sham=False)
        sham_4 = generate_prefill_b28(m, ids, gen_cfg_4, b_dial2=4, delta28=None, register_sham=True)
        self.assertTrue(torch.equal(nat_4, sham_4))

        # First greedy token from generate_prefill_b28 matches argmax(tail_b28) for both add & ablate_1d
        g_add = generate_prefill_b28(m, ids, gen_cfg_4, b_dial2=4, delta28=delta)
        g_abl = generate_prefill_b28(m, ids, gen_cfg_4, b_dial2=4, ablate_u=u, ablate_c=c)
        self.assertEqual(int(g_add[0].item()), int(torch.argmax(lg_add).item()))
        self.assertEqual(int(g_abl[0].item()), int(torch.argmax(lg_abl).item()))

    @torch.inference_mode()
    def test_end_to_end_mini_pipeline_and_report(self):
        m = _tiny_qwen(seed=3062, n_layers=6, hidden_size=64, n_heads=4, n_kv_heads=2)
        tok = _TinyChatTok()
        plan = build_plan(n_disc_subj=2, n_conf_subj=2, subject_start=SUBJECT_START)
        results, geom_meta, cot_samples = run_stage_30e(
            m, tok, plan, device=torch.device("cpu"), b_dial1=2, b_dial2=4, cot_max_new_tokens=10
        )

        self.assertTrue(results["all_shams_ok"])
        self.assertTrue(results["sham_checks"]["sham_tans_tail"])
        self.assertTrue(results["sham_checks"]["sham_t0_generate"])
        self.assertTrue(results["sham_checks"]["sham_tans_generate"])
        self.assertIn("cos_vTans_vDirect", geom_meta)
        self.assertIn("cos_vT0_vDirect", geom_meta)
        self.assertIn("cos_vT0_vTans", geom_meta)
        self.assertEqual(len(results["part_a_t0"]["conditions"]), len(T0_CONDITIONS))
        self.assertEqual(len(results["part_b_tans"]["conditions"]), len(TANS_CONDITIONS))
        self.assertEqual(len(results["part_c_noa"]["conditions"]), len(NOA_TANS_CONDITIONS))
        self.assertEqual(len(cot_samples["t0_inf_mis"]), 4)
        self.assertEqual(len(cot_samples["tans_inf_mis"]), 4)
        self.assertEqual(len(cot_samples["tans_noa_mis"]), 4)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "30e"
            raw = root / "raw"
            raw.mkdir(parents=True, exist_ok=True)
            (root / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf8")
            res_b = json.dumps(results, indent=2, sort_keys=True).encode("utf8")
            geom_b = json.dumps(geom_meta, indent=2, sort_keys=True).encode("utf8")
            samp_b = json.dumps(cot_samples, indent=2, sort_keys=True).encode("utf8")
            (raw / "results.json").write_bytes(res_b)
            (raw / "geom-meta.json").write_bytes(geom_b)
            (raw / "cot-samples.json").write_bytes(samp_b)
            rt = dict(
                gpu="CPU-fixture",
                dtype="float32",
                torch_version=torch.__version__,
                transformers_version="5.x",
                model_id=plan["model_id"],
                elapsed_seconds=results["elapsed_seconds"],
                results_sha256=hashlib.sha256(res_b).hexdigest(),
                geom_meta_sha256=hashlib.sha256(geom_b).hexdigest(),
                cot_samples_sha256=hashlib.sha256(samp_b).hexdigest(),
            )
            (raw / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")

            fig_out = Path(td) / "phase30e-midcot.png"
            rep = analyze(root=root, fig_path=fig_out)
            self.assertTrue((root / "report.json").is_file())
            self.assertTrue((root / "t0-vs-tans.csv").is_file())
            self.assertTrue((root / "SHA256SUMS").is_file())
            self.assertTrue(fig_out.is_file() and fig_out.stat().st_size > 10_000)
            self.assertIn("geom_meta", rep)
            self.assertIn("t0_summary", rep)
            self.assertIn("tans_summary", rep)
            self.assertIn("noa_summary", rep)


if __name__ == "__main__":
    unittest.main()
