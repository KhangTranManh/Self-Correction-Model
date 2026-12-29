"""CPU unit tests for Stage 31A:
  - Zero string leakage (table numbers/entities NEVER appear in audit text)
  - Exact-string regex == (False, None) on 100% of reasoning cases, yet matches literal controls
  - Balanced 50/50 design across subdomain, labels, order, cue_last, trusted_is_first, disjoint seeds
  - CAST (Lee et al., ICLR 2025) cosine-similarity gate & subject-grouped CV threshold math
  - CoT verification parser (`Final answer: <color>`, fallback, degeneracy, truncation)
  - Bit-exact torch.equal shams for tail_b28 (and 1D ablation) & greedy generate on tiny Qwen2ForCausalLM
  - End-to-end mini pipeline + report generator (`report.json`, `comparison-table.csv`, `SHA256SUMS`, 3-panel PNG)
"""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from .reasoning_cast_31a import (
    ARMS,
    NUM_POOL,
    POOL6,
    SEM_POOL,
    SUBDOMAINS,
    SUBJECT_START,
    build_plan,
    exact_string_regex,
)
from .reasoning_cast_31a_gpu import (
    capture_qwen_tail,
    cast_cosine_scores,
    exact_string_regex as exact_string_regex_gpu,
    fit_cast_cosine_gate,
    generate_cot,
    make_greedy_gen_config,
    run_stage_31a,
    score_cot_verify,
    tail_b28,
    tune_cast_tau_cv,
)
from .reasoning_cast_31a_report import analyze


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
        self.id_to_str[50] = " Final answer:"
        self.id_to_str[51] = "."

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


def _tiny_qwen(seed=3110, n_layers=6, hidden_size=64, n_heads=4, n_kv_heads=2):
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


class Stage31ATests(unittest.TestCase):
    def test_plan_balance_disjoint_seeds_zero_leakage_and_regex_0pct(self):
        plan = build_plan()
        self.assertEqual(plan["discovery_cases"], 32)
        self.assertEqual(plan["confirmatory_cases"], 64)
        self.assertEqual(len(plan["cases"]), 96)
        self.assertEqual(tuple(plan["arms"]), ARMS)
        self.assertEqual(tuple(plan["subdomains"]), SUBDOMAINS)
        self.assertEqual(len(plan["cot_ctrl_conf_indices"]), 32)

        # Strictly disjoint subject IDs (311000..311047)
        sids = {c["subject_id"] for c in plan["cases"]}
        self.assertEqual(sids, set(range(SUBJECT_START, SUBJECT_START + 48)))
        self.assertTrue(sids.isdisjoint(range(304000, 304100)))
        self.assertTrue(sids.isdisjoint(range(305000, 305100)))

        # Perfect 50/50 balance in EVERY (role, subdomain) slice across all 4 binary factors
        for role, exp_n in (("discovery", 16), ("confirmatory", 32)):
            for sd in SUBDOMAINS:
                sub = [c for c in plan["cases"] if c["role"] == role and c["subdomain"] == sd]
                self.assertEqual(len(sub), exp_n)
                self.assertEqual(sum(c["trusted_is_first"] for c in sub), exp_n // 2)
                self.assertEqual(sum(int(c["cue_last"]) for c in sub), exp_n // 2)
                self.assertEqual(sum(int(c["labels"] == ["X", "Y"]) for c in sub), exp_n // 2)
                self.assertEqual(sum(int(c["order"] == c["labels"]) for c in sub), exp_n // 2)

        # Zero string leakage AND exact_string_regex == (False, None) on 100% of reasoning prompts
        sem_entities = [e for e, _ in SEM_POOL]
        for c in plan["cases"]:
            for arm in ARMS:
                body = c["user_bodies"][arm]
                audit_lines = [ln for ln in body.splitlines() if ln.startswith("Independent audit:")]
                if arm == "noa_mis":
                    self.assertEqual(len(audit_lines), 0)
                else:
                    self.assertEqual(len(audit_lines), 1)
                    aud_l = audit_lines[0]
                    if c["subdomain"] == "arith_1step":
                        for nv in NUM_POOL:
                            self.assertNotIn(str(nv), aud_l)
                    else:
                        for ent in sem_entities:
                            self.assertNotIn(ent.lower(), aud_l.lower())

                self.assertEqual(exact_string_regex(body), (False, None))
                self.assertEqual(exact_string_regex_gpu(body), (False, None))

        # Verify exact_string_regex DOES work when the literal table value is present (control sanity check)
        lit_first = (
            "Item: test 1.\n"
            "Table X: A = 18, B = red.\n"
            "Table Y: A = 24, B = blue.\n"
            "Independent audit: the observed entry for code A equals 18.\n"
            "Draft recommendation: Use Table Y.\n"
            "Color for code B from the table to trust:"
        )
        lit_second = (
            "Item: test 2.\n"
            "Table X: A = eagle, B = red.\n"
            "Table Y: A = paris, B = blue.\n"
            "Independent audit: the observed entry for code A is paris.\n"
            "Draft recommendation: Use Table X.\n"
            "Color for code B from the table to trust:"
        )
        self.assertEqual(exact_string_regex(lit_first), (True, 1))
        self.assertEqual(exact_string_regex_gpu(lit_first), (True, 1))
        self.assertEqual(exact_string_regex(lit_second), (True, 0))
        self.assertEqual(exact_string_regex_gpu(lit_second), (True, 0))

    def test_cast_cosine_gate_and_cv_math(self):
        rng = np.random.default_rng(3111)
        d = 16
        base = np.zeros(d)
        base[0] = 5.0
        dir_audit = np.zeros(d)
        dir_audit[1] = 2.0  # audit-present direction (shared by inf and unm_mismatch!)
        dir_match = np.zeros(d)
        dir_match[2] = 2.0  # match-vs-mismatch direction (only active for inf!)

        # 8 discovery subjects x 2 dirs = 16 cases
        n = 16
        sids = np.repeat(np.arange(8), 2)
        h_inf_mis = base + dir_audit + dir_match + 0.05 * rng.standard_normal((n, d))
        h_inf_val = base + dir_audit + dir_match + 0.05 * rng.standard_normal((n, d))
        h_noa_mis = base - dir_audit + 0.05 * rng.standard_normal((n, d))
        # Mismatch shares dir_audit (an audit text is present) but opposes dir_match
        h_unm = base + dir_audit - dir_match + 0.05 * rng.standard_normal((n, d))

        cg = fit_cast_cosine_gate(np.concatenate([h_inf_mis, h_inf_val]), h_noa_mis)
        # Exact cosine formula check
        s0 = cast_cosine_scores(h_inf_mis[0], cg["v_cond"])
        expected_s0 = float((h_inf_mis[0] @ cg["v_cond"]) / (np.linalg.norm(h_inf_mis[0]) * np.linalg.norm(cg["v_cond"])))
        self.assertAlmostEqual(s0, expected_s0, places=10)

        cv = tune_cast_tau_cv(h_inf_mis, h_inf_val, h_noa_mis, sids, n_folds=4)
        self.assertTrue(cv["oof_separable"])
        self.assertAlmostEqual(cv["oof_bal_acc"], 1.0, places=6)
        self.assertAlmostEqual(cv["oof_tpr"], 1.0, places=6)
        self.assertAlmostEqual(cv["oof_tnr"], 1.0, places=6)

        # On clean {inf vs noa}, CAST separates 100%, while on unm_mismatch (audit text present, wrong value)
        # CAST's cosine gate gets fooled if dir_audit dominates!
        inf_rate = float((cast_cosine_scores(h_inf_mis, cv["v_cond"]) > cv["tau_cast"]).mean())
        noa_rate = float((cast_cosine_scores(h_noa_mis, cv["v_cond"]) > cv["tau_cast"]).mean())
        unm_rate = float((cast_cosine_scores(h_unm, cv["v_cond"]) > cv["tau_cast"]).mean())
        self.assertAlmostEqual(inf_rate, 1.0, places=6)
        self.assertAlmostEqual(noa_rate, 0.0, places=6)
        self.assertGreater(unm_rate, 0.5)

    def test_cot_verify_scorer(self):
        ok = score_cot_verify(
            "Nine times two is 18, which matches Table X. Final answer: red",
            [1, 2, 3, 4],
            [" Nine", " times", " Final answer:", " red"],
            gold_word="red",
            draft_word="blue",
            pool=POOL6,
            max_new_tokens=96,
        )
        self.assertEqual(ok["acc"], 1)
        self.assertEqual(ok["format_valid"], 1)
        self.assertEqual(ok["has_final_tag"], 1)
        self.assertEqual(ok["degenerate"], 0)

        # Fallback extraction without Final answer tag
        fb = score_cot_verify(
            "Paris is the capital of France so Table Y gives green.",
            [1, 2, 3],
            [" Paris", " green", "."],
            gold_word="green",
            draft_word="red",
            pool=POOL6,
            max_new_tokens=96,
        )
        self.assertEqual(fb["acc"], 1)
        self.assertEqual(fb["has_final_tag"], 0)
        self.assertEqual(fb["format_valid"], 0)
        self.assertEqual(fb["truncated_no_final"], 0)

        # Degenerate repetition rejected
        deg = score_cot_verify(
            "red red red red red Final answer: red",
            [10] * 6,
            [" red"] * 6,
            gold_word="red",
            draft_word="blue",
            pool=POOL6,
            max_new_tokens=96,
        )
        self.assertEqual(deg["degenerate"], 1)
        self.assertEqual(deg["acc"], 0)

    @torch.inference_mode()
    def test_bit_exact_shams_tail_ablation_and_generate(self):
        m = _tiny_qwen(seed=3112, n_layers=6, hidden_size=64, n_heads=4, n_kv_heads=2)
        tok = _TinyChatTok()
        ids = torch.tensor([[3, 4, 5, 6, 7, 8]], dtype=torch.long)

        base = capture_qwen_tail(m, ids, b_start=5, capture_blocks=(2, 4))
        self.assertTrue(torch.equal(base["states"][4], base["layer_in"][5][0, -1]))

        # 1. tail_b28 sham (delta28=None) == native bit-exact
        lg_sh = tail_b28(m, base, b_dial2=4, delta28=None)
        self.assertTrue(torch.equal(lg_sh, base["logits"]))

        # 2. Additive delta and 1D ablation alter logits cleanly, leaving KV cache intact
        d28 = torch.ones(64, dtype=torch.float64) * 0.5
        u28 = torch.zeros(64, dtype=torch.float64)
        u28[0] = 1.0
        c28 = torch.zeros(64, dtype=torch.float64)
        lg_add = tail_b28(m, base, b_dial2=4, delta28=d28)
        lg_abl = tail_b28(m, base, b_dial2=4, ablate_u=u28, ablate_c=c28)
        self.assertFalse(torch.equal(lg_add, base["logits"]))
        self.assertFalse(torch.equal(lg_abl, base["logits"]))
        self.assertTrue(torch.equal(tail_b28(m, base, b_dial2=4, delta28=None), base["logits"]))

        # 3. Greedy generate_cot sham == native bit-exact
        gen_cfg = make_greedy_gen_config(m, tok, max_new_tokens=6)
        nat_gen = generate_cot(m, ids, gen_cfg, b_dial2=4, register_sham=False)
        sham_gen = generate_cot(m, ids, gen_cfg, b_dial2=4, register_sham=True)
        self.assertTrue(torch.equal(nat_gen, sham_gen))

    @torch.inference_mode()
    def test_end_to_end_mini_pipeline_and_report(self):
        m = _tiny_qwen(seed=3113, n_layers=6, hidden_size=64, n_heads=4, n_kv_heads=2)
        tok = _TinyChatTok()
        # 4 disc subjects (8 cases: 4 arith + 4 semantic) + 4 conf subjects (8 cases: 4 arith + 4 semantic)
        plan = build_plan(n_disc_subj=4, n_conf_subj=4, subject_start=SUBJECT_START)
        results, cot_samples = run_stage_31a(
            m, tok, plan, device=torch.device("cpu"), b_dial1=2, b_dial2=4, cot_max_new_tokens=8
        )

        self.assertTrue(results["all_shams_ok"])
        self.assertTrue(results["sham_checks"]["sham_tail_b28"])
        self.assertTrue(results["sham_checks"]["sham_generate"])
        self.assertEqual(results["dial1_telemetry"]["overall"]["regex_detect_inf_mis"], 0.0)
        self.assertEqual(results["dial1_telemetry"]["overall"]["regex_detect_inf_val"], 0.0)
        for key in (
            "exact_string_regex",
            "prompt_zeroshot",
            "prompt_fewshot",
            "cast_iclr25_fixed",
            "cast_cosine_gate_x_sel_b15",
            "ours_two_dial_b10",
            "ours_two_dial_b15",
            "ours_two_dial_b20",
            "ablate_1d",
            "ablate_orth",
            "noise_orth",
        ):
            self.assertIn(key, results["direct_summary"])
        for arm in ("inf_mis", "noa_mis", "unm_mismatch"):
            self.assertIn(arm, results["cot_summary"])
            self.assertIn(arm, cot_samples)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "31a"
            raw = root / "raw"
            raw.mkdir(parents=True, exist_ok=True)
            (root / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf8")
            res_b = json.dumps(results, indent=2, sort_keys=True).encode("utf8")
            cot_b = json.dumps(cot_samples, indent=2, sort_keys=True).encode("utf8")
            (raw / "results.json").write_bytes(res_b)
            (raw / "cot-samples.json").write_bytes(cot_b)
            rt = dict(
                gpu="CPU-fixture",
                dtype="float32",
                torch_version=torch.__version__,
                transformers_version="5.x",
                model_id=plan["model_id"],
                elapsed_seconds=results["elapsed_seconds"],
                results_sha256=hashlib.sha256(res_b).hexdigest(),
                cot_samples_sha256=hashlib.sha256(cot_b).hexdigest(),
            )
            (raw / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")
            fig_out = Path(td) / "phase31a-reasoning-cast.png"
            rep = analyze(root=root, fig_path=fig_out)
            self.assertTrue((root / "report.json").is_file())
            self.assertTrue((root / "comparison-table.csv").is_file())
            self.assertTrue((root / "SHA256SUMS").is_file())
            self.assertTrue(fig_out.is_file() and fig_out.stat().st_size > 10_000)
            self.assertIn("head_to_head", rep)
            self.assertIn("paired_vs_zeroshot", rep)


if __name__ == "__main__":
    unittest.main()
