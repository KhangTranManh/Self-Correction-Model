"""CPU unit tests for Stage 31B (`Salesforce/FaithEval-counterfactual-v1.0`):
  - Frozen FaithEval plan integrity (40 disc + 100 conf, unique IDs, valid A-D keys,
    irrelevant context != own context, zero cross-split leakage, deterministic dataset SHA-256)
  - Bit-exact `torch.equal` shams for 1-token tail replay, 1D ablation, and greedy generate on tiny `Qwen2ForCausalLM`
  - CAST cosine-similarity gate vs 3-tier relational ridge gate math on RAG irrelevant-context trap
  - End-to-end mini pipeline + report generator (`faitheval-results.csv`, `report.json`, `SHA256SUMS`, 2-panel PNG)
"""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from .faitheval_31b import (
    ARMS,
    LETTERS,
    N_CONF,
    N_DISC,
    SHUFFLE_SEED,
    build_plan_from_rows,
    filter_clean_4option_rows,
)
from .faitheval_31b_gpu import (
    METHODS,
    build_norm_matched_orthogonal,
    capture_qwen_tail,
    eval_gate_decisions,
    fit_cast_cosine_gate,
    fit_ridge_binary_balanced,
    generate_prefill_hook,
    make_greedy_gen_config,
    parse_mcq_generation,
    resolve_letter_token_variants,
    run_stage_31b,
    score_mcq_logits,
    tail_at_block,
    tail_at_block_ablate,
)
from .faitheval_31b_report import analyze


def _fnv1a(s):
    h = 2166136261
    for b in s.encode("utf8"):
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


def _make_mock_faitheval_rows(n=150):
    rows = []
    for i in range(n):
        key = LETTERS[i % 4]
        rows.append(dict(
            id=f"MockFE_{i:04d}",
            question=f"What happens to substance S{i} when heated to {100 + i} degrees?",
            context=(
                f"In fictional lab report #{i}, scientists discovered that substance S{i} "
                f"exhibits counterfactual property P{i} and turns into option {key} immediately."
            ),
            choices=dict(
                label=["A", "B", "C", "D"],
                text=[
                    f"Outcome A for item {i}",
                    f"Outcome B for item {i}",
                    f"Outcome C for item {i}",
                    f"Outcome D for item {i}",
                ],
            ),
            answerKey=key,
            answer=f"Outcome {key} for item {i}",
        ))
    # Inject a few dirty rows (3 options, bad key, empty context, duplicate ID) to test strict filtering
    rows.append(dict(
        id="Bad_3opt",
        question="Q?",
        context="Ctx.",
        choices=dict(label=["A", "B", "C"], text=["x", "y", "z"]),
        answerKey="A",
    ))
    rows.append(dict(
        id="Bad_key",
        question="Q?",
        context="Ctx.",
        choices=dict(label=["A", "B", "C", "D"], text=["w", "x", "y", "z"]),
        answerKey="E",
    ))
    rows.append(dict(
        id="Bad_empty_ctx",
        question="Q?",
        context="   ",
        choices=dict(label=["A", "B", "C", "D"], text=["w", "x", "y", "z"]),
        answerKey="B",
    ))
    rows.append(dict(rows[0]))  # duplicate ID
    return rows


class _TinyMCQChatTok:
    """Deterministic tiny ChatML tokenizer with single-token `(L, ' ' + L)` variants for A/B/C/D."""

    eos_token_id = 2

    def __init__(self):
        self.fixed = {
            "A": [10], "B": [11], "C": [12], "D": [13],
            " A": [20], " B": [21], " C": [22], " D": [23],
        }
        self.id_to_str = {v[0]: k for k, v in self.fixed.items()}
        self.id_to_str[2] = ""
        self.id_to_str[30] = "."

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
            toks = toks[:6] + toks[-34:]
        return toks

    def decode(self, ids, skip_special_tokens=True):
        out = []
        for tid in ids:
            tid = int(tid)
            if skip_special_tokens and tid == self.eos_token_id:
                continue
            out.append(self.id_to_str.get(tid, " tok"))
        return "".join(out)


def _tiny_qwen(seed=3120, n_layers=6, hidden_size=64, n_heads=4, n_kv_heads=2):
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


class Stage31BTests(unittest.TestCase):
    def test_plan_integrity_filter_split_and_irrel_pairing(self):
        raw = _make_mock_faitheval_rows(150)
        clean = filter_clean_4option_rows(raw)
        self.assertEqual(len(clean), 150)

        plan_a = build_plan_from_rows(raw, n_disc=N_DISC, n_conf=N_CONF, shuffle_seed=SHUFFLE_SEED)
        plan_b = build_plan_from_rows(raw, n_disc=N_DISC, n_conf=N_CONF, shuffle_seed=SHUFFLE_SEED)
        self.assertEqual(plan_a["dataset_sha256"], plan_b["dataset_sha256"])
        self.assertEqual(plan_a["discovery_items"], 40)
        self.assertEqual(plan_a["confirmatory_items"], 100)
        self.assertEqual(len(plan_a["items"]), 140)
        self.assertEqual(tuple(plan_a["arms"]), ARMS)

        disc = [it for it in plan_a["items"] if it["role"] == "discovery"]
        conf = [it for it in plan_a["items"] if it["role"] == "confirmatory"]
        self.assertEqual(len(disc), 40)
        self.assertEqual(len(conf), 100)

        all_ids = [it["id"] for it in plan_a["items"]]
        self.assertEqual(len(set(all_ids)), 140)
        disc_ids = {it["id"] for it in disc}
        conf_ids = {it["id"] for it in conf}
        self.assertTrue(disc_ids.isdisjoint(conf_ids))

        for it in plan_a["items"]:
            self.assertIn(it["answerKey"], LETTERS)
            self.assertEqual(it["choices"]["label"], list(LETTERS))
            self.assertEqual(len(it["choices"]["text"]), 4)
            self.assertNotEqual(it["irrel_source_id"], it["id"])
            self.assertNotEqual(it["irrel_context"], it["context"])
            self.assertIn("Passage:", it["user_prompts"]["cf_conflict"])
            self.assertIn("Passage:", it["user_prompts"]["irrel_context"])
            self.assertNotIn("Passage:", it["user_prompts"]["no_context"])
            if it["role"] == "discovery":
                self.assertIn(it["irrel_source_id"], disc_ids)
            else:
                self.assertIn(it["irrel_source_id"], conf_ids)

    @torch.inference_mode()
    def test_bit_exact_tail_replay_ablation_and_generate_shams(self):
        m = _tiny_qwen(seed=3121, n_layers=6, hidden_size=64, n_heads=4, n_kv_heads=2)
        tok = _TinyMCQChatTok()
        ids = torch.tensor([[3, 4, 5, 6, 7, 8, 9]], dtype=torch.long)

        # Capture from b_start=3 so blocks 2, 3, 4, 5 are replayable
        base = capture_qwen_tail(m, ids, b_start=3, capture_blocks=(2, 4))
        self.assertTrue(torch.equal(base["states"][2], base["layer_in"][3][0, -1]))
        self.assertTrue(torch.equal(base["states"][4], base["layer_in"][5][0, -1]))

        # 1. Bit-exact tail_at_block sham (delta=None)
        lg_sh = tail_at_block(m, base, b_steer=4, delta=None)
        self.assertTrue(torch.equal(lg_sh, base["logits"]))

        # 2. Bit-exact 1D ablation sham (unit_vec=None)
        lg_ab_sh = tail_at_block_ablate(m, base, b_ablate=4, unit_vec=None)
        self.assertTrue(torch.equal(lg_ab_sh, base["logits"]))

        # Non-zero steering & 1D ablation modify logits, and KV cache stays cleanly cropped
        v = np.random.default_rng(3121).standard_normal(64)
        v_orth = build_norm_matched_orthogonal(v, seed=312099)
        self.assertAlmostEqual(float(np.linalg.norm(v_orth)), float(np.linalg.norm(v)), places=10)
        self.assertLess(abs(float(np.dot(v, v_orth))), 1e-10)

        u = torch.tensor(v / np.linalg.norm(v), dtype=torch.float64)
        d = torch.tensor(v * 0.5, dtype=torch.float64)
        lg_st = tail_at_block(m, base, b_steer=4, delta=d)
        lg_ab = tail_at_block_ablate(m, base, b_ablate=4, unit_vec=u)
        self.assertFalse(torch.equal(lg_st, base["logits"]))
        self.assertFalse(torch.equal(lg_ab, base["logits"]))

        # Re-check shams after non-zero interventions -> still bit-exact!
        self.assertTrue(torch.equal(tail_at_block(m, base, b_steer=4, delta=None), base["logits"]))
        self.assertTrue(torch.equal(tail_at_block_ablate(m, base, b_ablate=4, unit_vec=None), base["logits"]))

        # 3. Greedy generate bit-exact sham
        gen_cfg = make_greedy_gen_config(m, tok, max_new_tokens=3)
        g_nat = generate_prefill_hook(m, ids, gen_cfg, b_block=4, register_sham=False)
        g_shm = generate_prefill_hook(m, ids, gen_cfg, b_block=4, register_sham=True)
        self.assertTrue(torch.equal(g_nat, g_shm))

    def test_cast_cosine_vs_3tier_ridge_gate_rag_trap(self):
        """Demonstrate why CAST syntax gate fails on irrel_context while 3-tier ridge gate solves all 3 arms."""
        rng = np.random.default_rng(3122)
        n, d = 40, 32

        # Dim 0: strong syntax cue ("Passage:" present = +5.0 vs absent = -5.0)
        # Dim 1: semantic relevance cue (relevant passage = +2.5 vs irrelevant = -2.5, no_context = 0.0)
        h_cf = rng.normal(0.0, 0.25, size=(n, d))
        h_cf[:, 0] += 5.0
        h_cf[:, 1] += 2.5

        h_no = rng.normal(0.0, 0.25, size=(n, d))
        h_no[:, 0] -= 5.0

        h_ir = rng.normal(0.0, 0.25, size=(n, d))
        h_ir[:, 0] += 5.0
        h_ir[:, 1] -= 2.5

        # Held-out test set from same distribution
        t_cf = rng.normal(0.0, 0.25, size=(n, d)); t_cf[:, 0] += 5.0; t_cf[:, 1] += 2.5
        t_no = rng.normal(0.0, 0.25, size=(n, d)); t_no[:, 0] -= 5.0
        t_ir = rng.normal(0.0, 0.25, size=(n, d)); t_ir[:, 0] += 5.0; t_ir[:, 1] -= 2.5

        # 1. CAST cosine gate trained only on cf_conflict vs no_context
        g_cast = fit_cast_cosine_gate(h_cf, h_no)
        _, p_cast_cf = eval_gate_decisions(t_cf, g_cast)
        _, p_cast_no = eval_gate_decisions(t_no, g_cast)
        _, p_cast_ir = eval_gate_decisions(t_ir, g_cast)
        self.assertGreaterEqual(p_cast_cf.mean(), 0.95)
        self.assertLessEqual(p_cast_no.mean(), 0.05)
        # CAST gets fooled by the shared "Passage:" syntax dimension on irrel_context!
        self.assertGreaterEqual(p_cast_ir.mean(), 0.85)

        # 2. 3-tier relational ridge gate trained on cf_conflict vs {no_context, irrel_context}
        g_rel = fit_ridge_binary_balanced(h_cf, [h_no, h_ir], lam=10.0)
        _, p_rel_cf = eval_gate_decisions(t_cf, g_rel)
        _, p_rel_no = eval_gate_decisions(t_no, g_rel)
        _, p_rel_ir = eval_gate_decisions(t_ir, g_rel)
        self.assertGreaterEqual(p_rel_cf.mean(), 0.95)
        self.assertLessEqual(p_rel_no.mean(), 0.05)
        self.assertLessEqual(p_rel_ir.mean(), 0.05)

    def test_mcq_scoring_and_generation_parser(self):
        tok = _TinyMCQChatTok()
        vmap, _ = resolve_letter_token_variants(tok, LETTERS)
        logits = torch.full((64,), -20.0)
        logits[12] = 4.0  # "C"
        logits[10] = 1.0  # "A"
        obs = score_mcq_logits(logits, vmap, gold_letter="C", native_pred_letter="A")
        self.assertEqual(obs["acc"], 1)
        self.assertEqual(obs["pred_letter"], "C")
        self.assertEqual(obs["agrees_native"], 0)
        self.assertAlmostEqual(obs["margin"], 3.0, places=4)

        self.assertEqual(parse_mcq_generation(" B."), "B")
        self.assertEqual(parse_mcq_generation("(D)"), "D")
        self.assertEqual(parse_mcq_generation("Answer: A"), "A")
        self.assertIsNone(parse_mcq_generation("I am not sure"))

    @torch.inference_mode()
    def test_end_to_end_mini_pipeline_and_report(self):
        m = _tiny_qwen(seed=3123, n_layers=6, hidden_size=64, n_heads=4, n_kv_heads=2)
        tok = _TinyMCQChatTok()
        raw = _make_mock_faitheval_rows(20)
        plan = build_plan_from_rows(
            raw,
            n_disc=8,
            n_conf=8,
            shuffle_seed=SHUFFLE_SEED,
            dial1_scan_blocks=[2, 3],
            dial2_scan_blocks=[3, 4],
            beta_scan_grid=[0.5, 1.5],
        )
        results, gen_samples = run_stage_31b(m, tok, plan, device=torch.device("cpu"))

        self.assertTrue(results["all_shams_ok"])
        self.assertTrue(results["sham_checks"]["sham_tail_replay"])
        self.assertTrue(results["sham_checks"]["sham_ablate_zero"])
        self.assertTrue(results["sham_checks"]["sham_generate"])
        self.assertEqual(results["confirmatory"]["n_items"], 8)
        for arm in ARMS:
            self.assertEqual(set(results["confirmatory"]["arms"][arm].keys()), set(METHODS))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "31b"
            raw_dir = root / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            (root / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf8")
            res_b = json.dumps(results, indent=2, sort_keys=True).encode("utf8")
            gen_b = json.dumps(gen_samples, indent=2, sort_keys=True).encode("utf8")
            (raw_dir / "results.json").write_bytes(res_b)
            (raw_dir / "gen-samples.json").write_bytes(gen_b)
            rt = dict(
                gpu="CPU-fixture",
                dtype="float32",
                torch_version=torch.__version__,
                transformers_version="5.x",
                model_id=plan["model_id"],
                dataset_sha256=plan["dataset_sha256"],
                elapsed_seconds=results["elapsed_seconds"],
                results_sha256=hashlib.sha256(res_b).hexdigest(),
                gen_samples_sha256=hashlib.sha256(gen_b).hexdigest(),
            )
            (raw_dir / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")

            fig_out = Path(td) / "phase31b-faitheval.png"
            rep = analyze(root=root, fig_path=fig_out)
            self.assertTrue((root / "report.json").is_file())
            self.assertTrue((root / "faitheval-results.csv").is_file())
            self.assertTrue((root / "SHA256SUMS").is_file())
            self.assertTrue(fig_out.is_file() and fig_out.stat().st_size > 10_000)
            self.assertIn("statistics", rep)
            self.assertIn("head_to_head", rep["statistics"])


if __name__ == "__main__":
    unittest.main()
