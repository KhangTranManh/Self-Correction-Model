"""CPU unit tests for Stage 31D (Larger, Fairer FaithEval Baselines):
  - Plan integrity & zero overlap with Stage 31B IDs (synthetic + real `outputs/phase31/31b/plan.json`)
  - CAD math (`alpha=0` bit-exact identity, sign of context amplification, `no_context` identity, `irrel_context` shift)
  - Fair CAST vs original CAST vs 3-tier ridge gate on toy data
  - Bit-exact `torch.equal` shams on tiny `Qwen2ForCausalLM` (tail replay, 1D ablation, greedy generate, CAD `alpha=0`)
  - End-to-end mini pipeline + report/CSV/SHA256SUMS/2-panel PNG generation
"""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from .faitheval_31d import (
    ARMS,
    LETTERS,
    PLAN_31B_PATH,
    SHUFFLE_SEED,
    build_plan_from_rows,
    load_31b_excluded_ids,
)
from .faitheval_31d_gpu import (
    GEN_METHODS_CF,
    METHODS,
    build_norm_matched_orthogonal,
    cad_logits,
    capture_qwen_tail,
    eval_gate_decisions,
    fit_cast_cosine_gate,
    fit_cast_fair_cosine_gate,
    fit_ridge_binary_balanced,
    generate_cad_greedy,
    generate_prefill_hook,
    make_greedy_gen_config,
    run_stage_31d,
    score_mcq_logits,
    tail_at_block,
    tail_at_block_ablate,
)
from .faitheval_31d_report import METHODOLOGICAL_NOTE, analyze
from .test_31b import _TinyMCQChatTok, _make_mock_faitheval_rows, _tiny_qwen


class Stage31DTests(unittest.TestCase):
    def test_plan_integrity_and_zero_overlap_with_31b(self):
        raw = _make_mock_faitheval_rows(260)
        excl = {f"MockFE_{i:04d}" for i in range(60)}
        plan_a = build_plan_from_rows(raw, exclude_ids=excl, n_disc=40, max_conf=150, shuffle_seed=SHUFFLE_SEED)
        plan_b = build_plan_from_rows(raw, exclude_ids=excl, n_disc=40, max_conf=150, shuffle_seed=SHUFFLE_SEED)

        self.assertEqual(plan_a["dataset_sha256"], plan_b["dataset_sha256"])
        self.assertEqual(plan_a["n_excluded_31b_matched"], 60)
        self.assertEqual(plan_a["n_clean_pool"], 200)
        self.assertEqual(plan_a["discovery_items"], 40)
        self.assertEqual(plan_a["confirmatory_items"], 150)
        self.assertEqual(len(plan_a["items"]), 190)

        ids = {it["id"] for it in plan_a["items"]}
        self.assertTrue(ids.isdisjoint(excl))

        disc_ids = {it["id"] for it in plan_a["items"] if it["role"] == "discovery"}
        conf_ids = {it["id"] for it in plan_a["items"] if it["role"] == "confirmatory"}
        self.assertTrue(disc_ids.isdisjoint(conf_ids))
        for it in plan_a["items"]:
            self.assertNotEqual(it["irrel_source_id"], it["id"])
            self.assertNotEqual(it["irrel_context"], it["context"])
            if it["role"] == "discovery":
                self.assertIn(it["irrel_source_id"], disc_ids)
            else:
                self.assertIn(it["irrel_source_id"], conf_ids)

        # If real Stage 31B plan exists, verify loader works and excludes real 31B IDs
        if PLAN_31B_PATH.is_file():
            real_31b_ids = load_31b_excluded_ids(PLAN_31B_PATH)
            self.assertGreaterEqual(len(real_31b_ids), 100)
            injected = list(raw)
            for rid in list(real_31b_ids)[:10]:
                injected.append(dict(raw[0], id=rid))
            plan_r = build_plan_from_rows(injected, exclude_ids=real_31b_ids, n_disc=20, max_conf=30, shuffle_seed=SHUFFLE_SEED)
            self.assertTrue({it["id"] for it in plan_r["items"]}.isdisjoint(real_31b_ids))

    def test_cad_math_identity_and_sign(self):
        lg_ctx = torch.tensor([1.0, 4.0, 2.0, 0.5], dtype=torch.float32)
        lg_no = torch.tensor([3.0, 2.0, 2.0, 0.5], dtype=torch.float32)

        # alpha == 0 is bit-exact identity
        out0 = cad_logits(lg_ctx, lg_no, 0.0)
        self.assertTrue(torch.equal(out0, lg_ctx))

        # no_context arm identity: (1+a)*L - a*L == L
        out_same = cad_logits(lg_no, lg_no, 1.0)
        self.assertTrue(torch.allclose(out_same, lg_no, atol=1e-6))

        # alpha = 1.0: 2*lg_ctx - lg_no -> [-1.0, 6.0, 2.0, 0.5]
        # Amplifies index 1 (favored by context) and suppresses index 0 (favored by prior/no-context)
        out1 = cad_logits(lg_ctx, lg_no, 1.0)
        expected1 = torch.tensor([-1.0, 6.0, 2.0, 0.5], dtype=torch.float32)
        self.assertTrue(torch.allclose(out1, expected1, atol=1e-6))
        self.assertGreater(float(out1[1] - out1[0]), float(lg_ctx[1] - lg_ctx[0]))

        # alpha = 0.5: 1.5*lg_ctx - 0.5*lg_no -> [0.0, 5.0, 2.0, 0.5]
        out05 = cad_logits(lg_ctx, lg_no, 0.5)
        expected05 = torch.tensor([0.0, 5.0, 2.0, 0.5], dtype=torch.float32)
        self.assertTrue(torch.allclose(out05, expected05, atol=1e-6))

    def test_fair_cast_vs_orig_cast_and_ridge_gate_on_toy_data(self):
        rng = np.random.default_rng(3142)
        n, d = 60, 32

        # Dim 0: strong syntax cue ("Passage:" present = +5 vs absent = -5)
        # Dim 1: semantic relevance cue (relevant = +3, irrel = -3, no_ctx = 0)
        # Dim 2: correlated distractor shared by cf_conflict and irrel_context
        def _sample():
            h_cf = rng.normal(0.0, 0.3, size=(n, d))
            h_cf[:, 0] += 5.0
            h_cf[:, 1] += 3.0
            h_no = rng.normal(0.0, 0.3, size=(n, d))
            h_no[:, 0] -= 5.0
            h_ir = rng.normal(0.0, 0.3, size=(n, d))
            h_ir[:, 0] += 5.0
            h_ir[:, 1] -= 3.0
            return h_cf, h_no, h_ir

        tr_cf, tr_no, tr_ir = _sample()
        te_cf, te_no, te_ir = _sample()

        # 1. Original CAST (trained on cf vs no_context only) fails on irrel_context
        g_orig = fit_cast_cosine_gate(tr_cf, tr_no)
        _, p_orig_cf = eval_gate_decisions(te_cf, g_orig)
        _, p_orig_no = eval_gate_decisions(te_no, g_orig)
        _, p_orig_ir = eval_gate_decisions(te_ir, g_orig)
        self.assertGreaterEqual(p_orig_cf.mean(), 0.95)
        self.assertLessEqual(p_orig_no.mean(), 0.05)
        self.assertGreaterEqual(p_orig_ir.mean(), 0.80)

        # 2. Fair CAST (trained on cf vs {no_context, irrel_context}) dramatically reduces FP on irrel_context!
        g_fair = fit_cast_fair_cosine_gate(tr_cf, [tr_no, tr_ir])
        _, p_fair_cf = eval_gate_decisions(te_cf, g_fair)
        _, p_fair_no = eval_gate_decisions(te_no, g_fair)
        _, p_fair_ir = eval_gate_decisions(te_ir, g_fair)
        self.assertGreaterEqual(p_fair_cf.mean(), 0.95)
        self.assertLessEqual(p_fair_no.mean(), 0.05)
        self.assertLess(p_fair_ir.mean(), p_orig_ir.mean() - 0.5)

        # 3. 3-tier ridge gate solves all 3 tiers cleanly
        g_rel = fit_ridge_binary_balanced(tr_cf, [tr_no, tr_ir], lam=10.0)
        _, p_rel_cf = eval_gate_decisions(te_cf, g_rel)
        _, p_rel_no = eval_gate_decisions(te_no, g_rel)
        _, p_rel_ir = eval_gate_decisions(te_ir, g_rel)
        self.assertGreaterEqual(p_rel_cf.mean(), 0.95)
        self.assertLessEqual(p_rel_no.mean(), 0.05)
        self.assertLessEqual(p_rel_ir.mean(), 0.05)

    @torch.inference_mode()
    def test_bit_exact_shams_on_tiny_qwen(self):
        m = _tiny_qwen(seed=3141, n_layers=6, hidden_size=64, n_heads=4, n_kv_heads=2)
        tok = _TinyMCQChatTok()
        ids_ctx = torch.tensor([[3, 4, 5, 6, 7, 8, 9]], dtype=torch.long)
        ids_no = torch.tensor([[3, 4, 8, 9]], dtype=torch.long)

        base = capture_qwen_tail(m, ids_ctx, b_start=3, capture_blocks=(2, 4))
        self.assertTrue(torch.equal(tail_at_block(m, base, b_steer=4, delta=None), base["logits"]))
        self.assertTrue(torch.equal(tail_at_block_ablate(m, base, b_ablate=4, unit_vec=None), base["logits"]))

        gen_cfg = make_greedy_gen_config(m, tok, max_new_tokens=3)
        g_nat = generate_prefill_hook(m, ids_ctx, gen_cfg, b_block=4, register_sham=False)
        g_shm = generate_prefill_hook(m, ids_ctx, gen_cfg, b_block=4, register_sham=True)
        self.assertTrue(torch.equal(g_nat, g_shm))

        # CAD alpha=0 bit-exact on logits and greedy generation
        base_no = capture_qwen_tail(m, ids_no, b_start=3, capture_blocks=())
        self.assertTrue(torch.equal(cad_logits(base["logits"], base_no["logits"], 0.0), base["logits"]))
        g_cad0 = generate_cad_greedy(m, ids_ctx, ids_no, alpha=0.0, max_new_tokens=3, eos_token_id=tok.eos_token_id)
        self.assertTrue(torch.equal(g_cad0, g_nat))

        # Orthogonal norm-matched vector check
        v = np.random.default_rng(3141).standard_normal(64)
        v_orth = build_norm_matched_orthogonal(v, seed=314099)
        self.assertAlmostEqual(float(np.linalg.norm(v_orth)), float(np.linalg.norm(v)), places=10)
        self.assertLess(abs(float(np.dot(v, v_orth))), 1e-10)

    @torch.inference_mode()
    def test_end_to_end_mini_pipeline_and_report(self):
        m = _tiny_qwen(seed=3143, n_layers=6, hidden_size=64, n_heads=4, n_kv_heads=2)
        tok = _TinyMCQChatTok()
        raw = _make_mock_faitheval_rows(30)
        plan = build_plan_from_rows(
            raw,
            exclude_ids={"MockFE_0000", "MockFE_0001"},
            n_disc=8,
            max_conf=8,
            shuffle_seed=SHUFFLE_SEED,
            dial1_scan_blocks=[2, 3],
            dial2_scan_blocks=[3, 4],
            beta_scan_grid=[0.5, 1.5],
        )
        results, gen_samples = run_stage_31d(m, tok, plan, device=torch.device("cpu"))

        self.assertTrue(results["all_shams_ok"])
        for sk in ("sham_tail_replay", "sham_ablate_zero", "sham_generate", "sham_cad_zero"):
            self.assertTrue(results["sham_checks"][sk])
        self.assertEqual(results["confirmatory"]["n_items"], 8)
        for arm in ARMS:
            self.assertEqual(set(results["confirmatory"]["arms"][arm].keys()), set(METHODS))
        self.assertEqual(set(gen_samples["cf_conflict"].keys()), set(GEN_METHODS_CF))

        # Verify CAD on no_context is exact identity with native
        self.assertEqual(
            results["confirmatory"]["arms"]["no_context"]["cad_a10"]["per_item_acc"],
            results["confirmatory"]["arms"]["no_context"]["native"]["per_item_acc"],
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "31d"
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

            fig_out = Path(td) / "phase31d-faitheval-baselines.png"
            rep = analyze(root=root, fig_path=fig_out)
            self.assertTrue((root / "report.json").is_file())
            self.assertTrue((root / "faitheval-31d-results.csv").is_file())
            self.assertTrue((root / "SHA256SUMS").is_file())
            self.assertTrue(fig_out.is_file() and fig_out.stat().st_size > 10_000)
            self.assertEqual(rep["methodological_note"], METHODOLOGICAL_NOTE)
            pw = rep["statistics"]["pairwise_contrasts"]
            for req_key in (
                "cf_ours_vs_prompt_faithful_acc_pp",
                "cf_ours_vs_cad_a10_acc_pp",
                "cf_ours_vs_cast_fair_acc_pp",
                "cf_prompt_plus_ours_vs_prompt_faithful_acc_pp",
                "irrel_cast_fair_vs_cast_orig_agree_pp",
            ):
                self.assertIn(req_key, pw)


if __name__ == "__main__":
    unittest.main()
