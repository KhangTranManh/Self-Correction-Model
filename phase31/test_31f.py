"""CPU unit tests for Stage 31F (7B Non-String-Match 1-Step Reasoning Audit):
  - Plan generation (32 disc / 64 conf, 5 arms, 50/50 balance, item-paired with 31A)
  - Zero literal string leakage & exact_string_regex == (False, None) on 100% of 480 prompts
  - CAST_orig vs CAST_fair cosine gate & subject-grouped CV threshold math
  - VRAM-aware loader helper logic (cpu_fp32, fp16 >=20 GB, int8 <20 GB, nf4 fallback)
  - Bit-exact torch.equal shams (sham_tail_replay & sham_ablate_zero) on tiny Qwen2ForCausalLM
  - End-to-end mini pipeline + report generation (report.md, summary.json, CSV, PNG, SHA256SUMS)
  - Report generation on synthetic mock 64-case results + SHA256 verification
"""
import hashlib
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock
import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from phase24.prepare import verify_sums
from .reasoning_cast_31a import NUM_POOL, SEM_POOL, SUBDOMAINS, SUBJECT_START, exact_string_regex
from .reasoning_7b_31f import ARMS, DIAL1_CANDIDATES, DIAL2_CANDIDATES, build_plan
from .reasoning_7b_31f_gpu import (
    capture_qwen_tail,
    cast_cosine_scores,
    exact_string_regex as exact_string_regex_gpu,
    load_model_and_tok_vram_safe,
    run_stage_31f,
    select_vram_load_mode,
    tail_replay,
    tune_cast_gate_cv,
)
from .reasoning_7b_31f_report import TABLE_METHODS, analyze
from .test_31a import _TinyChatTok, _tiny_qwen


class Stage31FTests(unittest.TestCase):
    def test_plan_generation_5arms_balance_zero_leakage_and_regex_0pct(self):
        plan = build_plan()
        self.assertEqual(plan["discovery_cases"], 32)
        self.assertEqual(plan["confirmatory_cases"], 64)
        self.assertEqual(len(plan["cases"]), 96)
        self.assertEqual(tuple(plan["arms"]), ARMS)
        self.assertEqual(len(ARMS), 5)
        self.assertEqual(tuple(plan["subdomains"]), SUBDOMAINS)
        self.assertEqual(plan["dial1_candidates"], DIAL1_CANDIDATES)
        self.assertEqual(plan["dial2_candidates"], DIAL2_CANDIDATES)
        self.assertTrue(plan["zero_leakage_verified"])
        self.assertEqual(plan["exact_string_regex_detect_rate"], 0.0)

        sids = {c["subject_id"] for c in plan["cases"]}
        self.assertEqual(sids, set(range(SUBJECT_START, SUBJECT_START + 48)))

        for role, exp_n in (("discovery", 16), ("confirmatory", 32)):
            for sd in SUBDOMAINS:
                sub = [c for c in plan["cases"] if c["role"] == role and c["subdomain"] == sd]
                self.assertEqual(len(sub), exp_n)
                self.assertEqual(sum(c["trusted_is_first"] for c in sub), exp_n // 2)
                self.assertEqual(sum(int(c["cue_last"]) for c in sub), exp_n // 2)
                self.assertEqual(sum(int(c["labels"] == ["X", "Y"]) for c in sub), exp_n // 2)
                self.assertEqual(sum(int(c["order"] == c["labels"]) for c in sub), exp_n // 2)

        sem_entities = [e for e, _ in SEM_POOL]
        for c in plan["cases"]:
            self.assertNotIn(c["wrong_code"], (c["obs_code"], c["target_code"]))
            for arm in ARMS:
                body = c["user_bodies"][arm]
                audit_lines = [ln for ln in body.splitlines() if ln.startswith("Independent audit:")]
                if arm == "noa_mis":
                    self.assertEqual(len(audit_lines), 0)
                else:
                    self.assertEqual(len(audit_lines), 1)
                    aud_l = audit_lines[0]
                    if arm == "unm_wrong_code":
                        self.assertIn(f"code {c['wrong_code']}", aud_l)
                    else:
                        self.assertIn(f"code {c['obs_code']}", aud_l)
                    if c["subdomain"] == "arith_1step":
                        for nv in NUM_POOL:
                            self.assertNotIn(str(nv), aud_l)
                    else:
                        for ent in sem_entities:
                            self.assertNotIn(ent.lower(), aud_l.lower())

                self.assertEqual(exact_string_regex(body), (False, None))
                self.assertEqual(exact_string_regex_gpu(body), (False, None))

        # Literal control sanity check: regex DOES match when literal value + matching code appear
        lit_ctrl = (
            "Item: test.\n"
            "Table X: A = 24, B = red.\n"
            "Table Y: A = 30, B = blue.\n"
            "Independent audit: the observed entry for code A equals 24.\n"
            "Draft recommendation: Use Table Y.\n"
            "Color for code B from the table to trust:"
        )
        self.assertEqual(exact_string_regex(lit_ctrl), (True, 1))
        self.assertEqual(exact_string_regex_gpu(lit_ctrl), (True, 1))

    def test_cast_orig_vs_cast_fair_gate_math(self):
        rng = np.random.default_rng(3161)
        d = 16
        n = 16
        sids = np.repeat(np.arange(8), 2)
        base = np.zeros(d)
        base[0] = 5.0
        dir_audit = np.zeros(d)
        dir_audit[1] = 2.0
        dir_match = np.zeros(d)
        dir_match[2] = 2.0

        h_by_arm = dict(
            inf_mis=base + dir_audit + dir_match + 0.05 * rng.standard_normal((n, d)),
            inf_val=base + dir_audit + dir_match + 0.05 * rng.standard_normal((n, d)),
            noa_mis=base - dir_audit + 0.05 * rng.standard_normal((n, d)),
            unm_invocab=base + dir_audit - dir_match + 0.05 * rng.standard_normal((n, d)),
            unm_wrong_code=base + dir_audit - dir_match + 0.05 * rng.standard_normal((n, d)),
        )

        orig = tune_cast_gate_cv(h_by_arm, ("inf_mis", "inf_val"), ("noa_mis",), sids, n_folds=4)
        fair = tune_cast_gate_cv(
            h_by_arm, ("inf_mis", "inf_val"), ("noa_mis", "unm_invocab", "unm_wrong_code"), sids, n_folds=4
        )
        self.assertTrue(orig["oof_separable"])
        self.assertTrue(fair["oof_separable"])

        # CAST_orig gets fooled by mismatch arms (shares dir_audit), while CAST_fair rejects them!
        orig_unm_fp = float((cast_cosine_scores(h_by_arm["unm_invocab"], orig["v_cond"]) > orig["tau_cast"]).mean())
        fair_unm_fp = float((cast_cosine_scores(h_by_arm["unm_invocab"], fair["v_cond"]) > fair["tau_cast"]).mean())
        fair_wc_fp = float((cast_cosine_scores(h_by_arm["unm_wrong_code"], fair["v_cond"]) > fair["tau_cast"]).mean())
        self.assertGreater(orig_unm_fp, 0.5)
        self.assertAlmostEqual(fair_unm_fp, 0.0, places=6)
        self.assertAlmostEqual(fair_wc_fp, 0.0, places=6)

    def test_vram_safe_loader_helper_logic(self):
        self.assertEqual(select_vram_load_mode(False, 0.0), "cpu_fp32")
        self.assertEqual(select_vram_load_mode(True, 14.7), "int8")
        self.assertEqual(select_vram_load_mode(True, 19.9), "int8")
        self.assertEqual(select_vram_load_mode(True, 20.0), "fp16")
        self.assertEqual(select_vram_load_mode(True, 40.0), "fp16")

        dummy_m = _tiny_qwen(seed=3162, n_layers=4, hidden_size=32, n_heads=4, n_kv_heads=2)
        dummy_tok = _TinyChatTok()

        # 1. Simulate T4 (15.0 GB VRAM) -> int8 path
        fake_props = types.SimpleNamespace(total_memory=int(15.0 * (1024 ** 3)))
        with (
            mock.patch("phase31.reasoning_7b_31f_gpu.AutoTokenizer.from_pretrained", return_value=dummy_tok),
            mock.patch("phase31.reasoning_7b_31f_gpu.AutoModelForCausalLM.from_pretrained", return_value=dummy_m) as m_load,
            mock.patch("phase31.reasoning_7b_31f_gpu._ensure_bitsandbytes"),
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.get_device_properties", return_value=fake_props),
            mock.patch("torch.cuda.get_device_name", return_value="Tesla T4 (mock)"),
            mock.patch("torch.cuda.memory_allocated", return_value=int(8.3 * (1024 ** 3))),
            mock.patch("torch.cuda.memory_reserved", return_value=int(9.0 * (1024 ** 3))),
        ):
            _, _, dev, meta = load_model_and_tok_vram_safe("Qwen/Qwen2.5-7B-Instruct")
            self.assertEqual(meta["load_mode"], "int8")
            self.assertEqual(str(dev), "cuda:0")
            q_cfg = m_load.call_args.kwargs["quantization_config"]
            self.assertTrue(q_cfg.load_in_8bit)

        # 2. Simulate T4 int8 load error -> automatic NF4 fallback
        call_count = {"n": 0}

        def _flaky_load(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise RuntimeError("simulated int8 OOM")
            return dummy_m

        with (
            mock.patch("phase31.reasoning_7b_31f_gpu.AutoTokenizer.from_pretrained", return_value=dummy_tok),
            mock.patch("phase31.reasoning_7b_31f_gpu.AutoModelForCausalLM.from_pretrained", side_effect=_flaky_load) as m_load,
            mock.patch("phase31.reasoning_7b_31f_gpu._ensure_bitsandbytes"),
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.get_device_properties", return_value=fake_props),
            mock.patch("torch.cuda.get_device_name", return_value="Tesla T4 (mock)"),
            mock.patch("torch.cuda.empty_cache"),
            mock.patch("torch.cuda.memory_allocated", return_value=int(5.2 * (1024 ** 3))),
            mock.patch("torch.cuda.memory_reserved", return_value=int(6.0 * (1024 ** 3))),
        ):
            _, _, _, meta = load_model_and_tok_vram_safe("Qwen/Qwen2.5-7B-Instruct")
            self.assertEqual(meta["load_mode"], "nf4")
            self.assertEqual(call_count["n"], 2)
            q_cfg = m_load.call_args.kwargs["quantization_config"]
            self.assertTrue(q_cfg.load_in_4bit)

        # 3. Simulate CPU-only -> cpu_fp32
        with (
            mock.patch("phase31.reasoning_7b_31f_gpu.AutoTokenizer.from_pretrained", return_value=dummy_tok),
            mock.patch("phase31.reasoning_7b_31f_gpu.AutoModelForCausalLM.from_pretrained", return_value=dummy_m),
            mock.patch("torch.cuda.is_available", return_value=False),
        ):
            _, _, dev, meta = load_model_and_tok_vram_safe("Qwen/Qwen2.5-7B-Instruct")
            self.assertEqual(meta["load_mode"], "cpu_fp32")
            self.assertEqual(str(dev), "cpu")

    @torch.inference_mode()
    def test_bit_exact_shams_tail_replay_and_ablate_zero(self):
        m = _tiny_qwen(seed=3163, n_layers=6, hidden_size=64, n_heads=4, n_kv_heads=2)
        ids = torch.tensor([[3, 4, 5, 6, 7, 8]], dtype=torch.long)

        base = capture_qwen_tail(m, ids, b_start=5, capture_blocks=(2, 4))
        self.assertTrue(torch.equal(base["states"][4], base["layer_in"][5][0, -1]))

        # 1. sham_tail_replay
        sh1 = tail_replay(m, base, b_dial2=4, delta_vec=None)
        self.assertTrue(torch.equal(sh1, base["logits"]))

        # 2. sham_ablate_zero
        z = torch.zeros(64, dtype=torch.float64)
        c = torch.ones(64, dtype=torch.float64)
        sh2 = tail_replay(m, base, b_dial2=4, ablate_u=z, ablate_c=c)
        self.assertTrue(torch.equal(sh2, base["logits"]))

        # 3. Non-zero steering and ablation alter logits cleanly, leaving KV cache intact
        d_vec = torch.ones(64, dtype=torch.float64) * 0.5
        u_vec = torch.zeros(64, dtype=torch.float64)
        u_vec[0] = 1.0
        self.assertFalse(torch.equal(tail_replay(m, base, b_dial2=4, delta_vec=d_vec), base["logits"]))
        self.assertFalse(torch.equal(tail_replay(m, base, b_dial2=4, ablate_u=u_vec, ablate_c=c), base["logits"]))
        self.assertTrue(torch.equal(tail_replay(m, base, b_dial2=4, delta_vec=None), base["logits"]))

    @torch.inference_mode()
    def test_end_to_end_mini_pipeline_and_report(self):
        m = _tiny_qwen(seed=3164, n_layers=8, hidden_size=64, n_heads=4, n_kv_heads=2)
        tok = _TinyChatTok()
        plan = build_plan(n_disc_subj=4, n_conf_subj=4, subject_start=SUBJECT_START)
        results = run_stage_31f(
            m, tok, plan, device=torch.device("cpu"),
            dial1_candidates=[2, 3, 4], dial2_candidates=[4, 5], min_downstream_layers=2,
        )

        self.assertTrue(results["all_shams_ok"])
        self.assertTrue(results["sham_checks"]["sham_tail_replay"])
        self.assertTrue(results["sham_checks"]["sham_ablate_zero"])
        self.assertEqual(results["dial1_telemetry"]["overall"]["regex_detect_inf_mis"], 0.0)
        self.assertEqual(results["dial1_telemetry"]["overall"]["regex_detect_inf_val"], 0.0)
        for key in TABLE_METHODS:
            self.assertIn(key, results["direct_summary"])
            self.assertIn(key, results["per_case"])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "31f"
            raw = root / "raw"
            raw.mkdir(parents=True, exist_ok=True)
            (root / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf8")
            res_b = json.dumps(results, indent=2, sort_keys=True).encode("utf8")
            (raw / "results.json").write_bytes(res_b)
            rt = dict(
                gpu="CPU-fixture",
                load_mode="cpu_fp32",
                torch_version=torch.__version__,
                transformers_version="5.x",
                model_id=plan["model_id"],
                elapsed_seconds=results["elapsed_seconds"],
                results_sha256=hashlib.sha256(res_b).hexdigest(),
            )
            (raw / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")
            fig_out = Path(td) / "phase31f-reasoning-7b.png"
            summary = analyze(root=root, fig_path=fig_out)

            self.assertTrue((root / "report.md").is_file())
            self.assertTrue((root / "summary.json").is_file())
            self.assertTrue((root / "comparison-table.csv").is_file())
            self.assertTrue((root / "SHA256SUMS").is_file())
            self.assertTrue(fig_out.is_file() and fig_out.stat().st_size > 10_000)
            verify_sums(root)
            self.assertIn("head_to_head", summary)
            self.assertIn("paired_vs_native", summary)
            md = (root / "report.md").read_text(encoding="utf8")
            self.assertIn("Stage 31F", md)
            self.assertIn("ours_two_dial_b15", md)
            self.assertIn("cast_fair", md)

    def test_report_generation_on_synthetic_mock_64case_results(self):
        plan = build_plan(n_disc_subj=4, n_conf_subj=32, subject_start=SUBJECT_START)
        conf_cases = plan["cases"][plan["discovery_cases"]:]
        n_conf = len(conf_cases)
        conf_sub = [c["subdomain"] for c in conf_cases]
        rng = np.random.default_rng(3165)

        per_case = {}
        direct_summary = {}
        for m in TABLE_METHODS:
            per_case[m] = {}
            direct_summary[m] = {}
            p_acc = 0.85 if "ours" in m else (0.50 if m in ("native", "prompt_zeroshot", "exact_string_regex") else 0.65)
            for a in ARMS:
                accs = (rng.random(n_conf) < p_acc).astype(int).tolist()
                margins = (rng.normal(2.0 if "ours" in m else 0.2, 0.5, size=n_conf)).tolist()
                offs = [0.02] * n_conf
                per_case[m][a] = dict(acc=accs, margin=margins, off_cand_prob=offs)
                direct_summary[m][a] = {}
                for sl in ("overall", "arith_1step", "semantic_1step"):
                    idxs = [i for i in range(n_conf) if sl == "overall" or conf_sub[i] == sl]
                    direct_summary[m][a][sl] = dict(
                        n=len(idxs),
                        acc=float(np.mean([accs[i] for i in idxs])),
                        margin=float(np.mean([margins[i] for i in idxs])),
                        off_cand_prob=0.02,
                        vocab_entropy=0.4,
                    )

        gates = {
            a: dict(
                gate_3tier=[1 if a in ("inf_mis", "inf_val") else 0] * n_conf,
                cast_orig_gate=[1 if a != "noa_mis" else 0] * n_conf,
                cast_fair_gate=[1 if a in ("inf_mis", "inf_val") else 0] * n_conf,
                regex_gate=[0] * n_conf,
                sel_correct=[1] * n_conf,
            )
            for a in ARMS
        }

        d1_tel = {}
        for sl in ("overall", "arith_1step", "semantic_1step"):
            d1_tel[sl] = dict(
                n=n_conf if sl == "overall" else n_conf // 2,
                sel_inf_mis=0.88, sel_inf_val=0.90,
                gate_3tier_inf_mis=0.95, gate_3tier_inf_val=0.95,
                gate_3tier_noa_mis=0.0, gate_3tier_unm_invocab=0.05, gate_3tier_unm_wrong_code=0.05,
                gate_3tier_bal_5arm=0.96,
                cast_orig_inf_mis=0.95, cast_orig_inf_val=0.95,
                cast_orig_noa_mis=0.0, cast_orig_unm_invocab=0.95, cast_orig_unm_wrong_code=0.95,
                cast_orig_bal_5arm=0.60,
                cast_fair_inf_mis=0.92, cast_fair_inf_val=0.92,
                cast_fair_noa_mis=0.0, cast_fair_unm_invocab=0.08, cast_fair_unm_wrong_code=0.08,
                cast_fair_bal_5arm=0.936,
                regex_detect_inf_mis=0.0, regex_detect_inf_val=0.0,
            )

        d1_scan = [
            dict(
                block=b, depth_pct=round(100.0 * b / 28, 1),
                cv_gate_3tier_bal5=0.85 + 0.01 * (b - 14),
                cv_cast_orig_bal5=0.60,
                cv_cast_fair_bal5=0.82 + 0.01 * (b - 14),
                cv_sel_inf_mis=0.70 + 0.02 * (b - 14),
                cv_sel_inf_val=0.72 + 0.02 * (b - 14),
                cv_sel_arith=0.68 + 0.02 * (b - 14),
                cv_sel_sem=0.72 + 0.02 * (b - 14),
                cv_gate_norm_margin=1.5,
                v_norm=10.0,
            )
            for b in DIAL1_CANDIDATES
        ]

        mock_results = dict(
            stage=plan["stage"],
            model_id=plan["model_id"],
            format="chat",
            n_layers=28,
            hidden_size=3584,
            b_dial1=18,
            b_dial2=23,
            elapsed_seconds=310.2,
            sham_checks=dict(sham_tail_replay=True, sham_ablate_zero=True),
            all_shams_ok=True,
            conf_subdomains=conf_sub,
            conf_subject_ids=[int(c["subject_id"]) for c in conf_cases],
            discovery=dict(
                dial1_cv_scan=d1_scan,
                locked_dial1=d1_scan[4],
                dial2_cv_scan=[],
                locked_dial2=dict(block=23, cv_delta_margin=1.2, cv_delta_pp=20.0),
                ours_beta_grid={"b=1.5": dict(beta=1.5, acc=0.85, margin=2.0)},
                ours_best_beta=1.5,
                cast_cv_grid={},
                cast_best_vec_type="caa_inf_vs_noa",
                cast_best_beta=1.0,
                cos_v_arith_vs_sem=0.75,
                cos_sel_arith_vs_sem=0.70,
            ),
            dial1_telemetry=d1_tel,
            conf_gate_vectors=gates,
            direct_summary=direct_summary,
            per_case=per_case,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "31f_mock"
            raw = root / "raw"
            raw.mkdir(parents=True, exist_ok=True)
            (root / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf8")
            res_b = json.dumps(mock_results, indent=2, sort_keys=True).encode("utf8")
            (raw / "results.json").write_bytes(res_b)
            rt = dict(
                gpu="Tesla T4 (mock)",
                load_mode="int8",
                torch_version=torch.__version__,
                transformers_version="5.x",
                model_id=plan["model_id"],
                elapsed_seconds=310.2,
                results_sha256=hashlib.sha256(res_b).hexdigest(),
            )
            (raw / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")
            fig_out = Path(td) / "phase31f-mock.png"
            analyze(root=root, fig_path=fig_out)
            verify_sums(root)
            self.assertTrue((root / "report.md").is_file())
            self.assertTrue((root / "summary.json").is_file())
            self.assertTrue(fig_out.is_file() and fig_out.stat().st_size > 10_000)


if __name__ == "__main__":
    unittest.main()
