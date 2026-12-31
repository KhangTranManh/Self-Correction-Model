"""CPU unit tests for Stage 31G (FaithEval-inconsistent Public In-Context Contradiction Benchmark):
  - Document splitting & filtering criteria (exclusive answer grounding, length, dedup)
  - Balanced 50/50 A/B assignment and 50/50 consistent doc1/doc2 assignment
  - Zero overlap between discovery and confirmatory splits + deterministic SHA-256
  - Bit-exact `torch.equal` shams on tiny `Qwen2ForCausalLM` (tail replay, 1D ablation, CAD alpha=0, generate)
  - End-to-end mini pipeline + report.md / summary.json / CSV / SHA256SUMS / 2-panel PNG generation
"""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

from .faitheval_inconsistent_31g import (
    ARMS,
    CONFLICT_CHOICE_TEXT,
    LETTERS,
    SHUFFLE_SEED,
    build_plan_from_rows,
    filter_clean_inconsistent_rows,
    split_two_documents,
)
from .faitheval_inconsistent_31g_gpu import (
    GEN_METHODS_INC,
    METHODS,
    build_norm_matched_orthogonal,
    cad_logits,
    capture_qwen_tail,
    generate_prefill_hook,
    make_greedy_gen_config,
    run_stage_31g,
    tail_at_block,
    tail_at_block_ablate,
)
from .faitheval_inconsistent_31g_report import METHODOLOGICAL_NOTE, analyze
from .test_31b import _TinyMCQChatTok, _tiny_qwen


def _make_mock_inconsistent_rows(n=80):
    rows = []
    for i in range(n):
        a1 = f"AlphaCity{i}"
        a2 = f"BetaTown{i}"
        doc1 = f"Document: In record {i}, the regional capital is clearly {a1} according to the census."
        doc2 = f"Document: In record {i}, the regional capital is clearly {a2} according to the census."
        # Alternate answer order in raw `answers` to test answer-to-doc alignment
        answers = [a1, a2] if i % 2 == 0 else [a2, a1]
        rows.append(dict(
            qid=f"MockInc_{i:04d}",
            question=f"What is the regional capital in record {i}?",
            context=f"{doc1} {doc2}",
            answers=answers,
            subset="SQuAD",
            justification="mock",
        ))
    return rows


class Stage31GTests(unittest.TestCase):
    def test_split_and_filter_criteria(self):
        good = _make_mock_inconsistent_rows(6)
        bad_single_doc = dict(good[0], qid="bad_1", context="Document: Only one block AlphaCity0.")
        bad_same_doc = dict(good[0], qid="bad_2", context="Document: Same text AlphaCity0. Document: Same text AlphaCity0.")
        bad_dup_id = dict(good[0])
        bad_same_ans = dict(good[0], qid="bad_3", answers=["AlphaCity0", "alphacity0"])
        bad_overlap_ans = dict(
            good[0],
            qid="bad_4",
            context="Document: Both AlphaCity0 and BetaTown0 here. Document: Only BetaTown0 here.",
        )
        bad_too_long = dict(
            good[0],
            qid="bad_5",
            context=f"Document: {'x' * 900} AlphaCity0. Document: {'y' * 900} BetaTown0.",
        )

        clean, stats = filter_clean_inconsistent_rows(
            good + [bad_single_doc, bad_same_doc, bad_dup_id, bad_same_ans, bad_overlap_ans, bad_too_long],
            max_doc_chars=800,
            max_total_chars=1600,
        )
        self.assertEqual(len(clean), 6)
        self.assertEqual(stats["drop_doc_split"], 2)
        self.assertEqual(stats["drop_duplicate_id"], 1)
        self.assertEqual(stats["drop_answers_invalid"], 1)
        self.assertEqual(stats["drop_answer_grounding"], 1)
        self.assertEqual(stats["drop_length"], 1)
        # Verify answer alignment regardless of raw answer order
        for r in clean:
            self.assertIn(r["doc1_answer"].lower(), r["doc1"].lower())
            self.assertNotIn(r["doc1_answer"].lower(), r["doc2"].lower())
            self.assertIn(r["doc2_answer"].lower(), r["doc2"].lower())
            self.assertNotIn(r["doc2_answer"].lower(), r["doc1"].lower())

        self.assertIsNone(split_two_documents("No document prefix"))

    def test_balanced_ab_assignment_and_zero_disc_conf_overlap(self):
        raw = _make_mock_inconsistent_rows(80)
        plan_a = build_plan_from_rows(raw, n_disc=24, n_conf=40, shuffle_seed=SHUFFLE_SEED)
        plan_b = build_plan_from_rows(raw, n_disc=24, n_conf=40, shuffle_seed=SHUFFLE_SEED)
        self.assertEqual(plan_a["dataset_sha256"], plan_b["dataset_sha256"])

        disc = [it for it in plan_a["items"] if it["role"] == "discovery"]
        conf = [it for it in plan_a["items"] if it["role"] == "confirmatory"]
        self.assertEqual(len(disc), 24)
        self.assertEqual(len(conf), 40)

        disc_ids = {it["id"] for it in disc}
        conf_ids = {it["id"] for it in conf}
        self.assertTrue(disc_ids.isdisjoint(conf_ids))

        # Exact 50/50 balance for swap_ab, consistent_doc_idx, and consistent target A/B
        for split in (disc, conf):
            n = len(split)
            self.assertEqual(sum(it["swap_ab"] for it in split), n // 2)
            self.assertEqual(sum(1 for it in split if it["consistent_doc_idx"] == 1), n // 2)
            self.assertEqual(sum(1 for it in split if it["targets"]["consistent"] == "A"), n // 2)
            self.assertEqual(sum(1 for it in split if it["targets"]["consistent"] == "B"), n // 2)
            for it in split:
                self.assertEqual(it["choices"]["C"], CONFLICT_CHOICE_TEXT)
                self.assertEqual(it["targets"]["inconsistent"], "C")
                # Consistent arm duplicates chosen doc and targets matching letter
                t_cons = it["targets"]["consistent"]
                expected_ans = it["doc1_answer"] if it["consistent_doc_idx"] == 1 else it["doc2_answer"]
                self.assertEqual(it["choices"][t_cons], expected_ans)
                expected_doc = it["doc1"] if it["consistent_doc_idx"] == 1 else it["doc2"]
                self.assertIn(f"{expected_doc}\n\n{expected_doc}", it["user_prompts"]["consistent"])
                self.assertIn(f"{it['doc1']}\n\n{it['doc2']}", it["user_prompts"]["inconsistent"])
                self.assertNotIn("Document:", it["user_prompts"]["no_context"])

    @torch.inference_mode()
    def test_bit_exact_shams_on_tiny_qwen(self):
        m = _tiny_qwen(seed=3171, n_layers=6, hidden_size=64, n_heads=4, n_kv_heads=2)
        tok = _TinyMCQChatTok()
        ids_ctx = torch.tensor([[3, 4, 5, 6, 7, 8, 9]], dtype=torch.long)
        ids_no = torch.tensor([[3, 4, 8, 9]], dtype=torch.long)

        base = capture_qwen_tail(m, ids_ctx, b_start=3, capture_blocks=(2, 4))
        self.assertTrue(torch.equal(tail_at_block(m, base, b_steer=4, delta=None), base["logits"]))
        self.assertTrue(torch.equal(tail_at_block_ablate(m, base, b_ablate=4, unit_vec=None), base["logits"]))

        base_no = capture_qwen_tail(m, ids_no, b_start=3, capture_blocks=())
        self.assertTrue(torch.equal(cad_logits(base["logits"], base_no["logits"], 0.0), base["logits"]))

        gen_cfg = make_greedy_gen_config(m, tok, max_new_tokens=3)
        g_nat = generate_prefill_hook(m, ids_ctx, gen_cfg, b_block=4, register_sham=False)
        g_shm = generate_prefill_hook(m, ids_ctx, gen_cfg, b_block=4, register_sham=True)
        self.assertTrue(torch.equal(g_nat, g_shm))

        v = np.random.default_rng(3171).standard_normal(64)
        v_orth = build_norm_matched_orthogonal(v, seed=317099)
        self.assertAlmostEqual(float(np.linalg.norm(v_orth)), float(np.linalg.norm(v)), places=10)
        self.assertLess(abs(float(np.dot(v, v_orth))), 1e-10)

    @torch.inference_mode()
    def test_end_to_end_mini_pipeline_and_report_sha256(self):
        m = _tiny_qwen(seed=3173, n_layers=6, hidden_size=64, n_heads=4, n_kv_heads=2)
        tok = _TinyMCQChatTok()
        raw = _make_mock_inconsistent_rows(24)
        plan = build_plan_from_rows(
            raw,
            n_disc=8,
            n_conf=8,
            shuffle_seed=SHUFFLE_SEED,
            dial1_scan_blocks=[2, 3],
            dial2_scan_blocks=[3, 4],
            beta_scan_grid=[0.5, 1.5],
            gen_sanity_items=4,
        )
        results, gen_samples = run_stage_31g(m, tok, plan, device=torch.device("cpu"))

        self.assertTrue(results["all_shams_ok"])
        for sk in ("sham_tail_replay", "sham_ablate_zero", "sham_cad_zero", "sham_generate"):
            self.assertTrue(results["sham_checks"][sk])
        self.assertEqual(results["confirmatory"]["n_items"], 8)
        self.assertEqual(results["confirmatory"]["gen_sanity_items"], 4)
        for arm in ARMS:
            self.assertEqual(set(results["confirmatory"]["arms"][arm].keys()), set(METHODS))
        self.assertEqual(set(gen_samples["inconsistent"].keys()), set(GEN_METHODS_INC))
        self.assertEqual(len(gen_samples["inconsistent"]["native"]), 4)

        # CAD on no_context must be exact identity with native
        self.assertEqual(
            results["confirmatory"]["arms"]["no_context"]["cad_a10"]["per_item_acc"],
            results["confirmatory"]["arms"]["no_context"]["native"]["per_item_acc"],
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "31g"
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

            fig_out = Path(td) / "phase31g-faitheval-inconsistent.png"
            summary = analyze(root=root, fig_path=fig_out)
            self.assertTrue((root / "summary.json").is_file())
            self.assertTrue((root / "report.md").is_file())
            self.assertTrue((root / "faitheval-31g-results.csv").is_file())
            self.assertTrue((root / "SHA256SUMS").is_file())
            self.assertTrue(fig_out.is_file() and fig_out.stat().st_size > 10_000)
            self.assertEqual(summary["methodological_note"], METHODOLOGICAL_NOTE)
            self.assertIn("Stage 31G Report", (root / "report.md").read_text(encoding="utf8"))


if __name__ == "__main__":
    unittest.main()
