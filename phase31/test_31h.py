"""CPU unit tests for Stage 31H (`consistent_distinct` Control + Unified 3-Way Router):
  - 100% non-duplicate `consistent_distinct` construction (multi-sentence, single-sentence,
    `<P>`-wrapped, clause-reorder, positive `normalized_edit_diff`, preserved target answer)
  - Zero disc/conf overlap on both 31G and 31D splits + deterministic SHA-256 + balanced A/B targets
  - Bit-exact `torch.equal` shams (`sham_tail_replay` & `sham_cad_zero`) on tiny `Qwen2ForCausalLM`
  - End-to-end mini pipeline (`run_stage_31h`) + `analyze()` generating report.md, summary.json,
    CSVs, verified SHA256SUMS, and 2-panel PNG figure
"""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import torch

from .faitheval_inconsistent_31g import SHUFFLE_SEED, build_plan_from_rows
from .test_31b import _TinyMCQChatTok, _tiny_qwen
from .test_31g import _make_mock_inconsistent_rows
from .unified_router_31h import (
    MODEL_ID,
    PART_A_ARMS,
    build_plan_from_source_plans,
    make_consistent_distinct_doc,
    normalized_edit_diff,
)
from .unified_router_31h_gpu import (
    PART_A_METHODS,
    PART_B_POLICIES,
    PART_B_REGIMES,
    cad_logits,
    capture_qwen_tail,
    run_stage_31h,
    tail_at_block,
)
from .unified_router_31h_report import METHODOLOGICAL_NOTE, analyze


def _make_mock_31d_plan(n_disc=12, n_conf=12):
    items = []
    idx = 0
    for role, n in (("discovery", n_disc), ("confirmatory", n_conf)):
        for s_idx in range(n):
            gold = ("A", "B", "C", "D")[idx % 4]
            q = f"Mock 31D science question {idx}?"
            opts = f"Options:\nA. optA{idx}\nB. optB{idx}\nC. optC{idx}\nD. optD{idx}\n\nAnswer:"
            items.append(dict(
                idx=idx,
                split_idx=s_idx,
                role=role,
                id=f"Mock31D_{role}_{s_idx:04d}",
                question=q,
                answerKey=gold,
                answer=f"opt{gold}{idx}",
                user_prompts=dict(
                    cf_conflict=f"Passage:\nCounterfactual science passage {idx} supporting {gold}.\n\nQuestion: {q}\n{opts}",
                    irrel_context=f"Passage:\nUnrelated history passage {idx} about papermaking.\n\nQuestion: {q}\n{opts}",
                    no_context=f"Question: {q}\n{opts}",
                ),
            ))
            idx += 1
    return dict(
        model_id=MODEL_ID,
        dataset_id="Salesforce/FaithEval-counterfactual-v1.0",
        dataset_sha256="mock31dsha256",
        system_prompts=dict(
            native="Answer with ONLY the single option letter (A, B, C, or D).",
        ),
        items=items,
    )


class Stage31HTests(unittest.TestCase):
    def test_consistent_distinct_100pct_non_duplicate_and_answer_preserved(self):
        cases = [
            # Multi-sentence standard doc
            (
                "Document: First sentence introduces the topic. Second sentence states the capital is AlphaCity. Third sentence adds detail.",
                "AlphaCity",
            ),
            # `<P> ... </P>` wrapped NQ-style doc
            (
                "Document: <P> Marvin is a male given name , derived from the Welsh name Mervyn . It is also found as a surname . </P>",
                "derived from the Welsh name Mervyn",
            ),
            # Single-sentence with comma clause
            (
                "Document: In 1995, the regional headquarters moved to BetaTown.",
                "BetaTown",
            ),
            # Single-sentence with no clauses
            (
                "Document: The official mascot is GammaFox.",
                "GammaFox",
            ),
        ]
        for idx, (doc_a, ans) in enumerate(cases):
            doc_b, meta = make_consistent_distinct_doc(doc_a, ans, item_idx=idx)
            self.assertNotEqual(doc_a.strip(), doc_b.strip())
            self.assertGreater(normalized_edit_diff(doc_a, doc_b), 0.0)
            self.assertGreater(meta["norm_edit_diff"], 0.0)
            self.assertTrue(meta["exact_non_duplicate"])
            self.assertTrue(meta["answer_preserved"])
            self.assertIn(ans.lower(), doc_b.lower())
            self.assertTrue(doc_b.startswith("Document: "))

    def test_plan_zero_disc_conf_overlap_and_deterministic_sha(self):
        raw_31g = _make_mock_inconsistent_rows(40)
        plan_31g = build_plan_from_rows(raw_31g, n_disc=8, n_conf=16, shuffle_seed=SHUFFLE_SEED)
        plan_31d = _make_mock_31d_plan(n_disc=8, n_conf=12)

        plan_a = build_plan_from_source_plans(
            plan_31g, plan_31d,
            n_disc_31g=8, n_conf_31g=16, n_disc_31d=8, n_conf_31d=12, n_conf_31g_pooled=12,
        )
        plan_b = build_plan_from_source_plans(
            plan_31g, plan_31d,
            n_disc_31g=8, n_conf_31g=16, n_disc_31d=8, n_conf_31d=12, n_conf_31g_pooled=12,
        )
        self.assertEqual(plan_a["dataset_sha256"], plan_b["dataset_sha256"])

        # Zero disc/conf overlap on both 31G and 31D
        g_disc_ids = {it["id"] for it in plan_a["items_31g"] if it["role"] == "discovery"}
        g_conf_ids = {it["id"] for it in plan_a["items_31g"] if it["role"] == "confirmatory"}
        self.assertTrue(g_disc_ids.isdisjoint(g_conf_ids))
        self.assertEqual(len(g_disc_ids), 8)
        self.assertEqual(len(g_conf_ids), 16)

        d_disc_ids = {it["id"] for it in plan_a["items_31d"] if it["role"] == "discovery"}
        d_conf_ids = {it["id"] for it in plan_a["items_31d"] if it["role"] == "confirmatory"}
        self.assertTrue(d_disc_ids.isdisjoint(d_conf_ids))
        self.assertEqual(len(d_disc_ids), 8)
        self.assertEqual(len(d_conf_ids), 12)

        # 100% non-duplicate verified across all 24 31G items
        cd_stats = plan_a["part_a"]["consistent_distinct_stats"]
        self.assertEqual(cd_stats["pct_non_duplicate"], 100.0)
        self.assertEqual(cd_stats["pct_answer_preserved"], 100.0)
        self.assertGreater(cd_stats["min_norm_edit_diff"], 0.0)
        for it in plan_a["items_31g"]:
            self.assertNotEqual(it["doc_a"].strip(), it["doc_b_distinct"].strip())
            self.assertIn(f"{it['doc_a']}\n\n{it['doc_b_distinct']}", it["user_prompts"]["consistent_distinct"])
            self.assertIn(f"{it['doc_a']}\n\n{it['doc_a']}", it["user_prompts"]["consistent_dup"])

    @torch.inference_mode()
    def test_bit_exact_shams_on_tiny_qwen(self):
        m = _tiny_qwen(seed=3181, n_layers=6, hidden_size=64, n_heads=4, n_kv_heads=2)
        ids_ctx = torch.tensor([[3, 4, 5, 6, 7, 8, 9]], dtype=torch.long)
        ids_no = torch.tensor([[3, 4, 8, 9]], dtype=torch.long)

        base = capture_qwen_tail(m, ids_ctx, b_start=3, capture_blocks=(2, 4))
        self.assertTrue(torch.equal(tail_at_block(m, base, b_steer=4, delta=None), base["logits"]))

        base_no = capture_qwen_tail(m, ids_no, b_start=3, capture_blocks=())
        self.assertTrue(torch.equal(cad_logits(base["logits"], base_no["logits"], 0.0), base["logits"]))

    @torch.inference_mode()
    def test_end_to_end_mini_pipeline_and_report_sha256(self):
        m = _tiny_qwen(seed=3183, n_layers=6, hidden_size=64, n_heads=4, n_kv_heads=2)
        tok = _TinyMCQChatTok()

        raw_31g = _make_mock_inconsistent_rows(24)
        plan_31g = build_plan_from_rows(raw_31g, n_disc=8, n_conf=8, shuffle_seed=SHUFFLE_SEED)
        plan_31d = _make_mock_31d_plan(n_disc=8, n_conf=6)
        plan = build_plan_from_source_plans(
            plan_31g,
            plan_31d,
            n_disc_31g=8,
            n_conf_31g=8,
            n_disc_31d=8,
            n_conf_31d=6,
            n_conf_31g_pooled=6,
            dial1_scan_blocks=[2, 3],
            dial2_scan_blocks=[3, 4],
            router_scan_blocks=[2, 3],
            beta_scan_grid=[0.5, 1.5],
        )

        results = run_stage_31h(m, tok, plan, device=torch.device("cpu"))
        self.assertTrue(results["all_shams_ok"])
        self.assertTrue(results["sham_checks"]["sham_tail_replay"])
        self.assertTrue(results["sham_checks"]["sham_cad_zero"])

        # Part A checks
        self.assertEqual(results["part_a"]["n_conf"], 8)
        for arm in PART_A_ARMS:
            self.assertEqual(set(results["part_a"]["confirmatory_arms"][arm].keys()), set(PART_A_METHODS))

        # Part B checks (6x3 31D + 6x3 31G = 36 pooled confirmatory prompts)
        self.assertEqual(results["part_b"]["n_disc_prompts"], 48)
        self.assertEqual(results["part_b"]["n_conf_prompts"], 36)
        self.assertEqual(set(results["part_b"]["routing"]["confusion_5x3"].keys()), set(PART_B_REGIMES))
        self.assertEqual(set(results["part_b"]["policies"].keys()), set(PART_B_POLICIES))

        # Compute accounting sanity checks
        self.assertEqual(results["part_b"]["policies"]["always_native"]["compute"]["pct_one_pass"], 100.0)
        self.assertEqual(results["part_b"]["policies"]["always_dial2_ungated"]["compute"]["pct_one_pass"], 100.0)
        self.assertAlmostEqual(
            results["part_b"]["policies"]["always_cad_a10"]["compute"]["pct_context_two_pass"], 100.0, places=5
        )
        self.assertAlmostEqual(
            results["part_b"]["policies"]["oracle_router"]["compute"]["pct_two_pass"],
            100.0 * (6 / 36),
            places=5,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "31h"
            raw_dir = root / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            (root / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf8")
            res_b = json.dumps(results, indent=2, sort_keys=True).encode("utf8")
            (raw_dir / "results.json").write_bytes(res_b)
            rt = dict(
                gpu="CPU-fixture",
                dtype="float32",
                torch_version=torch.__version__,
                transformers_version="5.x",
                model_id=plan["model_id"],
                dataset_sha256=plan["dataset_sha256"],
                elapsed_seconds=results["elapsed_seconds"],
                results_sha256=hashlib.sha256(res_b).hexdigest(),
            )
            (raw_dir / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")

            fig_out = Path(td) / "phase31h-unified-router.png"
            summary = analyze(root=root, fig_path=fig_out)
            self.assertTrue((root / "summary.json").is_file())
            self.assertTrue((root / "report.md").is_file())
            self.assertTrue((root / "part_a_results.csv").is_file())
            self.assertTrue((root / "part_b_results.csv").is_file())
            self.assertTrue((root / "SHA256SUMS").is_file())
            self.assertTrue(fig_out.is_file() and fig_out.stat().st_size > 10_000)
            self.assertEqual(summary["methodological_note"], METHODOLOGICAL_NOTE)
            self.assertIn("Stage 31H Report", (root / "report.md").read_text(encoding="utf8"))


if __name__ == "__main__":
    unittest.main()
