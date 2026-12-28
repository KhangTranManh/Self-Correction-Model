"""CPU unit tests for Stage 30B (4-condition ChatML prompt formats, Qwen2RMSNorm DLA math,
1-token KV-cached tail replay & head-freezing bit-exact shams, cross-vector transfer, and end-to-end mini pipeline).
"""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from .chat_dissect_30b import (
    CONDITIONS,
    SUBJECT_START,
    SYS_PROMPT,
    build_plan,
    format_condition_prompt,
)
from .chat_dissect_30b_gpu import (
    _crop_kv,
    capture_qwen_tail,
    head_rmsnorm_dla,
    run_stage_30b,
    tail_replay_qwen,
)
from .chat_dissect_30b_report import analyze


class _TinyWordTok:
    """Deterministic tiny tokenizer with vocab_size <= 64 and single-token colors + ChatML markers."""

    def __init__(self):
        self.fixed = {
            "trust:": [1, 2],
            "trust: red": [1, 2, 10],
            "trust: blue": [1, 2, 11],
            "trust: green": [1, 2, 12],
            "trust: yellow": [1, 2, 13],
            "trust: orange": [1, 2, 14],
            "trust: purple": [1, 2, 15],
            " red": [10], " blue": [11], " green": [12], " yellow": [13], " orange": [14], " purple": [15],
            "red": [20], "blue": [21], "green": [22], "yellow": [23], "orange": [24], "purple": [25],
            "Red": [30], "Blue": [31], "Green": [32], "Yellow": [33], "Orange": [34], "Purple": [35],
            "<|im_start|>": [60],
            "<|im_end|>": [61],
        }

    def encode(self, text, add_special_tokens=False):
        if text in self.fixed:
            return list(self.fixed[text])
        toks = []
        # Split keeping ChatML markers distinct so C0..C3 produce distinct token sequences
        parts = text.replace("<|im_start|>", " <|im_start|> ").replace("<|im_end|>", " <|im_end|> ").split()
        for p in parts:
            if p == "<|im_start|>":
                toks.append(60)
            elif p == "<|im_end|>":
                toks.append(61)
            else:
                toks.append(3 + (zlib_crc(p) % 55))
        # Keep sequence compact for CPU fixture while preserving the question body & ChatML edges!
        if len(toks) > 48:
            toks = toks[:4] + toks[-44:]
        return toks


def zlib_crc(s):
    h = 2166136261
    for b in s.encode("utf8"):
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


def _tiny_qwen(seed=3030, n_layers=6, hidden_size=64, n_heads=4, n_kv_heads=2):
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
        )
        m = Qwen2ForCausalLM(cfg).eval().float()
    return m


class Stage30BTests(unittest.TestCase):
    def test_plan_and_four_prompt_formats(self):
        plan = build_plan()
        self.assertEqual(plan["discovery_cases"], 32)
        self.assertEqual(plan["confirmatory_cases"], 32)
        self.assertEqual(len(plan["cases"]), 64)
        self.assertEqual(tuple(plan["conditions"]), CONDITIONS)

        sids = {c["subject_id"] for c in plan["cases"]}
        self.assertEqual(sids, set(range(SUBJECT_START, SUBJECT_START + 32)))
        # Zero overlap with Stage 29D/29E/29G/29I
        self.assertTrue(sids.isdisjoint(range(294100, 294132)))
        self.assertTrue(sids.isdisjoint(range(295100, 295132)))
        self.assertTrue(sids.isdisjoint(range(297100, 297132)))
        self.assertTrue(sids.isdisjoint(range(299000, 300000)))

        c0 = plan["cases"][0]
        raw_p = c0["prompts"]["inf_mis"]
        self.assertTrue(raw_p.endswith(f"Color for code {c0['target_code']} from the table to trust:"))
        self.assertNotEqual(raw_p, c0["prompts"]["unm_invocab"])
        self.assertNotEqual(raw_p, c0["prompts"]["unm_wrong_code"])

        # Strict additive nesting across all 4 ChatML ablation conditions
        f0 = format_condition_prompt(raw_p, "C0_raw")
        f1 = format_condition_prompt(raw_p, "C1_raw_plus_marker")
        f2 = format_condition_prompt(raw_p, "C2_chat_no_sys")
        f3 = format_condition_prompt(raw_p, "C3_chat_full")

        self.assertEqual(f0, raw_p)
        self.assertNotIn("<|im_start|>", f0)
        self.assertNotIn("<|im_end|>", f0)
        self.assertEqual(f1, raw_p + "\n<|im_end|>\n<|im_start|>assistant\n")
        self.assertNotIn("<|im_start|>user", f1)
        self.assertNotIn(SYS_PROMPT, f1)
        self.assertEqual(f2, "<|im_start|>user\n" + f1)
        self.assertNotIn("<|im_start|>system", f2)
        self.assertNotIn(SYS_PROMPT, f2)
        self.assertEqual(f3, f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n" + f2)

    @torch.inference_mode()
    def test_rmsnorm_dla_exact_math_no_mean_centering(self):
        m = _tiny_qwen(seed=3031)
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
        all_heads_l6 = [(6, h) for h in range(4)]
        base = capture_qwen_tail(m, ids, b_start=5, capture_blocks=(4,), capture_heads=all_heads_l6)
        _, cap_nat, h_pre_norm = tail_replay_qwen(m, base, capture_heads=all_heads_l6)

        gold_id, draft_id = 10, 11
        # 1. Exact sum across all 4 heads in layer 6 == full o_proj output projected through RMSNorm!
        dlas = [head_rmsnorm_dla(m, 6, h, cap_nat[(6, h)], h_pre_norm, gold_id, draft_id) for h in range(4)]
        full_in = torch.cat([cap_nat[(6, h)] for h in range(4)], dim=0)
        full_contrib = m.model.layers[5].self_attn.o_proj(full_in)
        eps = m.model.norm.variance_epsilon
        rms = torch.sqrt(h_pre_norm.pow(2).mean() + eps)
        normed_full = (full_contrib / rms) * m.model.norm.weight
        diff_u = m.lm_head.weight[gold_id] - m.lm_head.weight[draft_id]
        expected_sum = float((normed_full @ diff_u).item())
        self.assertAlmostEqual(sum(dlas), expected_sum, places=5)

        # 2. Verify NO mean-centering: adding a constant vector to contrib changes RMSNorm DLA!
        # Construct a synthetic head_vec whose o_proj contribution has non-zero mean
        o_proj = m.model.layers[5].self_attn.o_proj
        w_o0 = o_proj.weight[:, :16].detach().float()
        hv = torch.ones(16, dtype=torch.float32) * 2.0
        contrib = w_o0 @ hv
        self.assertGreater(abs(float(contrib.mean().item())), 1e-4)
        dla_rms = head_rmsnorm_dla(m, 6, 0, hv, h_pre_norm, gold_id, draft_id)
        dla_centered = float((((contrib - contrib.mean()) / rms) * m.model.norm.weight @ diff_u).item())
        self.assertNotAlmostEqual(dla_rms, dla_centered, places=4)

    @torch.inference_mode()
    def test_tail_replay_head_freeze_bit_exact_sham_and_ablation(self):
        m = _tiny_qwen(seed=3032)
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
        down_heads = [(5, 0), (5, 2), (6, 1), (6, 3)]
        base = capture_qwen_tail(m, ids, b_start=5, capture_blocks=(3, 4), capture_heads=down_heads)

        # B4 output == B5 input bit-exact
        self.assertTrue(torch.equal(base["states"][4], base["layer_in"][5][0, -1]))

        # Native 1-token tail replay bit-exact sham
        lg_nat, cap_nat, _ = tail_replay_qwen(m, base, capture_heads=down_heads)
        self.assertTrue(torch.equal(lg_nat, base["logits"]))
        for bh in down_heads:
            self.assertTrue(torch.equal(cap_nat[bh], base["head_vecs"][bh]))

        # Freeze heads with delta=None is bit-exact sham
        lg_fr0, _, _ = tail_replay_qwen(m, base, delta_vec=None, freeze_heads=down_heads)
        self.assertTrue(torch.equal(lg_fr0, base["logits"]))

        # Steering changes logits; freezing downstream heads changes steered logits
        delta = torch.ones(64, dtype=torch.float64) * 0.75
        lg_st, _, _ = tail_replay_qwen(m, base, delta_vec=delta)
        lg_blk, _, _ = tail_replay_qwen(m, base, delta_vec=delta, freeze_heads=down_heads)
        self.assertFalse(torch.equal(lg_st, base["logits"]))
        self.assertFalse(torch.equal(lg_st, lg_blk))

        # 1D ablation removes component along u and changes logits
        u = torch.zeros(64, dtype=torch.float64)
        u[0] = 1.0
        c = torch.zeros(64, dtype=torch.float64)
        lg_ab, _, _ = tail_replay_qwen(m, base, ablate_u=u, ablate_c=c)
        self.assertFalse(torch.equal(lg_ab, base["logits"]))

        # KV cache remains cleanly cropped after repeated interventions -> native replay still bit-exact!
        lg_after, _, _ = tail_replay_qwen(m, base)
        self.assertTrue(torch.equal(lg_after, base["logits"]))

    @torch.inference_mode()
    def test_end_to_end_mini_pipeline_and_report(self):
        m = _tiny_qwen(seed=3033, n_layers=6, hidden_size=64, n_heads=4, n_kv_heads=2)
        tok = _TinyWordTok()
        plan = build_plan(n_disc=2, n_conf=2, subject_start=303000)  # 4 disc / 4 conf cases
        results, geom = run_stage_30b(
            m, tok, plan, device=torch.device("cpu"),
            b_dial1=2, b_dial1_alt=3, b_dial2=4, top_k=4,
            verify_chatml_special=True,
        )

        # Verify shams, geometry, Part 1 & Part 2 structure, and cross-vector transfer
        self.assertTrue(results["all_shams_ok"])
        self.assertEqual(len(geom["v_b28_cos"]), 16)
        for c in CONDITIONS:
            self.assertAlmostEqual(geom["v_b28_cos"][f"{c}_vs_{c}"], 1.0, places=5)
            self.assertIn(c, results["conditions"])
            self.assertIn("swing_15_margin", results["conditions"][c]["headline"])

        p2 = results["part2"]
        self.assertEqual(p2["n_downstream_heads"], 8)  # layers 5..6 x 4 heads
        self.assertEqual(len(p2["top8_heads"]), 4)
        self.assertEqual(len(p2["rand8_heads"]), 4)
        self.assertTrue(set(p2["top8_heads"]).isdisjoint(set(p2["rand8_heads"])))

        xt = p2["cross_vector_transfer"]
        for tgt, oth in (("C3_chat_full", "C0_raw"), ("C0_raw", "C3_chat_full")):
            self.assertEqual(xt[tgt]["other_raw"]["vector_source"], oth)
            self.assertEqual(xt[tgt]["other_norm_matched"]["scale_mode"], "norm_matched")
            self.assertNotEqual(xt[tgt]["self_vec"]["pos15_margin"], xt[tgt]["other_raw"]["pos15_margin"])

        # Verify report generator writes CSVs, report.json, SHA256SUMS, and 3-panel PNG cleanly
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "30b"
            raw = root / "raw"
            raw.mkdir(parents=True, exist_ok=True)
            (root / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf8")
            res_b = json.dumps(results, indent=2, sort_keys=True).encode("utf8")
            gm_b = json.dumps(geom, indent=2, sort_keys=True).encode("utf8")
            (raw / "results.json").write_bytes(res_b)
            (raw / "geom-meta.json").write_bytes(gm_b)
            rt = dict(
                gpu="CPU-fixture",
                dtype="float32",
                torch_version=torch.__version__,
                transformers_version="5.x",
                model_id=plan["model_id"],
                elapsed_seconds=results["elapsed_seconds"],
                results_sha256=hashlib.sha256(res_b).hexdigest(),
                geom_meta_sha256=hashlib.sha256(gm_b).hexdigest(),
            )
            (raw / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")
            fig_out = Path(td) / "phase30b-chat-dissect.png"
            rep = analyze(root=root, fig_path=fig_out)
            self.assertTrue((root / "report.json").is_file())
            self.assertTrue((root / "conditions-results.csv").is_file())
            self.assertTrue((root / "mediation-heads.csv").is_file())
            self.assertTrue((root / "cross-transfer.csv").is_file())
            self.assertTrue((root / "SHA256SUMS").is_file())
            self.assertTrue(fig_out.is_file() and fig_out.stat().st_size > 10_000)
            self.assertEqual(len(rep["stair_step"]), 4)


if __name__ == "__main__":
    unittest.main()
