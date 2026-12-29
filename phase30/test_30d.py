"""CPU unit tests for Stage 30D (7B-scale prompt balance & disjointness, quantization-safe
`o_proj(masked)` Qwen2RMSNorm DLA equivalence to matrix-slice DLA, bit-exact tail replay &
head-freezing shams on tiny Qwen2ForCausalLM, and end-to-end mini pipeline + report/figure).
"""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import torch
import torch.nn as nn
from transformers import Qwen2Config, Qwen2ForCausalLM

from .scale_7b_30d import (
    ARMS,
    SUBJECT_START,
    SYS_PROMPT,
    build_plan,
    format_chat_prompt,
)
from .scale_7b_30d_gpu import (
    block_heads_rmsnorm_dla,
    capture_qwen_tail,
    head_rmsnorm_dla,
    run_stage_30d,
    tail_replay_qwen,
)
from .scale_7b_30d_report import analyze


class _TinyWordTok:
    """Deterministic tiny tokenizer with vocab_size <= 64, single-token colors, and ChatML markers."""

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
            " Red": [40], " Blue": [41], " Green": [42], " Yellow": [43], " Orange": [44], " Purple": [45],
            "<|im_start|>": [60],
            "<|im_end|>": [61],
        }

    def encode(self, text, add_special_tokens=False):
        if text in self.fixed:
            return list(self.fixed[text])
        toks = []
        parts = text.replace("<|im_start|>", " <|im_start|> ").replace("<|im_end|>", " <|im_end|> ").split()
        for p in parts:
            if p == "<|im_start|>":
                toks.append(60)
            elif p == "<|im_end|>":
                toks.append(61)
            else:
                toks.append(3 + (_fnv1a(p) % 55))
        if len(toks) > 48:
            toks = toks[:4] + toks[-44:]
        return toks


def _fnv1a(s):
    h = 2166136261
    for b in s.encode("utf8"):
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


def _tiny_qwen(seed=3050, n_layers=6, hidden_size=64, n_heads=4, n_kv_heads=2):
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


class _MockQuantizedLinear(nn.Module):
    """Simulates a bitsandbytes Linear8bitLt/Linear4bit module whose `.weight` is non-floating int8,
    so direct `o_proj.weight[:, sl]` indexing would fail or be wrong, while `o_proj(x)` is exact.
    """

    def __init__(self, real_linear):
        super().__init__()
        self._real = real_linear
        self.register_buffer("weight", torch.zeros_like(real_linear.weight, dtype=torch.int8))
        self.bias = real_linear.bias

    def forward(self, x):
        return self._real(x)


class Stage30DTests(unittest.TestCase):
    def test_plan_balance_and_disjointness(self):
        plan = build_plan()
        self.assertEqual(plan["discovery_cases"], 32)
        self.assertEqual(plan["confirmatory_cases"], 32)
        self.assertEqual(len(plan["cases"]), 64)
        self.assertEqual(tuple(plan["arms"]), ARMS)

        sids = {c["subject_id"] for c in plan["cases"]}
        self.assertEqual(sids, set(range(SUBJECT_START, SUBJECT_START + 32)))
        # Strictly disjoint from Phases 29D/29E/29G/29I and Stages 30A/30B/30C
        for rng_other in (
            range(294100, 294132),
            range(295100, 295132),
            range(297100, 297132),
            range(299000, 300000),
            range(301000, 301028),
            range(302000, 302020),
            range(303000, 303032),
            range(304000, 304028),
        ):
            self.assertTrue(sids.isdisjoint(rng_other))

        disc = plan["cases"][:32]
        conf = plan["cases"][32:]
        self.assertEqual(sum(c["trusted_is_first"] for c in disc), 16)
        self.assertEqual(sum(c["trusted_is_first"] for c in conf), 16)
        self.assertTrue(all(c["role"] == "discovery" for c in disc))
        self.assertTrue(all(c["role"] == "confirmatory" for c in conf))

        c0 = disc[0]
        raw_p = c0["prompts"]["inf_mis"]
        self.assertNotEqual(raw_p, c0["prompts"]["unm_invocab"])
        self.assertNotEqual(raw_p, c0["prompts"]["unm_wrong_code"])
        chat_p = format_chat_prompt(raw_p)
        self.assertEqual(
            chat_p,
            f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{raw_p}\n<|im_end|>\n<|im_start|>assistant\n",
        )

    @torch.inference_mode()
    def test_masked_o_proj_dla_equivalence_and_quantization_safety(self):
        m = _tiny_qwen(seed=3051)
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
        all_heads_l6 = [(6, h) for h in range(4)]
        base = capture_qwen_tail(m, ids, b_start=5, capture_blocks=(4,), capture_heads=all_heads_l6)
        _, cap_nat, h_pre_norm = tail_replay_qwen(m, base, capture_heads=all_heads_l6)

        gold_id, draft_id = 10, 11
        o_proj = m.model.layers[5].self_attn.o_proj
        hdim = 16
        eps = m.model.norm.variance_epsilon
        rms = torch.sqrt(h_pre_norm.pow(2).mean() + eps)
        diff_u = m.lm_head.weight[gold_id] - m.lm_head.weight[draft_id]

        # 1. Single-head o_proj(masked) DLA == direct matrix-slice DLA & batched DLA
        batched = block_heads_rmsnorm_dla(
            m, 6, {h: cap_nat[(6, h)] for h in range(4)}, h_pre_norm, gold_id, draft_id
        )
        dlas = []
        for h in range(4):
            sl = slice(h * hdim, (h + 1) * hdim)
            mat_contrib = o_proj.weight[:, sl].detach().float() @ cap_nat[(6, h)].float()
            mat_dla = float((((mat_contrib / rms) * m.model.norm.weight) @ diff_u).item())
            masked_dla = head_rmsnorm_dla(m, 6, h, cap_nat[(6, h)], h_pre_norm, gold_id, draft_id)
            self.assertAlmostEqual(masked_dla, mat_dla, places=5)
            self.assertAlmostEqual(batched[h], mat_dla, places=5)
            dlas.append(masked_dla)

        # 2. Sum across all 4 heads == full o_proj output through RMSNorm (NO mean centering!)
        full_in = torch.cat([cap_nat[(6, h)] for h in range(4)], dim=0)
        full_contrib = o_proj(full_in)
        expected_sum = float((((full_contrib / rms) * m.model.norm.weight) @ diff_u).item())
        self.assertAlmostEqual(sum(dlas), expected_sum, places=5)

        # 3. Quantization-safe check: replace o_proj with mock int8-weight module (and also test non-zero bias!)
        real_o = m.model.layers[5].self_attn.o_proj
        real_with_bias = nn.Linear(64, 64, bias=True).eval().float()
        real_with_bias.weight.data.copy_(real_o.weight.data)
        real_with_bias.bias.data.fill_(0.37)
        m.model.layers[5].self_attn.o_proj = _MockQuantizedLinear(real_with_bias)

        batched_q = block_heads_rmsnorm_dla(
            m, 6, {h: cap_nat[(6, h)] for h in range(4)}, h_pre_norm, gold_id, draft_id
        )
        for h in range(4):
            q_dla = head_rmsnorm_dla(m, 6, h, cap_nat[(6, h)], h_pre_norm, gold_id, draft_id)
            self.assertAlmostEqual(q_dla, dlas[h], places=5)
            self.assertAlmostEqual(batched_q[h], dlas[h], places=5)

    @torch.inference_mode()
    def test_tail_replay_head_freeze_bit_exact_shams_and_multidepth_cv(self):
        m = _tiny_qwen(seed=3052)
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
        down_heads = [(5, 0), (5, 2), (6, 1), (6, 3)]
        base = capture_qwen_tail(m, ids, b_start=4, capture_blocks=(3, 4), capture_heads=down_heads)

        # Native tail replay bit-exact sham at b_start=4 AND b_start_override=5, 6 (multi-depth Dial 2 CV!)
        for bs in (4, 5, 6):
            lg_nat, _, _ = tail_replay_qwen(m, base, b_start_override=bs)
            self.assertTrue(torch.equal(lg_nat, base["logits"]))

        # Freeze heads with delta=None is bit-exact sham
        lg_fr0, _, _ = tail_replay_qwen(m, base, delta_vec=None, freeze_heads=down_heads, b_start_override=5)
        self.assertTrue(torch.equal(lg_fr0, base["logits"]))

        # Steering changes logits; freezing downstream heads changes steered logits
        delta = torch.ones(64, dtype=torch.float64) * 0.75
        lg_st, _, _ = tail_replay_qwen(m, base, delta_vec=delta, b_start_override=5)
        lg_blk, _, _ = tail_replay_qwen(m, base, delta_vec=delta, freeze_heads=down_heads, b_start_override=5)
        self.assertFalse(torch.equal(lg_st, base["logits"]))
        self.assertFalse(torch.equal(lg_st, lg_blk))

        # 1D ablation changes logits
        u = torch.zeros(64, dtype=torch.float64)
        u[0] = 1.0
        c = torch.zeros(64, dtype=torch.float64)
        lg_ab, _, _ = tail_replay_qwen(m, base, ablate_u=u, ablate_c=c, b_start_override=5)
        self.assertFalse(torch.equal(lg_ab, base["logits"]))

        # KV cache remains cleanly cropped -> native replay still bit-exact!
        lg_after, _, _ = tail_replay_qwen(m, base)
        self.assertTrue(torch.equal(lg_after, base["logits"]))

    @torch.inference_mode()
    def test_end_to_end_mini_pipeline_and_report(self):
        m = _tiny_qwen(seed=3053, n_layers=6, hidden_size=64, n_heads=4, n_kv_heads=2)
        tok = _TinyWordTok()
        # 4 discovery subjects (8 cases, exercises full 4-fold subject CV) + 2 confirmatory subjects (4 cases)
        plan = build_plan(n_disc=4, n_conf=2, subject_start=SUBJECT_START)
        results = run_stage_30d(
            m, tok, plan, device=torch.device("cpu"),
            dial1_candidates=(2, 3),
            dial2_candidates=(2, 3, 4),
            min_downstream_layers=2,
            top_k=4,
            verify_chatml_special=True,
        )

        self.assertTrue(results["all_shams_ok"])
        self.assertEqual(len(results["discovery"]["loso_dial1_scan"]), 6)
        self.assertIn(results["b_dial1"], (2, 3))
        self.assertGreaterEqual(results["b_dial2"], results["b_dial1"])
        self.assertLessEqual(results["b_dial2"], 4)  # leaves >= 2 downstream layers

        med = results["confirmatory"]["mediation"]
        self.assertEqual(len(med["top8_heads"]), 4)
        self.assertEqual(len(med["rand8_heads"]), 4)
        self.assertTrue(set(med["top8_heads"]).isdisjoint(set(med["rand8_heads"])))

        # Verify report generator writes CSVs, report.json, SHA256SUMS, and 3-panel PNG cleanly
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "30d"
            raw = root / "raw"
            raw.mkdir(parents=True, exist_ok=True)
            (root / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf8")
            res_b = json.dumps(results, indent=2, sort_keys=True).encode("utf8")
            (raw / "results.json").write_bytes(res_b)
            rt = dict(
                gpu="CPU-fixture",
                load_mode="cpu_fp32",
                vram_total_gb=0.0,
                vram_allocated_gb=0.0,
                vram_reserved_gb=0.0,
                torch_version=torch.__version__,
                transformers_version="5.x",
                model_id=plan["model_id"],
                elapsed_seconds=results["elapsed_seconds"],
                results_sha256=hashlib.sha256(res_b).hexdigest(),
            )
            (raw / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")
            fig_out = Path(td) / "phase30d-scale-7b.png"
            rep = analyze(root=root, fig_path=fig_out)
            self.assertTrue((root / "report.json").is_file())
            self.assertTrue((root / "dose-response.csv").is_file())
            self.assertTrue((root / "mediation-heads.csv").is_file())
            self.assertTrue((root / "SHA256SUMS").is_file())
            self.assertTrue(fig_out.is_file() and fig_out.stat().st_size > 10_000)
            self.assertEqual(rep["headline"]["b_dial2"], results["b_dial2"])


if __name__ == "__main__":
    unittest.main()
