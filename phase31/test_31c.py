"""CPU unit tests for Stage 31C:
  1. Plan structure, locked Pythia Top-7 & Qwen Top-8 head sets, and strict subject disjointness
  2. Direct verification of HuggingFace GPTNeoXAttention interleaved QKV layout
     ([B, T, n_heads, 3, head_size]) on a real GPTNeoXForCausalLM fixture
  3. All 5 bit-exact torch.equal shams + non-trivial steered Q/K/V/Out mediation effects on Pythia
  4. Qwen2 GQA Q/K/V slicing, KV-head tracking, all 5 bit-exact shams + non-trivial steered effects
  5. End-to-end mini dual-model pipeline (Qwen + Pythia) -> report.json, qkv-mediation.csv,
     SHA256SUMS, and 2-panel PNG figure.
"""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, Qwen2Config, Qwen2ForCausalLM

from .qkv_mediation_31c import (
    EXPECTED_PYTHIA_TOP7,
    EXPECTED_QWEN_TOP8,
    N_CONF_SUBJ,
    N_DISC_SUBJ,
    SUBJECT_START,
    build_plan,
    format_qwen_chat_prompt,
)
from .qkv_mediation_31c_gpu import (
    INTERVENTIONS,
    capture_pythia_tail,
    capture_qwen_tail,
    run_stage_31c_pythia,
    run_stage_31c_qwen,
    tail_replay_pythia,
    tail_replay_qwen,
)
from .qkv_mediation_31c_report import analyze


def _fnv1a(s):
    h = 2166136261
    for b in s.encode("utf8"):
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


class _TinyWordTok:
    """Deterministic tiny tokenizer with vocab_size <= 64, single-token colors & ChatML markers."""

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
        parts = text.replace("<|im_start|>", " <|im_start|> ").replace("<|im_end|>", " <|im_end|> ").split()
        for p in parts:
            if p == "<|im_start|>":
                toks.append(60)
            elif p == "<|im_end|>":
                toks.append(61)
            else:
                toks.append(3 + (_fnv1a(p) % 55))
        if len(toks) > 40:
            toks = toks[:4] + toks[-36:]
        return toks


def _tiny_pythia(seed=3130, n_layers=6, hidden_size=64, n_heads=4):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        cfg = GPTNeoXConfig(
            vocab_size=64,
            hidden_size=hidden_size,
            intermediate_size=hidden_size * 2,
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            max_position_embeddings=64,
            use_parallel_residual=True,
        )
        m = GPTNeoXForCausalLM(cfg).eval().float()
    return m


def _tiny_qwen(seed=3131, n_layers=6, hidden_size=64, n_heads=8, n_kv_heads=2):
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


class Stage31CTests(unittest.TestCase):
    def test_plan_structure_and_disjointness(self):
        plan = build_plan()
        self.assertEqual(plan["discovery_subjects"], N_DISC_SUBJ)
        self.assertEqual(plan["confirmatory_subjects"], N_CONF_SUBJ)
        self.assertEqual(plan["discovery_cases"], 24)
        self.assertEqual(plan["confirmatory_cases"], 128)
        self.assertEqual(len(plan["cases"]), 152)

        sids = {c["subject_id"] for c in plan["cases"]}
        self.assertEqual(sids, set(range(SUBJECT_START, SUBJECT_START + 76)))
        # Zero overlap with prior phases (29I, 30B, 30C, 30D, etc.)
        self.assertTrue(sids.isdisjoint(range(299000, 300000)))
        self.assertTrue(sids.isdisjoint(range(303000, 306000)))

        # Verify locked downstream heads match Stage 28D & Stage 30B exactly
        self.assertEqual(tuple(plan["pythia"]["top_heads"]), EXPECTED_PYTHIA_TOP7)
        self.assertEqual(tuple(plan["qwen"]["top_heads"]), EXPECTED_QWEN_TOP8)
        self.assertEqual(len(plan["pythia"]["rand_heads"]), 7)
        self.assertEqual(len(plan["qwen"]["rand_heads"]), 8)
        self.assertTrue(set(plan["pythia"]["top_heads"]).isdisjoint(set(plan["pythia"]["rand_heads"])))
        self.assertTrue(set(plan["qwen"]["top_heads"]).isdisjoint(set(plan["qwen"]["rand_heads"])))
        self.assertTrue(all(b >= 15 for b, _ in plan["pythia"]["rand_coords"]))
        self.assertTrue(all(b >= 29 for b, _ in plan["qwen"]["rand_coords"]))

        # Verify pairing of confirmatory cases (2 consecutive directions per subject)
        conf = plan["cases"][24:]
        for k in range(0, len(conf), 2):
            self.assertEqual(conf[k]["subject_id"], conf[k + 1]["subject_id"])
            self.assertEqual(conf[k]["trusted_is_first"] + conf[k + 1]["trusted_is_first"], 1)
            self.assertIn("inf_mis", conf[k]["prompts"])

        chat_p = format_qwen_chat_prompt(conf[0]["prompts"]["inf_mis"])
        self.assertTrue(chat_p.startswith("<|im_start|>system\n"))
        self.assertTrue(chat_p.endswith("<|im_start|>assistant\n"))

    @torch.inference_mode()
    def test_gpt_neox_interleaved_qkv_slicing_exact(self):
        """Directly verify against HF GPTNeoXAttention's own QKV chunking that
        `out.view(B, T, n_heads, 3, head_size)` indexes Q (0), K (1), V (2) bit-exact."""
        m = _tiny_pythia(seed=3132, n_layers=4, hidden_size=64, n_heads=4)
        attn = m.gpt_neox.layers[2].attention
        n_heads = m.config.num_attention_heads
        head_size = m.config.hidden_size // n_heads
        self.assertEqual(attn.head_size, head_size)

        x = torch.randn(1, 5, 64)
        raw_qkv = attn.query_key_value(x)

        # Exact HF GPTNeoXAttention.forward decomposition:
        hf_qkv = raw_qkv.view(1, 5, -1, 3 * head_size).transpose(1, 2)
        hf_q, hf_k, hf_v = hf_qkv.chunk(3, dim=-1)  # each [1, n_heads, 5, head_size]

        # Our Stage 31C interleaved view:
        our_qkv = raw_qkv.view(1, 5, n_heads, 3, head_size)
        for h in range(n_heads):
            self.assertTrue(torch.equal(our_qkv[0, -1, h, 0, :], hf_q[0, h, -1, :]))
            self.assertTrue(torch.equal(our_qkv[0, -1, h, 1, :], hf_k[0, h, -1, :]))
            self.assertTrue(torch.equal(our_qkv[0, -1, h, 2, :], hf_v[0, h, -1, :]))

        # Verify mutating ONLY comp=0 (Q) of head 2 leaves K, V, and all other heads bit-exact unchanged!
        for comp_idx, target_name in ((0, "Q"), (1, "K"), (2, "V")):
            y = raw_qkv.clone()
            yv = y.view(1, 5, n_heads, 3, head_size)
            yv[0, -1, 2, comp_idx, :] += 3.5
            q2, k2, v2 = y.view(1, 5, -1, 3 * head_size).transpose(1, 2).chunk(3, dim=-1)
            for h in range(n_heads):
                if h == 2 and target_name == "Q":
                    self.assertFalse(torch.equal(q2[0, h, -1, :], hf_q[0, h, -1, :]))
                else:
                    self.assertTrue(torch.equal(q2[0, h, -1, :], hf_q[0, h, -1, :]))
                if h == 2 and target_name == "K":
                    self.assertFalse(torch.equal(k2[0, h, -1, :], hf_k[0, h, -1, :]))
                else:
                    self.assertTrue(torch.equal(k2[0, h, -1, :], hf_k[0, h, -1, :]))
                if h == 2 and target_name == "V":
                    self.assertFalse(torch.equal(v2[0, h, -1, :], hf_v[0, h, -1, :]))
                else:
                    self.assertTrue(torch.equal(v2[0, h, -1, :], hf_v[0, h, -1, :]))

    @torch.inference_mode()
    def test_pythia_qkv_shams_and_steered_effects(self):
        m = _tiny_pythia(seed=3133, n_layers=6, hidden_size=64, n_heads=4)
        ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7]], dtype=torch.long)
        top_heads = [(5, 0), (5, 2), (6, 1)]
        rand_heads = [(5, 1), (6, 0), (6, 3)]
        all_heads = sorted(set(top_heads) | set(rand_heads))

        base = capture_pythia_tail(m, ids, b_start=5, capture_blocks=(3, 4), capture_heads=all_heads)
        self.assertTrue(torch.equal(base["states"][4], base["layer_in"][5][0, -1]))

        # All 5 bit-exact shams (delta=None)
        self.assertTrue(torch.equal(tail_replay_pythia(m, base), base["logits"]))
        for mode in ("out", "Q", "K", "V"):
            lg_sh = tail_replay_pythia(m, base, delta_vec=None, freeze_heads=top_heads, freeze_mode=mode)
            self.assertTrue(torch.equal(lg_sh, base["logits"]), f"Pythia {mode} zero-delta sham failed!")

        # Non-trivial steered pass: freeze_Q_top MUST change logits relative to steer!
        delta = torch.linspace(-1.0, 1.0, 64, dtype=torch.float64) * 2.5
        lg_st = tail_replay_pythia(m, base, delta_vec=delta)
        lg_out = tail_replay_pythia(m, base, delta_vec=delta, freeze_heads=top_heads, freeze_mode="out")
        lg_q = tail_replay_pythia(m, base, delta_vec=delta, freeze_heads=top_heads, freeze_mode="Q")
        lg_k = tail_replay_pythia(m, base, delta_vec=delta, freeze_heads=top_heads, freeze_mode="K")
        lg_v = tail_replay_pythia(m, base, delta_vec=delta, freeze_heads=top_heads, freeze_mode="V")

        self.assertFalse(torch.equal(lg_st, base["logits"]))
        self.assertFalse(torch.equal(lg_out, lg_st))
        self.assertFalse(torch.equal(lg_q, lg_st))
        self.assertFalse(torch.equal(lg_k, lg_st))
        self.assertFalse(torch.equal(lg_v, lg_st))
        self.assertFalse(torch.equal(lg_q, lg_k))
        self.assertFalse(torch.equal(lg_q, lg_v))
        self.assertFalse(torch.equal(lg_q, lg_out))

        # 1D ablation changes logits
        u = torch.zeros(64, dtype=torch.float64)
        u[0] = 1.0
        lg_ab = tail_replay_pythia(m, base, ablate_u=u, ablate_c=torch.zeros(64, dtype=torch.float64))
        self.assertFalse(torch.equal(lg_ab, base["logits"]))

        # KV cache remains cleanly cropped after all replays
        self.assertTrue(torch.equal(tail_replay_pythia(m, base), base["logits"]))

    @torch.inference_mode()
    def test_qwen_gqa_qkv_shams_and_steered_effects(self):
        m = _tiny_qwen(seed=3134, n_layers=6, hidden_size=64, n_heads=8, n_kv_heads=2)
        ids = torch.tensor([[60, 4, 5, 6, 7, 61, 60]], dtype=torch.long)
        # gqa_group = 8 // 2 = 4 -> heads (5, 0), (5, 1) map to KV0; (6, 5) maps to KV1
        top_heads = [(5, 0), (5, 1), (6, 5)]
        rand_heads = [(5, 4), (6, 0), (6, 2)]
        all_heads = sorted(set(top_heads) | set(rand_heads))

        base = capture_qwen_tail(m, ids, b_start=5, capture_blocks=(3, 4), capture_heads=all_heads)
        self.assertTrue(torch.equal(base["states"][4], base["layer_in"][5][0, -1]))
        # Verify KV cache keys captured only the relevant KV heads
        self.assertIn((5, 0), base["k_vecs"])
        self.assertIn((6, 1), base["k_vecs"])

        # All 5 bit-exact shams (delta=None)
        self.assertTrue(torch.equal(tail_replay_qwen(m, base), base["logits"]))
        for mode in ("out", "Q", "K", "V"):
            lg_sh = tail_replay_qwen(m, base, delta_vec=None, freeze_heads=top_heads, freeze_mode=mode)
            self.assertTrue(torch.equal(lg_sh, base["logits"]), f"Qwen {mode} zero-delta sham failed!")

        # Non-trivial steered pass: freeze_Q_top MUST change logits relative to steer!
        delta = torch.linspace(-1.0, 1.0, 64, dtype=torch.float64) * 2.5
        lg_st = tail_replay_qwen(m, base, delta_vec=delta)
        lg_out = tail_replay_qwen(m, base, delta_vec=delta, freeze_heads=top_heads, freeze_mode="out")
        lg_q = tail_replay_qwen(m, base, delta_vec=delta, freeze_heads=top_heads, freeze_mode="Q")
        lg_k = tail_replay_qwen(m, base, delta_vec=delta, freeze_heads=top_heads, freeze_mode="K")
        lg_v = tail_replay_qwen(m, base, delta_vec=delta, freeze_heads=top_heads, freeze_mode="V")

        self.assertFalse(torch.equal(lg_st, base["logits"]))
        self.assertFalse(torch.equal(lg_out, lg_st))
        self.assertFalse(torch.equal(lg_q, lg_st))
        self.assertFalse(torch.equal(lg_k, lg_st))
        self.assertFalse(torch.equal(lg_v, lg_st))
        self.assertFalse(torch.equal(lg_q, lg_k))
        self.assertFalse(torch.equal(lg_q, lg_v))

        # KV cache remains cleanly cropped after all replays
        self.assertTrue(torch.equal(tail_replay_qwen(m, base), base["logits"]))

    @torch.inference_mode()
    def test_end_to_end_mini_pipeline_and_report(self):
        tok = _TinyWordTok()
        m_qwen = _tiny_qwen(seed=3135, n_layers=6, hidden_size=64, n_heads=8, n_kv_heads=2)
        m_pythia = _tiny_pythia(seed=3136, n_layers=6, hidden_size=64, n_heads=4)
        plan = build_plan(n_disc_subj=2, n_conf_subj=4, subject_start=313000)

        q_top = [(5, 0), (5, 2), (6, 5)]
        q_rand = [(5, 4), (6, 0), (6, 2)]
        p_top = [(5, 0), (5, 2), (6, 1)]
        p_rand = [(5, 1), (6, 0), (6, 3)]

        q_res = run_stage_31c_qwen(
            m_qwen, tok, plan, device=torch.device("cpu"),
            b_dial1=3, b_dial2=4,
            top_coords=q_top, rand_coords=q_rand,
            top_names=[f"B{b}H{h}" for b, h in q_top],
            rand_names=[f"B{b}H{h}" for b, h in q_rand],
        )
        p_res = run_stage_31c_pythia(
            m_pythia, tok, plan, device=torch.device("cpu"),
            b_dial1=3, b_dial2=4,
            top_coords=p_top, rand_coords=p_rand,
            top_names=[f"B{b}H{h}" for b, h in p_top],
            rand_names=[f"B{b}H{h}" for b, h in p_rand],
        )

        self.assertTrue(q_res["all_shams_ok"])
        self.assertTrue(p_res["all_shams_ok"])
        self.assertEqual(q_res["arch_info"]["gqa_group_size"], 4)
        self.assertEqual(q_res["arch_info"]["qwen_kv_heads_touched"], ["B5KV0", "B6KV1"])
        self.assertEqual(p_res["arch_info"]["architecture"], "MHA")

        results = dict(
            stage=plan["stage"],
            interventions=list(INTERVENTIONS),
            models=dict(pythia=p_res, qwen=q_res),
            all_shams_ok=True,
            elapsed_seconds=1.0,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "31c"
            raw = root / "raw"
            raw.mkdir(parents=True, exist_ok=True)
            (root / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf8")
            res_b = json.dumps(results, indent=2, sort_keys=True).encode("utf8")
            (raw / "results.json").write_bytes(res_b)
            rt = dict(
                gpu="CPU-fixture",
                dtype="float32",
                torch_version=torch.__version__,
                transformers_version="5.x",
                elapsed_seconds=1.0,
                pythia_elapsed_seconds=0.5,
                qwen_elapsed_seconds=0.5,
                results_sha256=hashlib.sha256(res_b).hexdigest(),
            )
            (raw / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")
            fig_out = Path(td) / "phase31c-qkv-mediation.png"

            rep = analyze(root=root, fig_path=fig_out)
            self.assertTrue((root / "report.json").is_file())
            self.assertTrue((root / "qkv-mediation.csv").is_file())
            self.assertTrue((root / "SHA256SUMS").is_file())
            self.assertTrue(fig_out.is_file() and fig_out.stat().st_size > 10_000)
            self.assertIn("qwen_gqa_info", rep)
            self.assertEqual(rep["qwen_gqa_info"]["qwen_kv_heads_touched"], ["B5KV0", "B6KV1"])

            for mkey in ("pythia", "qwen"):
                mc = rep["models"][mkey]["conditions"]
                self.assertEqual(set(mc.keys()), set(INTERVENTIONS))
                for k in INTERVENTIONS:
                    self.assertGreaterEqual(mc[k]["delta_margin_p"], 0.0)
                    self.assertLessEqual(mc[k]["delta_margin_p"], 1.0)
                self.assertIn("mediation_pct_ci", mc["freeze_Q_top"])
                self.assertIn("freeze_Q_top_vs_freeze_Q_rand", rep["models"][mkey]["contrasts"])


if __name__ == "__main__":
    unittest.main()
