"""CPU unit tests for Stage 31I (`Qwen/Qwen2.5-3B-Instruct [chat]` All-Position
Full-Sequence Q / K / V / KV Mediation on Qwen2 GQA, `use_cache=False`):

  1. Plan integrity: 32 discovery subjects (`302000..302031`), 64 confirmatory
     subjects (`302100..302163`), exact 50/50 `trusted_is_first` balance, `C3_chat_full`
     ChatML formatting, and strict disjointness from prior phases.
  2. Exact `query_start_idx` computation on `C3_chat_full` prompts.
  3. All 7 bit-exact `torch.equal` shams on tiny GQA `Qwen2ForCausalLM`
     (`num_attention_heads=8, num_key_value_heads=2`, GQA group size 4):
       - wrapped attention (`mode=None`) == stock `Qwen2Attention.forward` (`max_abs_diff == 0.0`)
       - `fullseq_zero` == `native`
       - `steer=0` + `freeze_Out` == `native`
       - `steer=0` + `freeze_Q` == `native`
       - `steer=0` + `freeze_K` == `native`
       - `steer=0` + `freeze_V` == `native`
       - `steer=0` + `freeze_KV` == `native`
  4. Strict GQA per-head `K` and `V` isolation: freezing `K` (or `V`) of head `h=0`
     (in KV group 0, shared with Q heads `1, 2, 3`) changes ONLY head `0`'s
     `attn_output[:, :, 0, :]`, leaving heads `1, 2, 3` (same KV group!) and
     `4, 5, 6, 7` bit-exact (`torch.equal`) to the unfrozen steered pass!
  5. Non-zero logit changes for `freeze_K`, `freeze_V`, `freeze_KV`, `freeze_Q`,
     and `freeze_Out` under `R2_all_pos`, plus distinct steered logits across
     `R1_last`, `R2_all_pos`, and `R3_query_span`.
  6. End-to-end mini pipeline (`run_stage_31i_qwen`) -> `analyze()` -> verifies
     `report.md`, `summary.json`, `qkv-qwen-31i.csv`, `SHA256SUMS`, and PNG figure.
"""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import Qwen2Config, Qwen2ForCausalLM

from .qkv_qwen_31i import (
    CONDITIONS,
    CONF_SUBJECT_START,
    DISC_SUBJECT_START,
    N_CONF_SUBJ,
    N_DISC_SUBJ,
    REGIMES,
    build_plan,
)
from .qkv_qwen_31i_gpu import (
    capture_qwen_fullseq,
    compute_query_start_idx,
    fullseq_replay_qwen,
    patch_qwen_gqa_layers,
    run_stage_31i_qwen,
)
from .qkv_qwen_31i_report import analyze


def _fnv1a(s):
    h = 2166136261
    for b in s.encode("utf8"):
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


class _TinyWordTok:
    """Deterministic tiny tokenizer with vocab_size <= 64 and single-token colors."""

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
        }

    def encode(self, text, add_special_tokens=False):
        if text in self.fixed:
            return list(self.fixed[text])
        toks = []
        for p in text.split():
            toks.append(3 + (_fnv1a(p) % 55))
        return toks


def _tiny_qwen_gqa(seed=3190, n_layers=6, hidden_size=64, n_heads=8, n_kv_heads=2, max_pos=512, init_range=0.2):
    """Tiny Qwen2ForCausalLM with GQA (8 Q heads, 2 KV heads -> group size 4, head_dim=8)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        cfg = Qwen2Config(
            vocab_size=64,
            hidden_size=hidden_size,
            intermediate_size=hidden_size * 2,
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv_heads,
            max_position_embeddings=max_pos,
            initializer_range=init_range,
        )
        m = Qwen2ForCausalLM(cfg).eval().float()
    return m


class Stage31ITests(unittest.TestCase):
    def test_plan_integrity_and_disjointness(self):
        plan = build_plan()
        self.assertEqual(plan["discovery_subjects"], N_DISC_SUBJ)
        self.assertEqual(plan["confirmatory_subjects"], N_CONF_SUBJ)
        self.assertEqual(plan["discovery_cases"], 32)
        self.assertEqual(plan["confirmatory_cases"], 64)
        self.assertEqual(len(plan["cases"]), 96)
        self.assertEqual(tuple(plan["regimes"]), REGIMES)
        self.assertEqual(tuple(plan["conditions"]), CONDITIONS)

        disc = plan["cases"][:32]
        conf = plan["cases"][32:]
        disc_ids = {c["subject_id"] for c in disc}
        conf_ids = {c["subject_id"] for c in conf}
        self.assertEqual(disc_ids, set(range(DISC_SUBJECT_START, DISC_SUBJECT_START + 32)))
        self.assertEqual(conf_ids, set(range(CONF_SUBJECT_START, CONF_SUBJECT_START + 64)))
        self.assertTrue(disc_ids.isdisjoint(conf_ids))
        # Disjoint from 30B (303000..), 31C (313000..), 31E (315000..)
        all_ids = disc_ids | conf_ids
        self.assertTrue(all_ids.isdisjoint(range(303000, 306000)))
        self.assertTrue(all_ids.isdisjoint(range(313000, 316000)))

        # Balanced trusted_is_first
        self.assertEqual(sum(c["trusted_is_first"] for c in disc), 16)
        self.assertEqual(sum(c["trusted_is_first"] for c in conf), 32)

        # ChatML C3_chat_full markers present
        for c in disc:
            self.assertIn("inf_mis", c["prompts"])
            self.assertIn("inf_val", c["prompts"])
            self.assertIn("<|im_start|>system\n", c["prompts"]["inf_mis"])
            self.assertTrue(c["prompts"]["inf_mis"].endswith("<|im_start|>assistant\n"))
        for c in conf:
            self.assertIn("inf_mis", c["prompts"])
            self.assertNotIn("inf_val", c["prompts"])
            self.assertIn("<|im_start|>system\n", c["prompts"]["inf_mis"])

    def test_query_start_idx_on_chatml(self):
        tok = _TinyWordTok()
        plan = build_plan(n_disc_subj=2, n_conf_subj=4)
        for c in plan["cases"][2:]:
            prompt = c["prompts"]["inf_mis"]
            full_ids = tok.encode(prompt, add_special_tokens=False)
            q_start = compute_query_start_idx(tok, prompt, full_ids=full_ids)
            pos = prompt.rfind("\n\nItem:")
            self.assertGreater(pos, 0)
            self.assertEqual(q_start, len(prompt[:pos + 2].split()))
            self.assertEqual(full_ids[q_start], tok.encode("Item:", add_special_tokens=False)[0])
            self.assertGreater(q_start, 50)
            self.assertLess(q_start, len(full_ids) - 10)

    @torch.inference_mode()
    def test_four_required_and_seven_total_bit_exact_shams(self):
        """Verify all 7 bit-exact torch.equal shams on tiny GQA Qwen2ForCausalLM (8Q / 2KV)."""
        m = _tiny_qwen_gqa(seed=3191, n_layers=6, hidden_size=64, n_heads=8, n_kv_heads=2)
        ids = torch.tensor([[1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34]], dtype=torch.long)
        b_start = 5
        top_heads = [(5, 0), (5, 5), (6, 2), (6, 7)]

        # Sham 1: wrapped attention (mode=None) == stock Qwen2Attention.forward
        with sdpa_kernel(SDPBackend.MATH):
            lg_stock = m(ids, use_cache=False).logits[0, -1].float()
            with patch_qwen_gqa_layers(m, b_start, dict(mode=None)):
                lg_wrapped = m(ids, use_cache=False).logits[0, -1].float()
        self.assertTrue(torch.equal(lg_wrapped, lg_stock), "wrapped_noop_vs_stock drift!")
        self.assertEqual((lg_wrapped - lg_stock).abs().max().item(), 0.0)

        # Capture full-sequence base
        base = capture_qwen_fullseq(m, ids, b_start=b_start, capture_blocks=(3, 4), capture_heads=top_heads)
        self.assertTrue(torch.equal(base["logits"], lg_stock))
        self.assertTrue(torch.equal(base["states"][4], base["layer_in"][5][0, -1]))

        # Sham 2: fullseq_zero
        lg_z = fullseq_replay_qwen(m, base, delta_vec=None)
        self.assertTrue(torch.equal(lg_z, base["logits"]))

        # Shams 3..7: steer=0 + freeze Q / K / V / KV / Out == native
        for mode in ("Q", "K", "V", "KV", "out"):
            lg_sh = fullseq_replay_qwen(m, base, delta_vec=None, freeze_heads=top_heads, freeze_mode=mode)
            self.assertTrue(torch.equal(lg_sh, base["logits"]), f"freeze_{mode} zero-delta sham failed!")

    @torch.inference_mode()
    def test_gqa_per_head_kv_isolation_and_allpos_effects(self):
        """Verify strict 1-head-of-8 GQA K/V isolation (zero leakage to sibling Q heads
        sharing the same KV group!) AND non-zero logit changes under R2_all_pos."""
        m = _tiny_qwen_gqa(seed=3192, n_layers=6, hidden_size=64, n_heads=8, n_kv_heads=2, init_range=0.25)
        ids = torch.tensor([[2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35]], dtype=torch.long)
        b_start = 5
        # Head (5, 0) shares KV group 0 with heads (5, 1), (5, 2), (5, 3)!
        target_single = [(5, 0)]
        base = capture_qwen_fullseq(m, ids, b_start=b_start, capture_blocks=(3, 4), capture_heads=target_single)

        delta = torch.linspace(-1.0, 1.0, 64, dtype=torch.float64) * 2.5

        # Capture layer-5 attn_output under unfrozen steered R2_all_pos
        attn_steer = {}
        lg_r2 = fullseq_replay_qwen(
            m, base, delta_vec=delta, pos_mode="all", capture_attn_out_by_b=attn_steer
        )

        # Freeze ONLY K of head (5, 0), and separately ONLY V of head (5, 0)
        for mode in ("K", "V", "KV", "Q", "out"):
            attn_fr = {}
            lg_fr = fullseq_replay_qwen(
                m, base, delta_vec=delta, pos_mode="all",
                freeze_heads=target_single, freeze_mode=mode,
                capture_attn_out_by_b=attn_fr,
            )
            # Head 0 MUST change at layer 5!
            diff_h0 = (attn_fr[5][0, :, 0, :] - attn_steer[5][0, :, 0, :]).abs().max().item()
            self.assertGreater(diff_h0, 1e-4, f"Head 0 did not change under freeze_{mode}")

            # Sibling Q heads 1, 2, 3 (SAME KV group 0!) and heads 4..7 MUST be bit-exact unchanged!
            for other_h in range(1, 8):
                self.assertTrue(
                    torch.equal(attn_fr[5][0, :, other_h, :], attn_steer[5][0, :, other_h, :]),
                    f"GQA leakage detected! Freezing {mode} on head 0 modified sibling head {other_h}!",
                )

            # Final logits must also change
            self.assertGreater((lg_fr - lg_r2).abs().max().item(), 1e-4, f"freeze_{mode} had zero logit effect")

        # Verify R1_last, R2_all_pos, R3_query_span produce distinct steered logits
        lg_r1 = fullseq_replay_qwen(m, base, delta_vec=delta, pos_mode="last")
        lg_r3 = fullseq_replay_qwen(m, base, delta_vec=delta, pos_mode="query_span", query_start_idx=6)
        self.assertFalse(torch.equal(lg_r1, base["logits"]))
        self.assertFalse(torch.equal(lg_r2, base["logits"]))
        self.assertFalse(torch.equal(lg_r3, base["logits"]))
        self.assertFalse(torch.equal(lg_r1, lg_r2))
        self.assertFalse(torch.equal(lg_r2, lg_r3))
        self.assertFalse(torch.equal(lg_r1, lg_r3))

    @torch.inference_mode()
    def test_end_to_end_mini_pipeline_and_report(self):
        tok = _TinyWordTok()
        m_qwen = _tiny_qwen_gqa(seed=3193, n_layers=6, hidden_size=64, n_heads=8, n_kv_heads=2, max_pos=512)
        plan = build_plan(n_disc_subj=4, n_conf_subj=6)

        q_res = run_stage_31i_qwen(
            m_qwen, tok, plan, device=torch.device("cpu"),
            b_dial1=3, b_dial2=4, top_k=4,
        )

        self.assertTrue(q_res["all_shams_ok"])
        self.assertEqual(len(q_res["sham_checks"]), 7)
        self.assertEqual(len(q_res["top_heads"]), 4)
        self.assertEqual(len(q_res["rand_heads"]), 4)
        self.assertTrue(set(q_res["top_heads"]).isdisjoint(set(q_res["rand_heads"])))
        self.assertGreater(q_res["mean_query_start_idx"], 50.0)
        self.assertGreater(q_res["mean_query_span_len"], 10.0)

        results = dict(
            stage=plan["stage"],
            regimes=list(REGIMES),
            conditions=list(CONDITIONS),
            qwen=q_res,
            all_shams_ok=True,
            elapsed_seconds=1.0,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "31i"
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
                qwen_elapsed_seconds=1.0,
                results_sha256=hashlib.sha256(res_b).hexdigest(),
            )
            (raw / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")
            fig_out = Path(td) / "phase31i-qkv-qwen.png"

            summary = analyze(root=root, fig_path=fig_out)
            self.assertTrue((root / "summary.json").is_file())
            self.assertTrue((root / "report.md").is_file())
            self.assertTrue((root / "qkv-qwen-31i.csv").is_file())
            self.assertTrue((root / "SHA256SUMS").is_file())
            self.assertTrue(fig_out.is_file() and fig_out.stat().st_size > 10_000)

            for reg in REGIMES:
                rc = summary["regimes"][reg]["conditions"]
                self.assertEqual(set(rc.keys()), set(CONDITIONS))
                for k in CONDITIONS:
                    self.assertGreaterEqual(rc[k]["delta_margin_p"], 0.0)
                    self.assertLessEqual(rc[k]["delta_margin_p"], 1.0)
                for fk in (
                    "freeze_Top8_Out", "freeze_Top8_Q", "freeze_Top8_K",
                    "freeze_Top8_V", "freeze_Top8_KV", "freeze_Rand8_Out", "freeze_Rand8_Q",
                ):
                    self.assertIn("mediation_pct_ci", rc[fk])
                ct = summary["regimes"][reg]["contrasts"]
                for cname in ("Q_vs_K", "Q_vs_V", "KV_vs_Q", "Top_Q_vs_Rand_Q", "Top_Out_vs_Rand_Out", "Q_vs_Out"):
                    self.assertIn(cname, ct)


if __name__ == "__main__":
    unittest.main()
