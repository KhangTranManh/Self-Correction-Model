"""CPU unit tests for Stage 31E (All-Position Full-Sequence Q/K/V/KV Mediation):
  1. Plan integrity, 24 discovery / 64 confirmatory cases, Top-7 & Rand-7 disjointness,
     and strict seed disjointness from Stage 31C & prior phases.
  2. Exact `query_start_idx` computation on real 4-shot prompts.
  3. Direct verification of HuggingFace GPTNeoXAttention interleaved QKV layout
     ([B, T, n_heads, 3, head_size]) across ALL token positions 0..T-1.
  4. All 6 bit-exact torch.equal shams (fullseq_zero + freeze out/Q/K/V/KV with delta=None).
  5. Explicit verification that `freeze_K_top` and `freeze_V_top` (plus `freeze_KV_top`,
     `freeze_Q_top`, `freeze_out_top`) produce NON-ZERO logit changes under `R2_all_pos`,
     and that `R1_last_token`, `R2_all_pos`, `R3_query_span` produce distinct steered logits.
  6. End-to-end mini pipeline -> report.json, qkv-allpos.csv, SHA256SUMS, and grouped-bar PNG.
"""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from .qkv_allpos_31e import (
    N_CONF_SUBJ,
    N_DISC_SUBJ,
    SUBJECT_START,
    build_plan,
)
from .qkv_allpos_31e_gpu import (
    CONDITIONS,
    REGIMES,
    capture_pythia_fullseq,
    compute_query_start_idx,
    fullseq_replay_pythia,
    run_stage_31e_pythia,
)
from .qkv_allpos_31e_report import analyze
from .qkv_mediation_31c import EXPECTED_PYTHIA_TOP7, SUBJECT_START as SUBJECT_START_31C


def _fnv1a(s):
    h = 2166136261
    for b in s.encode("utf8"):
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


class _TinyWordTok:
    """Deterministic tiny tokenizer with vocab_size <= 64, single-token colors,
    and no truncation so full 4-shot prompts preserve exact prefix token boundaries."""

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


def _tiny_pythia(seed=3150, n_layers=6, hidden_size=64, n_heads=4, max_pos=512, init_range=0.02):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        cfg = GPTNeoXConfig(
            vocab_size=64,
            hidden_size=hidden_size,
            intermediate_size=hidden_size * 2,
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            max_position_embeddings=max_pos,
            use_parallel_residual=True,
            initializer_range=init_range,
        )
        m = GPTNeoXForCausalLM(cfg).eval().float()
    return m


class Stage31ETests(unittest.TestCase):
    def test_plan_integrity_and_disjointness_from_31c(self):
        plan = build_plan()
        self.assertEqual(plan["discovery_subjects"], N_DISC_SUBJ)
        self.assertEqual(plan["confirmatory_subjects"], N_CONF_SUBJ)
        self.assertEqual(plan["discovery_cases"], 24)
        self.assertEqual(plan["confirmatory_cases"], 64)
        self.assertEqual(len(plan["cases"]), 88)
        self.assertEqual(tuple(plan["regimes"]), REGIMES)

        sids = {c["subject_id"] for c in plan["cases"]}
        self.assertEqual(sids, set(range(SUBJECT_START, SUBJECT_START + 44)))
        # Strict disjointness from 31C (313000..313075), 29I (299000..), 30B-D (303000..305999)
        self.assertTrue(sids.isdisjoint(range(SUBJECT_START_31C, SUBJECT_START_31C + 200)))
        self.assertTrue(sids.isdisjoint(range(299000, 300000)))
        self.assertTrue(sids.isdisjoint(range(303000, 306000)))

        # Locked Pythia Top-7 & disjoint Rand-7
        self.assertEqual(tuple(plan["pythia"]["top_heads"]), EXPECTED_PYTHIA_TOP7)
        self.assertEqual(len(plan["pythia"]["rand_heads"]), 7)
        self.assertTrue(set(plan["pythia"]["top_heads"]).isdisjoint(set(plan["pythia"]["rand_heads"])))
        self.assertTrue(all(b >= 15 for b, _ in plan["pythia"]["rand_coords"]))

        # Verify paired confirmatory cases
        conf = plan["cases"][24:]
        for k in range(0, len(conf), 2):
            self.assertEqual(conf[k]["subject_id"], conf[k + 1]["subject_id"])
            self.assertEqual(conf[k]["trusted_is_first"] + conf[k + 1]["trusted_is_first"], 1)
            self.assertIn("inf_mis", conf[k]["prompts"])

    def test_query_start_idx_accuracy(self):
        tok = _TinyWordTok()
        plan = build_plan(n_disc_subj=1, n_conf_subj=2, subject_start=SUBJECT_START)
        for c in plan["cases"][2:]:
            prompt = c["prompts"]["inf_mis"]
            full_ids = tok.encode(prompt, add_special_tokens=False)
            q_start = compute_query_start_idx(tok, prompt, full_ids=full_ids)

            pos = prompt.rfind("\n\nItem:")
            self.assertGreater(pos, 0)
            prefix_words = prompt[:pos + 2].split()
            query_words = prompt[pos + 2:].split()

            # Exact word-token boundary check
            self.assertEqual(q_start, len(prefix_words))
            self.assertEqual(len(full_ids) - q_start, len(query_words))
            self.assertEqual(query_words[0], "Item:")
            self.assertEqual(full_ids[q_start], tok.encode("Item:", add_special_tokens=False)[0])
            # Query span is strictly inside the prompt (after 4-shot examples, before end)
            self.assertGreater(q_start, 50)
            self.assertLess(q_start, len(full_ids) - 10)

    @torch.inference_mode()
    def test_gpt_neox_interleaved_qkv_all_positions_exact(self):
        """Verify GPTNeoXAttention interleaved QKV layout [B, T, n_heads, 3, head_size]
        matches HF chunking bit-exact across ALL token positions 0..T-1."""
        m = _tiny_pythia(seed=3151, n_layers=4, hidden_size=64, n_heads=4)
        attn = m.gpt_neox.layers[2].attention
        n_heads = m.config.num_attention_heads
        head_size = m.config.hidden_size // n_heads
        T = 11

        x = torch.randn(1, T, 64)
        raw_qkv = attn.query_key_value(x)
        hf_q, hf_k, hf_v = raw_qkv.view(1, T, -1, 3 * head_size).transpose(1, 2).chunk(3, dim=-1)
        our_qkv = raw_qkv.view(1, T, n_heads, 3, head_size)

        for h in range(n_heads):
            self.assertTrue(torch.equal(our_qkv[0, :, h, 0, :], hf_q[0, h, :, :]))
            self.assertTrue(torch.equal(our_qkv[0, :, h, 1, :], hf_k[0, h, :, :]))
            self.assertTrue(torch.equal(our_qkv[0, :, h, 2, :], hf_v[0, h, :, :]))

        # Mutating ONLY K & V across all positions of head 1 leaves Q and all other heads unchanged
        y = raw_qkv.clone()
        yv = y.view(1, T, n_heads, 3, head_size)
        yv[0, :, 1, 1, :] += 2.5
        yv[0, :, 1, 2, :] -= 1.5
        q2, k2, v2 = y.view(1, T, -1, 3 * head_size).transpose(1, 2).chunk(3, dim=-1)
        for h in range(n_heads):
            self.assertTrue(torch.equal(q2[0, h], hf_q[0, h]))
            if h == 1:
                self.assertFalse(torch.equal(k2[0, h], hf_k[0, h]))
                self.assertFalse(torch.equal(v2[0, h], hf_v[0, h]))
            else:
                self.assertTrue(torch.equal(k2[0, h], hf_k[0, h]))
                self.assertTrue(torch.equal(v2[0, h], hf_v[0, h]))

    @torch.inference_mode()
    def test_fullseq_shams_and_nonzero_kv_under_allpos(self):
        """Verify all 6 bit-exact shams AND verify freeze_K_top and freeze_V_top
        produce NON-ZERO logit changes under R2_all_pos."""
        m = _tiny_pythia(seed=3152, n_layers=6, hidden_size=64, n_heads=4, init_range=0.2)
        ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]], dtype=torch.long)
        q_start = 7
        top_heads = [(5, 0), (5, 2), (6, 1)]
        rand_heads = [(5, 1), (6, 0), (6, 3)]
        all_heads = sorted(set(top_heads) | set(rand_heads))

        base = capture_pythia_fullseq(m, ids, b_start=5, capture_blocks=(3, 4), capture_heads=all_heads)
        self.assertTrue(torch.equal(base["states"][4], base["layer_in"][5][0, -1]))

        # All 6 bit-exact torch.equal shams (delta=None)
        self.assertTrue(torch.equal(fullseq_replay_pythia(m, base, delta_vec=None), base["logits"]))
        for mode in ("out", "Q", "K", "V", "KV"):
            lg_sh = fullseq_replay_pythia(
                m, base, delta_vec=None, freeze_heads=top_heads, freeze_mode=mode
            )
            self.assertTrue(torch.equal(lg_sh, base["logits"]), f"31E {mode} zero-delta sham failed!")

        # Compare steering regimes: R1_last_token vs R2_all_pos vs R3_query_span
        delta = torch.linspace(-1.0, 1.0, 64, dtype=torch.float64) * 2.5
        lg_r1 = fullseq_replay_pythia(m, base, delta_vec=delta, pos_mode="last")
        lg_r2 = fullseq_replay_pythia(m, base, delta_vec=delta, pos_mode="all")
        lg_r3 = fullseq_replay_pythia(m, base, delta_vec=delta, pos_mode="query_span", query_start_idx=q_start)

        self.assertFalse(torch.equal(lg_r1, base["logits"]))
        self.assertFalse(torch.equal(lg_r2, base["logits"]))
        self.assertFalse(torch.equal(lg_r3, base["logits"]))
        self.assertFalse(torch.equal(lg_r1, lg_r2))
        self.assertFalse(torch.equal(lg_r2, lg_r3))
        self.assertFalse(torch.equal(lg_r1, lg_r3))

        # Under R2_all_pos, freeze_K_top and freeze_V_top MUST produce NON-ZERO logit changes!
        lg_out = fullseq_replay_pythia(m, base, delta_vec=delta, pos_mode="all", freeze_heads=top_heads, freeze_mode="out")
        lg_q = fullseq_replay_pythia(m, base, delta_vec=delta, pos_mode="all", freeze_heads=top_heads, freeze_mode="Q")
        lg_k = fullseq_replay_pythia(m, base, delta_vec=delta, pos_mode="all", freeze_heads=top_heads, freeze_mode="K")
        lg_v = fullseq_replay_pythia(m, base, delta_vec=delta, pos_mode="all", freeze_heads=top_heads, freeze_mode="V")
        lg_kv = fullseq_replay_pythia(m, base, delta_vec=delta, pos_mode="all", freeze_heads=top_heads, freeze_mode="KV")

        self.assertGreater((lg_k - lg_r2).abs().max().item(), 1e-4, "freeze_K_top must change logits under R2_all_pos")
        self.assertGreater((lg_v - lg_r2).abs().max().item(), 1e-4, "freeze_V_top must change logits under R2_all_pos")
        self.assertGreater((lg_kv - lg_r2).abs().max().item(), 1e-4, "freeze_KV_top must change logits under R2_all_pos")
        self.assertGreater((lg_q - lg_r2).abs().max().item(), 1e-4, "freeze_Q_top must change logits under R2_all_pos")
        self.assertGreater((lg_out - lg_r2).abs().max().item(), 1e-4, "freeze_out_top must change logits under R2_all_pos")

        # Distinct effects across Q, K, V, KV, Out
        self.assertFalse(torch.equal(lg_k, lg_v))
        self.assertFalse(torch.equal(lg_kv, lg_k))
        self.assertFalse(torch.equal(lg_kv, lg_v))
        self.assertFalse(torch.equal(lg_q, lg_kv))
        self.assertFalse(torch.equal(lg_q, lg_out))

    @torch.inference_mode()
    def test_end_to_end_mini_pipeline_and_report(self):
        tok = _TinyWordTok()
        m_pythia = _tiny_pythia(seed=3153, n_layers=6, hidden_size=64, n_heads=4, max_pos=512)
        plan = build_plan(n_disc_subj=2, n_conf_subj=4, subject_start=SUBJECT_START)

        p_top = [(5, 0), (5, 2), (6, 1)]
        p_rand = [(5, 1), (6, 0), (6, 3)]

        p_res = run_stage_31e_pythia(
            m_pythia, tok, plan, device=torch.device("cpu"),
            b_dial1=3, b_dial2=4,
            top_coords=p_top, rand_coords=p_rand,
            top_names=[f"B{b}H{h}" for b, h in p_top],
            rand_names=[f"B{b}H{h}" for b, h in p_rand],
        )

        self.assertTrue(p_res["all_shams_ok"])
        self.assertEqual(len(p_res["sham_checks"]), 6)
        self.assertGreater(p_res["mean_query_start_idx"], 50.0)
        self.assertGreater(p_res["mean_query_span_len"], 10.0)

        results = dict(
            stage=plan["stage"],
            regimes=list(REGIMES),
            conditions=list(CONDITIONS),
            pythia=p_res,
            all_shams_ok=True,
            elapsed_seconds=1.0,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "31e"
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
                pythia_elapsed_seconds=1.0,
                results_sha256=hashlib.sha256(res_b).hexdigest(),
            )
            (raw / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")
            fig_out = Path(td) / "phase31e-qkv-allpos.png"

            rep = analyze(root=root, fig_path=fig_out)
            self.assertTrue((root / "report.json").is_file())
            self.assertTrue((root / "qkv-allpos.csv").is_file())
            self.assertTrue((root / "SHA256SUMS").is_file())
            self.assertTrue(fig_out.is_file() and fig_out.stat().st_size > 10_000)
            self.assertIn("rotary_exactness_note", rep)

            for reg in REGIMES:
                rc = rep["regimes"][reg]["conditions"]
                self.assertEqual(set(rc.keys()), set(CONDITIONS))
                for k in CONDITIONS:
                    self.assertGreaterEqual(rc[k]["delta_margin_p"], 0.0)
                    self.assertLessEqual(rc[k]["delta_margin_p"], 1.0)
                for fk in ("freeze_out_top", "freeze_Q_top", "freeze_K_top", "freeze_V_top", "freeze_KV_top", "freeze_Q_rand"):
                    self.assertIn("mediation_pct_ci", rc[fk])
                ct = rep["regimes"][reg]["contrasts"]
                for cname in ("Q_vs_K", "Q_vs_V", "KV_vs_Q", "Top_Q_vs_Rand_Q", "Top_Out_vs_Rand_Out"):
                    self.assertIn(cname, ct)


if __name__ == "__main__":
    unittest.main()
