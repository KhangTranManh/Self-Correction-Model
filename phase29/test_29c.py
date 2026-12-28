"""CPU unit tests for Stage 29C (confound-free POOL6/DOMAIN6 sampling, wrong-code trap, frozen 29B loader, KV-cache sham)."""
import base64
import hashlib
import io
import unittest
import numpy as np
import torch

from .two_dial_29c import DOMAIN6, POOL6, domain_examples, domain_question, para_examples, para_question, scorer
from .two_dial_29c_gpu import load_frozen_29b, lock_panel_dials_29c


class Stage29CTests(unittest.TestCase):
    def test_para_and_domain_prompts_distinct_and_clean(self):
        tables = {"X": ("red", "blue"), "Y": ("green", "yellow")}
        p1 = para_examples(("X", "Y")) + para_question("case 1", ("X", "Y"), tables, ("X", "Y"), "A", "B", "X", "Y", "inferred", True)
        p2 = para_examples(("X", "Y")) + para_question("case 1", ("X", "Y"), tables, ("X", "Y"), "A", "B", "X", "Y", "inferred", True, audit_val="orange")
        self.assertIn("measured A is red", p1)
        self.assertIn("measured A is orange", p2)
        self.assertNotIn("Independent audit", p1)

        dt = {"J": ("star", "ring"), "K": ("cube", "coin")}
        d1 = domain_examples(("J", "K")) + domain_question("item 1", ("J", "K"), dt, ("J", "K"), "A", "B", "J", "K", "inferred", False)
        self.assertIn("slot A shows star", d1)
        self.assertNotIn("color", d1.lower())
        self.assertEqual(len(set(POOL6)), 6)
        self.assertEqual(len(set(DOMAIN6)), 6)

    def test_frozen_loader_and_lock_dials(self):
        buf = io.BytesIO()
        h = 32
        z = np.zeros(h, dtype=np.float64)
        o = np.ones(h, dtype=np.float64)
        np.savez_compressed(buf, gate_std_mu=z, gate_std_sd=o, gate_std_w=o,
                            gate_strict_mu=z, gate_strict_sd=o, gate_strict_w=o,
                            sel_mu=z, sel_sd=o, sel_w=o, v_b14=o)
        raw = buf.getvalue()
        plan = dict(
            frozen_29b_npz_b64=base64.b64encode(raw).decode("ascii"),
            frozen_29b_sha256=hashlib.sha256(raw).hexdigest(),
            frozen_29b_meta=dict(gate_std=dict(tau=0.1), gate_strict=dict(tau=0.2)),
        )
        fr = load_frozen_29b(plan)
        self.assertAlmostEqual(fr["gate_std"]["tau"], 0.1)
        self.assertAlmostEqual(fr["v_b14_norm"], np.sqrt(h), places=5)

        rng = np.random.default_rng(2903)
        w_syn, w_rel, w_wc, w_pos = rng.normal(0, 1, size=(4, h))
        b12, b14, meta = {}, {}, []
        for j in range(16):
            pos = j % 2
            s = 1.0 if pos else -1.0
            meta.append(dict(case=j, trusted_is_first=pos))
            for a in ("inf_mis", "inf_val"):
                b12[(j, a)] = w_syn + w_rel + w_wc + s * w_pos + rng.normal(0, 0.05, size=h)
                b14[(j, a)] = s * w_pos + rng.normal(0, 0.05, size=h)
            for a in ("noa_mis", "sta_mis"):
                b12[(j, a)] = -w_syn - w_rel + rng.normal(0, 0.05, size=h)
                b14[(j, a)] = rng.normal(0, 0.05, size=h)
            b12[(j, "unm_invocab")] = w_syn - w_rel + rng.normal(0, 0.05, size=h)
            b14[(j, "unm_invocab")] = rng.normal(0, 0.05, size=h)
            b12[(j, "unm_wrong_code")] = w_syn + w_rel - w_wc + rng.normal(0, 0.05, size=h)
            b14[(j, "unm_wrong_code")] = rng.normal(0, 0.05, size=h)
        pd = lock_panel_dials_29c("rel_pool6", b12, b14, meta)
        for gn in ("std", "invocab", "full"):
            self.assertTrue(pd["gates"][gn]["separable"])
        self.assertTrue(pd["selector"]["separable"])

    @torch.inference_mode()
    def test_kv_tail_sham_bit_exact(self):
        from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
        env = {"__name__": "fixture"}
        exec(scorer(), env)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(29030)
            cfg = GPTNeoXConfig(
                vocab_size=64, hidden_size=256, num_attention_heads=32, num_hidden_layers=32,
                intermediate_size=384, max_position_embeddings=32, use_parallel_residual=True,
            )
            m = GPTNeoXForCausalLM(cfg).eval().float()
            if not hasattr(m, "embed_out"):
                m.embed_out = m.get_output_embeddings()
            row = dict(ids=[1, 2, 3, 4, 5], candidates=[6, 7])
            full = m(torch.tensor([row["ids"]], dtype=torch.long), use_cache=False).logits[0, -1].float()
            base = env["capture_29c"](m, row, need_tail=True)
            self.assertTrue(torch.allclose(base["logits"], full, atol=1e-5))
            self.assertTrue(torch.equal(env["b14_steer_tail_29c"](m, base, None), base["logits"]))
            d = torch.ones(256, dtype=torch.float64) * 0.4
            s1 = env["b14_steer_tail_29c"](m, base, d)
            s2 = env["b14_steer_tail_29c"](m, base, d)
            self.assertTrue(torch.equal(s1, s2))
            self.assertFalse(torch.equal(s1, base["logits"]))
            self.assertTrue(torch.equal(env["b14_steer_tail_29c"](m, base, None), base["logits"]))


if __name__ == "__main__":
    unittest.main()
