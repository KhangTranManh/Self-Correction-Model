"""Analytic checks for the crossed geometry and semantic-context panel."""
import unittest
import numpy as np
import torch
from .semantic_axis_gpu import axis_basis
from .semantic_report import contrasts, halfgap


class AxisTests(unittest.TestCase):
    def test_virtual_probes(self):
        rng = torch.Generator().manual_seed(217)
        w = torch.randn(96, 12, dtype=torch.float64, generator=rng)
        q, _ = torch.linalg.qr(w-w.mean(0))
        read = torch.randn(96, dtype=w.dtype, generator=rng)
        p, fractions, d = axis_basis(read, q, [.22, .50])
        self.assertTrue(torch.allclose(p[0], read-read.mean()))
        self.assertTrue(torch.allclose(p.mean(1), torch.zeros(3, dtype=w.dtype), atol=1e-10))
        self.assertTrue(torch.allclose(p @ q @ d / p[0].norm(), p.new_tensor(fractions)))
        change = q @ d
        # A fixed perturbation strictly inside the head, followed by a scalar
        # response, has identical proportional loss at every alignment.
        for row in p:
            edit = .25*change / (row @ change)
            self.assertAlmostEqual(float(row @ (.2*edit)), .05)
        reverse, _, reverse_d = axis_basis(-read, q, [.22,.50])
        self.assertTrue(torch.allclose(reverse, -p) and torch.allclose(reverse_d, -d))

    def test_paired_estimates(self):
        rows = [dict(block=b, axis=2*b+a, match=m, pole=c, probe=j,
                     test=100*b+10*a+c+3*m+2*j)
                for b in range(16) for a in range(2) for m in range(2)
                for c in range(2) for j in range(3)]
        indices = np.random.default_rng(10).integers(0,16,(200,16))
        summary = contrasts(rows, "test", indices)
        for key, expected in (("geometry",2), ("context",3), ("interaction",0),
                              ("abs_mean_difference",-1), ("mean_abs_difference",-1)):
            self.assertAlmostEqual(summary[key]["mean"], expected)
        self.assertAlmostEqual(halfgap({"arms":[{"fixed":{"scores":[2]}},
                                                {"fixed":{"scores":[1.5]}}]}, "fixed", 0), .25)

    @torch.inference_mode()
    def test_native_reconstruction(self):
        from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
        from .damping import scorer
        from . import semantic_axis_gpu
        from pathlib import Path
        namespace = {"__name__": "fixture"}
        exec(scorer(), namespace)
        exec(Path(semantic_axis_gpu.__file__).read_text(), namespace)
        namespace["forward"] = lambda model,row: model(torch.tensor([row["ids"]]),use_cache=False).logits[0,-1].float()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(319)
            config = GPTNeoXConfig(vocab_size=64, hidden_size=256, num_attention_heads=32,
                                   num_hidden_layers=32, intermediate_size=384, max_position_embeddings=32,
                                   use_parallel_residual=True)
            model = GPTNeoXForCausalLM(config).eval().float()
            if not hasattr(model, "embed_out"):
                model.embed_out = model.get_output_embeddings()
            w = model.gpt_neox.layers[17].attention.dense.weight[:,168:176].double()
            q, r = torch.linalg.qr(w-w.mean(0))
            row = dict(ids=[1,2,3,4,5], candidates=[6,7])
            z, home = namespace["sender_capture"](model,row,record=True)
            tests = namespace["axis_case"](model,row,home,q,r,dict(levels=[.22,.5],target=.25))
            for j,t in enumerate(tests):
                for sign,arm in zip((1,-1),t["arms"]):
                    self.assertAlmostEqual(arm["predicted"][j],sign*.25,places=5)
                    for name in ("free","b31","fixed"):
                        a,b = arm[name]["logits"]
                        self.assertAlmostEqual(arm[name]["scores"][0], a-b-float(z[6]-z[7]),places=5)
            self.assertTrue(torch.equal(z,namespace["forward"](model,row)))
