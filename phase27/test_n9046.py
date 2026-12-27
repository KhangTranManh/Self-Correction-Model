"""Check intervention routing, native residual projection and discovery ordering."""
import unittest
import numpy as np
import torch
from .n9046 import scorer
from .n9046_gpu import select_9046


class TraceTests(unittest.TestCase):
    def test_selection(self):
        screen=np.zeros((16,2,2,2,990))
        screen[:,0,0,0,7]=1
        screen[:,1,0,0,7]=1
        screen[:,:,1,0,6]=-3
        screen[:,:,0,0,13]=2
        screen[:,:,0,0,980]=4
        screen[:,:,1,0,102]=5
        selected=select_9046(screen.reshape(-1,2,990))
        self.assertEqual(selected["joint"],[6,13,7])
        self.assertEqual(selected["mlp"],[980])
        self.assertNotIn(selected["control"][0],selected["joint"])

    @torch.inference_mode()
    def test_trace(self):
        from transformers import GPTNeoXConfig,GPTNeoXForCausalLM
        env={"__name__":"fixture"}
        exec(scorer(),env)
        env["N9046"]=5
        env["forward"]=lambda m,row: m(torch.tensor([row["ids"]]),use_cache=False,logits_to_keep=1).logits[0,-1].float()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19046)
            cfg=GPTNeoXConfig(vocab_size=64,hidden_size=256,num_attention_heads=32,num_hidden_layers=32,
                              intermediate_size=384,max_position_embeddings=32,use_parallel_residual=True)
            m=GPTNeoXForCausalLM(cfg).eval().float()
            if not hasattr(m,"embed_out"):
                m.embed_out=m.get_output_embeddings()
            w=m.gpt_neox.layers[17].attention.dense.weight[:,168:176]
            q,r=torch.linalg.qr(w.double())
            a,b=[env["sense_trajectory"](m,dict(ids=ids,candidates=[6,7]),q,r)
                 for ids in ([1,2,3,4,5],[3,4,5])]
            patch=env["reroute_9046"]
            original=a["record"]["local"]
            sham=patch(m,a,a,[1,565,935,985])
            self.assertAlmostEqual(sham["local"],original,places=7)
            x=env["direct_9046"](m,a,b)
            self.assertEqual(x.shape,(2,990))
            # B30 writes only feed 9046 through the residual and its layer norm.
            for k in (928,945,959,989):
                live=patch(m,a,b,[k])
                self.assertAlmostEqual(original-live["local"],x[0,k],places=5)
            for k in (3,565,933):
                for mode in ("full","baseline","response"):
                    self.assertTrue(np.isfinite(patch(m,a,b,[k],mode)["local"]))

    def test_route_signs(self):
        from .n9046_report import rows_for_case, contrast,stats
        from .n9046_diagnostics import decompose
        rows,paths=[],[]
        for j in range(16):
            for pole in (0,1):
                for key,s in (("p",1),("s",-1)):
                    arms=[dict(a=-v*s,z=-v*s,free=v*.2,clamp=v*(.2+s*.01),
                               logits=[v*.2,0],restored=[v*(.2+s*.01),0]) for v in (1,-1)]
                    rerouted=[dict(a=v*s,z=v*s,isolated=v*(.2+s*.02),logits=[v*(.2+s*.02),0])
                              for v in (1,-1)]
                    rec=dict(native=[1,0],a=0,z=0,coef=.01,local=s*.01,arms=arms,
                             patches=dict(first=dict(arms=rerouted,local=-s*.01)))
                    label=dict(family="test",role="validation")
                    row,routes=rows_for_case(j,label,key+str(pole),rec)
                    rows.append(row)
                    paths.extend(routes)
        self.assertAlmostEqual(stats(contrast(paths,"isolated_removed"))["mean"],.04)
        self.assertAlmostEqual(stats(contrast(paths,"isolated_after"))["mean"],-.02)
        self.assertAlmostEqual(decompose(rows)["input_and_scale"]["mean"],.02)

    @torch.inference_mode()
    def test_matched_baseline(self):
        from transformers import GPTNeoXConfig,GPTNeoXForCausalLM
        from . import n9046_offset
        env={"__name__":"fixture"}
        exec(n9046_offset.scorer(),env)
        env["N9046"]=5
        env["forward"]=lambda m,row: m(torch.tensor([row["ids"]]),use_cache=False,logits_to_keep=1).logits[0,-1].float()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(29046)
            cfg=GPTNeoXConfig(vocab_size=64,hidden_size=256,num_attention_heads=32,num_hidden_layers=32,
                              intermediate_size=384,max_position_embeddings=32,use_parallel_residual=True)
            m=GPTNeoXForCausalLM(cfg).eval().float()
            if not hasattr(m,"embed_out"):
                m.embed_out=m.get_output_embeddings()
            w=m.gpt_neox.layers[17].attention.dense.weight[:,168:176]
            q,r=torch.linalg.qr(w.double())
            a,b=[env["sense_trajectory"](m,dict(ids=ids,candidates=[6,7]),q,r)
                 for ids in ([1,2,3,4,5],[3,4,5])]
            shift=env["native_offset"](m,a["home"],b["home"])[0]
            for ix in (941,989):
                changed=env["patched_effect"](m,a,b,[ix])
                self.assertAlmostEqual(a["record"]["z"]-changed["z"],shift[ix],places=5)
            for ix in (525,565,663,692):
                same=env["patched_effect"](m,a,a,[ix])
                for name in ("a","z"):
                    self.assertEqual(same[name],a["record"][name])
                # The downstream offset is applied as base + (live - base).
                # Subtracting and adding float32 values can round on this CPU fixture.
                for actual,expected in zip(same["arms"],a["record"]["arms"]):
                    for name in expected:
                        np.testing.assert_allclose(actual[name],expected[name],rtol=0,atol=5e-7)
            frozen=env["patched_effect"](m,a,b,[692],True)
            self.assertEqual(frozen["z"],a["record"]["z"])
