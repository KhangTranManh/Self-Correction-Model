"""Verify directional dose symmetry, readout predictions and fixed-write controls."""
import unittest
import torch
from transformers import GPTNeoXConfig,GPTNeoXForCausalLM
from .damping import MULTIPLIERS,scorer,summarize_pair


class DampingTest(unittest.TestCase):
    @torch.inference_mode()
    def test_signed_interventions(self):
        code={"__name__":"fixture"}
        exec(scorer(),code)
        def forward(model,row):
            return model(torch.tensor([row["ids"]]),use_cache=False).logits[0,-1].float()
        code["forward"]=forward
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2719)
            cfg=GPTNeoXConfig(vocab_size=64,hidden_size=256,num_attention_heads=32,num_hidden_layers=32,
                              intermediate_size=384,max_position_embeddings=32,use_parallel_residual=True)
            model=GPTNeoXForCausalLM(cfg).eval().float()
            row=dict(ids=[1,2,3,4,5],candidates=[6,7])
            donor=dict(ids=[3,4,1,2,5],candidates=[6,7])
            capture=code["sender_capture"]
            native,home=capture(model,row,record=True)
            _,other=capture(model,donor,record=True)
            w=model.gpt_neox.layers[17].attention.dense.weight[:,168:176]
            q,r=torch.linalg.qr(w.double())
            params=dict(multipliers=MULTIPLIERS,matched_norm=1.,target=.25)
            def grid(gold):
                return code["response_grid"](model,row,home,other,gold,q,r,params,18,False)["tests"]
            a,b=grid(0),grid(1)
            self.assertEqual(len(a),16)
            for name in ("pos","neg"):
                opposite="neg" if name=="pos" else "pos"
                self.assertAlmostEqual(a["margin_"+name]["predicted"],.25 if name=="pos" else -.25,places=5)
                self.assertAlmostEqual(a["norm_"+name]["write_norm"],1.,places=5)
                self.assertAlmostEqual(a["noise_"+name]["predicted"],0.,places=5)
                self.assertEqual(a["margin_"+name]["free"],b["margin_"+opposite]["free"])
                self.assertIn("joint",a["margin_"+name])
            for m in MULTIPLIERS:
                self.assertEqual(a[f"natural_{m}"]["free"],b[f"natural_{m}"]["free"])
                self.assertAlmostEqual(a[f"natural_{m}"]["predicted"],-a[f"natural_{-m}"]["predicted"],places=5)
            self.assertTrue(torch.equal(forward(model,row),native))
            geo=code["token_geometry"](model,[6,7])
            self.assertEqual(geo,code["token_geometry"](model,[7,6]))
            self.assertAlmostEqual(geo["b18h21_readout_proj_norm"],code["readout_axis"](model,q,[6,7]).norm().item())

    def test_paired_estimator(self):
        keys=[f"natural_{s*m}" for m in MULTIPLIERS for s in [1,-1]]
        keys+=[x+"_"+s for x in ("margin","norm","noise") for s in ("pos","neg")]
        rows=[]
        for k in keys:
            for natural in (1,-1,2,-2):
                v=natural*float(k.split("_")[1]) if k.startswith("natural") else 1 if k.endswith("pos") else -1
                rows.append(dict(arm=k,natural=natural,write_norm=abs(v),fixed=v,free=.7*v+.1,
                                 response=-.3*v+.1,abs_reduction=abs(v)-abs(.7*v+.1),
                                 **{"removed_"+str(b):-.2*v for b in (29,30,31,32,"joint")}))
        x=summarize_pair(rows,{},0)
        self.assertAlmostEqual(x["margin_attenuation"],.3)
        self.assertAlmostEqual(x["margin_even"],.1)
        self.assertAlmostEqual(x["2_attenuation"],.9)
        self.assertAlmostEqual(x["clamp_joint"],.2)


if __name__=="__main__":
    torch.set_num_threads(2)
    unittest.main()
