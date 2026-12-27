"""Check the head edit, replay, unit masks and paired contrast."""
import unittest
import torch
import numpy as np
from .senses import scorer
from .senses_gpu import lock_senses


class SenseTests(unittest.TestCase):
    def test_mask_swap(self):
        a = np.random.default_rng(51).normal(size=(1,2,2,16384))
        x,y = [lock_senses(t,31)[0] for t in (a,a[:,::-1])]
        self.assertEqual(x["A"],y["B"])
        self.assertEqual(x["B"],y["A"])
        self.assertEqual(x["shared"],y["shared"])
        self.assertEqual(x["A1"],x["A"][:1])
        self.assertFalse(set(x["A"]) & set(x["B"]))

    @torch.inference_mode()
    def test_replay(self):
        from transformers import GPTNeoXConfig,GPTNeoXForCausalLM
        namespace = {"__name__":"fixture"}
        exec(scorer(),namespace)
        namespace["forward"] = lambda model,row: model(torch.tensor([row["ids"]]),use_cache=False,logits_to_keep=1).logits[0,-1].float()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(128)
            cfg=GPTNeoXConfig(vocab_size=64,hidden_size=256,num_attention_heads=32,num_hidden_layers=32,
                              intermediate_size=384,max_position_embeddings=32,use_parallel_residual=True)
            model=GPTNeoXForCausalLM(cfg).eval().float()
            if not hasattr(model,"embed_out"):
                model.embed_out=model.get_output_embeddings()
            w=model.gpt_neox.layers[17].attention.dense.weight[:,168:176]
            q,r=torch.linalg.qr(w.double())
            row=dict(ids=[1,2,3,4,5],candidates=[6,7])
            for dose in ("margin","unit"):
                item,a,c=namespace["sense_case"](model,row,q,r,dose,dict(all=list(range(384)),single=[2]),True)
                self.assertEqual(a.shape,(3,384))
                self.assertEqual(c.shape,(384,))
                for name,s in (("pos",1),("neg",-1)):
                    self.assertEqual(item[name]["all"],item[name]["whole"])
                    if dose=="unit":
                        self.assertAlmostEqual(item[name]["size"],1,places=5)
                    else:
                        self.assertAlmostEqual(item[name]["target"],s*.25,places=5)


    def test_pair_estimate(self):
        from .senses_report import summary, contrast
        result=summary(np.ones(16))
        self.assertAlmostEqual(result["permutation"],2/65536)
        self.assertEqual(result["ci"],[1.,1.])
        self.assertEqual(summary(np.zeros(16))["permutation"],1)
        self.assertEqual(contrast(dict(pos={"A":[1.,0.]},neg={"A":[0.,1.]}),"A"),1.)
