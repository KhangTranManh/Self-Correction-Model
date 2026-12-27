"""CPU checks for the B18H21 sender, the fixed branches and the receiver controls."""
import unittest
from unittest.mock import patch

import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from . import sender_trace_gpu as trace


class TraceFixture(unittest.TestCase):
    @torch.inference_mode()
    def test_query_interventions(self):
        def forward(model,row):
            return model(torch.tensor([row["ids"]]),use_cache=False).logits[0,-1].float()

        def observe(z,candidates):
            return z[candidates].tolist()

        with torch.random.fork_rng(devices=[]), patch.multiple(
                trace,torch=torch,forward=forward,observe_logits=observe,create=True):
            torch.manual_seed(271821)
            cfg=GPTNeoXConfig(vocab_size=64,hidden_size=256,num_attention_heads=32,num_hidden_layers=32,
                              intermediate_size=384,max_position_embeddings=32,use_parallel_residual=True)
            model=GPTNeoXForCausalLM(cfg).float().eval()
            row=dict(ids=[1,2,3,4,5],candidates=[7,11])
            donor=dict(ids=[3,4,1,2,5],candidates=row["candidates"])
            baseline,home=trace.sender_capture(model,row,record=True)
            _,other=trace.sender_capture(model,donor,record=True)
            transfer={(18,21):trace.receiver_value(model,other,18,21)}
            _,changed=trace.sender_capture(model,row,transfer,True)
            _,fixed=trace.sender_capture(model,row,transfer,True,fixed=home)
            delta=changed["s18"]-home["s18"]
            self.assertGreater(delta.norm().item(),1e-5)
            torch.testing.assert_close(fixed["final"]-home["final"],delta,atol=1e-6,rtol=1e-5)
            for branch in ("heads","mlp"):
                self.assertTrue(torch.equal(changed[19,branch],fixed[19,branch]))
            proj=trace.read_axes(model,dict(groups=[dict(rows={"last":0})],parity_groups=0),[row])[7,11]
            pieces=trace.trace_contributions(model,home,changed,proj,1)
            self.assertEqual(len(pieces),462)
            # Compare all 462 projected changes with the net downstream residual change.
            diff=changed["final"]-home["final"]-delta
            scale=(home["final"].var(unbiased=False)+model.gpt_neox.final_layer_norm.eps).rsqrt()
            self.assertAlmostEqual(sum(pieces),(diff@proj[0]*scale).item(),places=5)
            receivers=[(19,5),(22,-1),(32,29),(32,-1)]
            result=trace.sender_trial(model,row,(baseline,home),other,receivers,"last",487,True)
            for component in result["components"].values():
                signal,noise=component["norms"]
                self.assertGreater(signal,0)
                self.assertAlmostEqual(noise/signal,1.,places=4)
            self.assertTrue(torch.equal(forward(model,row),baseline))


if __name__=="__main__":
    torch.set_num_threads(2)
    unittest.main()
