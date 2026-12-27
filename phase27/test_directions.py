"""CPU checks for the exact head output split and all subset interventions."""
import unittest
from unittest.mock import patch
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
from . import directions_gpu as directions
from . import sender_trace_gpu as capture


class DirectionTest(unittest.TestCase):
    def test_split(self):
        generator=torch.Generator().manual_seed(2718)
        w=torch.randn(96,16,dtype=torch.float64,generator=generator)
        q,r=torch.linalg.qr(w)
        v=torch.randn(16,dtype=torch.float64,generator=generator)
        readout=torch.randn(96,dtype=torch.float64,generator=generator)
        source=torch.randn(16,dtype=torch.float64,generator=generator)
        x=r@v
        axis=q.T@readout
        parts,s=directions.split_write(x,axis,source)
        torch.testing.assert_close(q@sum(parts),w@v)
        torch.testing.assert_close((q@parts[0])@readout,(w@v)@readout)
        self.assertLess(abs(float(s@axis)),1e-10)
        self.assertLess(abs(float(parts[2]@source)),1e-10)
        self.assertLess(abs(float(parts[2]@axis)),1e-10)
        reverse,_=directions.split_write(x,source,axis)
        torch.testing.assert_close(reverse[2],parts[2])

    @torch.inference_mode()
    def test_replay(self):
        def forward(model,row):
            return model(torch.tensor([row["ids"]]),use_cache=False).logits[0,-1].float()
        def observe(z,ids):
            return {"logits":z[ids].tolist()}
        with torch.random.fork_rng(devices=[]),patch.multiple(capture,forward=forward,create=True),patch.multiple(
                directions,receiver_value=capture.receiver_value,sender_capture=capture.sender_capture,
                observe_logits=observe,create=True):
            torch.manual_seed(2718)
            cfg=GPTNeoXConfig(vocab_size=64,hidden_size=256,num_attention_heads=32,num_hidden_layers=32,
                              intermediate_size=384,max_position_embeddings=32,use_parallel_residual=True)
            model=GPTNeoXForCausalLM(cfg).float().eval()
            w=model.gpt_neox.layers[17].attention.dense.weight[:,168:176]
            q,r=torch.linalg.qr(w.double())
            row=dict(ids=[2,3,4,5,6],candidates=[7,11])
            donor=dict(ids=[4,5,2,3,6],candidates=row["candidates"])
            label=dict(ids=[2,3,4,1,6],candidates=row["candidates"])
            base=capture.sender_capture(model,row,record=True)
            _,other=capture.sender_capture(model,donor,record=True)
            _,contrary=capture.sender_capture(model,label,record=True)
            result=directions.patch_directions(model,row,other,base,contrary,torch.randn(8).double(),q,r,12,True)
            self.assertEqual(len(result["scores"]),17)
            self.assertAlmostEqual(sum(x["fraction"] for x in result["info"]["parts"].values()),1.)
            ref,_=capture.sender_capture(model,row,{(18,21):capture.receiver_value(model,other,18,21)})
            self.assertEqual(result["scores"]["total"],observe(ref,row["candidates"]))
            self.assertTrue(torch.equal(forward(model,row),base[0]))


if __name__=="__main__":
    torch.set_num_threads(2)
    unittest.main()
