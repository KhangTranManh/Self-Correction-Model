"""Exercise the packaged hooks with a tiny CPU NeoX model."""
import unittest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
from .direction_routes import scorer,POINTS


class RouteFixture(unittest.TestCase):
    @torch.inference_mode()
    def test_partial_and_group_clamps(self):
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
            inputs=code["route_inputs"](model,row,home,other,q,r,torch.randn(8).double())
            axis=code["read_axes"](model,{"groups":[{"rows":{"last":0}}],"parity_groups":0},[row])[6,7]
            for key,value in inputs.items():
                send={(18,21):value}
                trial=code["route_trial"](model,row,home,send,axis,1,None,22,None)
                self.assertEqual(len(trial["scan"]),462)
                lock=code["choose_routes"]({k:[trial["scan"]] for k in inputs},POINTS)
                chosen=lock[key]["selected"]
                self.assertEqual(len(set(chosen)),6)
                full=code["route_trial"](model,row,home,send,axis,1,chosen,22,(native,))
                self.assertEqual(len(full["paths"]),6)
                for k in ("free","fixed","attention_only","mlp_only"):
                    self.assertEqual(trial["arms"][k],full["arms"][k])
                for frozen,arm in (("attn","mlp_only"),("mlp","attention_only")):
                    edits={c:code["receiver_value"](model,home,*c) for c in POINTS if (c[1]<0)==(frozen=="mlp")}
                    z,_=capture(model,row,edits|send)
                    self.assertEqual(z[row["candidates"]].tolist(),full["arms"][arm]["logits"])
                self.assertTrue(torch.equal(native,forward(model,row)))


if __name__=="__main__":
    torch.set_num_threads(2)
    unittest.main()
