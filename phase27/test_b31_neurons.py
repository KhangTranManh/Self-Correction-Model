"""Check partial neuron replays against full forwards on a CPU NeoX model."""
import unittest
import torch
from transformers import GPTNeoXConfig,GPTNeoXForCausalLM
from .b31_neurons import scorer,panel,Tokenizer,TOKENIZER


class NeuronTest(unittest.TestCase):
    def test_panel(self):
        p=panel(Tokenizer.from_file(str(TOKENIZER)))
        self.assertEqual(len(set(x["prompt_hash"] for x in p.rows)),224)
        for i in range(56):
            self.assertEqual(sum(g["gold"] for g in p.groups[4*i:4*i+4]),2)

    @torch.inference_mode()
    def test_replay(self):
        code={"__name__":"fixture"}
        exec(scorer(),code)
        def forward(model,row):
            return model(torch.tensor([row["ids"]]),use_cache=False,logits_to_keep=1).logits[0,-1].float()
        code["forward"]=forward
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2731)
            cfg=GPTNeoXConfig(vocab_size=64,hidden_size=256,num_attention_heads=32,num_hidden_layers=32,
                              intermediate_size=384,max_position_embeddings=32,use_parallel_residual=True)
            model=GPTNeoXForCausalLM(cfg).eval().float()
            row=dict(ids=[1,2,3,4,5],candidates=[6,7])
            q,r=torch.linalg.qr(model.gpt_neox.layers[17].attention.dense.weight[:,168:176].double())
            home=code["neuron_capture"](model,row)
            edits,_=code["neuron_inputs"](model,row,1,home,q,r,.25)
            ids=[7,19,32,120,231]
            rec,a,w=code["neuron_case"](model,row,1,q,r,.25,{"top64":ids},True)
            for i,label in enumerate(("pos","neg")):
                live=code["neuron_capture"](model,row,edits[i])
                for mode,src,edit in (("clamp",home,edits[i]),("isolate",live,{})):
                    def hook(_m,args):
                        x=args[0].clone()
                        x[0,-1,ids]=src["activation"][0,-1,ids]
                        return (x,)
                    with model.gpt_neox.layers[30].mlp.dense_4h_to_h.register_forward_pre_hook(hook):
                        z=code["sender_capture"](model,row,edit)[0]
                    self.assertEqual(rec[label]["tests"]["top64"][mode],z[row["candidates"]].tolist())
            self.assertTrue(torch.equal(home["output"],forward(model,row)))


if __name__=="__main__":
    torch.set_num_threads(2)
    unittest.main()

