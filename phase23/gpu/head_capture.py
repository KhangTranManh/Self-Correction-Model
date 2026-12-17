"""Measure the final query without modifying attention implementation or outputs."""
import torch
from transformers.models.gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb


def measure(model, forward, candidates, blocks=(18,19,20)):
    net=model.gpt_neox
    cache={}
    handles=[]
    def save(key):
        def hook(module,args,out):
            if key=="rope":
                cache[key]=out
            elif key[1]=="dense":
                cache[key]=(args[0][0,-1],out[0,-1])
            elif key[1]=="input":
                cache[key]=args[0][0,-1]
            else:
                cache[key]=out
        return hook
    try:
        handles.append(net.rotary_emb.register_forward_hook(save("rope")))
        for b in blocks:
            layer=net.layers[b-1]
            for name,module in (("input",layer.input_layernorm),("qkv",layer.attention.query_key_value),
                                ("dense",layer.attention.dense)):
                handles.append(module.register_forward_hook(save((b,name))))
        z=forward()
    finally:
        for h in handles:
            h.remove()
    ln=net.final_layer_norm
    w=model.embed_out.weight[candidates].float()*ln.weight.float()
    w=w-w.mean(-1,keepdim=True)
    outputs=[]
    tokens=[]
    for b in blocks:
        att=net.layers[b-1].attention
        d=att.head_size
        raw=cache[b,"qkv"]
        q,k,v=raw.view(1,raw.size(1),-1,3*d).transpose(1,2).chunk(3,dim=-1)
        q,k=apply_rotary_pos_emb(q,k,*cache["rope"])
        # The last query can attend to every token in these unpadded single examples.
        prob=((q[0,:,-1:].float() @ k[0].float().transpose(1,2))*att.scaling).squeeze(1).softmax(-1)
        ctx,out=cache[b,"dense"]
        scale=(cache[b,"input"].float().var(unbiased=False)+ln.eps).rsqrt()
        proj=w*scale
        ov=(proj @ att.dense.weight.float()).view(len(candidates),-1,d).permute(1,2,0)
        value_logits=v[0].float() @ ov
        head=(ctx.float().view(-1,1,d) @ ov).squeeze(1)
        bias=proj @ att.dense.bias.float()
        total=proj @ out.float()
        tokens.append(torch.cat([prob.unsqueeze(-1),value_logits],dim=-1))
        outputs.append(dict(head=head.tolist(),bias=bias.tolist(),total=total.tolist(),scale=scale.item(),
                            head_error=(head.sum(0)+bias-total).abs().max().item(),
                            source_error=((prob.unsqueeze(1)@value_logits).squeeze(1)-head).abs().max().item()))
    return z,outputs,torch.stack(tokens)
