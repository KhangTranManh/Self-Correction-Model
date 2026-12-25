"""Collect a frozen all-depth remap trace and the mid-block attention scan."""
import torch
from transformers.models.gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb


def trace_capture(model,row,meta,projection,files,scan):
    net=model.gpt_neox
    spans=meta["spans"]
    source=spans["sources"]
    cue=spans["cues"]
    positions=[-1,cue[0][-1]-1,cue[-1][-1]-1]
    positions.extend(source[a][f"queried_{field}"][-1]-1 for field in ("key","value") for a in ("X","Y"))
    selected=[]
    writes={}
    heads={}
    aux={}
    handles=[]
    def state_hook(module,args,result):
        state=result[0] if isinstance(result,tuple) else result
        selected.append(state[0,positions].clone())
    def save(key,query=False):
        def record(module,args,value):
            out=value[0] if isinstance(value,tuple) else value
            aux[key]=out[0,-1].clone() if query else out
        return record
    def input_save(key):
        def record(module,args):
            aux[key]=args[0][0,-1].clone()
        return record
    ids=tokens(row)
    try:
        handles.append(net.embed_in.register_forward_hook(state_hook))
        def rotary(module,args,value):
            aux["rotary"]=value
        handles.append(net.rotary_emb.register_forward_hook(rotary))
        for b,layer in enumerate(net.layers,1):
            handles.append(layer.register_forward_hook(state_hook))
            for label,module in (("attn",layer.attention),("mlp",layer.mlp),
                                 ("attn_ln",layer.input_layernorm),("mlp_ln",layer.post_attention_layernorm)):
                handles.append(module.register_forward_hook(save((b,label),True)))
            if b in scan:
                handles.extend([layer.attention.dense.register_forward_pre_hook(input_save((b,"heads"))),
                                layer.attention.query_key_value.register_forward_hook(save((b,"qkv")))])
        z=model(ids,use_cache=False,logits_to_keep=1).logits[0,-1].float()
    finally:
        for h in handles:
            h.remove()
    states=torch.stack(selected)
    assert states.shape[0]==33
    states[:,0].contiguous().cpu().numpy().tofile(files["query"])
    projected=(states.float()@projection).half()
    projected.cpu().numpy().tofile(files["projected"])
    options=row["candidates"]
    ln=net.final_layer_norm
    weights=model.embed_out.weight[options].float()
    native=z[options].tolist()
    lens=torch.nn.functional.linear(ln(states),model.embed_out.weight[options]).float()
    fixed=(weights*ln.weight.float())
    fixed=fixed-fixed.mean(dim=-1,keepdim=True)
    scales=(states[:,0].float().var(dim=-1,unbiased=False)+ln.eps).rsqrt()
    fixed_lens=(states.float()@fixed.T)*scales[20]+(weights@ln.bias.float())
    branch_stacked=torch.stack([aux[b,name] for b in range(1,33) for name in ("attn","mlp")]).reshape(32,2,-1)
    reconstruct=(branch_stacked[:,1]+branch_stacked[:,0])+states[:-1,0]
    assert torch.equal(reconstruct,states[1:,0]),"parallel residual reconstruction"
    for b in range(1,33):
        writes[str(b)]=dict(candidate=(branch_stacked[b-1].float()@fixed.T*scales[20]).tolist(),
                            norm=[aux[b,k].float().norm().item() for k in ("attn","mlp","attn_ln","mlp_ln")])
    for b in scan:
        layer=net.layers[b-1]
        nh=model.config.num_attention_heads
        head_dim=model.config.hidden_size//nh
        q,k,v=aux[b,"qkv"].view(1,-1,nh,3*head_dim).transpose(1,2).chunk(3,-1)
        q,k=apply_rotary_pos_emb(q,k,*aux["rotary"])
        scores=((q[0,:,-1:].float()@k[0].float().transpose(-1,-2))*layer.attention.scaling).squeeze(1)
        probability=scores.softmax(dim=-1)
        coef=(fixed@layer.attention.dense.weight.float()).view(len(options),nh,head_dim)
        head_write=(coef*aux[b,"heads"].float().view(nh,head_dim)[None]).sum(dim=-1)*scales[20]
        attribution=torch.einsum("ohd,htd->oht",coef,v[0].float())*probability[None]*scales[20]
        records={}
        for label,item in source.items():
            for field in ("table","queried_key","queried_value"):
                lo,hi=item[field]
                name=label+"_"+field
                records[name]=dict(mass=probability[:,lo:hi].sum(-1).tolist(),
                                   qk=scores[:,lo:hi].mean(-1).tolist(),
                                   ov=attribution[:,:,lo:hi].sum(-1).tolist())
        # Exact Q/K/V on the locked eight-original technical subset.
        if meta["retain_qkv"]:
            uv=aux[b,"qkv"][0,positions].contiguous()
            uv.cpu().numpy().tofile(files["qkv"])
        heads[str(b)]=dict(write=head_write.tolist(),sources=records)
    return dict(native=native,lens=lens.tolist(),fixed=fixed_lens.tolist(),writes=writes,heads=heads,
                scale=scales[20].item(),bias=(weights@ln.bias.float()).tolist())
