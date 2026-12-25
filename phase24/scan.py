"""Capture B28–32 query states and project matched component differences."""
import torch
from transformers.models.gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb

BLOCKS=(28,29,30,31,32)


def capture(model, ids, head18=None, state19=None):
    net=model.gpt_neox
    aux={}
    handles=[]
    def output(key):
        def hook(module,args,value):
            aux[key]=value[0,-1].clone()
        return hook
    def head_input(module,args):
        value=args[0]
        aux["head18"]=value[0,-1,21*128:22*128].clone()
        if head18 is not None:
            value=value.clone()
            value[0,-1,21*128:22*128]=head18
            return (value,*args[1:])
    def state_input(module,args):
        value=args[0]
        aux["state19"]=value[0,-1].clone()
        if state19 is not None:
            value=value.clone()
            value[0,-1]=state19
            return (value,*args[1:])
    def query_input(key):
        def hook(module,args):
            aux[key]=args[0][0,-1].clone()
        return hook
    def full_output(key):
        def hook(module,args,value):
            aux[key]=value
        return hook
    try:
        handles.append(net.layers[17].attention.dense.register_forward_pre_hook(head_input))
        handles.append(net.layers[19].register_forward_pre_hook(state_input))
        handles.append(net.rotary_emb.register_forward_hook(full_output("rope")))
        for block in BLOCKS:
            layer=net.layers[block-1]
            handles.extend((
                layer.attention.dense.register_forward_pre_hook(query_input((block,"heads"))),
                layer.attention.query_key_value.register_forward_hook(full_output((block,"qkv"))),
                layer.mlp.dense_h_to_4h.register_forward_hook(output((block,"pre"))),
                layer.mlp.dense_4h_to_h.register_forward_pre_hook(query_input((block,"post"))),
            ))
        result=collect(model,ids,28)
    finally:
        for h in handles:
            h.remove()
    result.update(aux)
    return result


def retained_tensors(data):
    # Fixed layout per prompt and block. QKV is raw, before rotary position embedding.
    values=[]
    for b in BLOCKS:
        for key in ("input","output","attention_ln","mlp_ln","attention","mlp","qkv"):
            values.append(data[b,key][0,-1])
        for key in ("heads","pre","post"):
            values.append(data[b,key])
    return torch.cat(values)


def decompose(model, base, changed, candidate_ids, gold, alternative, spans):
    net=model.gpt_neox
    ln=net.final_layer_norm
    weight=model.embed_out.weight[candidate_ids].float()
    contrast=(weight[gold]-weight[alternative])*ln.weight.float()
    contrast-=contrast.mean()
    unit=contrast/contrast.norm()
    bias=weight@ln.bias.float()
    weighted=weight*ln.weight.float()
    weighted-=weighted.mean(-1,keepdim=True)
    def scale(x):
        return (x.var(unbiased=False)+ln.eps).rsqrt()
    def state(record,b):
        return record[b,"output"][0,-1].float() if b>27 else record[28,"input"][0,-1].float()
    def decode(record,b,x):
        return record["native"][candidate_ids] if b==32 else (weighted@x)*scale(x)+bias
    def native(data):
        logits=data["native"]
        options=logits[candidate_ids]
        log_prob=logits.log_softmax(-1)
        return dict(mass=log_prob[candidate_ids].exp().sum().item(), entropy=-(log_prob.exp()*log_prob).sum().item(),
                    top=int(logits.argmax()),choice=int(options.argmax()),
                    gap=float(options.topk(2).values.diff().abs()[0]))
    states=[]
    for s in range(27,33):
        a,b=state(base,s),state(changed,s)
        delta=b-a
        projection=unit@delta
        remainder=delta-unit*projection
        states.append(dict(state=s,base=decode(base,s,a).tolist(),changed=decode(changed,s,b).tolist(),
                           norms=[a.norm().item(),b.norm().item()],scale=[scale(a).item(),scale(b).item()],
                           direct=projection.item(),remainder=remainder.norm().item(),
                           fixed_scale=(contrast@delta*scale(a)).item()))
    branches=[]
    heads=[]
    neurons=[]
    for b in BLOCKS:
        layer=net.layers[b-1]
        vectors=[state(data,s) for data in (base,changed) for s in (b-1,b)]
        x,y,u,v=vectors
        sx,sy,su,sv=[scale(z) for z in vectors]
        a0,m0=[base[b,k][0,-1].float() for k in ("attention","mlp")]
        a1,m1=[changed[b,k][0,-1].float() for k in ("attention","mlp")]
        da,dm=a1-a0,m1-m0
        # The common projection scale makes head and neuron rankings comparable within a pair.
        common=contrast*sx
        attn_natural=contrast@(a1*su-a0*sx)
        mlp_natural=contrast@(m1*su-m0*sx)
        norm_effect=contrast@(v*(sv-su)-y*(sy-sx))
        rounding=contrast@((v-u-a1-m1)*su-(y-x-a0-m0)*sx)
        define=lambda record,key:record[b,key][0,-1].float().norm().item()
        branches.append(dict(block=b,attention=(common@da).item(),mlp=(common@dm).item(),
                             attention_natural=attn_natural.item(),mlp_natural=mlp_natural.item(),
                             final_scale=norm_effect.item(),rounding=rounding.item(),
                             attention_norm=da.norm().item(),mlp_norm=dm.norm().item(),
                             attention_ln=[define(base,"attention_ln"),define(changed,"attention_ln")],
                             mlp_ln=[define(base,"mlp_ln"),define(changed,"mlp_ln")],
                             branch_error=max(float(((rec[b,"mlp"]+rec[b,"attention"])+rec[b,"input"]-rec[b,"output"]).abs().max())
                                              for rec in (base,changed))))
        coef=(common@layer.attention.dense.weight.float()).view(32,128)
        diff=(changed[b,"heads"].float()-base[b,"heads"].float()).view(32,128)
        head=(coef*diff).sum(-1)
        roles={}
        for j,record in enumerate((base,changed)):
            q,k,v=record[b,"qkv"].view(1,-1,32,384).transpose(1,2).chunk(3,-1)
            q,k=apply_rotary_pos_emb(q,k,*record["rope"])
            probability=((q[0,:,-1:].float() @ k[0].float().transpose(-1,-2))*layer.attention.scaling).squeeze(1).softmax(-1)
            signed=probability*(v[0].float()*coef[:,None]).sum(-1)
            for name,(lo,hi) in spans[j].items():
                values=torch.stack((probability[:,lo:hi].sum(-1),signed[:,lo:hi].sum(-1)),dim=1).tolist()
                roles.setdefault(name,{})[str(j)]=values
        heads.append(dict(block=b,values=head.tolist(),roles=roles))
        z=changed[b,"post"].float()-base[b,"post"].float()
        coefficients=common@layer.mlp.dense_4h_to_h.weight.float()
        neurons.append(z*coefficients)
    return dict(states=states,branches=branches,heads=heads,native=[native(base),native(changed)]),torch.stack(neurons)
