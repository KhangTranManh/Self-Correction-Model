"""Decompose the B20H11 query response and replay B31–32 at the final query."""
import torch
import torch.nn.functional as F


def collect_followup(model, ids, candidates):
    contexts = {}
    handles = []
    def save_dense(index):
        def hook(module, args, output):
            contexts[index] = args[0][0,-1].clone()
        return hook
    def collect_native():
        native.update(capture_live(model,ids,candidates))
        return native["logits"]
    native={}
    try:
        for b,layer in enumerate(model.gpt_neox.layers[:19],1):
            handles.append(layer.attention.dense.register_forward_hook(save_dense(b)))
        data=capture(model,lambda:collect_native())
    finally:
        for h in handles:
            h.remove()
    return data,contexts,native


def query_sources(model, reference, changed, candidates, proposal, pos):
    ca,ha,a = reference
    cb,hb,b = changed
    contrast=torch.full((4,),-1/3,device=a["logits"].device)
    contrast[proposal]=1
    ra=Replay(model,ca,20,[11],contrast,dict(candidates=candidates,proposal_pos=pos,verdict_pos=pos))
    rb=Replay(model,cb,20,[11],contrast,dict(candidates=candidates,proposal_pos=pos,verdict_pos=pos))
    _,k,v=ra.qkv
    q=ra.qkv[0][0,-1]
    other=rb.qkv[0][0,-1]
    # Undo query rotation on the keys to express QK scores in the raw query basis.
    _,keys=apply_rotary_pos_emb(k[None],k[None],ra.cos[:,-1:],-ra.sin[:,-1:])
    weight=ra.att.query_key_value.weight.view(32,3*ra.d,-1)[11,:ra.d].float()
    score_weight=(keys[0,0]@weight)*ra.att.scaling
    readout=(((v[0]@ra.wo[0])@ra.proj)).float()
    source=torch.zeros_like(readout)
    source[pos]=1.
    values=torch.stack((readout,source),dim=-1)
    x0,x1=ra.x,rb.x
    mod=ra.layer.input_layernorm
    grid=torch.cat((torch.tensor([0.,1.],device=x0.device),
                    (torch.arange(64,device=x0.device)+.5)/64))
    x=x0+grid[:,None]*(x1-x0)
    centered=x-x.mean(-1,keepdim=True)
    inverse=(centered.square().mean(-1,keepdim=True)+mod.eps).rsqrt()
    unit=centered*inverse
    norm=unit*mod.weight.float()
    score=(norm-norm[0])@score_weight.T+(k[0]@q)*ra.att.scaling
    probability=score.softmax(-1)
    output=probability@values
    derivative=probability[2:,:,None]*(values[None]-output[2:,None,:])
    gradient=(derivative.transpose(1,2)@score_weight)*mod.weight.float()
    grad=(inverse[2:,None,:]*(gradient-gradient.mean(-1,keepdim=True)-
                              unit[2:,None,:]*(gradient*unit[2:,None,:]).mean(-1,keepdim=True))).mean(0)
    attn=torch.stack([b["branches"][i,"a"].float()-a["branches"][i,"a"].float() for i in range(1,20)])
    mlp=torch.stack([b["branches"][i,"m"].float()-a["branches"][i,"m"].float() for i in range(1,20)])
    heads=[]
    for i in range(1,20):
        dense=model.gpt_neox.layers[i-1].attention.dense.weight
        projected=(grad@dense.float()).view(2,32,-1)
        heads.append((projected*(hb[i]-ha[i]).float().view(32,-1)).sum(-1).T)
    exact_prob=((torch.stack((q,other))@k[0].T)*ra.att.scaling).softmax(-1)
    exact=exact_prob@values
    return dict(attention=(attn@grad.T).tolist(),mlp=(mlp@grad.T).tolist(),
                heads=torch.stack(heads).tolist(), observed=(exact[1]-exact[0]).tolist(),
                rounding=((x1-x0-attn.sum(0)-mlp.sum(0))@grad.T).tolist(),
                quadrature=(output[1]-output[0]-grad@(x1-x0)).tolist(),
                q_precision=(exact[1]-exact[0]-output[1]+output[0]).tolist())


def late_factorial(model, pending, verdict, candidates):
    old31=pending["branches"][31,"m"]
    old32=pending["branches"][32,"m"]
    m31=verdict["branches"][31,"m"]
    layer=model.gpt_neox.layers[31]
    results={}
    for dose in (0.,.5,1.,2.):
        write=(m31.float()+dose*(old31.float()-m31.float())).to(m31.dtype)
        state=verdict["states"][31].clone()
        state[0,-1]=(write+verdict["branches"][31,"a"])+verdict["states"][30][0,-1]
        arms={}
        def observe(key):
            def hook(module,args,result):
                arms[key]=(result[0] if isinstance(result,tuple) else result)[0,-1].clone()
            return hook
        hooks=[layer.attention.register_forward_hook(observe("a")),layer.mlp.register_forward_hook(observe("m"))]
        try:
            out=layer(state,**verdict["params"][32])[0]
        finally:
            for hook in hooks:
                hook.remove()
        replaced=(old32+arms["a"])+state[0,-1]
        native=decode(model,out[0,-1],candidates)
        joint=decode(model,replaced,candidates)
        # Hold the baseline final-layer scale while comparing downstream writes.
        final=model.gpt_neox.final_layer_norm
        weight=model.embed_out.weight[candidates].float()*final.weight.float()
        weight=weight-weight.mean(-1,keepdim=True)
        base=verdict["states"][32][0,-1].float()
        x=out[0,-1].float()
        s0=(base.var(unbiased=False)+final.eps).rsqrt()
        s1=(x.var(unbiased=False)+final.eps).rsqrt()
        def project(vector):
            return (weight@vector).tolist()
        results[str(dose)]=dict(native=native,joint=joint,
            input=project((state[0,-1].float()-verdict["states"][31][0,-1].float())*s0),
            attn=project((arms["a"].float()-verdict["branches"][32,"a"].float())*s0),
            mlp=project((arms["m"].float()-verdict["branches"][32,"m"].float())*s0),
            scale=project(x*(s1-s0)))
    return results
