"""Patch the final query's MLP write and recompute the remaining GPT-NeoX blocks."""
import torch


def capture_live(model, ids, candidates):
    net = model.gpt_neox
    branches, states, parameters, handles = {}, {}, {}, []
    query = lambda tensor: tensor[0,-1].clone()
    def save(store, key, full=False):
        def hook(module, args, result):
            tensor = result[0] if isinstance(result, tuple) else result
            store[key] = tensor if full else query(tensor)
        return hook
    def args_at(block):
        def hook(module, args, kwargs):
            parameters[block] = kwargs.copy()
        return hook
    try:
        handles.append(net.embed_in.register_forward_hook(save(states,0)))
        for index, layer in enumerate(net.layers,1):
            handles.extend((layer.attention.register_forward_hook(save(branches,(index,"a"))),
                            layer.mlp.register_forward_hook(save(branches,(index,"m"))),
                            layer.register_forward_hook(save(states,index,full=index>=29))))
            if index>=31:
                handles.append(layer.register_forward_pre_hook(args_at(index),with_kwargs=True))
        logits = model(ids, use_cache=False, logits_to_keep=1).logits[0,-1].float()
    finally:
        for handle in handles:
            handle.remove()
    return dict(states=states, branches=branches, params=parameters, logits=logits)


def native_trace(model, record, candidates):
    states, branches = record["states"],record["branches"]
    x = torch.stack([states[i] if i<29 else states[i][0,-1] for i in range(33)])
    a,m = [torch.stack([branches[b,k] for b in range(1,33)]) for k in ("a","m")]
    assert torch.equal((m+a)+x[:-1],x[1:]), "parallel residual order"
    state,attn,mlp = x.float(),a.float(),m.float()
    ln = model.gpt_neox.final_layer_norm
    w = model.embed_out.weight[candidates].float()
    scale = (state.var(-1,unbiased=False,keepdim=True)+ln.eps).rsqrt()
    def proj(t):
        return ((t-t.mean(-1,keepdim=True))*ln.weight.float()) @ w.T
    lens = proj(state)*scale + w @ ln.bias.float()
    attention, mlp_in = proj(attn)*scale[:-1],proj(mlp)*scale[:-1]
    rescale = proj(state[1:])*(scale[1:]-scale[:-1])
    rounding = proj(state[1:]-state[:-1]-attn-mlp)*scale[:-1]
    error = (lens.diff(dim=0)-attention-mlp_in-rescale-rounding).abs().max().item()
    data = {k:t.tolist() for k,t in dict(lens=lens,attention=attention,mlp=mlp_in,
                                       rescale=rescale,rounding=rounding,scale=scale.flatten()).items()}
    data["reconstruction"]=error
    return data,torch.cat([x,a,m])


def decode(model, vector, candidates):
    logits = model.embed_out(model.gpt_neox.final_layer_norm(vector).unsqueeze(0))[0].float()
    return dict(logits=logits[candidates].tolist(), mass=logits.softmax(-1)[candidates].sum().item(),
                top_id=int(logits.argmax()))


def replace(model, record, block, write, candidates):
    state = record["states"][block].clone()
    incoming = record["states"][block-1][0,-1]
    native = record["branches"][block,"m"]
    state[0,-1] = (write + record["branches"][block,"a"])+incoming
    local = decode(model,state[0,-1],candidates)
    downstream = list(model.gpt_neox.layers[block:])
    for index, layer in enumerate(downstream,block+1):
        state = layer(state,**record["params"][index])[0]
    outcome = decode(model,state[0,-1],candidates) if downstream else local.copy()
    outcome["local_logits"] = local["logits"]
    outcome["norm"] = (write.float()-native.float()).norm().item()
    return outcome


def interventions(model, captures, candidates, group, labels=("P","Q")):
    baseline = captures[0]
    results = {}
    for index, label in enumerate(labels,1):
        verdict = captures[index]
        write_n = baseline["branches"][31,"m"]
        write_v = verdict["branches"][31,"m"]
        difference = write_v.float()-write_n.float()
        norm = difference.norm()
        arms = dict(
            clamp=replace(model,verdict,31,write_n,candidates),
            restore=replace(model,verdict,31,write_v,candidates),
            transfer_0=replace(model,baseline,31,write_n,candidates),
            transfer_half=replace(model,baseline,31,(write_n.float()+difference*.5).to(write_n.dtype),candidates),
            transfer_1=replace(model,baseline,31,write_v,candidates),
        )
        for block in (30,32):
            arms[f"B{block}"]=replace(model,verdict,block,baseline["branches"][block,"m"],candidates)
            arms[f"B{block}_self"]=replace(model,verdict,block,verdict["branches"][block,"m"],candidates)
        generator = torch.Generator(device=write_v.device).manual_seed(230217+group*2+index)
        for j in range(5):
            direction = torch.randn(write_v.shape,device=write_v.device,generator=generator)
            noise = direction*(norm/direction.norm())
            target = (write_v.float()+noise).to(write_v.dtype)
            arms[f"noise{j+1}"]=replace(model,verdict,31,target,candidates)
        results[label]=arms
    return results
