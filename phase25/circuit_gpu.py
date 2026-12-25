"""Sender × receiver clamp on a locked R25-3 selector route."""
import torch


def receiver_run(model,reference,boundary,state,receiver,operation=None,with_local=False):
    target=model.gpt_neox.layers[receiver-1]
    heads=model.config.num_attention_heads
    width=model.config.hidden_size//heads
    cache={}
    hooks=[]
    name,value,positions,head=(None,None,None,None) if operation is None else operation
    def capture_out(key):
        def hook(module,args,output):
            x=output[0] if isinstance(output,tuple) else output
            if operation is None:
                cache[key]=x[0,-1].clone() if key!="qkv" else x[0].view(-1,heads,3,width).clone()
            if key==name:
                y=x.clone()
                y[0,-1]=value
                return (y,*output[1:]) if isinstance(output,tuple) else y
            if key=="qkv" and name in ("Q","K","V"):
                y=x.clone().view(1,-1,heads,3,width)
                y[0,positions,head,("Q","K","V").index(name)]=value
                return y.view_as(x)
        return hook
    def capture_in(key):
        def hook(module,args):
            x=args[0]
            if operation is None:
                cache[key]=x[0,-1].clone()
            if key==name:
                y=x.clone()
                if key=="head":
                    y[0,-1,head*width:(head+1)*width]=value
                else:
                    y[0,-1,positions]=value
                return (y,*args[1:])
        return hook
    try:
        hooks.extend((target.attention.register_forward_hook(capture_out("attention")),
                      target.mlp.register_forward_hook(capture_out("mlp")),
                      target.attention.query_key_value.register_forward_hook(capture_out("qkv")),
                      target.attention.dense.register_forward_pre_hook(capture_in("head")),
                      target.mlp.dense_4h_to_h.register_forward_pre_hook(capture_in("neurons"))))
        if with_local:
            def keep_local(module,args,output):
                hidden=output[0] if isinstance(output,tuple) else output
                cache["local"]=hidden[0,-1].clone()
            hooks.append(target.register_forward_hook(keep_local))
        logits=replay_suffix(model,reference,boundary,state)
    finally:
        for hook in hooks:
            hook.remove()
    return logits,cache


def component(cache,op,positions,head,width):
    if op in ("Q","K","V"):
        return cache["qkv"][positions,head,("Q","K","V").index(op)]
    if op=="head":
        return cache["head"][head*width:(head+1)*width]
    if op=="neurons":
        return cache["neurons"][positions]
    return cache[op]


def incoming_to(model,reference,source,state,target):
    x=state
    for j,layer in enumerate(model.gpt_neox.layers[source:target],source):
        x=layer(x,**reference[j][1])[0]
    return x


def circuit_trial(model,base,donor,b,route,meta,options,candidates,seed,sentinel,with_local=False):
    reference,native=base
    other=donor[0]
    clean_state=reference[b][0]
    changed=clean_state.clone()
    positions=[-1] if route=="query" else sorted({i for lo,hi in meta["spans"]["cues"] for i in range(lo,hi)})
    changed[0,positions]=other[b][0][0,positions]
    values=sorted({i for name in ("X","Y") for i in range(*meta["spans"]["sources"][name]["queried_value"])})
    width=model.config.hidden_size//model.config.num_attention_heads
    rng=torch.Generator(device=clean_state.device).manual_seed(seed)
    def lens(z,cache,receiver):
        if receiver==32:
            return z[options].tolist()
        state=model.gpt_neox.final_layer_norm(cache["local"])
        return torch.nn.functional.linear(state,model.embed_out.weight[options]).float().tolist()
    output={}
    for c in candidates:
        receiver=c["block"]
        h=c.get("head",0)
        boundary=receiver-1
        clean_input=incoming_to(model,reference,b,clean_state,boundary)
        treated_input=incoming_to(model,reference,b,changed,boundary)
        baseline,start=receiver_run(model,reference,boundary,clean_input,receiver,with_local=with_local)
        treated,end=receiver_run(model,reference,boundary,treated_input,receiver,with_local=with_local)
        assert torch.equal(baseline,native),"receiver replay mismatch"
        result=dict(m00=baseline[options].tolist(),m10=treated[options].tolist(),arms={})
        if with_local:
            result.update(local_m00=lens(baseline,start,receiver),local_m10=lens(treated,end,receiver))
        for op in c["operations"]:
            idx=[-1] if op=="Q" else values if op in ("K","V") else c.get("neurons")
            a=component(start,op,idx,h,width)
            d=component(end,op,idx,h,width)
            clamp,local_clamp=receiver_run(model,reference,boundary,treated_input,receiver,(op,a,idx,h),with_local)
            delta=a.float()-d.float()
            size=delta.norm()
            noise=torch.randn(delta.shape,device=d.device,generator=rng)
            if size>0:
                noise-=delta*((noise*delta).sum()/size.square())
            noise=(d.float()+noise*(size/noise.norm().clamp_min(1e-12))).to(d.dtype)
            control,local_noise=receiver_run(model,reference,boundary,treated_input,receiver,(op,noise,idx,h),with_local)
            if sentinel:
                sham,_=receiver_run(model,reference,boundary,clean_input,receiver,(op,a,idx,h))
                restored,_=receiver_run(model,reference,boundary,treated_input,receiver,(op,d,idx,h))
                assert torch.equal(sham,baseline) and torch.equal(restored,treated),"receiver sham and restoration"
            result["arms"][op]=dict(m11=clamp[options].tolist(),noise=control[options].tolist(),
                                    norm=size.item(),noise_norm=(noise.float()-d.float()).norm().item())
            if with_local:
                result["arms"][op].update(local_m11=lens(clamp,local_clamp,receiver),
                                          local_noise=lens(control,local_noise,receiver))
        output[str(receiver)]=result
    return output
