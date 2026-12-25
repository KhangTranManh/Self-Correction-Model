"""Test residual carriage and induced writes on the same S27 perturbation."""
import torch


def downstream(model, data, incoming, edit_block=None, writes=None):
    layers=model.gpt_neox.layers
    x=data[28,"input"].clone()
    x[0,-1]=incoming
    trace={}
    captured={}
    def observe(b,key,overwrite):
        def hook(module,args,out):
            raw=out[0] if isinstance(out,tuple) else out
            if overwrite is not None:
                raw=raw.clone()
                raw[0,-1]=overwrite
            captured[b,key]=raw[0,-1].clone()
            return ((raw,*out[1:]) if isinstance(out,tuple) else raw) if overwrite is not None else None
        return hook
    states=[x[0,-1]]
    for block in range(28,33):
        layer=layers[block-1]
        use=writes if block==edit_block else {}
        handles=[layer.attention.register_forward_hook(observe(block,"attention",use.get("attention"))),
                 layer.mlp.register_forward_hook(observe(block,"mlp",use.get("mlp")))]
        try:
            x=layer(x,**data[block,"kwargs"])[0]
        finally:
            for h in handles:
                h.remove()
        states.append(x[0,-1])
    trace["states"]=torch.stack(states)
    trace["native"]=readout(model,x)
    trace["writes"]=captured
    return trace


def test_bridge(model, base, donor, candidates, seed):
    clean_in=base[28,"input"][0,-1]
    treat_in=donor[28,"input"][0,-1]
    clean=downstream(model,base,clean_in)
    treated=downstream(model,base,treat_in)
    assert torch.equal(clean["native"],base["native"]),"clean replay"
    def logits(data):
        raw=model.embed_out(model.gpt_neox.final_layer_norm(data["states"])).float()[:,candidates]
        raw[-1]=data["native"][candidates]
        return raw.tolist()
    changes={}
    for b in range(28,33):
        changes[b]={branch:clean["writes"][b,branch].float()-treated["writes"][b,branch].float()
                    for branch in ("attention","mlp")}
    norms={b:sum(changes[b].values()).norm().item() for b in changes}
    common=min(norms.values())
    rng=torch.Generator(device=clean_in.device).manual_seed(seed)
    arms={}
    for b in changes:
        original={k:clean["writes"][b,k] for k in changes[b]}
        induced={k:treated["writes"][b,k] for k in changes[b]}
        native_self=downstream(model,base,clean_in,b,original)
        restore=downstream(model,base,treat_in,b,induced)
        assert torch.equal(native_self["native"],clean["native"]) and torch.equal(restore["native"],treated["native"])
        keep=downstream(model,base,treat_in,b,original)
        f=common/norms[b] if norms[b] else 0.
        matched={name:(induced[name].float()+f*delta).to(induced[name].dtype) for name,delta in changes[b].items()}
        normal=torch.randn(clean_in.shape,device=clean_in.device,generator=rng)
        random_matched={"mlp":(induced["mlp"].float()+normal*(common/normal.norm())).to(induced["mlp"].dtype)}
        matched_pass=downstream(model,base,treat_in,b,matched)
        noise_pass=downstream(model,base,treat_in,b,random_matched)
        arms[str(b)]=dict(both=logits(keep),matched=logits(matched_pass),noise=logits(noise_pass),
                          norm=norms[b],actual_matched_norm=sum(matched[k].float()-induced[k].float() for k in changes[b]).norm().item())
        if b in (31,32):
            for branch,value in original.items():
                arms[str(b)][branch]=logits(downstream(model,base,treat_in,b,{branch:value}))
            arms[str(b)]["transfer"]=logits(downstream(model,base,clean_in,b,induced))
    return dict(clean=logits(clean),treatment=logits(treated),arms=arms,common_norm=common,
                input_norm=(treat_in.float()-clean_in.float()).norm().item())
