"""Frozen GPU collector for head and MLP attribution and component swaps."""
from contextlib import ExitStack


def capture_parts(model,row):
    net=model.gpt_neox
    heads,mlps,final={},{},{}

    def pre(store,key):
        return lambda _m,args: store.update({key:args[0][0,-1].clone()})

    def post(store,key):
        return lambda _m,_a,out: store.update({key:out[0,-1].clone()})

    with ExitStack() as stack:
        for i,layer in enumerate(net.layers):
            stack.callback(layer.attention.dense.register_forward_pre_hook(pre(heads,i)).remove)
            stack.callback(layer.mlp.register_forward_hook(post(mlps,i)).remove)
        stack.callback(net.final_layer_norm.register_forward_pre_hook(pre(final,"query")).remove)
        logits=forward(model,row)
    return logits,torch.stack(list(heads.values())),torch.stack(list(mlps.values())),final["query"]


def projection_axes(model,plan,rows):
    ordered=sorted({tuple(rows[j]["candidates"]) for group in plan["groups"][plan["parity_groups"]:]
                    for j in group["rows"].values()})
    ln=model.gpt_neox.final_layer_norm
    out=model.embed_out.weight
    axes=torch.stack([(out[a].float()-out[b].float())*ln.weight.float() for a,b in ordered])
    axes-=axes.mean(dim=-1,keepdim=True)
    per_head=torch.stack([axes@layer.attention.dense.weight.float() for layer in model.gpt_neox.layers],dim=1)
    return {p:(a,h) for p,a,h in zip(ordered,axes,per_head)}


def contributions(captured,axes,sign,eps):
    _,heads,mlps,final=captured
    axis,head_axes=axes
    scale=sign*(final.float().var(unbiased=False)+eps).rsqrt()
    h=(heads.float()*head_axes).reshape(32,32,128).sum(dim=-1)*scale
    m=(mlps.float()*axis).sum(dim=-1)*scale
    return torch.cat([h.flatten(),m]).tolist()


def component_entry(model,record,index):
    block=index//32 if index<1024 else index-1024
    layer=model.gpt_neox.layers[block]
    if index<1024:
        part=slice((index%32)*128,(index%32+1)*128)
        return layer.attention.dense,part,record[1][block,part],layer.attention.dense.weight[:,part]
    return layer.mlp,slice(None),record[2][block],None


def replace_write(model,row,module,part,replacement,attention):
    def edit(x):
        result=x.clone()
        result[0,-1,part]=replacement
        return result
    if attention:
        handle=module.register_forward_pre_hook(lambda _m,args:(edit(args[0]),*args[1:]))
    else:
        handle=module.register_forward_hook(lambda _m,_a,out:edit(out))
    try:
        return forward(model,row)
    finally:
        handle.remove()


def noise_like(value,donor,weight,seed):
    d=donor.float()-value.float()
    rng=torch.Generator(device=d.device).manual_seed(seed)
    n=torch.randn(d.shape,device=d.device,generator=rng)
    n-=d*(d*n).sum()/d.square().sum().clamp_min(1e-12)
    if weight is not None:
        mat=weight.float()
        ratio=(mat@d).norm()/(mat@n).norm().clamp_min(1e-12)
    else:
        ratio=d.norm()/n.norm().clamp_min(1e-12)
    return (value.float()+ratio*n).to(value.dtype)


def score_parts(model,plan,rows,output):
    axes=projection_axes(model,plan,rows)
    eps=model.gpt_neox.final_layer_norm.eps
    n=plan["parity_groups"]
    end=n+plan["discovery"]
    selection=None
    shams=0
    discovery=[]
    with (output/"scores.jsonl").open("w") as stream:
        def emit(record):
            print(json.dumps(record,allow_nan=False,separators=(",",":")),file=stream,flush=True)

        for i,g in enumerate(plan["groups"]):
            inputs={k:rows[j] for k,j in g["rows"].items()}
            if i<n:
                emit(dict(index=i,native={k:observe_logits(forward(model,r),r["candidates"]) for k,r in inputs.items()}))
                continue

            captures={k:capture_parts(model,r) for k,r in inputs.items()}
            native={k:observe_logits(c[0],inputs[k]["candidates"]) for k,c in captures.items()}
            if i<end:
                for k,s in native.items():
                    ref=g["reference"][k]
                    assert max(abs(a-b) for a,b in zip(s["logits"],ref["logits"]))<=.02
                    assert s["top_candidate"]==ref["top_candidate"]
                values={k:contributions(c,axes[tuple(inputs[k]["candidates"])],
                                        1 if g["gold"][k]==0 else -1,eps) for k,c in captures.items()}
                if native["first"]["top_candidate"]==g["gold"]["first"] and native["last"]["top_candidate"]!=g["gold"]["last"]:
                    discovery.append([a-b for a,b in zip(values["first"],values["last"])])
                emit(dict(index=i,native=native,contributions=values))
                if (i-n+1)%16==0:
                    print(f"Verified {i-n+1}/{plan['discovery']} head and MLP scan originals",flush=True)
                continue

            if selection is None:
                assert len(discovery)>=8,"too few position-sensitive discovery cases"
                rank=torch.tensor(discovery).mean(dim=0).tolist()
                selection=(sorted(range(1024),key=lambda j:(-rank[j],j))[:plan["head_count"]]
                           +sorted(range(1024,1056),key=lambda j:(-rank[j],j))[:plan["mlp_count"]])
                (output/"component-lock.json").write_text(json.dumps(dict(selected=selection,
                                                                         screened_cases=len(discovery),rank=rank)))
                print(f"Verified component lock with {len(discovery)} discovery errors",flush=True)
            effects={}
            for j in selection:
                arms={}
                for rec,src in (("last","first"),("first","last"),("agree_last","agree_first")):
                    module,part,base,weight=component_entry(model,captures[rec],j)
                    _,_,donor,_=component_entry(model,captures[src],j)
                    r=inputs[rec]
                    if i==end:
                        untouched=replace_write(model,r,module,part,base,j<1024)
                        assert torch.equal(untouched,captures[rec][0]),"component self-sham"
                        shams+=1
                    transplant=replace_write(model,r,module,part,donor,j<1024)
                    arms[rec]=observe_logits(transplant,r["candidates"])
                    if rec=="last":
                        noise=noise_like(base,donor,weight,274500+i*1056+j)
                        z=replace_write(model,r,module,part,noise,j<1024)
                        arms["noise"]=observe_logits(z,r["candidates"])
                effects[str(j)]=arms
            emit(dict(index=i,native=native,effects=effects))
            if (i-end+1)%8==0:
                print(f"Verified {i-end+1}/{plan['test']} component patch originals",flush=True)
    (output/"batch-audit.json").write_text(json.dumps(dict(shams=shams,
        component_lock_sha256=digest(output/"component-lock.json"))))
