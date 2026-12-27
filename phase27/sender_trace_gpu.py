"""Track downstream responses to a B18H21 query write."""
from contextlib import ExitStack


BLOCKS=tuple(range(19,33))


def sender_capture(model,row,edits=None,record=False,fixed=None):
    net=model.gpt_neox
    cache={}
    edits={} if edits is None else edits

    def save_state(_m,_a,out):
        cache["s18"]=(out[0] if isinstance(out,tuple) else out)[0,-1].clone()

    def save_final(_m,args):
        cache["final"]=args[0][0,-1].clone()

    def head_hook(b,patches):
        def hook(_m,args):
            x=args[0]
            if patches:
                x=x.clone()
                for part,value in patches:
                    x[0,-1,part]=value
            if record:
                cache[b,"heads"]=x[0,-1].clone()
            if patches:
                return (x,*args[1:])
        return hook

    def branch_hook(b,kind,replacement):
        def hook(_m,_a,out):
            x=out[0] if isinstance(out,tuple) else out
            if replacement is not None:
                x=x.clone()
                x[0,-1]=replacement
            if record:
                cache[b,kind]=x[0,-1].clone()
            if fixed is not None:
                x=x.clone()
                x[0,-1]=fixed[b,kind]
            if fixed is not None or replacement is not None:
                return (x,*out[1:]) if isinstance(out,tuple) else x
        return hook

    with ExitStack() as stack:
        def attach(handle):
            stack.callback(handle.remove)
        # Keep head indices zero-based and use the model's actual concatenated width.
        width=model.config.hidden_size//model.config.num_attention_heads
        sender=net.layers[17].attention.dense
        x=edits.get((18,21))
        if record or x is not None:
            patches=[] if x is None else [(slice(21*width,22*width),x)]
            attach(sender.register_forward_pre_hook(head_hook(18,patches)))
        if record:
            attach(net.layers[17].register_forward_hook(save_state))
            attach(net.final_layer_norm.register_forward_pre_hook(save_final))
        for b in BLOCKS:
            layer=net.layers[b-1]
            patches=[(slice(h*width,(h+1)*width),v) for (k,h),v in edits.items() if k==b and h>=0]
            if record or patches:
                attach(layer.attention.dense.register_forward_pre_hook(head_hook(b,patches)))
            mlp=edits.get((b,-1))
            if record or mlp is not None or fixed is not None:
                attach(layer.mlp.register_forward_hook(branch_hook(b,"mlp",mlp)))
            if record or fixed is not None:
                attach(layer.attention.register_forward_hook(branch_hook(b,"attn",None)))
        return forward(model,row),cache


def receiver_value(model,c,b,h):
    width=model.config.hidden_size//model.config.num_attention_heads
    if h<0:
        return c[b,"mlp"]
    return c[b,"heads"][h*width:(h+1)*width]


def receiver_noise(model,base,changed,b,h,seed):
    delta=changed.float()-base.float()
    rng=torch.Generator(device=delta.device).manual_seed(seed)
    noise=torch.randn(delta.shape,device=delta.device,generator=rng)
    if h>=0:
        width=model.config.hidden_size//model.config.num_attention_heads
        w=model.gpt_neox.layers[b-1].attention.dense.weight[:,h*width:(h+1)*width].float()
        d,n=w@delta,w@noise
    else:
        d,n=delta,noise
    noise-=delta*(d*n).sum()/d.square().sum().clamp_min(1e-12)
    n=w@noise if h>=0 else noise
    replacement=(base.float()+noise*d.norm()/n.norm().clamp_min(1e-12)).to(base.dtype)
    actual=replacement.float()-base.float()
    measured=w@actual if h>=0 else actual
    return replacement,d.norm().item(),measured.norm().item()


def read_axes(model,plan,rows):
    net=model.gpt_neox
    candidates=sorted({tuple(rows[j]["candidates"]) for g in plan["groups"][plan["parity_groups"]:]
                       for j in g["rows"].values()})
    weight=model.embed_out.weight
    axes=torch.stack([(weight[a].float()-weight[b].float())*net.final_layer_norm.weight.float()
                      for a,b in candidates])
    axes-=axes.mean(dim=-1,keepdim=True)
    heads=torch.stack([axes@net.layers[b-1].attention.dense.weight.float() for b in BLOCKS],dim=1)
    return {p:(a,h) for p,a,h in zip(candidates,axes,heads)}


def trace_contributions(model,home,changed,projection,sign):
    axis,head_axes=projection
    normal=model.gpt_neox.final_layer_norm
    scale=sign*(home["final"].float().var(unbiased=False)+normal.eps).rsqrt()
    pieces=[]
    for i,b in enumerate(BLOCKS):
        heads=changed[b,"heads"].float()-home[b,"heads"].float()
        mlp=changed[b,"mlp"].float()-home[b,"mlp"].float()
        h=(heads*head_axes[i]).reshape(model.config.num_attention_heads,-1).sum(dim=-1)*scale
        pieces.extend(h.tolist())
        pieces.append((mlp@axis*scale).item())
    return pieces


def sender_trial(model,row,base,donor,selected,tag,seed,sentinel):
    native_z,native=base
    s=(18,21)
    transfer={s:receiver_value(model,donor,18,21)}
    changed_z,changed=sender_capture(model,row,transfer,True)
    def observe(z):
        return observe_logits(z,row["candidates"])
    result=dict(native=observe(native_z),total=observe(changed_z))
    components={}
    pure=None
    if tag=="last":
        residual_z,pure=sender_capture(model,row,transfer,True,fixed=native)
        result["residual_only"]=observe(residual_z)
        if sentinel:
            self_z,_=sender_capture(model,row,{s:receiver_value(model,native,18,21)},fixed=native)
            assert torch.equal(self_z,native_z),"residual-only self-sham"
    home={c:receiver_value(model,native,*c) for c in selected}
    moved={c:receiver_value(model,changed,*c) for c in selected}
    for index,c in enumerate(selected):
        key=f"{c[0]}:{c[1]}"
        isolated,_=sender_capture(model,row,{c:moved[c]})
        components[key]=dict(path=observe(isolated))
        if tag!="last":
            continue
        clamped,_=sender_capture(model,row,transfer | {c:home[c]})
        noise,pnorm,nnorm=receiver_noise(model,home[c],moved[c],*c,seed+index)
        noise_z,_=sender_capture(model,row,{c:noise})
        strict,_=sender_capture(model,row,{c:receiver_value(model,pure,*c)})
        components[key].update(clamp=observe(clamped),noise=observe(noise_z),strict=observe(strict),
                               norms=[pnorm,nnorm])
        if sentinel:
            sham_z,_=sender_capture(model,row,{c:home[c]})
            restore_z,_=sender_capture(model,row,transfer | {c:moved[c]})
            assert torch.equal(sham_z,native_z) and torch.equal(restore_z,changed_z),"receiver sham and restore"
    if tag=="last":
        joint,_=sender_capture(model,row,moved)
        joint_clamp,_=sender_capture(model,row,transfer | home)
        result.update(joint=observe(joint),joint_clamp=observe(joint_clamp))
    result["components"]=components
    return result


def score_sender_trace(model,plan,rows,output):
    axes=read_axes(model,plan,rows)
    points=[(b,h) for b in BLOCKS for h in (*range(32),-1)]
    n=plan["parity_groups"]
    end=n+plan["discovery"]
    contributions=[]
    selected=None
    with (output/"scores.jsonl").open("w") as stream:
        for i,g in enumerate(plan["groups"]):
            inputs={k:rows[j] for k,j in g["rows"].items()}
            if i<n:
                native={k:observe_logits(forward(model,r),r["candidates"]) for k,r in inputs.items()}
                record=dict(index=i,native=native)
            else:
                captures={k:sender_capture(model,r,record=True) for k,r in inputs.items()}
                if i<end:
                    row=inputs["last"]
                    donor=receiver_value(model,captures["first"][1],18,21)
                    s=(18,21)
                    z,changed=sender_capture(model,row,{s:donor},True)
                    home=captures["last"][1]
                    ref=g["reference"]
                    assert torch.equal(z[row["candidates"]],torch.tensor(ref["total"]["logits"],device=z.device))
                    raw=captures["last"][0]
                    assert torch.equal(raw[row["candidates"]],torch.tensor(ref["native"]["logits"],device=z.device))
                    path=trace_contributions(model,home,changed,axes[tuple(row["candidates"])],
                                             1 if g["gold"]["last"]==0 else -1)
                    contributions.append(path)
                    record=dict(index=i,contributions=path,
                                native=observe_logits(raw,row["candidates"]),
                                total=observe_logits(z,row["candidates"]))
                    if (i-n+1)%16==0:
                        print(f"Verified {i-n+1}/{plan['discovery']} downstream trace originals",flush=True)
                else:
                    if selected is None:
                        rank=torch.tensor(contributions).mean(dim=0).tolist()
                        selected=[]
                        for sign in (-1,1):
                            for mlp in (False,True):
                                order=sorted((j for j,c in enumerate(points) if (c[1]<0)==mlp),
                                             key=lambda j:(-sign*rank[j],j))
                                selected.extend(points[j] for j in order[:2])
                        assert len(set(selected))==len(selected)
                        (output/"component-lock.json").write_text(json.dumps(dict(selected=selected,points=points,rank=rank)))
                        print("Verified lock of eight receivers",flush=True)
                    trials={}
                    for tag,other in (("last","first"),("first","last"),("agree_last","agree_first")):
                        trials[tag]=sender_trial(model,inputs[tag],captures[tag],captures[other][1],selected,
                                                 tag,218000+i*16,i==end)
                    record=dict(index=i,trials=trials)
                    if (i-end+1)%8==0:
                        print(f"Verified {i-end+1}/{plan['test']} sender-to-receiver originals",flush=True)
            print(json.dumps(record,allow_nan=False,separators=(",",":")),file=stream,flush=True)
    (output/"batch-audit.json").write_text(json.dumps(dict(shams=1+2*len(selected),
        component_lock_sha256=digest(output/"component-lock.json"))))
