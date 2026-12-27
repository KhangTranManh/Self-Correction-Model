"""GPU collection for B18H21 to B20H25 interventions."""
from contextlib import ExitStack
from transformers.models.gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb


HEADS=((18,21),(20,25))
W=128


def path_run(model,row,sender=None,receiver=None,receiver_input=None,capture=False):
    net=model.gpt_neox
    cache={}

    def dense_hook(site,head,patch):
        part=slice(head*W,(head+1)*W)
        def hook(_module,args):
            x=args[0]
            if patch is not None:
                where,values=patch
                x=x.clone()
                x[0,where,part]=values
            if capture:
                cache[site,"head"]=x[0,:,part].clone()
            if patch is not None:
                return (x,*args[1:])
        return hook

    def qkv_hook(site,head,patch):
        def hook(_module,_args,out):
            y=out.reshape(1,-1,32,3,W)
            if patch is not None:
                y=y.clone()
                for kind,idx,value in patch:
                    y[0,idx,head,kind]=value
            if capture:
                cache[site,"qkv"]=y[0,:,head].clone()
            if patch is not None:
                return y.reshape_as(out)
        return hook

    with ExitStack() as stack:
        def attach(handle):
            stack.callback(handle.remove)
        for site,(b,h) in zip(("sender","receiver"),HEADS):
            layer=net.layers[b-1]
            patch=sender if site=="sender" else receiver
            if capture or (patch and patch[0]=="head"):
                attach(layer.attention.dense.register_forward_pre_hook(
                    dense_hook(site,h,patch[1] if patch and patch[0]=="head" else None)))
            if capture or (patch and patch[0]=="qkv"):
                attach(layer.attention.query_key_value.register_forward_hook(
                    qkv_hook(site,h,patch[1] if patch and patch[0]=="qkv" else None)))
        if capture:
            def save_out(_m,_a,out):
                cache["s18"]=(out[0] if isinstance(out,tuple) else out).clone()
            def save_final(_m,args):
                cache["final"]=args[0][0,-1].clone()
            def save_rope(_m,_a,out):
                cache["rope"]=out
            attach(net.layers[17].register_forward_hook(save_out))
            attach(net.final_layer_norm.register_forward_pre_hook(save_final))
            attach(net.rotary_emb.register_forward_hook(save_rope))
        if capture or receiver_input is not None:
            def override(_m,args):
                x=args[0] if receiver_input is None else receiver_input
                if capture:
                    cache["b20_in"]=x.clone()
                if receiver_input is not None:
                    return (x,*args[1:])
            attach(net.layers[19].register_forward_pre_hook(override))
        logits=forward(model,row)
    return logits,cache


def token_trace(model,cache,site,candidates,gold):
    b,h=HEADS[site=="receiver"]
    layer=model.gpt_neox.layers[b-1].attention
    query,key,value=(cache[site,"qkv"][:,i][None,None] for i in range(3))
    query,key=apply_rotary_pos_emb(query,key,*cache["rope"])
    score=(query[0,0,-1].float()@key[0,0].float().T)*layer.scaling
    attn=score.softmax(dim=0)
    expected=attn@value[0,0].float()
    error=(cache[site,"head"][-1].float()-expected).abs().max().item()
    normal=model.gpt_neox.final_layer_norm
    contrast=(model.embed_out.weight[candidates[gold]].float()
              -model.embed_out.weight[candidates[1-gold]].float())*normal.weight.float()
    contrast-=contrast.mean()
    scale=(cache["final"].float().var(unbiased=False)+normal.eps).rsqrt()
    weight=layer.dense.weight[:,h*W:(h+1)*W].float()
    signed=attn*(value[0,0].float()@(contrast@weight))*scale
    return dict(attention=attn.tolist(),signed_ov=signed.tolist(),error=error)


def norm_noise(base,changed,weight,seed):
    d=changed.float()-base.float()
    generator=torch.Generator(device=d.device).manual_seed(seed)
    n=torch.randn(d.shape,device=d.device,generator=generator)
    m=weight.float()
    wd,wn=m@d,m@n
    n-=d*((wd*wn).sum()/wd.square().sum().clamp_min(1e-12))
    n*=wd.norm()/(m@n).norm().clamp_min(1e-12)
    return (base.float()+n).to(base.dtype)


def route_trial(model,row,own,donor,positions,donor_positions,meta,gold,seed,extended,sham):
    raw_z,clean=own
    sender=("head",(positions,donor["sender","head"][donor_positions]))
    changed_z,changed=path_run(model,row,sender=sender,capture=True)
    home=clean["receiver","head"][-1]
    moved=changed["receiver","head"][-1]
    weight=model.gpt_neox.layers[19].attention.dense.weight[:,25*W:26*W]
    noise=norm_noise(home,moved,weight,seed)
    def write(value):
        return ("head",([-1],value[None]))
    def observe(z):
        return observe_logits(z,row["candidates"])
    result={"total":observe(changed_z)}
    for k,s,r in (("path",None,write(moved)),("clamp",sender,write(home)),("noise",None,write(noise))):
        z,_=path_run(model,row,sender=s,receiver=r)
        result[k]=observe(z)
    if sham:
        own_sender=("head",(positions,clean["sender","head"][positions]))
        z,_=path_run(model,row,sender=own_sender,receiver=write(home))
        z2,_=path_run(model,row,sender=sender,receiver=write(moved))
        assert torch.equal(z,raw_z) and torch.equal(z2,changed_z),"path sham and restore"
    trace=token_trace(model,changed,"receiver",row["candidates"],gold)
    native_read=clean["receiver","qkv"]
    patched_read=changed["receiver","qkv"]
    targets=meta["tokens"]
    result["diagnostics"]=dict(
        max_source_kv_delta=max((patched_read[targets[k],1:].float()-native_read[targets[k],1:].float()).abs().max().item()
                                for k in ("named","other")),
        receiver_write_norm=(weight.float()@(moved.float()-home.float())).norm().item(),
        noise_write_norm=(weight.float()@(noise.float()-home.float())).norm().item(),
        named_mass=sum(trace["attention"][i] for i in targets["named"]),
        other_mass=sum(trace["attention"][i] for i in targets["other"]),
        error=trace["error"])
    if extended:
        components={"Q":[(0,[-1])],
                    "K_named":[(1,targets["named"])],"V_named":[(2,targets["named"])],
                    "K_other":[(1,targets["other"])],"V_other":[(2,targets["other"])],
                    "KV_tables":[(j,targets["named"]+targets["other"]) for j in (1,2)]}
        for name,parts in components.items():
            patch=("qkv",[(j,idx,patched_read[idx,j]) for j,idx in parts])
            z,_=path_run(model,row,receiver=patch)
            result[name]=observe(z)
        # Carry only the B18 residual difference around the native B19 update.
        residual_delta=changed["s18"].float()-clean["s18"].float()
        direct_in=(clean["b20_in"].float()+residual_delta).to(clean["b20_in"].dtype)
        _,direct=path_run(model,row,receiver_input=direct_in,capture=True)
        z,_=path_run(model,row,receiver=write(direct["receiver","head"][-1]))
        result["residual_only"]=observe(z)
    return result


def score_head_path(model,plan,rows,output):
    audit=dict(shams=0,max_attention_error=0.)
    with (output/"scores.jsonl").open("w") as stream:
        for i,g in enumerate(plan["groups"]):
            inputs={key:rows[j] for key,j in g["rows"].items()}
            if i<plan["parity_groups"]:
                native={k:observe_logits(forward(model,r),r["candidates"]) for k,r in inputs.items()}
                record=dict(index=i,native=native)
            else:
                captures={k:path_run(model,r,capture=True) for k,r in inputs.items()}
                native={k:observe_logits(c[0],inputs[k]["candidates"]) for k,c in captures.items()}
                trace={k:{site:token_trace(model,c[1],site,inputs[k]["candidates"],g["gold"][k])
                          for site in ("sender","receiver")} for k,c in captures.items()}
                audit["max_attention_error"]=max(audit["max_attention_error"],
                                                   *(r["error"] for t in trace.values() for r in t.values()))
                routes={}
                for rec,src in (("last","first"),("first","last"),("agree_last","agree_first")):
                    a,b=(g["spans"][k] for k in (rec,src))
                    routes[rec]={}
                    for j,which in enumerate(("query","tables")):
                        def indexes(span):
                            return [-1] if which=="query" else span["tokens"]["named"]+span["tokens"]["other"]
                        sham=i==plan["parity_groups"]
                        routes[rec][which]=route_trial(model,inputs[rec],captures[rec],captures[src][1],
                                                        indexes(a),indexes(b),a,g["gold"][rec],72500+i*37+j,
                                                        rec=="last",sham)
                        audit["shams"]+=2*int(sham)
                record=dict(index=i,native=native,trace=trace,routes=routes)
                if (i-plan["parity_groups"]+1)%8==0:
                    print(f"Verified {i-plan['parity_groups']+1}/{plan['test']} head-path originals",flush=True)
            print(json.dumps(record,allow_nan=False,separators=(",",":")),file=stream,flush=True)
    (output/"batch-audit.json").write_text(json.dumps(audit))
