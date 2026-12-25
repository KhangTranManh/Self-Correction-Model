"""GPU routines embedded into the frozen extension packages."""
import torch


def tokens(row):
    return torch.tensor([row["ids"]],device="cuda")


def forward(model,row):
    return model(tokens(row),use_cache=False,logits_to_keep=1).logits[0,-1].float()


def observe_logits(z, candidates):
    c = z[candidates]
    mass = z.softmax(0)[candidates].sum()
    top = int(z.argmax())
    return dict(logits=c.tolist(),top=top,mass=mass.item(),entropy=torch.special.entr(z.softmax(0)).sum().item(),
                gap=c.topk(2).values.diff().abs().item(),top_candidate=int(c.argmax()),
                tie=bool((c==c.max()).sum()>1))


def preserve(model, rows, group, policy):
    base = collect(model,tokens(rows["base"]),31)
    options = rows["base"]["candidates"]
    ordinary = observe_logits(base["native"],options)
    retry = observe_logits(forward(model,rows["retry"]),options)
    role = group["role"].split("_")[0]
    eligible = (group["family"]=="rule" and role in ("conflict","agreement")) or (
                group["family"]=="feedback" and role=="rejected")
    # The rule eligibility must also be identical for agreement and conflict.
    fired = eligible and ordinary["gap"]<=policy["max_gap"]
    own=base[31,"mlp"][0,-1]
    native = replay(model,base,31,mlp=own)
    assert torch.equal(native,base["native"]),"preservation self-sham"
    if fired:
        donor = collect(model,tokens(rows["donor"]),31)
        value = torch.lerp(own.float(),donor[31,"mlp"][0,-1].float(),policy["dose"]).to(own.dtype)
        z = replay(model,base,31,mlp=value)
        patch_norm=(value.float()-own.float()).norm().item()
    else:
        z=native
        patch_norm=0.
    return dict(base=ordinary,retry=retry,matched_retry=retry if fired else ordinary,
                patched=observe_logits(z,options),eligible=eligible,fired=fired,norm=patch_norm)


def group_interventions(model, base, incoming, clean, treated, options, groups, seed):
    layer = model.gpt_neox.layers[30]
    features = []
    handle=layer.mlp.dense_4h_to_h.register_forward_pre_hook(
        lambda module,args: features.append(args[0][0,-1].float().clone()))
    try:
        for value in (base[28,"input"][0,-1], incoming):
            downstream(model,base,value)
    finally:
        handle.remove()
    delta = features[0]-features[1]
    weight = layer.mlp.dense_4h_to_h.weight
    own=treated["writes"][31,"mlp"]
    full=clean["writes"][31,"mlp"].float()-own.float()
    generator=torch.Generator(device=own.device).manual_seed(seed)

    def effect(write):
        patched=(own.float()+write).to(own.dtype)
        logits=downstream(model,base,incoming,31,{"mlp":patched})["native"][options].tolist()
        return dict(logits=logits,norm=(patched.float()-own.float()).norm().item())

    def write(indices):
        return weight[:,indices].float()@delta[indices]

    output={}
    for count in (16,64,128):
        pp=groups["positive_neurons"][:count]
        nn=groups["negative_neurons"][:count]
        union=list(dict.fromkeys(pp+nn))
        perm=torch.randperm(len(delta),device=own.device,generator=generator).tolist()
        control=[i for i in perm if i not in union][:count]
        random_write=write(control)
        joint=write(union)
        terms={"positive":write(pp),"negative":write(nn),"joint":joint,"complement":full-joint}
        output[str(count)]={name:effect(d) for name,d in terms.items()}
        for name in ("positive","negative"):
            output[str(count)][name+"_matched_random"]=effect(
                random_write*(terms[name].norm()/random_write.norm().clamp_min(1e-12)))
    return output


def edge_candidate(model,base,recipient,donor,options,seed):
    target=model.gpt_neox.layers[30].attention
    reference=recipient["writes"][31,"attention"]
    original=recipient["writes"][30,"mlp"]
    patched=donor["writes"][30,"mlp"]
    clean_in=base[28,"input"][0,-1]
    generator=torch.Generator(device=original.device).manual_seed(seed)
    random=torch.randn(original.shape,generator=generator,device=original.device)
    noise=(original.float()+random*((patched.float()-original).norm()/random.norm())).to(original.dtype)
    def run(value, attention=None):
        def replace(module,args,y):
            x=y[0].clone()
            x[0,-1]=attention
            return (x,*y[1:])
        handle=target.register_forward_hook(replace) if attention is not None else None
        try:
            return downstream(model,base,clean_in,30,{"mlp":value})
        finally:
            if handle is not None:
                handle.remove()
    normal=run(patched)
    restored=run(patched,normal["writes"][31,"attention"])
    assert torch.equal(restored["native"],normal["native"])
    assert torch.equal(run(original,reference)["native"],recipient["native"])
    records={"sender":normal,"clamped":run(patched,reference),"noise":run(noise),"noise_clamped":run(noise,reference)}
    return {k:dict(final=v["native"][options].tolist(),
                   local=model.embed_out(model.gpt_neox.final_layer_norm(v["states"][4]))[options].float().tolist())
            for k,v in records.items()}


def contrast(model,base,donor,options,groups,seed,run_edge=False,native_patch=False):
    clean_in=base[28,"input"][0,-1]
    incoming=donor[28,"input"][0,-1]
    clean=downstream(model,base,clean_in)
    treated=downstream(model,base,incoming)
    assert torch.equal(clean["native"],base["native"])
    if native_patch:
        assert torch.equal(treated["native"],donor["native"]),"full upstream B18 replay"
    def summary(v):
        return observe_logits(v["native"],options)
    def lens(v,i):
        return model.embed_out(model.gpt_neox.final_layer_norm(v["states"][i]))[options].float().tolist()
    deltas={b:{k:clean["writes"][b,k].float()-treated["writes"][b,k].float() for k in ("attention","mlp")}
            for b in range(28,33)}
    sizes={b:sum(d.values()).norm().item() for b,d in deltas.items()}
    common=min(sizes.values())
    generator=torch.Generator(device=incoming.device).manual_seed(seed)
    outputs={}
    for b,d in deltas.items():
        original={k:clean["writes"][b,k] for k in d}
        induced={k:treated["writes"][b,k] for k in d}
        assert torch.equal(downstream(model,base,clean_in,b,original)["native"],clean["native"])
        assert torch.equal(downstream(model,base,incoming,b,induced)["native"],treated["native"])
        scale=common/sizes[b] if sizes[b] else 0.
        matched={k:(induced[k].float()+d[k]*scale).to(induced[k].dtype) for k in d}
        random=torch.randn(incoming.shape,device=incoming.device,generator=generator)
        noise={"mlp":(induced["mlp"].float()+random*(common/random.norm())).to(incoming.dtype)}
        clamped=downstream(model,base,incoming,b,original)
        same_norm=downstream(model,base,incoming,b,matched)
        outputs[str(b)] = dict(natural=summary(clamped),matched=summary(same_norm),
                               noise=summary(downstream(model,base,incoming,b,noise)),
                               local_natural=lens(clamped,b-27),local_matched=lens(same_norm,b-27),
                               local_treatment=lens(treated,b-27),
                               natural_norm=sizes[b],matched_norm=sum(matched[k].float()-induced[k].float()
                                                                     for k in d).norm().item())
    result=dict(base=summary(clean),treated=summary(treated),anchor=[lens(clean,0),lens(treated,0)],
                blocks=outputs,common_norm=common)
    if groups:
        result["groups"]=group_interventions(model,base,incoming,clean,treated,options,groups,seed+1)
    if run_edge:
        result["edge"]=edge_candidate(model,base,clean,treated,options,seed+2)
    return result


def confirm(model, rows, group, neuron_groups, seed):
    family=group["family"]
    if family=="rule":
        native={k:capture(model,tokens(rows[k])) for k in ("conflict","agreement")}
        directions={}
        for j,(side,other) in enumerate((("conflict","agreement"),("agreement","conflict"))):
            donor=capture(model,tokens(rows[side]),head18=native[other]["head18"])
            directions[side]=contrast(model,native[side],donor,rows[side]["candidates"],
                                      neuron_groups[family] if side=="conflict" else None,
                                      seed+j,native_patch=True)
    else:
        native={k:collect(model,tokens(rows[k]),28) for k in ("pending","rejected","accepted")}
        directions={}
        for side in ("rejected","accepted"):
            test_edge=family=="feedback" and group["role"]=="wrong" and side=="rejected"
            directions[side]=contrast(model,native["pending"],native[side],rows[side]["candidates"],
                                      neuron_groups[family] if test_edge else None,seed,run_edge=test_edge)
        if family=="feedback" and group["role"]=="wrong":
            directions["reverse"]=contrast(model,native["rejected"],native["pending"],
                                           rows["pending"]["candidates"],None,seed+1)
    scores={k:observe_logits(native[k]["native"] if k in native else forward(model,r),r["candidates"])
            for k,r in rows.items()}
    return dict(native=scores,directions=directions)
