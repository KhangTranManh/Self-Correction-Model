"""Patch a shared final-query direction at the input to each late block."""
import torch


def evaluate_format(model, payload, rows, plan, style):
    results=[]
    for item in payload:
        arms={}
        for arm,j in item["formats"][style].items():
            row=rows[j]
            arms[arm]=observe_logits(forward(model,row),row["candidates"])
        results.append(arms)
    return results


def competence(items, native, plan, style):
    categories={"single":("single_a","single_b"),"validity":("probe_a","probe_b"),
                "application":("a_active","b_active")}
    output={}
    for label,arms in categories.items():
        strata=[]
        for s in range(8):
            checks=[]
            by_arm={arm:[] for arm in arms}
            for item,data in zip(items,native):
                if item["stratum"]!=s:
                    continue
                for arm in arms:
                    seen=data[arm]
                    target=plan["gold"][item["formats"][style][arm]]
                    by_arm[arm].append(int(not seen["tie"] and seen["top_candidate"]==target))
                    checks.append(by_arm[arm][-1])
            strata.append(dict(correct=sum(checks),n=len(checks),
                               by_arm={a:sum(v)/len(v) for a,v in by_arm.items()}))
        output[label]=strata
    return output


def qualifying(checks, gate):
    return all(p>=gate for strata in checks.values() for x in strata for p in x["by_arm"].values())


def choose_format(calibration, formats, gate):
    ranked=[]
    for order,style in enumerate(formats):
        result=calibration[style]
        rates=[p for strata in result.values() for x in strata for p in x["by_arm"].values()]
        ranked.append((qualifying(result,gate),min(rates),sum(rates)/len(rates),-order,style))
    return max(ranked)[-1]


def local_s32(model,reference,block,state,options):
    local=model.embed_out(model.gpt_neox.final_layer_norm(state[:,-1:]))[0,-1].float()[options]
    out=state
    for b in range(block+1,33):
        layer=model.gpt_neox.layers[b-1]
        out=layer(out,**reference[b,"kwargs"])[0]
    z=readout(model,out)
    return dict(local=local.tolist(),final=z[options].tolist()),z


def stimulated(model,reference,block,incoming):
    layer=model.gpt_neox.layers[block-1]
    records={}
    def save(name):
        def hook(module,args,out):
            value=out[0] if isinstance(out,tuple) else out
            records[name]=value[0,-1].clone()
        return hook
    x=reference[block,"input"].clone()
    x[0,-1]=incoming
    hooks=[layer.attention.register_forward_hook(save("attention")),
           layer.mlp.register_forward_hook(save("mlp"))]
    try:
        y=layer(x,**reference[block,"kwargs"])[0]
    finally:
        for hook in hooks:
            hook.remove()
    return y,records


def dose_panel(model, rows, index, blocks, doses):
    native={arm:collect(model,tokens(rows[arm]),30) for arm in
            ("single_a","single_b","a_active","b_active")}
    options=rows["a_active"]["candidates"]
    device=native["single_a"][31,"input"].device
    generator=torch.Generator(device=device).manual_seed(240451+index)
    deltas={b:native["single_a"][b,"input"][0,-1].float()-native["single_b"][b,"input"][0,-1].float()
            for b in blocks}
    norm=deltas[31].norm()
    assert norm>0
    result={}
    for b in blocks:
        direction=deltas[b]/deltas[b].norm()
        signal=direction*norm
        direction_noise=torch.randn(direction.shape,device=device,generator=generator)
        direction_noise-=direction*(direction_noise@direction)
        noise=direction_noise*(norm/direction_noise.norm())
        block_data={}
        for arm in ("a_active","b_active"):
            ref=native[arm]
            x0=ref[b,"input"][0,-1]
            base={k:ref[b,k][0,-1] for k in ("attention","mlp")}
            sham,sham_writes=stimulated(model,ref,b,x0)
            assert torch.equal(sham,ref[b,"output"])
            assert all(torch.equal(sham_writes[k],v) for k,v in base.items())
            baseline,baseline_full=local_s32(model,ref,b,sham,options)
            assert torch.equal(baseline_full,ref["native"]),"exact native replay"
            # Read the incoming margin on the same final-LN lens used at the block output.
            embedding=model.embed_out
            normalization=model.gpt_neox.final_layer_norm
            def read_input(x):
                return embedding(normalization(x))[options].float().tolist()
            baseline["input"]=read_input(x0)
            results={"0":dict(input=baseline["input"],actual_norm=0.,native=baseline,both=baseline)}
            axes=[("signal",signal,doses)]
            if b==31:
                axes.append(("noise",noise,(-1,1)))
            for kind,direction_vector,steps in axes:
                for scale in steps:
                    if scale==0:
                        continue
                    x=(x0.float()+scale*direction_vector).to(x0.dtype)
                    y,used=stimulated(model,ref,b,x)
                    expected=(used["mlp"]+used["attention"])+x
                    assert torch.equal(expected,y[0,-1]),"restore/parallel write"
                    raw,_=local_s32(model,ref,b,y,options)
                    def clamp(attention,mlp):
                        copy=y.clone()
                        copy[0,-1]=(mlp+attention)+x
                        return local_s32(model,ref,b,copy,options)[0]
                    payload=dict(input=read_input(x),actual_norm=(x.float()-x0.float()).norm().item(),
                                 native=raw,both=clamp(base["attention"],base["mlp"]))
                    if b==31 and kind=="signal":
                        payload.update(attention=clamp(base["attention"],used["mlp"]),
                                       mlp=clamp(used["attention"],base["mlp"]))
                    key=str(scale) if kind=="signal" else f"noise{scale:+d}"
                    results[key]=payload
            block_data[arm]=results
        result[str(b)]=block_data
    scores={arm:observe_logits(native[arm]["native"] if arm in native else forward(model,row), row["candidates"])
            for arm,row in rows.items()}
    return dict(native=scores,blocks=result,reference_norm=norm.item())
