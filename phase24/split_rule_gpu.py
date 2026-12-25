"""Measure final-query writes at B31 for each stage of the task."""
import torch


def stage_panel(model,pair,x_index,seed):
    block=31
    native={label:collect(model,tokens(row),block) for label,row in pair.items()}
    options=pair["X"]["candidates"]
    assert options==pair["Y"]["candidates"]
    norm_layer=model.gpt_neox.final_layer_norm
    weights=model.embed_out.weight[options].float()
    w=(weights[x_index]-weights[1-x_index])*norm_layer.weight.float()
    w=w-w.mean()
    inputs=torch.stack([native[label][block,"input"][0,-1].float() for label in ("X","Y")])
    scale=(inputs.var(dim=-1,unbiased=False)+norm_layer.eps).rsqrt().mean()
    signal=w*(.25/(w.norm().square()*scale))
    generator=torch.Generator(device=w.device).manual_seed(seed)
    noise=torch.randn(w.shape,device=w.device,generator=generator)
    noise-=w*((noise@w)/w.norm().square())
    noise*=signal.norm()/noise.norm()
    outputs={}
    for label,other in (("X","Y"),("Y","X")):
        ref=native[label]
        x0=ref[block,"input"][0,-1]
        base={k:ref[block,k][0,-1] for k in ("attention","mlp")}
        clean,clean_full=local_s32(model,ref,block,ref[block,"output"],options)
        assert torch.equal(clean_full,ref["native"]),"native final replay"
        restored,writes=stimulated(model,ref,block,x0)
        assert torch.equal(restored,ref[block,"output"]) and all(torch.equal(writes[k],v) for k,v in base.items())
        def lens(x):
            return model.embed_out(norm_layer(x))[options].float().tolist()
        def perturb(x,kind):
            state,writes=stimulated(model,ref,block,x)
            recreated=(writes["mlp"]+writes["attention"])+x
            assert torch.equal(recreated,state[0,-1]),"branch restoration"
            response,z=local_s32(model,ref,block,state,options)
            def clamp(attention,mlp):
                altered=state.clone()
                altered[0,-1]=(mlp+attention)+x
                local,final=local_s32(model,ref,block,altered,options)
                if kind=="donor":
                    return dict(**local,behavior=observe_logits(final,options))
                return local
            arms=dict(native=response,both=clamp(base["attention"],base["mlp"]),
                      incoming=lens(x),norm=(x.float()-x0.float()).norm().item())
            if kind!="noise":
                arms["attention"]=clamp(base["attention"],writes["mlp"])
                arms["mlp"]=clamp(writes["attention"],base["mlp"])
            if kind=="donor":
                arms["native"]["behavior"]=observe_logits(z,options)
            return arms
        runs={}
        for name,direction in (("signal",signal),("noise",noise)):
            for sign in (-1,1):
                runs[f"{name}{sign:+d}"]=perturb((x0.float()+sign*direction).to(x0.dtype),name)
        donor=native[other][block,"input"][0,-1]
        runs["donor"]=perturb(donor,"donor")
        outputs[label]=dict(native=observe_logits(clean_full,options),clean=clean,incoming=lens(x0),runs=runs)
    return outputs
