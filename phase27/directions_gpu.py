"""Interventions in the output subspace of the final-query B18H21 write."""
import torch


def unit(x):
    assert x.norm().item()>1e-10
    return x/x.norm()


def split_write(delta,answer,source):
    a=unit(answer)
    s=unit(source-(source@a)*a)
    da=(delta@a)*a
    ds=(delta@s)*s
    parts=[da,ds,delta-da-ds]
    return parts,s


def readout_axis(model,q,pair):
    # q maps orthonormal head coordinates into the full residual stream.
    weight=model.embed_out.weight
    diff=weight[pair[0]].double()-weight[pair[1]].double()
    axis=diff*model.gpt_neox.final_layer_norm.weight.double()
    return q.T@(axis-axis.mean()).cpu()


def patch_directions(model,row,other,base,opposite_name,source,q,r,seed,full):
    z,home=base
    def head(c):
        return receiver_value(model,c,18,21)
    h=head(home)
    u=h.double().cpu()
    delta=r@(head(other).double().cpu()-u)
    axis=readout_axis(model,q,row["candidates"])
    parts,s=split_write(delta,axis,source)
    rev,_=split_write(delta,source,axis)
    def candidate(v):
        return (u+torch.linalg.solve_triangular(r,v[:,None],upper=True).flatten()).to(h)
    def observe(logits):
        return observe_logits(logits,row["candidates"])
    def patch(v,fixed=False):
        y,_=sender_capture(model,row,{(18,21):candidate(v)},fixed=home if fixed else None)
        return observe(y)
    rebuilt=sum(parts)
    assert torch.equal(candidate(rebuilt),head(other)),"FP16 donor reconstruction"
    name_delta=r@(u-head(opposite_name).double().cpu())
    info=dict(delta_norm=delta.norm().item(),axis_cosine=(unit(axis)@unit(source)).item(),
              label_delta=(name_delta@s).item(),label_raw=(name_delta@unit(source)).item(),
              label_native=((r@u)@s).item(),source_shift=(delta@s).item(),
              reconstruction=(rebuilt-delta).norm().item(),parts={})
    scores=dict(native=observe(z),total=patch(rebuilt))
    if full:
        sham=patch(delta*0)
        assert sham==scores["native"]
        scores["fixed_total"]=patch(delta,True)
        scores["source_first"]=patch(rev[0])
        scores["answer_second"]=patch(rev[1])
    generator=torch.Generator().manual_seed(seed)
    for key,v in zip(("answer","source","other"),parts):
        scores[key]=patch(v)
        actual=r@(candidate(v).double().cpu()-u)
        details=dict(norm=v.norm().item(),fraction=(v.square().sum()/delta.square().sum()).item(),
                     realized_norm=actual.norm().item(),projection=(v@unit(axis)).item(),
                     realized_projection=(actual@unit(axis)).item())
        if full:
            scores["without_"+key]=patch(delta-v)
            scores["fixed_"+key]=patch(v,True)
            noise=torch.randn(v.shape,generator=generator,dtype=v.dtype)
            if v.norm()>1e-10:
                noise-=unit(v)*(noise@unit(v))
            control=unit(noise)*v.norm()
            scores["noise_"+key]=patch(control)
            details["noise_norm"]=(r@(candidate(control).double().cpu()-u)).norm().item()
        info["parts"][key]=details
    return dict(scores=scores,info=info)


def score_directions(model,plan,rows,output):
    width=model.config.hidden_size//model.config.num_attention_heads
    w=model.gpt_neox.layers[17].attention.dense.weight[:,21*width:22*width]
    # One CPU QR avoids rounding the source contrast or the inverse map to FP16.
    q,r=torch.linalg.qr(w.cpu().double(),mode="reduced")
    n=plan["parity_groups"]
    end=n+plan["fit"]
    contrasts={}
    checks=0
    shams=0
    with (output/"scores.jsonl").open("w") as stream:
        for i,g in enumerate(plan["groups"]):
            inputs={k:rows[j] for k,j in g["rows"].items()}
            if i<n:
                native={k:observe_logits(forward(model,x),x["candidates"]) for k,x in inputs.items()}
                record=dict(index=i,native=native)
            elif i<end:
                values={}
                for k,x in inputs.items():
                    _,cache=sender_capture(model,x,record=True)
                    values[k]=r@receiver_value(model,cache,18,21).cpu().double()
                d=values["left"]-values["right"]
                contrasts.setdefault(g["labels"],[]).append(d)
                record=dict(index=i,contrast=d.tolist())
                if i+1==end:
                    sources={k:torch.stack(xs).mean(0) for k,xs in contrasts.items()}
                    print("Verified label contrasts", {k:len(xs) for k,xs in contrasts.items()},flush=True)
            else:
                captures={k:sender_capture(model,x,record=True) for k,x in inputs.items()}
                trials={}
                for key,donor in (("last","first"),("first","last"),("agree_last","agree_first")):
                    full=key=="last"
                    t=patch_directions(model,inputs[key],captures[donor][1],captures[key],
                                       captures["switch_"+key][1],sources[g["labels"]],q,r,271821+i,full)
                    for arm,prior in g["reference"][key].items():
                        assert prior==t["scores"][arm]["logits"],"archived candidate scores"
                        checks+=1
                    shams+=int(full)
                    trials[key]=t
                record=dict(index=i,trials=trials)
                if (i-end+1)%8==0:
                    print(f"Verified {i-end+1}/{plan['test']} directional originals",flush=True)
            print(json.dumps(record,allow_nan=False,separators=(",",":")),file=stream,flush=True)
    audit=dict(shams=shams,archived=checks,basis_error=(q.T@q-torch.eye(width)).abs().max().item(),
               source_axes={k:unit(v).tolist() for k,v in sources.items()})
    (output/"batch-audit.json").write_text(json.dumps(audit))
