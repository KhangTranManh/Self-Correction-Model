"""Apply answer-axis doses at the final B18H21 write of a frozen NeoX model."""
import torch


def response_grid(model,row,home,donor,gold,q,r,plan,index,reference):
    h=receiver_value(model,home,18,21)
    u=h.cpu().double()
    direction=readout_axis(model,q,row["candidates"])*(1-2*gold)
    axis=unit(direction)
    delta=r@(receiver_value(model,donor,18,21).cpu().double()-u)
    signed=(delta@axis).item()
    norm=model.gpt_neox.final_layer_norm
    scale=(home["final"].double().var(unbiased=False)+norm.eps).rsqrt().item()
    gain=direction.norm().item()*scale
    w=model.embed_out.weight
    a,b=row["candidates"]
    read=(w[a].double()-w[b].double())*norm.weight.double()*(1-2*gold)
    read=(read-read.mean())*scale

    def point(d):
        v=torch.linalg.solve_triangular(r,d[:,None],upper=True).flatten()
        return (u+v).to(h)
    def obs(z):
        return observe_logits(z,row["candidates"])
    def intervention(d,clamps):
        value=point(d)
        send={(18,21):value}
        actual=r@(value.cpu().double()-u)
        z,changed=sender_capture(model,row,send,record=True)
        fixed,_=sender_capture(model,row,send,fixed=home)
        effects={}
        for block in (29,30,31,32):
            write=changed[block,"mlp"].double()-home[block,"mlp"].double()
            item=dict(projection=(read@write).item(),norm=write.norm().item())
            if clamps:
                clamped,_=sender_capture(model,row,send|{(block,-1):home[block,"mlp"]})
                item["clamp"]=obs(clamped)
            effects[str(block)]=item
        result=dict(free=obs(z),fixed=obs(fixed),write_norm=actual.norm().item(),
                    signed_norm=(axis@actual).item(),predicted=(axis@actual).item()*gain,mlps=effects)
        if clamps:
            joint,_=sender_capture(model,row,send|{(b,-1):home[b,"mlp"] for b in (29,30,31,32)})
            result["joint"]=obs(joint)
        return result

    tests={"natural_1":intervention(signed*axis,False)}
    if not reference:
        for magnitude in plan["multipliers"]:
            for m in (magnitude,-magnitude):
                if m!=1:
                    tests[f"natural_{m}"]=intervention((m*signed)*axis,False)
        generator=torch.Generator().manual_seed(273100+index)
        noise=torch.randn(axis.shape,dtype=axis.dtype,generator=generator)
        orthogonal=unit(noise-(noise@axis)*axis)
        for label,sign in (("pos",1),("neg",-1)):
            tests["norm_"+label]=intervention(sign*plan["matched_norm"]*axis,False)
            tests["margin_"+label]=intervention(sign*(plan["target"]/gain)*axis,True)
            tests["noise_"+label]=intervention(sign*plan["matched_norm"]*orthogonal,False)
    return dict(natural=signed,readout_gain=gain,tests=tests)


def score_damping(model,plan,rows,output):
    width=model.config.hidden_size//model.config.num_attention_heads
    w=model.gpt_neox.layers[17].attention.dense.weight[:,21*width:22*width]
    q,r=torch.linalg.qr(w.cpu().double(),mode="reduced")
    n=plan["parity_groups"]
    end=n+plan["archive"]
    shams=0
    exact=0
    geometries={}
    with (output/"scores.jsonl").open("w") as stream:
        for i,g in enumerate(plan["groups"]):
            inputs={k:rows[j] for k,j in g["rows"].items()}
            if i<n:
                native={k:observe_logits(forward(model,x),x["candidates"]) for k,x in inputs.items()}
                record=dict(index=i,native=native)
            else:
                row=inputs["last"]
                z,home=sender_capture(model,row,record=True)
                _,donor=sender_capture(model,inputs["first"],record=True)
                native=observe_logits(z,row["candidates"])
                response=response_grid(model,row,home,donor,g["gold"],q,r,plan,i,i<end)
                record=dict(index=i,native=native,**response)
                if i<end:
                    base=response["tests"]["natural_1"]
                    assert all(v["logits"]==g["reference"][k] for k,v in
                               (("native",native),("free",base["free"]),("fixed",base["fixed"]))),"archived replay"
                    exact+=3
                    if (i-n+1)%16==0:
                        print(f"Verified {i-n+1}/{plan['archive']} archived dose replays",flush=True)
                else:
                    pair=tuple(sorted(row["candidates"]))
                    if pair not in geometries:
                        geometries[pair]=token_geometry(model,pair)
                    record["geometry"]=geometries[pair]
                    sham={(18,21):receiver_value(model,home,18,21)}
                    for fixed in (None,home):
                        replay,_=sender_capture(model,row,sham,fixed=fixed)
                        assert torch.equal(replay,z),"dose zero"
                        shams+=1
                    if (i-end+1)%8==0:
                        print(f"Verified {i-end+1}/{plan['test']} signed dose originals",flush=True)
            print(json.dumps(record,allow_nan=False,separators=(",",":")),file=stream,flush=True)
    (output/"batch-audit.json").write_text(json.dumps(dict(replays=exact,shams=shams,pairs=len(geometries))))
