"""Collect source remap, probe, and last-block intervention measurements."""
import torch


def probe_features(model,row,cue,projection):
    result=[]
    def keep(module,args,value):
        state=value[0] if isinstance(value,tuple) else value
        result.append(state[0,[cue,-1]].float()@projection)
    handles=[layer.register_forward_hook(keep) for layer in model.gpt_neox.layers]
    try:
        z=forward(model,row)
    finally:
        for handle in handles:
            handle.remove()
    assert len(result)==32
    return z,torch.stack(result).to(torch.float16)


def source_native(model,record,options):
    z=record["native"]
    lens={}
    for state in range(27,32):
        x=record[28,"input"][0,-1] if state==27 else record[state,"output"][0,-1]
        y=model.embed_out(model.gpt_neox.final_layer_norm(x)).float()
        lens[str(state)]=y[options].tolist()
    lens["32"]=z[options].tolist()
    return dict(native=observe_logits(z,options),lens=lens)


def regulatory_panel(model,base,donors,options,blocks):
    direction={}
    for b in blocks:
        x=base[b,"input"][0,-1].float()
        direction[b]={name:d[b,"input"][0,-1].float()-x for name,d in donors.items()}
    # Equal size within each block. Controls also use that block's own
    # causal input boundary and its native representation direction.
    common=min(value.norm().item() for per_block in direction.values() for value in per_block.values())
    output={}
    for b in blocks:
        x=base[b,"input"][0,-1]
        clean,final=local_s32(model,base,b,base[b,"output"],options)
        sham,writes=stimulated(model,base,b,x)
        own={k:base[b,k][0,-1] for k in ("attention","mlp")}
        assert torch.equal(final,base["native"]) and torch.equal(sham,base[b,"output"])
        assert all(torch.equal(writes[k],val) for k,val in own.items())
        instances={}
        for name,v in direction[b].items():
            amount=torch.linalg.vector_norm(v).item()
            d=v*(common/amount) if amount else torch.zeros_like(v)
            state=(x.float()+d).to(x.dtype)
            changed,eff=stimulated(model,base,b,state)
            assert torch.equal(changed[0,-1],(eff["mlp"]+eff["attention"])+state)
            natural,_=local_s32(model,base,b,changed,options)
            def clamp(attention,mlp):
                replacement=changed.clone()
                replacement[0,-1]=(mlp+attention)+state
                return local_s32(model,base,b,replacement,options)[0]
            row=dict(native=natural,both=clamp(own["attention"],own["mlp"]),
                     requested_norm=common,actual_norm=(state.float()-x.float()).norm().item(),
                     donor_norm=amount)
            if b==31:
                row["attention"]=clamp(own["attention"],eff["mlp"])
                row["mlp"]=clamp(eff["attention"],own["mlp"])
            instances[name]=row
        output[str(b)]=dict(native=clean,sources=instances)
    return output
