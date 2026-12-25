"""Replay selector and content interventions at locked residual boundaries."""
import torch


def capture_boundaries(model,row,blocks):
    results={}
    handles=[]
    def register(block):
        def hook(module,args,kwargs):
            results[block-1]=(args[0] if block-1 in blocks else None,dict(kwargs))
        return hook
    try:
        for b,layer in enumerate(model.gpt_neox.layers,1):
            if b>min(blocks) or b-1 in blocks:
                handles.append(layer.register_forward_pre_hook(register(b),with_kwargs=True))
        z=forward(model,row)
    finally:
        for h in handles:
            h.remove()
    return results,z


def replay_suffix(model,reference,b,state):
    x=state
    for i,layer in enumerate(model.gpt_neox.layers[b:],b):
        x=layer(x,**reference[i][1])[0]
    return readout(model,x)


def trial(model,target,donor,b,meta,options,seed,content=None):
    ref,base_logits=target
    upstream,donor_logits=donor
    base=ref[b][0]
    other=upstream[b][0]
    assert base.shape==other.shape
    own=replay_suffix(model,ref,b,base)
    assert torch.equal(own,base_logits),"boundary replay parity"
    generator=torch.Generator(device=base.device).manual_seed(seed)
    def scores(state):
        return replay_suffix(model,ref,b,state)[options].tolist()
    def patches(positions):
        value=other[0,positions]
        vector=value.float()-base[0,positions].float()
        norm=vector.norm()
        edited=base.clone()
        edited[0,positions]=value
        z=scores(edited)
        rnd=torch.randn(vector.shape,device=base.device,generator=generator)
        square=norm.square()
        if square>0:
            rnd-=vector*((rnd*vector).sum()/square)
        rnd=rnd*(norm/rnd.norm().clamp_min(1e-12))
        replaced=(base[0,positions].float()+rnd).to(base.dtype)
        edited[0,positions]=replaced
        noise=scores(edited)
        edited[0,positions]=base[0,positions]
        assert torch.equal(edited,base),"restoration at patched positions"
        return dict(patch=z,noise=noise,norm=norm.item(),
                    noise_norm=(replaced.float()-base[0,positions].float()).norm().item())
    full=replay_suffix(model,ref,b,other)
    assert torch.equal(full,donor_logits),"full-state positive control"
    if content:
        span=meta["spans"]["sources"][content]["queried_value"]
        result=patches(list(range(*span)))
        result.update(native=own[options].tolist(),full=full[options].tolist())
        return result
    cue_positions=sorted({position for span in meta["spans"]["cues"] for position in range(*span)})
    before=cue_positions[0]-1
    assert before>=0 and torch.equal(base[0,before],other[0,before]),"causal pre-cue control"
    return dict(native=own[options].tolist(),full=full[options].tolist(),
                cue=patches(cue_positions),query=patches([-1]),before=scores(base))
