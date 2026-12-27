"""Trace one matched attribute perturbation and test its inherited receiver."""
import torch


def mechanism_case(model, reference, donor, baseline, arm, candidates, states, seed):
    ref=reference[0]
    lens={str(s):readout(model,ref[s][0])[candidates].tolist() for s in states if s<32}
    lens["32"]=baseline[candidates].tolist()
    b=9
    base=ref[b][0]
    positions=arm["positions"]
    delta=torch.zeros_like(base,dtype=torch.float32)
    delta[0,positions]=donor[0][b][0][0,positions].float()-base[0,positions].float()
    words=list(arm["labels"]) if arm["metric"]=="P" else arm["pair"]
    pair=[candidates[arm["candidates"].index(w)] for w in words]
    path=trajectory(model,ref,b,base)
    gradient=pullbacks(model,ref,path,pair,b)[b].float()
    predicted=(delta*gradient).sum().item()
    scale=delta.norm().item()*gradient.norm().item()
    generator=torch.Generator(device=base.device).manual_seed(seed)
    direction=delta[0,positions]
    random=torch.randn(direction.shape,device=base.device,generator=generator)
    random-=direction*((random*direction).sum()/direction.square().sum().clamp_min(1e-20))
    random*=direction.norm()/random.norm().clamp_min(1e-20)
    noise=base.clone()
    noise[0,positions]=(base[0,positions].float()+random).to(base.dtype)
    unrelated=base.clone()
    unrelated[0,arm["unrelated"]]=(base[0,arm["unrelated"]].float()+random).to(base.dtype)
    outcome={}
    for dose in (0.,-.1,.1,-.25,.25,1.):
        edit=(base.float()+dose*delta).to(base.dtype)
        z=replay_suffix(model,ref,b,edit)
        if dose==0.:
            assert torch.equal(z,baseline),"exact self-sham"
        outcome[str(dose)]=dict(logits=z[candidates].tolist(),norm=(edit.float()-base.float()).norm().item())
    control={}
    for name,x in (("noise",noise),("unrelated",unrelated)):
        control[name]=dict(logits=replay_suffix(model,ref,b,x)[candidates].tolist(),
                           norm=(x.float()-base.float()).norm().item())
    edit=(base.float()+delta).to(base.dtype)
    a=incoming_to(model,ref,b,base,17)
    c=incoming_to(model,ref,b,edit,17)
    z,old=receiver_run(model,ref,17,a,18)
    shifted,new=receiver_run(model,ref,17,c,18)
    assert torch.equal(z,baseline) and shifted[candidates].tolist()==outcome["1.0"]["logits"]
    width=model.config.hidden_size//model.config.num_attention_heads
    clamp={}
    for operation in ("head","Q"):
        v=component(old,operation,[-1],21,width)
        w=component(new,operation,[-1],21,width)
        x,_=receiver_run(model,ref,17,c,18,(operation,v,[-1],21))
        restored,_=receiver_run(model,ref,17,c,18,(operation,w,[-1],21))
        assert torch.equal(restored,shifted),"receiver restoration"
        clamp[operation]=x[candidates].tolist()
    edit.copy_(base)
    assert torch.equal(replay_suffix(model,ref,b,edit),baseline),"sender restoration"
    return dict(lens=lens,outcome=outcome,control=control,clamp=clamp,
                norm=direction.norm().item(),sensitivity=gradient.norm().item(),
                alignment=predicted/scale if scale else None,vjp=predicted,restored=True)
