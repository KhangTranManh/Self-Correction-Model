"""Evaluate a fixed, label-conditioned receiver intervention without answer labels."""
import torch


def evaluate_preservation(model,rows,group,policy):
    b=policy["block"]-1
    role=policy["operation"]
    h=policy["head"]
    options=rows["base"]["candidates"]
    parent=forward(model,rows["base"])
    native=observe_logits(parent,options)
    result=dict(native=native,retry=observe_logits(forward(model,rows["retry"]),options),
                router=observe_logits(forward(model,rows["router"]),options))
    active=bool(group["eligible"] and not native["tie"] and native["gap"]<=policy["max_gap"])
    result.update(fired=active,norm=0.,patch=native)
    if active:
        own,own_logits=capture_boundaries(model,rows["base"],[b])
        other,other_logits=capture_boundaries(model,rows["donor"],[b])
        native_z,first=receiver_run(model,own,b,own[b][0],policy["block"])
        donor_z,second=receiver_run(model,other,b,other[b][0],policy["block"])
        assert torch.equal(native_z,parent) and torch.equal(donor_z,other_logits)
        pos=[-1] if role=="Q" else group["spans"] if role in ("K","V") else policy.get("neurons")
        width=model.config.hidden_size//model.config.num_attention_heads
        v=component(first,role,pos,h,width)
        u=component(second,role,pos,h,width)
        changed=(v.float()+policy["dose"]*(v.float()-u.float())).to(v.dtype)
        sham,_=receiver_run(model,own,b,own[b][0],policy["block"],(role,v,pos,h))
        assert torch.equal(sham,native_z),"policy self-replacement"
        z,_=receiver_run(model,own,b,own[b][0],policy["block"],(role,changed,pos,h))
        result.update(patch=observe_logits(z,options),norm=(changed.float()-v.float()).norm().item())
    return result
