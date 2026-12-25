"""Boundary replacements and late-block joint clamps on S27 inputs."""
import torch


def boundary_panel(model, reference, donor, options, gold, alt, seed):
    base_input=reference[28,"input"]
    target_input=base_input.clone()
    target_input[0,-1]=donor[28,"input"][0,-1]
    clean=edge_pass(model,reference,base_input,28)
    upstream=edge_pass(model,reference,target_input,28)
    output=model.embed_out.weight[options].float()*model.gpt_neox.final_layer_norm.weight.float()
    centered=output-output.mean(-1,keepdim=True)
    axis=centered[gold]-centered[alt]
    axis=axis/axis.norm()
    rng=torch.Generator(device=axis.device).manual_seed(seed)
    def view(x):
        z=readout(model,x)
        return z[options].tolist()
    results={}
    for boundary in range(27,32):
        recipient_x=base_input if boundary==27 else clean[boundary]["output"]
        donor_x=target_input if boundary==27 else upstream[boundary]["output"]
        start=recipient_x[0,-1].float()
        delta=donor_x[0,-1].float()-start
        direct=(delta@axis)*axis
        remainder=delta-direct
        random=torch.randn(axis.shape,device=axis.device,generator=rng)
        random=random-random.mean()-(random@axis)*axis
        random*=remainder.norm()/random.norm()
        center=start-start.mean()
        projection=center@axis
        new_projection=projection+(direct@axis)
        perpendicular=center-projection*axis
        budget=center.square().sum()-new_projection.square()
        proposals={"sham":start,"full":start+delta,"direct":start+direct,"remainder":start+remainder,
                   "matched_remainder_noise":start+random}
        if budget>=0 and perpendicular.norm()>0:
            proposals["fixed_scale_direct"]=start.mean()+axis*new_projection+perpendicular*(budget.sqrt()/perpendicular.norm())
        row={}
        for name,vector in proposals.items():
            inbound=recipient_x.clone()
            inbound[0,-1]=vector.to(inbound.dtype)
            states=edge_pass(model,reference,inbound,boundary+1)
            z=view(states[32]["output"])
            if name=="sham":
                assert z==view(clean[32]["output"]),"boundary self-sham"
            local=view(inbound)
            row[name]=dict(local=local,final=z,norm=(inbound[0,-1].float()-start).norm().item())
            if boundary==27 and name in ("full","direct","remainder"):
                cells={}
                for clamped in ((30,),(31,),(32,),(31,32),(30,32)):
                    x=inbound
                    for block in range(28,33):
                        record=edge_pass(model,reference,x,block,last=block)[block]
                        x=query_state(record,{branch:clean[block][branch] for branch in BRANCHES}) if block in clamped else record["output"]
                    cells["+".join(map(str,clamped))]=view(x)
                row[name]["clamps"]=cells
        results[str(boundary)]=row
    doses=[]
    for s,r in EDGE_PAIRS[:4]:
        for branch in BRANCHES:
            before=clean[s][branch]
            delta=upstream[s][branch].float()-before.float()
            for dose in (.0,.5,1.):
                write=(before.float()+dose*delta).to(before.dtype)
                x=query_state(clean[s],{branch:write})
                recipient=edge_pass(model,reference,x,s+1,last=r)[r]
                stimulated=line_readout(model,reference,recipient["output"],r,options)
                for target in BRANCHES:
                    held=query_state(recipient,{target:clean[r][target]})
                    changed=line_readout(model,reference,held,r,options)
                    if dose==0:
                        assert changed["final"]==stimulated["final"]==view(clean[32]["output"])
                    doses.append(dict(sender=s,receiver=r,sender_branch=branch,receiver_branch=target,dose=dose,
                                      norm=(write.float()-before.float()).norm().item(),native=stimulated,clamp=changed))
    return results,doses
