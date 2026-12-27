"""Score changes downstream of two distinct B18H21 interventions."""
from contextlib import ExitStack
import torch

ROUTES=("answer","other")


def route_inputs(model,row,home,donor,q,r,source):
    head=receiver_value(model,home,18,21)
    u=head.cpu().double()
    delta=r@(receiver_value(model,donor,18,21).cpu().double()-u)
    parts,_=split_write(delta,readout_axis(model,q,row["candidates"]),source)
    def convert(v):
        change=torch.linalg.solve_triangular(r,v[:,None],upper=True).flatten()
        return (u+change).to(head)
    return {"answer":convert(parts[0]),"other":convert(parts[2])}


def unilateral(model,row,send,home,freeze_kind):
    # Fix a whole branch only at the last query. Other positions cannot see the intervention.
    def replace(value):
        def hook(_module,_args,out):
            x=(out[0] if isinstance(out,tuple) else out).clone()
            x[0,-1]=value
            return (x,*out[1:]) if isinstance(out,tuple) else x
        return hook
    with ExitStack() as stack:
        for b in BLOCKS:
            layer=model.gpt_neox.layers[b-1]
            module=layer.attention if freeze_kind=="attn" else layer.mlp
            stack.callback(module.register_forward_hook(replace(home[b,freeze_kind])).remove)
        return sender_capture(model,row,send)[0]


def choose_routes(scans,points):
    lock={}
    for route,sign in zip(ROUTES,(1,-1)):
        means=torch.tensor(scans[route],dtype=torch.float64).mean(0).tolist()
        chosen=[]
        for mlp in (False,True):
            candidates=[j for j,(_,h) in enumerate(points) if (h<0)==mlp]
            order=sorted(candidates,key=lambda j:(-sign*means[j],j))
            chosen.extend(order[:2]+order[-1:])
        lock[route]=dict(selected=[points[j] for j in chosen],means=means)
    return lock


def route_trial(model,row,home,send,axis,sign,chosen,seed,check_control):
    def observe(z):
        return observe_logits(z,row["candidates"])
    free,changed=sender_capture(model,row,send,True)
    fixed,pure=sender_capture(model,row,send,True,fixed=home)
    scan=trace_contributions(model,home,changed,axis,sign)
    arms=dict(free=observe(free),fixed=observe(fixed),
              attention_only=observe(unilateral(model,row,send,home,"mlp")),
              mlp_only=observe(unilateral(model,row,send,home,"attn")))
    result=dict(arms=arms,scan=scan)
    if chosen is None:
        return result

    def run(edits):
        return observe(sender_capture(model,row,edits)[0])
    paths={}
    for j,c in enumerate(chosen):
        base=receiver_value(model,home,*c)
        moved=receiver_value(model,changed,*c)
        restricted=receiver_value(model,pure,*c)
        noise,n0,n1=receiver_noise(model,base,moved,*c,seed+j)
        paths[f"{c[0]}:{c[1]}"]=dict(isolate=run({c:moved}),clamp=run(send|{c:base}),
                                          direct=run({c:restricted}),noise=run({c:noise}),norms=[n0,n1])
        if check_control:
            saved,_=sender_capture(model,row,send|{c:moved})
            restored,_=sender_capture(model,row,{c:base})
            assert torch.equal(saved,free) and torch.equal(restored,check_control[0]),"receiver controls"
    result["paths"]=paths
    # First two sites of each class follow the expected signed direction.
    primary=[chosen[j] for j in (0,1,3,4)]
    for label,group in (("heads",primary[:2]),("mlps",primary[2:]),("joint",primary)):
        arms[label+"_clamp"]=run(send|{c:receiver_value(model,home,*c) for c in group})
        if label=="joint":
            arms["joint_isolate"]=run({c:receiver_value(model,changed,*c) for c in group})
    return result


def score_routes(model,plan,rows,output):
    width=model.config.hidden_size//model.config.num_attention_heads
    w=model.gpt_neox.layers[17].attention.dense.weight[:,21*width:22*width]
    q,r=torch.linalg.qr(w.cpu().double(),mode="reduced")
    sources={name:torch.tensor(axis,dtype=torch.float64) for name,axis in plan["source_axes"].items()}
    axes=read_axes(model,plan,rows)
    points=[(b,h) for b in BLOCKS for h in (*range(32),-1)]
    n=plan["parity_groups"]
    end=n+plan["discovery"]
    scans={route:[] for route in ROUTES}
    lock=None
    replays=0
    with (output/"scores.jsonl").open("w") as stream:
        for i,g in enumerate(plan["groups"]):
            inputs={k:rows[j] for k,j in g["rows"].items()}
            if i<n:
                record=dict(index=i,native={k:observe_logits(forward(model,x),x["candidates"])
                                             for k,x in inputs.items()})
            else:
                if i==end:
                    lock=choose_routes(scans,points)
                    (output/"route-lock.json").write_text(json.dumps(lock))
                    print("Verified receiver lock",{k:z["selected"] for k,z in lock.items()},flush=True)
                row=inputs["last"]
                native,home=sender_capture(model,row,record=True)
                _,donor=sender_capture(model,inputs["first"],record=True)
                changes=route_inputs(model,row,home,donor,q,r,sources[g["labels"]])
                record=dict(index=i,native=observe_logits(native,row["candidates"]),routes={})
                if i<end:
                    assert record["native"]["logits"]==g["reference"]["native"]
                    replays+=1
                for j,route in enumerate(ROUTES):
                    chosen=lock[route]["selected"] if lock else None
                    trial=route_trial(model,row,home,{(18,21):changes[route]},axes[tuple(row["candidates"])],
                                      1 if g["gold"]==0 else -1,chosen,271900+i*32+8*j,
                                      (native,) if i==end else None)
                    if i<end:
                        for arm,key in (("free",route),("fixed","fixed_"+route)):
                            assert trial["arms"][arm]["logits"]==g["reference"][key],"direction replay"
                            replays+=1
                        scans[route].append(trial["scan"])
                    record["routes"][route]=trial
                if (i-n+1)%8==0:
                    stage="discovery" if i<end else "patch"
                    print(f"Verified {(i-n if i<end else i-end)+1}/48 {stage} cases",flush=True)
            print(json.dumps(record,separators=(",",":"),allow_nan=False),file=stream,flush=True)
    audit=dict(replays=replays,controls=2*sum(len(z["selected"]) for z in lock.values()),
               lock_hash=digest(output/"route-lock.json"))
    (output/"batch-audit.json").write_text(json.dumps(audit))
