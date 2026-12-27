"""B31 intermediate-unit screen and exact last-block replays."""
import numpy as np
import torch
from contextlib import ExitStack


def neuron_capture(model,row,edits=None):
    layer=model.gpt_neox.layers[30]
    store={}
    def save(_m,args):
        store["activation"]=args[0].detach().clone()
    def before(_m,args,kwargs):
        store["before"]=args[0][0,-1].clone()
    def after(_m,args,kwargs):
        store["after"]=args[0].detach().clone()
        store["kwargs"]=kwargs.copy()
        store["args"]=args[1:]
    with ExitStack() as stack:
        stack.callback(layer.mlp.dense_4h_to_h.register_forward_pre_hook(save).remove)
        stack.callback(layer.register_forward_pre_hook(before,with_kwargs=True).remove)
        stack.callback(model.gpt_neox.layers[31].register_forward_pre_hook(after,with_kwargs=True).remove)
        z,cache=sender_capture(model,row,edits,record=True)
    store.update(attn=cache[31,"attn"],mlp=cache[31,"mlp"],final=cache["final"],
                 head=receiver_value(model,cache,18,21),output=z)
    return store


def neuron_replay(model,base,donor,ids):
    net=model.gpt_neox
    x=base["activation"].clone()
    if ids is None:
        x[0,-1]=donor["activation"][0,-1]
    else:
        x[0,-1,ids]=donor["activation"][0,-1,ids]
    write=net.layers[30].mlp.dense_4h_to_h(x)
    state=base["after"].clone()
    state[0,-1]=(write[0,-1]+base["attn"])+base["before"]
    y=net.layers[31](state,*base["args"],**base["kwargs"])
    if isinstance(y,tuple):
        y=y[0]
    return model.embed_out(net.final_layer_norm(y)[:,-1:,:])[0,-1].float()


def neuron_lock(contributions,strata,seed,activations):
    avg=contributions.mean(axis=0,dtype=np.float64)
    order=np.argsort(-avg,kind="stable")
    rng=np.random.default_rng(seed)
    groups={f"top{k}":order[:k].tolist() for k in (16,64,256,1024)}
    groups["opposing64"]=order[-64:][::-1].tolist()
    groups["union128"]=groups["top64"]+groups["opposing64"]
    # Match discovery RMS activation changes without using their output direction.
    x=activations.astype(np.float64)
    rms=np.sqrt(np.mean((x[:,1:]-x[:,:1])**2,axis=(0,1)))
    available=rms.copy()
    available[order[:64]]=np.inf
    matched=[]
    for j in order[:64]:
        k=int(np.argmin(np.abs(available-rms[j])))
        matched.append(k)
        available[k]=np.inf
    groups["matched64"]=matched
    for j in range(8):
        groups[f"random{j}"]=rng.choice(len(avg),64,replace=False).tolist()
        groups[f"unit{j}"]=[int(order[j])]
    local={}
    for index in sorted(set(strata)):
        score=contributions[np.array(strata)==index].mean(axis=0,dtype=np.float64)
        local[str(index)]=np.argsort(-score,kind="stable")[:64].tolist()
    return dict(groups=groups,local=local)


def neuron_inputs(model,row,gold,home,q,r,target):
    h=home["head"]
    u=h.cpu().double()
    direction=readout_axis(model,q,row["candidates"])*(1-2*gold)
    axis=unit(direction)
    scale=(home["final"].double().var(unbiased=False)+model.gpt_neox.final_layer_norm.eps).rsqrt().item()
    gain=direction.norm().item()*scale
    def edit(sign):
        diff=sign*(target/gain)*axis
        value=(u+torch.linalg.solve_triangular(r,diff[:,None],upper=True).flatten()).to(h)
        return {(18,21):value}
    return [edit(1),edit(-1)],scale


def neuron_case(model,row,gold,q,r,target,masks,check_full):
    home=neuron_capture(model,row)
    edits,scale=neuron_inputs(model,row,gold,home,q,r,target)
    a,b=row["candidates"]
    ln=model.gpt_neox.final_layer_norm
    weight=model.embed_out.weight
    read=(weight[a].double()-weight[b].double())*ln.weight.double()*(1-2*gold)
    read=((read-read.mean())*scale).float()
    # Native final scale for discovery only. Patches recompute the true LayerNorm.
    coeff=read@model.gpt_neox.layers[30].mlp.dense_4h_to_h.weight.float()
    def logits(z):
        return z[row["candidates"]].tolist()
    item=dict(native=logits(home["output"]))
    data=[home["activation"][0,-1].cpu().half().numpy()]
    for key,edit in zip(("pos","neg"),edits):
        live=neuron_capture(model,row,edit)
        data.append(live["activation"][0,-1].cpu().half().numpy())
        free=live["output"]
        full=neuron_replay(model,live,home,None)
        sham=neuron_replay(model,live,live,None)
        assert torch.equal(free,sham),"B32 replay drift"
        if check_full:
            ref=sender_capture(model,row,edit|{(31,-1):home["mlp"]})[0]
            assert torch.equal(full,ref),"all-neuron replacement vs whole MLP"
        direct=(read@(live["mlp"].float()-home["mlp"].float())).item()
        item[key]=dict(free=logits(free),full=logits(full),projection=direct)
        if masks is not None:
            tests={}
            for label,indices in masks.items():
                ids=torch.as_tensor(indices,dtype=torch.long,device=free.device)
                tests[label]=dict(clamp=logits(neuron_replay(model,live,home,ids)))
                if label in ("top64","top256","opposing64","union128","local64","rotated64"):
                    tests[label]["isolate"]=logits(neuron_replay(model,home,live,ids))
            item[key]["tests"]=tests
    return item,np.stack(data),coeff.cpu().numpy()


def score_neurons(model,plan,rows,output):
    width=model.config.hidden_size//model.config.num_attention_heads
    w=model.gpt_neox.layers[17].attention.dense.weight[:,21*width:22*width]
    q,r=torch.linalg.qr(w.cpu().double(),mode="reduced")
    n=plan["parity_groups"]
    end=n+plan["discovery"]
    activations,coefficients,training,strata=[],[],[],[]
    lock=None
    with (output/"scores.jsonl").open("w") as stream:
        for i,g in enumerate(plan["groups"]):
            inputs={k:rows[j] for k,j in g["rows"].items()}
            if i<n:
                record=dict(index=i,native={k:observe_logits(forward(model,x),x["candidates"]) for k,x in inputs.items()})
            else:
                if i==end:
                    lock=neuron_lock(np.stack(training),strata,plan["seed"],np.stack(activations))
                    (output/"neuron-lock.json").write_text(json.dumps(lock))
                    print("Verified B31 lock. Leading IDs",lock["groups"]["top16"],flush=True)
                masks=None if lock is None else dict(lock["groups"])
                if masks is not None and g["cohort"]=="same":
                    masks["local64"]=lock["local"][str(g["stratum"])]
                    masks["rotated64"]=lock["local"][str((g["stratum"]+13)%32)]
                item,act,coef=neuron_case(model,inputs["last"],g["gold"],q,r,plan["target"],masks,
                                         i in (n,end,end+plan["same"]))
                activations.append(act)
                coefficients.append(coef)
                if i<end:
                    check=[item["native"]]+[item[s][a] for s in ("pos","neg") for a in ("free","full")]
                    assert check==g["reference"],"prior free and whole-MLP results"
                    training.append((act[2].astype(np.float32)-act[1].astype(np.float32))*coef*.5)
                    strata.append(g["stratum"])
                record=dict(index=i,**item)
                if (i-n+1)%16==0:
                    print(f"Verified {i-n+1}/{len(plan['groups'])-n} B31 originals ({g['cohort']})",flush=True)
            print(json.dumps(record,separators=(",",":"),allow_nan=False),file=stream,flush=True)
    np.savez_compressed(output/"neurons.npz",activations=np.stack(activations),coefficients=np.stack(coefficients))
    audit=dict(shams=2*len(activations),prior=5*plan["discovery"],whole=6,
               arrays=digest(output/"neurons.npz"),lock=digest(output/"neuron-lock.json"))
    (output/"batch-audit.json").write_text(json.dumps(audit))
