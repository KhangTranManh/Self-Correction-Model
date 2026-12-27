"""Direct residual screen and held-out sender -> B31 unit -> output patching."""
from contextlib import ExitStack
import torch
import numpy as np

N9046 = 9046


def trace_capture(model, row, delta=None, replacements=None, scan=False):
    """Patch the query. Add the same B18 edit to the current, possibly altered head."""
    replace = replacements or {}
    layers = model.gpt_neox.layers
    heads, mlps, pre = {}, {}, {}
    width = model.config.hidden_size//32
    def head(b):
        def hook(module, args):
            x = args[0]
            change = b in replace or (b == 18 and delta is not None)
            if change:
                x = x.clone()
                for h,val in replace.get(b, {}).items():
                    if h>=0:
                        x[0,-1,h*width:(h+1)*width] = val
                if b==18 and delta is not None:
                    part=x[0,-1,21*width:22*width]
                    part.copy_((part.double()+delta).to(part))
            if scan:
                heads[b] = x[0,-1].clone()
            if change:
                return (x,*args[1:])
        return hook
    def mlp(b):
        def hook(module,args,out):
            change = -1 in replace.get(b,{})
            if change:
                out=out.clone()
                out[0,-1]=replace[b][-1]
            if scan:
                mlps[b]=out[0,-1].clone()
            if change:
                return out
        return hook
    def record_z(module,args,out):
        pre["z"]=float(out[0,-1,N9046])
    with ExitStack() as stack:
        for b in range(1,31):
            if scan or b in replace or b==18:
                stack.callback(layers[b-1].attention.dense.register_forward_pre_hook(head(b)).remove)
            if scan or b in replace:
                stack.callback(layers[b-1].mlp.register_forward_hook(mlp(b)).remove)
        stack.callback(layers[30].mlp.dense_h_to_4h.register_forward_hook(record_z).remove)
        state=neuron_capture(model,row)
    state.update(heads=heads,mlps=mlps,z=pre["z"],a=float(state["activation"][0,-1,N9046]))
    return state


def sense_trajectory(model,row,q,r):
    home=trace_capture(model,row,scan=True)
    edits,scale=neuron_inputs(model,row,0,home,q,r,.25)
    net=model.gpt_neox
    a,b=row["candidates"]
    read=(model.embed_out.weight[a].float()-model.embed_out.weight[b].float())
    effective=read*net.final_layer_norm.weight.float()
    col=net.layers[30].mlp.dense_4h_to_h.weight[:,N9046].float()
    coef=float((effective-effective.mean())@col)*scale
    idx=torch.tensor([N9046],device=read.device)
    def observe(z):
        return z[row["candidates"]].tolist()
    def replay(live,other):
        saved={}
        def hook(module,args,out):
            saved["score"]=float(out[0,-1].float()@read)
        with net.final_layer_norm.register_forward_hook(hook):
            z=neuron_replay(model,live,other,idx)
        return observe(z),saved["score"]
    record=dict(native=observe(home["output"]),z=home["z"],a=home["a"],coef=coef,arms=[])
    states=[]
    for edit in edits:
        delta=edit[18,21].double()-home["head"].double()
        live=trace_capture(model,row,delta,scan=True)
        assert torch.equal(live["head"],edit[18,21])
        self_z,free=replay(live,live)
        assert self_z==observe(live["output"]), "unit replay drift"
        full,clamp=replay(live,home)
        record["arms"].append(dict(z=live["z"],a=live["a"],free=free,clamp=clamp,
                                   logits=self_z,restored=full))
        states.append((delta,live))
    record["local"]=(states[1][1]["a"]-states[0][1]["a"])*coef/2
    return dict(row=row,home=home,states=states,replay=replay,record=record)


def direct_9046(model,recipient,donor):
    # Replace one write in the B31 input with all intervening writes frozen.
    net=model.gpt_neox
    layer=net.layers[30]
    width=model.config.hidden_size//32
    ln=layer.post_attention_layernorm
    w=layer.mlp.dense_h_to_4h.weight[N9046].float()
    bias=layer.mlp.dense_h_to_4h.bias[N9046].float()
    def response(x):
        normal=torch.nn.functional.layer_norm(x,(x.shape[-1],),ln.weight.float(),ln.bias.float(),ln.eps)
        return torch.nn.functional.gelu(normal@w+bias)
    ys,norms=[],[]
    for (_,live),(_,other) in zip(recipient["states"],donor["states"]):
        writes=[]
        for b in range(1,31):
            diff=other["heads"][b].float()-live["heads"][b].float()
            if b==18:
                sl=slice(21*width,22*width)
                diff[sl]=donor["home"]["head"].float()-recipient["home"]["head"].float()
            mat=net.layers[b-1].attention.dense.weight.view(-1,32,width).permute(1,0,2)
            writes.append(torch.bmm(mat.float(),diff.view(32,width,1)).squeeze(-1))
        writes.append(torch.stack([other["mlps"][b].float()-live["mlps"][b].float() for b in range(1,31)]))
        diffs=torch.cat(writes)
        x=live["before"].float()
        base=response(x)
        assert abs(float(base)-live["a"])<.02*(1+abs(live["a"])),"unit reconstruction"
        ys.append(response(x+diffs)-base)
        norms.append(diffs.norm(dim=1))
    # positive = removal of local attenuation
    removed=(ys[0]-ys[1])*recipient["record"]["coef"]/2
    return torch.stack([removed,(norms[0]+norms[1])/2]).cpu().numpy()


def select_9046(records):
    screen=np.stack(records).reshape(16,2,2,2,990)
    score=(screen[:,:,0,0]-screen[:,:,1,0]).mean(axis=(0,1))
    scale=screen[:,:,:,1].mean(axis=(0,1,2))
    order=np.argsort(-score[:960],kind="stable")
    top=order[:3].tolist()
    same=np.arange(top[0]//32*32,top[0]//32*32+32)
    eligible=[int(h) for h in same if h not in top and abs(score[h])<=np.median(abs(score[same]))]
    control=min(eligible,key=lambda h:abs(scale[h]-scale[top[0]]))
    return dict(first=[top[0]],second=[top[1]],third=[top[2]],joint=top,
                control=[control],mlp=[int(960+np.argmax(score[960:]))])


def reroute_9046(model,rec,donor,selected,mode="full"):
    width=model.config.hidden_size//32
    acts=[]
    for (delta,live),(_,other) in zip(rec["states"],donor["states"]):
        replacements={}
        for ix in selected:
            b,h=(ix//32+1,ix%32) if ix<960 else (ix-959,-1)
            def value(state):
                if h<0:
                    return state["mlps"][b]
                return state["heads"][b][h*width:(h+1)*width]
            # At the original sender transfer only the native component. Keep
            # the recipient's signed dose even when an earlier head changes.
            x=value(donor["home"] if b<=18 else other)
            if mode=="baseline":
                x=value(donor["home"]).float()+value(live).float()-value(rec["home"]).float() if b>18 else value(donor["home"])
            elif mode=="response":
                x=value(rec["home"]).float()+value(other).float()-value(donor["home"]).float() if b>18 else value(rec["home"])
            replacements.setdefault(b,{})[h]=x
        changed=trace_capture(model,rec["row"],delta,replacements)
        if donor is rec:
            assert torch.equal(changed["output"],live["output"]), "source self-swap"
        # Transfer only the recomputed unit into the original trajectory.
        logits,score=rec["replay"](live,changed)
        acts.append(dict(a=changed["a"],z=changed["z"],isolated=score,logits=logits))
    return dict(arms=acts,local=(acts[1]["a"]-acts[0]["a"])*rec["record"]["coef"]/2)


def score_9046(model,plan,rows,output):
    net=model.gpt_neox
    width=model.config.hidden_size//32
    w=net.layers[17].attention.dense.weight[:,21*width:22*width]
    q,r=torch.linalg.qr(w.cpu().double(),mode="reduced")
    n=plan["parity_groups"]
    scans=[]
    selected=None
    with (output/"scores.jsonl").open("w") as stream:
        for i,g in enumerate(plan["groups"]):
            if i<n:
                record=dict(index=i,native={k:observe_logits(forward(model,rows[j]),rows[j]["candidates"])
                                            for k,j in g["rows"].items()})
            else:
                j=i-n
                if j==16:
                    selected=select_9046(scans)
                    (output/"selection.json").write_text(json.dumps(selected))
                    print("Verified discovery lock",selected,flush=True)
                cases={}
                for pole in range(2):
                    pair=[sense_trajectory(model,rows[g["rows"][s+str(pole)]],q,r) for s in ("p","s")]
                    for k,rec in enumerate(pair):
                        other=pair[1-k]
                        result=rec["record"]
                        cases["ps"[k]+str(pole)]=result
                        scans.append(direct_9046(model,rec,other))
                        if selected:
                            patches={label:reroute_9046(model,rec,other,ids) for label,ids in selected.items()}
                            for mode in ("baseline","response"):
                                patches[mode]=reroute_9046(model,rec,other,selected["first"],mode)
                            reroute_9046(model,rec,rec,selected["joint"]+selected["mlp"])
                            result["patches"]=patches
                record=dict(index=i,cases=cases)
                print(f"Verified {j+1}/32 scenarios",flush=True)
            print(json.dumps(record,separators=(",",":"),allow_nan=False),file=stream,flush=True)
    np.save(output/"scan.npy",np.stack(scans))
    audit=dict(shams=2*len(scans),source_shams=128,scan=digest(output/"scan.npy"),
               selection=digest(output/"selection.json"))
    (output/"batch-audit.json").write_text(json.dumps(audit))


