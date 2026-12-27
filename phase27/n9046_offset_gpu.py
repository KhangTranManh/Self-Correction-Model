"""Additional controls on the fully patched trajectory, including its own unedited baseline."""
import numpy as np
import torch


def native_offset(model,rec,donor):
    net=model.gpt_neox
    layer=net.layers[30]
    ln=layer.post_attention_layernorm
    w=layer.mlp.dense_h_to_4h.weight[N9046].float()
    width=model.config.hidden_size//32
    changes=[]
    for b in range(1,31):
        x=donor["heads"][b].float()-rec["heads"][b].float()
        mat=net.layers[b-1].attention.dense.weight.view(-1,32,width).permute(1,0,2)
        changes.append(torch.bmm(mat.float(),x.view(32,width,1)).squeeze(-1))
    changes.append(torch.stack([donor["mlps"][b].float()-rec["mlps"][b].float() for b in range(1,31)]))
    change=torch.cat(changes)
    x=rec["before"].float()
    def pre(v):
        return torch.nn.functional.layer_norm(v,(x.numel(),),ln.weight.float(),ln.bias.float(),ln.eps)@w
    return torch.stack((pre(x)-pre(x+change),change.norm(dim=1))).cpu().numpy()


def offset_lock(scans,chosen):
    arr=np.stack(scans).reshape(16,2,2,2,990)
    gap=(arr[:,:,0,0]-arr[:,:,1,0]).mean(axis=(0,1))
    lengths=arr[:,:,:,1].mean(axis=(0,1,2))
    ranked=np.argsort(-gap[:960],kind="stable")
    tests=dict(chosen)
    tests["offset"]=[int(ranked[0])]
    tests["offset_joint"]=ranked[:3].tolist()
    tests["offset_mlp"]=[int(960+np.argmax(gap[960:]))]
    for name in ("first","second","third","offset"):
        idx=tests[name][0]
        same=np.arange(idx//32*32,idx//32*32+32)
        eligible=[int(h) for h in same if h not in tests["joint"]+tests["offset_joint"]
                  and abs(gap[h])<=np.median(abs(gap[same]))]
        tests[name+"_match"]=[min(eligible,key=lambda h:abs(lengths[h]-lengths[idx]))]
    return tests


def patched_effect(model,rec,donor,ids,freeze=False):
    # Transfer only the native difference. Keep recipient response at that head.
    # The freeze arm instead removes the response with no cross-context transfer.
    width=model.config.hidden_size//32
    row=rec["row"]
    def patch(state):
        changes={}
        for ix in ids:
            b,h=(ix//32+1,ix%32) if ix<960 else (ix-959,-1)
            def val(x):
                if h<0:
                    return x["mlps"][b]
                return x["heads"][b][h*width:(h+1)*width]
            if freeze:
                replacement=val(rec["home"])
            else:
                replacement=val(donor["home"]) if b<=18 else val(donor["home"]).float()+(val(state).float()-val(rec["home"]).float())
            changes.setdefault(b,{})[h]=replacement
        return changes
    home=rec["home"] if freeze else trace_capture(model,row,replacements=patch(rec["home"]))
    arms=[]
    for delta,live in rec["states"]:
        other=trace_capture(model,row,delta,patch(live))
        raw,score=rec["replay"](other,other)
        assert raw==other["output"][row["candidates"]].tolist()
        restored,clamp=rec["replay"](other,home)
        arms.append(dict(z=other["z"],a=other["a"],free=score,clamp=clamp,logits=raw,restored=restored))
    return dict(z=home["z"],a=home["a"],arms=arms)


def score_offset(model,plan,rows,output):
    width=model.config.hidden_size//32
    w=model.gpt_neox.layers[17].attention.dense.weight[:,21*width:22*width]
    q,r=torch.linalg.qr(w.cpu().double(),mode="reduced")
    n=plan["parity_groups"]
    scans=[]
    shams=0
    with (output/"scores.jsonl").open("w") as stream:
        for i,g in enumerate(plan["groups"]):
            if i<n:
                record=dict(index=i,native={k:observe_logits(forward(model,rows[j]),rows[j]["candidates"])
                                            for k,j in g["rows"].items()})
            else:
                j=i-n
                if j==16:
                    tests=offset_lock(scans,plan["selected"])
                    (output/"selection.json").write_text(json.dumps(tests))
                    print("Verified native lock",tests,flush=True)
                cases={}
                for pole in range(2):
                    inputs=[rows[g["rows"][s+str(pole)]] for s in ("p","s")]
                    if j<16:
                        pair=[trace_capture(model,row,scan=True) for row in inputs]
                        for k,home in enumerate(pair):
                            cases["ps"[k]+str(pole)]=dict(z=home["z"],native=home["output"][inputs[k]["candidates"]].tolist())
                            scans.append(native_offset(model,home,pair[1-k]))
                        continue
                    pair=[sense_trajectory(model,row,q,r) for row in inputs]
                    for k,rec in enumerate(pair):
                        tests_done={}
                        saved={}
                        for label,indices in tests.items():
                            for freeze in (False,True):
                                if freeze and (label not in ("first","second","third","mlp","offset","control")
                                               or indices[0]<18*32):
                                    continue
                                key=tuple(indices),freeze
                                if key not in saved:
                                    saved[key]=patched_effect(model,rec,pair[1-k],indices,freeze)
                                    shams+=2
                                tests_done[("freeze_" if freeze else "")+label]=saved[key]
                        cases["ps"[k]+str(pole)]=dict(base=rec["record"],tests=tests_done)
                record=dict(index=i,cases=cases)
                print(f"Verified {j+1}/32 baseline scenarios",flush=True)
            print(json.dumps(record,allow_nan=False,separators=(",",":")),file=stream,flush=True)
    np.save(output/"scan.npy",np.stack(scans))
    (output/"batch-audit.json").write_text(json.dumps(dict(shams=shams,scan=digest(output/"scan.npy"),
                                                   selection=digest(output/"selection.json"))))

