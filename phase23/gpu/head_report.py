"""Descriptive final-query head analysis, with matched source decompositions."""
import json
from pathlib import Path

import numpy as np

from .heads import OUT,TRACE,check,digest,read
from .diagnostics import scores,write_csv

BLOCKS=(18,19,20)
ARMS=("N","P","Q")
PAIRS=((2,1),(1,0),(2,0))


def verify():
    plan=read(OUT/"plan.json")
    rows=scores(OUT)
    tokens=OUT/"raw/tokens.bin"
    check(digest(tokens)==read(OUT/"raw/runtime.json")["tokens"],"token checksum")
    check(plan["reference"]==digest(TRACE/"raw/scores.jsonl"),"reference")
    ref={r["prompt_hash"]:r for r in map(json.loads,(TRACE/"raw/scores.jsonl").read_text().splitlines())}
    check(len(rows)==384 and len({r["prompt_hash"] for r in rows})==384,"rows")
    check({len(r["input_ids"]) for r in rows}=={212},"lengths")
    check(tokens.stat().st_size==384*96*212*5*4,"binary layout")
    data=np.memmap(tokens,dtype="<f4",mode="r",shape=(384,3,32,212,5))
    checks=dict(native=0.,branch=0.,head=0.,source=0.,mass=0.)
    for r,t in zip(rows,data):
        old=ref[r["prompt_hash"]]
        check(np.argmax(r["logits"])==np.argmax(old["logits"]),"choice changed")
        checks["native"]=max(checks["native"],float(np.max(np.abs(np.subtract(r["logits"],old["logits"])))))
        check(np.isfinite(t).all() and t[...,0].min()>=0,"bad token data")
        checks["mass"]=max(checks["mass"],float(np.max(abs(t[...,0].sum(-1)-1))))
        for b,x,source in zip(BLOCKS,r["blocks"],t):
            h=np.array(x["head"])
            total=np.array(x["total"])
            check(h.shape==(32,4) and np.isfinite(h).all() and x["scale"]>0,"head data")
            checks["branch"]=max(checks["branch"],float(np.max(abs(total-old["attention"][b-1]))))
            checks["head"]=max(checks["head"],float(np.max(abs(total-h.sum(0)-x["bias"]))))
            recon=(source[:,:,0:1]*source[:,:,1:]).sum(1,dtype=float)
            checks["source"]=max(checks["source"],float(np.max(abs(recon-h))))
    check(checks["mass"]<1e-5 and max(checks.values())<=.02,checks)
    return rows,data,checks


def paired(rows,data):
    metrics=[]
    sources=[]
    for start in range(0,len(rows),3):
        triplet=rows[start:start+3]
        r=triplet[0]
        check(tuple(t["treatment"] for t in triplet)==ARMS,"arm order")
        roles=dict(demos=(0,r["token_spans"]["rule"][0]),**r["token_spans"])
        check(sorted(i for a,b in roles.values() for i in range(a,b))==list(range(212)),"span partition")
        check(all(all(t[k]==r[k] for k in ("original_id","variant_id","p","candidate_order","gold","alternative","token_spans"))
                  for t in triplet),"unmatched")
        changed=np.flatnonzero(np.ptp([t["input_ids"] for t in triplet],axis=0))
        check(changed.tolist()==[roles["feedback"][0]],"changed context")
        order=r["candidate_order"]
        p=order.index(r["p"])
        g=order.index(r["gold"])
        alt=order.index(r["alternative"])
        # A linear candidate contrast allows exact addition across heads.
        weights=np.full(4,-1/3)
        weights[p]=1.
        h=np.array([[x["head"] for x in t["blocks"]] for t in triplet])
        scale=np.array([[x["scale"] for x in t["blocks"]] for t in triplet])[:,:,None,None]
        mass=np.asarray(data[start:start+3,...,0],dtype=float)
        values=np.asarray(data[start:start+3,...,1:],dtype=float)@weights
        old=h@weights
        gold=h[...,g]-h[...,alt]
        item={}
        loc={}
        for a,b in PAIRS:
            key=ARMS[a]+ARMS[b]
            item[key]=old[a]-old[b]
            item[key+"_gold"]=gold[a]-gold[b]
        # Split the Q-P product difference symmetrically, separating incoming LN scale.
        u,v=mass[2],mass[1]
        x,y=values[2],values[1]
        sx,sy=scale[2],scale[1]
        routing=(u-v)*(x/sx+y/sy)*(sx+sy)/4
        content=(u+v)*(x/sx-y/sy)*(sx+sy)/4
        rescale=(u*x/sx+v*y/sy)*(sx-sy)/2
        check(np.max(abs(u*x-v*y-routing-content-rescale))<1e-8,"product split")
        for name,arr in (("routing",routing),("content",content),("scale",rescale)):
            item[name]=arr.sum(-1)
        item["rounding"]=item["QP"]-item["routing"]-item["content"]-item["scale"]
        for role,(lo,hi) in roles.items():
            loc[role]={k:z[...,lo:hi].sum(-1) for k,z in (
                ("N_mass",mass[0]),("P_mass",v),("Q_mass",u),("QP_write",u*x-v*y),
                ("routing",routing),("content",content),("scale",rescale))}
        metrics.append(item)
        sources.append(loc)
    return metrics,sources


def summarize(rows,metrics,sources):
    ids=np.array([r["original_id"] for r in rows[::3]])
    right=np.array([r["gold"]==r["p"] for r in rows[::3]])
    data={k:np.stack([r[k] for r in metrics]) for k in metrics[0]}
    check(len(set(ids))==8 and right.sum()==32,"originals")
    table=[]
    roles=[]
    for status,mask in (("all",np.ones(128,dtype=bool)),("wrong",~right),("right",right)):
        avg={k:v[mask].mean(0) for k,v in data.items()}
        by_id=np.stack([data["QP"][mask&(ids==i)].mean(0) for i in sorted(set(ids))])
        role_data={role:{k:np.mean([s[role][k] for j,s in enumerate(sources) if mask[j]],axis=0)
                         for k in fields} for role,fields in sources[0].items()}
        for i,b in enumerate(BLOCKS):
            for h in range(32):
                base=dict(block=b,head=h,status=status)
                effects=by_id[:,i,h]
                table.append(dict(**base,**{k:float(v[i,h]) for k,v in avg.items()},
                                  mean_abs=float(abs(data["QP"][mask,i,h]).mean()),
                                  negative_originals=int((effects<0).sum()),minimum=float(effects.min()),maximum=float(effects.max())))
                for role,fields in role_data.items():
                    roles.append(dict(**base,role=role,**{k:float(v[i,h]) for k,v in fields.items()}))
    table.sort(key=lambda r:(r["status"],-abs(r["QP"])))
    write_csv("heads.csv",table,OUT)
    write_csv("sources.csv",roles,OUT)
    np.savez_compressed(OUT/"effects.npz",original=ids,correct=right,**data)
    return table,roles


def main():
    rows,data,checks=verify()
    metrics,sources=paired(rows,data)
    table,roles=summarize(rows,metrics,sources)
    print(checks)
    for b in BLOCKS:
        subset=[r for r in table if r["block"]==b and r["status"]=="all"]
        print("block",b,sum(r["QP"] for r in subset))
        for r in subset[:5]:
            print(r["head"],*(round(r[k],5) for k in ("QP","PN","QN","routing","content","scale","mean_abs","negative_originals")))
    (OUT/"audit.json").write_text(json.dumps(checks,indent=2))


if __name__=="__main__":
    main()
