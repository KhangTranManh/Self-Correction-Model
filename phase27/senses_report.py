"""Paired estimates for B31 neuron effects under two uses of the same words."""
import csv
import numpy as np

from phase24.edges_report import archive, write_csv
from phase24.prepare import read, check, digest, verify_sums
from phase25.prepare import freeze
from .senses import ROOT, prior
from .senses_gpu import lock_senses
from .runtime_parity import compare

SIGNS = 1 - 2*((np.arange(2**16)[:,None] >> np.arange(16)) & 1)
BOOT = np.random.default_rng(127031).integers(0,16,(30000,16))


def summary(vector):
    x = np.asarray(vector,dtype=float)
    check(x.shape==(16,) and np.isfinite(x).all(),"16 distinct pairs")
    # Enumerate all exchanges of the preferred mask with the opposite one per pair.
    p = float(np.mean(abs((SIGNS*x).mean(1))>=abs(x.mean())-1e-14))
    return dict(mean=float(x.mean()),ci=np.quantile(x[BOOT].mean(1),[.025,.975]).tolist(),
                permutation=p,positive=int((x>0).sum()),negative=int((x<0).sum()))


def margin(x):
    return x[0]-x[1]


def contrast(record, group):
    return .5*(margin(record["pos"][group])-margin(record["neg"][group]))


def analyze():
    plan,rt,raw=archive(ROOT)
    check(plan["parent"]==verify_sums(prior.ROOT),"B31 identity")
    n=plan["parity_groups"]
    check(len(raw)==rt["groups"]==len(plan["groups"])==n+192,"complete")
    check([x["index"] for x in raw]==list(range(n+192)),"order")
    parity=compare(plan["groups"][:n],raw[:n],rt["gpu"])
    audit=read(ROOT/"raw/batch-audit.json")
    check(parity["passed"] and audit["shams"]==384 and audit["whole"]==6,"replays")
    for f in ("masks.json","units.npz"):
        check(digest(ROOT/"raw"/f)==audit[f.split(".")[0]],f)
    masks=read(ROOT/"raw/masks.json")
    with np.load(ROOT/"raw/units.npz",allow_pickle=False) as z:
        a=z["activations"].astype(np.float32)
        c=z["coefficients"]
    check(a.shape==(192,3,16384) and c.shape==(192,16384),"neuron arrays")
    score=(a[:,2]-a[:,1])*c*.5
    check(np.isfinite(score).all(),"finite")
    check(lock_senses(score[:64].reshape(16,2,2,-1),plan["seed"])==masks,"discovery masks")
    groups,records=plan["groups"][n:],raw[n:]
    output=[]
    flips={}
    for i,(g,r) in enumerate(zip(groups,records)):
        j=i%64//4
        sense=i//2%2
        check((g["pair"],g["sense"],g["pole"])==(j,sense,i%2),"factorial order")
        check(g["dose"]==("unit" if i>=128 else "margin"),"prespecified dose")
        if i>=128:
            check(r["native"]==records[i-64]["native"],"same prompts and baseline across doses")
        value=margin(r["native"])*(1-2*g["pole"])
        visit=dict(index=i,pair=plan["pairs"][j],sense=sense,use=g["wording"],pole=g["pole"],
                   split=g["role"],dose=g["dose"],correct=int(value>0),tie=int(value==0),
                   native_margin=value,free=contrast(r,"free"),whole=contrast(r,"whole")-contrast(r,"free"))
        check_full=[]
        for label,sign in (("pos",1),("neg",-1)):
            err=abs(r[label]["target"]-sign*.25) if i<128 else abs(r[label]["size"]-1.)
            check_full.append(err)
        visit["max_edit_error"]=max(check_full)
        check(visit["max_edit_error"]<.005,"dose")
        if i>=64:
            for name in masks[j]:
                visit[name]=contrast(r,name)-visit["free"]
                for label in ("pos","neg"):
                    base=margin(r[label]["free"])*(1-2*g["pole"])
                    clamped=margin(r[label][name])*(1-2*g["pole"])
                    which=("own" if name=="AB"[sense] else "other") if name in ("A","B") else name
                    counts=flips.setdefault(g["dose"]+"_"+which,dict(help=0,harm=0,touch_tie=0,n=0))
                    counts["n"]+=1
                    counts["help"]+=int(base<0<clamped)
                    counts["harm"]+=int(base>0>clamped)
                    counts["touch_tie"]+=int((base==0)!=(clamped==0))
            for key,suffix in (("group",""),("single","1")):
                visit[key+"_own"]=visit["AB"[sense]+suffix]
                visit[key+"_other"]=visit["AB"[1-sense]+suffix]
                visit[key+"_advantage"]=visit[key+"_own"]-visit[key+"_other"]
            visit["random_advantage"]=(visit["randomA"]-visit["randomB"])*(1-2*sense)
        output.append(visit)
    write_csv(ROOT/"validation.csv",output[64:])
    write_csv(ROOT/"discovery.csv",output[:64])
    results={}
    pairs=[]
    for idx,dose in enumerate(("margin","unit")):
        subset=output[64+idx*64:128+idx*64]
        names=["group_own","group_other","group_advantage","single_advantage","random_advantage",
               "shared","whole","u2976","u7073","u3700","u8731"]
        arr={k:np.array([x[k] for x in subset]).reshape(16,2,2).mean(axis=(1,2)) for k in names}
        results[dose]={k:summary(v) for k,v in arr.items()}
        for j,p in enumerate(plan["pairs"]):
            pairs.append(dict(pair=p,dose=dose,A=groups[4*j]["wording"],B=groups[4*j+2]["wording"],
                              neuron_A=masks[j]["A1"][0],neuron_B=masks[j]["B1"][0],
                              **{k:v[j] for k,v in arr.items()}))
    write_csv(ROOT/"pair-effects.csv",pairs)
    behavior={}
    for split,sub in (("discovery",output[:64]),("validation",output[64:128])):
        x=np.array([r["native_margin"] for r in sub]).reshape(16,2,2)
        behavior[split]=dict(correct=int((x>0).sum()),ties=int((x==0).sum()),
                             both=int((x>0).all(2).sum()),all_four=int((x>0).all((1,2)).sum()),
                             cue=summary(x.mean((1,2))))
    effects=score.reshape(3,16,2,2,-1).mean(axis=3)
    units=[]
    for j,pair in enumerate(plan["pairs"]):
        for name,indices in masks[j].items():
            if len(indices)!=1:
                continue
            h=indices[0]
            row=dict(pair=pair,unit=h,selection=name)
            for t,stage in enumerate(("discovery","test","unit")):
                for s in range(2):
                    row[stage+"_"+"AB"[s]]=float(effects[t,j,s,h])
                    if t:
                        start=t*64+4*j+2*s
                        row[stage+"_clamp_"+"AB"[s]]=np.mean([o[name] for o in output[start:start+2]])
            units.append(row)
    write_csv(ROOT/"single-neurons.csv",units)
    primary=results["margin"]["group_advantage"]
    report=dict(results=results,behavior=behavior,flips=flips,parity=parity,audit=audit,
                max_edit_error=max(r["max_edit_error"] for r in output),
                passed=primary["ci"][0]>0 and primary["permutation"]<.05)
    freeze(ROOT/"report.json",report)
    files=("plan.json","prompts.json","raw/runtime.json","raw/scores.jsonl","raw/batch-audit.json",
           "raw/masks.json","raw/units.npz","validation.csv","discovery.csv","pair-effects.csv",
           "single-neurons.csv","report.json")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/f)}  {f}\n" for f in files),encoding="ascii")
    verify_sums(ROOT)
    print(behavior)
    for dose in results:
        print(dose,results[dose]["group_advantage"],results[dose]["single_advantage"])


if __name__=="__main__":
    analyze()
