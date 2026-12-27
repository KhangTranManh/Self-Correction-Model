"""Post hoc controls for a common gain on all B31 units in one context."""
import csv
import numpy as np
from phase24.edges_report import archive,write_csv
from phase24.prepare import check, read, verify_sums, digest
from phase25.prepare import freeze
from .senses_report import summary,ROOT,margin
from .senses_gpu import lock_senses


def normalized(x):
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    return np.divide(x,norm,out=np.zeros_like(x),where=norm>0)


def analyze():
    report=dict(origin=verify_sums(ROOT))
    plan,_,raw=archive(ROOT)
    raw=raw[plan["parity_groups"]:]
    masks=read(ROOT/"raw/masks.json")
    with np.load(ROOT/"raw/units.npz",allow_pickle=False) as z:
        x=z["activations"].astype(np.float64)
        local=((x[:,2]-x[:,1])*.5*z["coefficients"]).reshape(3,16,2,2,-1)
    # Remove a common multiplier independently on every sentence.
    scaled=normalized(local)
    alternative=lock_senses(scaled[0],plan["seed"])
    result=[]
    for i,r in enumerate(raw):
        for name,s in (("pos",1),("neg",-1)):
            check(r[name]["target"]*s>0,"edit direction")
            if i>=128:
                reference=raw[i-64][name]
                ratio=(r[name]["target"]/r[name]["size"])/(reference["target"]/reference["size"])
                check(abs(1-ratio)<.001,"consistent direct slope at the two doses")
    with (ROOT/"validation.csv").open() as f:
        records=list(csv.DictReader(f))
    for idx,dose in enumerate(["margin","unit"],1):
        sub=records[64*(idx-1):64*idx]
        clamp=np.array([[float(r[k]) for k in ("A","B")] for r in sub]).reshape(16,2,2,2)
        means=clamp.mean(axis=2)
        lead=(means[:,:,0]-means[:,:,1])*np.array([1,-1])
        diag=means[:,(0,1),(0,1)]
        ratio=normalized(clamp).mean(axis=2)
        gain_free=(ratio[:,:,0]-ratio[:,:,1])*np.array([1,-1])
        selected=[]
        flips={}
        for j in range(16):
            delta=scaled[idx,j,0].mean(0)-scaled[idx,j,1].mean(0)
            selected.append(.5*(delta[alternative[j]["A"]].sum()-delta[alternative[j]["B"]].sum()))
            for sense in (0,1):
                own,other="AB"[sense],"AB"[1-sense]
                row=dict(pair=plan["pairs"][j],dose=dose,sense=own,own=means[j,sense,sense],
                         other=means[j,sense,1-sense],normalized_advantage=gain_free[j,sense])
                for group in ("A","B","shared"):
                    row[group+"_projection"]=local[idx,j,sense].mean(0)[masks[j][group]].sum()
                result.append(row)
                for pole in (0,1):
                    r=raw[64*idx+4*j+2*sense+pole]
                    for arm in ("pos","neg"):
                        helpful=(arm=="pos")==bool(pole==0)
                        for label,name in (("own",own),("other",other),("single",own+"1")):
                            k=label+("_toward" if helpful else "_away")
                            entry=flips.setdefault(k,dict(n=0,help=0,harm=0,tie_change=0))
                            a,b=[margin(r[arm][g])*(1-2*pole) for g in ("free",name)]
                            entry["n"]+=1
                            entry["help"]+=int(a<0<b)
                            entry["harm"]+=int(a>0>b)
                            entry["tie_change"]+=int((a==0)!=(b==0))
        report[dose]=dict(double_preference=int((lead>0).all(1).sum()),
                          both_own_positive=int((diag>0).all(1).sum()),
                          both_own_positive_and_larger=int(((lead>0)&(diag>0)).all(1).sum()),
                          normalized_clamps=summary(gain_free.mean(1)),
                          normalized_local_reselection=summary(selected),flips=flips)
    write_csv(ROOT/"context-controls.csv",result)
    freeze(ROOT/"gain-check.json",report)
    files=("SHA256SUMS","gain-check.json","context-controls.csv","unit-comparison.csv","sensitivity.json")
    (ROOT/"supplement.sha256").write_text("".join(f"{digest(ROOT/p)}  {p}\n" for p in files),encoding="ascii")
    print(report)


if __name__=="__main__":
    analyze()
