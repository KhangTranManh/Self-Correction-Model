"""Pair-level neuron membership and robustness summaries from the locked B31 run."""
import csv
import numpy as np

from phase24.prepare import verify_sums,read
from phase24.edges_report import write_csv
from phase25.prepare import freeze
from .b31_neurons import ROOT,PAIRS,interval


def main():
    source=verify_sums(ROOT)
    with np.load(ROOT/"raw/neurons.npz",allow_pickle=False) as npz:
        a=npz["activations"].astype(np.float32)
        w=npz["coefficients"]
    delta=(a[:,2]-a[:,1])/2
    signed=(w*delta).reshape(88,4,-1).mean(axis=1)
    lock=read(ROOT/"raw/neuron-lock.json")
    with (ROOT/"group-patches.csv").open(encoding="utf8",newline="") as f:
        paths=list(csv.DictReader(f))
    ids=set(lock["groups"]["top64"])
    members=[]
    comparisons=[]
    local=[set(lock["local"][str(j)]) for j in range(32)]
    for j,pair in enumerate(PAIRS):
        name="/".join(pair)
        cohort="same" if j<32 else "fresh"
        row=dict(pair=name,cohort=cohort)
        data=[x for x in paths if x["cohort"]==cohort and x["pair"]==name and x["mode"]=="clamp"]
        for key in sorted({r["group"] for r in data}):
            row[key]=float(np.mean([float(r["effect"]) for r in data if r["group"]==key]))
        row["random_mean"]=float(np.mean([row["random"+str(i)] for i in range(8)]))
        row["top64_over_random"]=row["top64"]-row["random_mean"]
        if j<32:
            row["local_over_rotated"]=row["local64"]-row["rotated64"]
            row["local_global_overlap"]=len(ids & local[j])
            row["local_rotated_overlap"]=len(local[j]&local[(j+13)%32])
            for k,unit in enumerate(lock["local"][str(j)]):
                members.append(dict(pair=name,rank=k+1,neuron=unit,in_global=int(unit in ids),
                                    discovery=signed[j,unit],same=signed[j+32,unit]))
        comparisons.append(row)
    write_csv(ROOT/"pair-effects.csv",comparisons)
    write_csv(ROOT/"pair-neurons.csv",members)
    global_units=[]
    for label in ("top64","opposing64","matched64"):
        for rank,unit in enumerate(lock["groups"][label],1):
            row=dict(group=label,neuron=unit,rank=rank,local_count=sum(unit in s for s in local))
            for cohort,x in (("discovery",signed[:32]),("same",signed[32:64]),("fresh",signed[64:])):
                v=x[:,unit]
                row[cohort+"_mean"]=v.mean()
                row[cohort+"_positive"]=int((v>0).sum())
                row[cohort+"_mean_abs"]=abs(v).mean()
                idx=int(np.argmax(abs(v)))
                row[cohort+"_peak_pair"]="/".join(PAIRS[idx+(32 if cohort=="fresh" else 0)])
                row[cohort+"_peak_fraction"]=abs(v[idx])/max(1e-15,abs(v).sum())
            global_units.append(row)
    write_csv(ROOT/"shortlist.csv",global_units)
    count=[len(x&y) for i,x in enumerate(local) for y in local[:i]]
    out=dict(parent=source,union=len(set.union(*local)),median_pair_intersection=float(np.median(count)),
             average_pair_intersection=float(np.mean(count)),random_expectation=64*64/16384,
             recurring=sorted([(u,sum(u in s for s in local)) for u in set.union(*local)],
                              key=lambda t:(-t[1],t[0]))[:16])
    for cohort in ("same","fresh"):
        values=[x for x in comparisons if x["cohort"]==cohort]
        stats={}
        for k in ("top64","opposing64","union128","whole","top64_over_random","local_over_rotated"):
            if k not in values[0]:
                continue
            x=np.asarray([row[k] for row in values])
            stats[k]=dict(median=float(np.median(x)),leave_one_out=[float((x.sum()-x.max())/(len(x)-1)),
                          float((x.sum()-x.min())/(len(x)-1))])
        stats["union_minus_sum"]=interval([x["union128"]-x["top64"]-x["opposing64"] for x in values])
        stats["top64_minus_matched"]=interval([x["top64"]-x["matched64"] for x in values])
        if cohort=="same":
            stats["local_minus_global"]=interval([x["local64"]-x["top64"] for x in values])
        out[cohort]=stats
    freeze(ROOT/"specificity.json",out)


if __name__=="__main__":
    main()
