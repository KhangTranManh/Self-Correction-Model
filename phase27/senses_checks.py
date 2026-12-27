"""Descriptive checks on B31 effects, separated from the locked pair test."""
import csv
import numpy as np
from phase24.prepare import read, verify_sums
from phase24.edges_report import write_csv
from phase25.prepare import freeze
from .senses_report import ROOT, summary


def analyze():
    origin=verify_sums(ROOT)
    plan=read(ROOT/"plan.json")
    with (ROOT/"validation.csv").open() as f:
        cases=list(csv.DictReader(f))
    with (ROOT/"single-neurons.csv").open() as f:
        units=list(csv.DictReader(f))
    masks=read(ROOT/"raw/masks.json")
    with np.load(ROOT/"raw/units.npz",allow_pickle=False) as z:
        a=z["activations"].astype(np.float32)
        effect=(a[:,2]-a[:,1])*.5*z["coefficients"]
    e=effect.reshape(3,16,2,2,-1).mean(axis=3)
    # Cross-validated local projection. Remove the shared component of the two
    # uses within the pair before testing whether the pattern replicates.
    d=e[:,:,0]-e[:,:,1]
    def similarity(x,y):
        return (x*y).sum(-1)/(np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1))
    results=dict(origin=origin)
    detail=[]
    for idx,dose in enumerate(("margin","unit"),1):
        group=cases[(idx-1)*64:idx*64]
        def values(k):
            return np.array([float(r[k]) for r in group]).reshape(16,2,2)
        key="test" if idx==1 else "unit"
        ids=[r for r in units if r["selection"] in ("A1","B1")]
        own=np.array([float(r[key+"_clamp_"+r["selection"][0]]) for r in ids])
        other=np.array([float(r[key+"_clamp_"+("B" if r["selection"]=="A1" else "A")]) for r in ids])
        local_own=np.array([float(r[key+"_"+r["selection"][0]]) for r in ids])
        local_other=np.array([float(r[key+"_"+("B" if r["selection"]=="A1" else "A")]) for r in ids])
        criterion=values("native_margin").min((1,2))>0
        avg=values("group_advantage").mean((1,2))
        local=[]
        for j,m in enumerate(masks):
            A,B=m["A"],m["B"]
            local.append(.5*(d[idx,j,A].sum()-d[idx,j,B].sum()))
        results[dose]=dict(contrast_cosine=summary(similarity(d[0],d[idx])),
                           direct_local_contrast=summary(local),
                           single_greater=int((own>other).sum()),single_smaller=int((own<other).sum()),
                           single_equal=int((own==other).sum()),strict_opposite=int((own*other<0).sum()),
                           local_greater=int((local_own>local_other).sum()),
                           local_opposite=int((local_own*local_other<0).sum()),
                           correct_all_four=int(criterion.sum()),
                           correct_subset=float(avg[criterion].mean()) if criterion.any() else None,
                           positive_cue_slope=int((values("native_margin").mean(2)>0).all(1).sum()))
        for i,r in enumerate(ids):
            detail.append(dict(dose=dose,pair=r["pair"],neuron=r["unit"],chosen_for=r["selection"][0],
                               own=own[i],other=other[i],advantage=own[i]-other[i],
                               local_own=local_own[i],local_other=local_other[i]))
    write_csv(ROOT/"unit-comparison.csv",detail)
    # A relative advantage can arise when both signs are the same. Separate
    # that from opposing signs that are observed under both dose settings.
    repeated=[]
    for x,y in zip(detail[:32],detail[32:],strict=True):
        assert (x["pair"],x["neuron"],x["chosen_for"])==(y["pair"],y["neuron"],y["chosen_for"])
        if (x["own"]*x["other"]<0 and y["own"]*y["other"]<0 and x["own"]*y["own"]>0):
            repeated.append([x["pair"],x["neuron"],x["chosen_for"]])
    results["same_sign_reversal_in_both_doses"]=repeated
    results["distinct_leading_ids"]=len({x["neuron"] for x in detail})
    freeze(ROOT/"sensitivity.json",results)
    print(results)


if __name__=="__main__":
    analyze()
