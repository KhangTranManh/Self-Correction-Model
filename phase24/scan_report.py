"""Audit R24-1 and summarize trajectories, branches, heads and neuron rankings."""
from collections import defaultdict
import csv
from hashlib import sha256
import json

import numpy as np

from .run_scan import OUT, check, digest, read


def write_csv(name, records):
    rows=iter(records)
    first=next(rows)
    with (OUT/name).open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def bootstrap(items, values, strata, seed):
    rng=np.random.default_rng(seed)
    means={key:np.mean([x for i,x in zip(items,values) if i==key],axis=0) for key in sorted(set(items))}
    groups=defaultdict(list)
    for key,s in zip(items,strata):
        if key not in groups[s]:
            groups[s].append(key)
    sample=np.concatenate([np.asarray([means[i] for i in keys])[rng.integers(len(keys),size=(10000,len(keys)))]
                           for keys in groups.values()],axis=1).mean(1)
    return np.stack(list(means.values())).mean(0),np.quantile(sample,[.025,.975],axis=0)


def verify():
    plan=read(OUT/"plan.json")
    runtime=read(OUT/"raw/runtime.json")
    check(digest(OUT/"plan.json")==runtime["plan"] and digest(OUT/"prompts.json")==plan["prompts_sha256"],"input manifests")
    check(sha256(json.dumps(runtime["weights"],sort_keys=True).encode()).hexdigest()==plan["weights_sha256"],"checkpoint")
    check(runtime["counts"]=={"p22":[240,192],"p23":[576,384]} and runtime["drift"]<=.02,"coverage or native parity")
    for name,expected in runtime["files"].items():
        check(digest(OUT/"raw"/name)==expected,name)
    scores=list(map(json.loads,(OUT/"raw/scores.jsonl").read_text().splitlines()))
    check(len(scores)==576,"contrast coverage")
    neurons={}
    for family,(states,contrasts) in runtime["counts"].items():
        check((OUT/"raw"/f"query-{family}.bin").stat().st_size==states*5*73728*2,"query shape")
        path=OUT/"raw"/f"neurons-{family}.bin"
        check(path.stat().st_size==contrasts*5*16384*4,"neuron shape")
        neurons[family]=np.memmap(path,mode="r",dtype="<f4",shape=(contrasts,5,16384))
    return plan,runtime,scores,neurons


def main():
    plan,run,raw,tensors=verify()
    records,branches,heads,role_rows=[],[],[],[]
    groups=defaultdict(list)
    closure=[]
    for item in raw:
        g=plan["groups"][item["group"]]
        index=g["inputs"][item["direction"] if g["family"]=="p22" else "N"]
        a,b=[plan["meta"][index][name] for name in ("gold","alt")]
        key="/".join((g["family"],item["direction"],item["source"]))
        meta=dict(contrast=key,original=g["original"],stratum=g["stratum"],
                  variant=g.get("variant",0),case=item["group"])
        def margin(z):
            return z[a]-z[b]
        values=[]
        common_scale=item["states"][0]["scale"][0]
        scale_ratio=np.array([common_scale/s["scale"][0] for s in item["states"][:-1]])
        for state in item["states"]:
            delta=margin(state["changed"])-margin(state["base"])
            values.append(delta)
            records.append(dict(**meta,state=state["state"],base_gold=state["base"][a],base_alt=state["base"][b],
                                changed_gold=state["changed"][a],changed_alt=state["changed"][b],effect=delta,
                                direct_norm=abs(state["direct"]),signed_direct=state["direct"],remainder_norm=state["remainder"],
                                fixed_scale=state["fixed_scale"],base_norm=state["norms"][0],changed_norm=state["norms"][1],
                                base_scale=state["scale"][0],changed_scale=state["scale"][1],
                                base_mass=item["native"][0]["mass"],changed_mass=item["native"][1]["mass"],
                                base_entropy=item["native"][0]["entropy"],changed_entropy=item["native"][1]["entropy"],
                                base_gap=item["native"][0]["gap"],changed_gap=item["native"][1]["gap"],
                                base_choice=item["native"][0]["choice"],changed_choice=item["native"][1]["choice"]))
        for j,branch in enumerate(item["branches"]):
            predicted=sum(branch[k] for k in ("attention_natural","mlp_natural","final_scale","rounding"))
            error=values[j+1]-values[j]-predicted
            closure.append((branch["block"],error))
            check(branch["branch_error"]==0,"parallel residual")
            branches.append(dict(**meta,**branch,readout_rounding=error,
                                 attention_s27_scale=branch["attention"]*scale_ratio[j],
                                 mlp_s27_scale=branch["mlp"]*scale_ratio[j]))
        projected=np.array([x["values"] for x in item["heads"]])
        neuron=tensors[g["family"]][item["neuron_slot"]]
        check(np.isfinite(neuron).all() and np.isfinite(projected).all(),"nonfinite component")
        check(np.max(abs(projected.sum(-1)-[b["attention"] for b in item["branches"]]))<.01,"head projection")
        check(np.max(abs(neuron.sum(-1)-[b["mlp"] for b in item["branches"]]))<.01,"neuron projection")
        for block in item["heads"]:
            for role,conditions in block["roles"].items():
                if "0" not in conditions or "1" not in conditions:
                    continue
                for head,(before,after) in enumerate(zip(conditions["0"],conditions["1"])):
                    role_rows.append(dict(**meta,block=block["block"],role=role,head=head,
                                          mass_delta=after[0]-before[0],signed_delta=after[1]-before[1]))
        groups[key].append(dict(**meta,values=values,heads=projected,neuron_slot=item["neuron_slot"],family=g["family"],
                               scale_ratio=scale_ratio,
                               branch=[[b["attention"],b["mlp"],b["final_scale"]] for b in item["branches"]]))
    write_csv("trajectory.csv",records)
    write_csv("branches.csv",branches)
    write_csv("head_sources.csv",role_rows)
    summary,candidates={},{}
    for key,group in sorted(groups.items()):
        ids=[g["original"] for g in group]
        strata=[g["stratum"] for g in group]
        matrix=np.array([g["values"] for g in group])
        mu,ci=bootstrap(ids,matrix,strata,plan["seed"])
        delta,ci_delta=bootstrap(ids,np.diff(matrix,axis=1),strata,plan["seed"])
        average=np.array([g["branch"] for g in group]).mean(0)
        family=group[0]["family"]
        neurons=tensors[family][[g["neuron_slot"] for g in group]]
        hm=np.stack([g["heads"] for g in group])
        scale_ratios=np.stack([g["scale_ratio"] for g in group])[...,None]
        hmean=hm.mean(0)
        ha=abs(hm).mean(0)
        nm=neurons.mean(0)
        na=abs(neurons).mean(0)
        h27=(hm*scale_ratios).mean(0)
        n27=(neurons*scale_ratios).mean(0)
        summary[key]=dict(n=len(group),originals=len(set(ids)),states=mu.tolist(),
                          ci95=ci.T.tolist(),block_delta=delta.tolist(),block_ci95=ci_delta.T.tolist(),
                          average_branches=average.tolist(),retention=float(mu[-1]/mu[0]) if abs(mu[0])>=.1 else None)
        candidates[key]={}
        for b in range(5):
            heads.extend(dict(contrast=key,block=b+28,head=h,mean=float(hmean[b,h]),mean_absolute=float(ha[b,h]),
                              mean_at_s27_scale=float(h27[b,h]))
                         for h in range(32))
            ranked=np.argsort(nm[b])
            candidates[key][str(b+28)]=dict(heads=np.argsort(abs(hmean[b]))[-8:][::-1].tolist(),
                                             positive_neurons=ranked[-128:][::-1].tolist(),
                                             negative_neurons=ranked[:128].tolist())
        archive=np.stack((nm,na,n27),axis=-1)
        np.save(OUT/("neuron-rank-"+key.replace("/","-")+".npy"),archive)
    write_csv("all_heads.csv",heads)
    (OUT/"ranked_candidates.json").write_text(json.dumps(candidates)+"\n")
    max_lens_closure=max(abs(x) for b,x in closure if b!=32)
    max_native_closure=max(abs(x) for b,x in closure if b==32)
    check(max_lens_closure<.002,"intermediate readout closure")
    report=dict(gpu=run["gpu"],native_drift=run["drift"],branches_reconstruct_exact=True,
                max_lens_closure=max_lens_closure,max_native_closure=max_native_closure,contrasts=summary)
    (OUT/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    for name,data in summary.items():
        print(name,data["n"],*[round(v,5) for v in data["states"]],*[round(v,5) for v in data["block_delta"]])


if __name__=="__main__":
    main()
