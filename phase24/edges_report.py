"""Audit R24-2 factorials and estimate recipient effects by original."""
from collections import defaultdict
import csv
from hashlib import sha256
import json

import numpy as np

from .run_edges import ROOT, BRIDGE
from .prepare import check,digest,read
from .scan_report import bootstrap


def archive(root):
    plan=read(root/"plan.json")
    run=read(root/"raw/runtime.json")
    check(digest(root/"plan.json")==run["plan"] and digest(root/"raw/scores.jsonl")==run["scores"],"score identity")
    check(digest(root/"prompts.json")==plan["prompts_sha256"],"prompt identity")
    check(sha256(json.dumps(run["weights"],sort_keys=True).encode()).hexdigest()==plan["weights_sha256"],"weights")
    prompts=read(root/"prompts.json")
    serialized="".join(json.dumps(dict(hash=r["prompt_hash"],ids=r["input_ids"],candidates=r["candidate_ids"],
                                       check=r["treatment"]=="blind"))+"\n" for r in prompts)
    check(sha256(serialized.encode()).hexdigest()==plan["inputs"],"frozen input encoding")
    scores=list(map(json.loads,(root/"raw/scores.jsonl").read_text().splitlines()))
    return plan,run,scores


def column(rows,key):
    return np.asarray([r[key] for r in rows],dtype=float)


def sampling(rows,key,seed=240217):
    rng=np.random.default_rng(seed)
    originals=defaultdict(list)
    strata=defaultdict(set)
    for row in rows:
        originals[row["original"]].append(row[key])
        strata[row["stratum"]].add(row["original"])
    grouped=[np.asarray([np.mean(originals[name]) for name in sorted(names)]) for names in strata.values()]
    sample=np.concatenate([x[rng.integers(len(x),size=(10000,len(x)))] for x in grouped],axis=1).mean(axis=1)
    return float(np.concatenate(grouped).mean()),sample


def stat(rows,key,alpha=.05):
    mean,draw=sampling(rows,key)
    ci=np.quantile(draw,[alpha/2,1-alpha/2]).tolist()
    p=(1+int(np.sum(abs(draw-mean)>=abs(mean))))/(1+len(draw))
    return dict(mean=mean,ci=ci,p=p)


def holm(items):
    ordered=sorted(items,key=lambda row:row["p"])
    prev=0.
    for i,row in enumerate(ordered):
        prev=max(prev,min(1.,row["p"]*(len(ordered)-i)))
        row["holm_p"]=prev


def write_csv(path,rows):
    with path.open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def edge_rows(family):
    plan,run,raw=archive(ROOT/family)
    check(len(raw)==run["recipients"]==(48 if family=="p22" else 72),"recipient coverage")
    rows=[]
    routes=[]
    for record in raw:
        group=plan["groups"][record["group"]]
        prefix=record["side"]
        meta=plan["meta"][group["inputs"][prefix]]
        gi,ai=meta["gold"],meta["alt"]
        def m(state,where):
            z=state[where]
            return z[gi]-z[ai]
        label=prefix if family=="p22" else "wrong_reverse" if record["direction"]=="Q_reverse" else group["proposal_status"]
        common=dict(cohort=family+"/"+label,original=group["original"],stratum=group["stratum"])
        check(len(record["tests"])==12,"six edges and two senders")
        for t in record["tests"]:
            edge=dict(**common,sender=t["sender"],receiver=t["receiver"],sender_branch=t["branch"],sender_norm=t["norm"])
            baseline=t["clean"]
            treated=t["stimulated"]
            for arm,item in t["receivers"].items():
                detail=dict(**edge,receiver_branch=arm,induced_write_norm=item["induced_write_norm"])
                for where in ("local","final"):
                    sender=m(treated,where)-m(baseline,where)
                    k=m(item["clamp"],where)-m(treated,where)
                    noise=np.mean([m(x["clamped"],where)-m(x["native"],where) for x in item["noise"]])
                    transfer=m(item["transfer"],where)-m(baseline,where)
                    detail.update({where+"_sender":sender,where+"_k":k,where+"_noise_k":float(noise),
                                   where+"_k_minus_noise":float(k-noise),where+"_transfer":transfer})
                detail["helpful"]=int(np.argmax(item["clamp"]["final"])==gi and np.argmax(treated["final"])!=gi)
                detail["harmful"]=int(np.argmax(item["clamp"]["final"])!=gi and np.argmax(treated["final"])==gi)
                detail["noise_norm_error"]=max(abs(z["norm"]/t["norm"]-1) for z in item["noise"]) if t["norm"] else 0.
                rows.append(detail)
            for name,result in t["restricted"].items():
                routes.append(dict(**edge,route=name,**{k:m(result,k)-m(baseline,k) for k in ("local","final")},
                                   **{k:float(v) for k,v in t["feature_deltas"].items()}))
    check(max(r["noise_norm_error"] for r in rows)<.01,"matched norm")
    return rows,routes,run


def specificity():
    raw=read(BRIDGE/"effects.json")
    cohorts=defaultdict(list)
    for item in raw:
        if item["contrast"]=="p23/right":
            continue
        orient=-1 if item["contrast"]=="p22/agreement" else 1
        row={k:item[k] for k in ("original","stratum")}
        for b in ("28","29","30","32"):
            for arm in ("k","matched_k"):
                row[b+arm]=orient*(item["blocks"]["31"][arm][-1]-item["blocks"][b][arm][-1])
        cohorts[item["contrast"]].append(row)
    outcome={}
    for label,rows in cohorts.items():
        contrasts={str(b):{arm:stat(rows,str(b)+arm,.05/8) for arm in ("k","matched_k")} for b in (28,29,30,32)}
        holm([measurement for measures in contrasts.values() for measurement in measures.values()])
        outcome[label]=contrasts
    return outcome


def main():
    p22,r22,audit22=edge_rows("p22")
    p23,r23,audit23=edge_rows("p23")
    rows=p22+p23
    routes=r22+r23
    write_csv(ROOT/"edge_cells.csv",rows)
    write_csv(ROOT/"restricted_routes.csv",routes)
    key_fields=("cohort","sender","receiver","sender_branch","receiver_branch")
    metrics=("local_sender","final_sender","local_k","final_k","final_k_minus_noise","final_noise_k","local_transfer","final_transfer")
    by_route=defaultdict(list)
    for r in rows:
        by_route[tuple(r[k] for k in key_fields)].append(r)
    summarized=[]
    for key,sample in sorted(by_route.items()):
        adjacent=key[2]==key[1]+1
        result=dict(zip(key_fields,key))
        for measure in metrics:
            adjust=.05/32 if adjacent and measure in ("final_k","final_k_minus_noise") else .05
            result[measure]=stat(sample,measure,adjust)
        result.update(n=len(sample),adjacent=adjacent,helpful=sum(r["helpful"] for r in sample),
                      harmful=sum(r["harmful"] for r in sample))
        summarized.append(result)
    for cohort in {r["cohort"] for r in summarized}:
        family=[r for r in summarized if r["cohort"]==cohort and r["adjacent"]]
        holm([r[key] for r in family for key in ("final_k","final_k_minus_noise")])
        for row in family:
            a,b=[row[k] for k in ("final_k","final_k_minus_noise")]
            row["material"]=(abs(a["mean"])>=.02 and all(x["holm_p"]<=.05 and x["ci"][0]*x["ci"][1]>0 for x in (a,b))
                             and a["mean"]*b["mean"]>0)
    by_restricted=defaultdict(list)
    for row in routes:
        by_restricted[tuple(row[key] for key in ("cohort","sender","receiver","route"))].append(row)
    restricted=[dict(cohort=k[0],sender=k[1],receiver=k[2],route=k[3],local=stat(group,"local"),final=stat(group,"final"),
                     qkv_norms={name:float(column(group,name).mean()) for name in ("Q","K","V","activation")})
                for k,group in sorted(by_restricted.items())]
    reverse={"p22/conflict":"p22/agreement","p22/agreement":"p22/conflict",
             "p23/wrong":"p23/wrong_reverse","p23/wrong_reverse":"p23/wrong"}
    index={(a["cohort"],a["sender"],a["receiver"],a["sender_branch"],a["receiver_branch"]):a for a in summarized}
    for row in summarized:
        other=index.get((reverse.get(row["cohort"]),row["sender"],row["receiver"],row["sender_branch"],row["receiver_branch"]))
        row["reverse_k_sign"]=(row["final_k"]["mean"]*other["final_k"]["mean"]<0) if other else None
    report=dict(gpu=[audit22["gpu"],audit23["gpu"]],native_drift=max(audit22["native_drift"],audit23["native_drift"]),
                cells=len(rows),routes=summarized,restricted=restricted,specificity=specificity(),
                adjacent_material_with_reverse=sum(r.get("material",False) and r["reverse_k_sign"] is True for r in summarized),
                scope="historical discovery; adjacent K and K minus noise intervals simultaneous within each cohort")
    (ROOT/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    graph=dict(blocks=[28,29,30,31,32],position="final query",inference_scope="historical discovery",
               edges=[dict(sender=r["sender"],receiver=r["receiver"],cohort=r["cohort"],
                           sender_branch=r["sender_branch"],receiver_branch=r["receiver_branch"],
                           local_k=r["local_k"],final_k=r["final_k"],against_noise=r["final_k_minus_noise"],
                           material=r.get("material"),reverse_sign=r["reverse_k_sign"]) for r in summarized])
    (ROOT/"pathway_graph.json").write_text(json.dumps(graph,indent=2)+"\n")
    for cohort in sorted({r["cohort"] for r in summarized}):
        print(cohort)
        for r in sorted((r for r in summarized if r["cohort"]==cohort and r["adjacent"]),key=lambda x:-abs(x["final_k"]["mean"]))[:5]:
            print(r["sender"],r["receiver"],r["sender_branch"],r["receiver_branch"],
                  round(r["final_k"]["mean"],6),round(r["final_k_minus_noise"]["mean"],6),r["material"],r["reverse_k_sign"])


if __name__=="__main__":
    main()
