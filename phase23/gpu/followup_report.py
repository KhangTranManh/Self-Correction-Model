"""Summarize upstream projections, late-block interactions and observed flips."""
from collections import defaultdict
from hashlib import sha256
import json

import numpy as np
from .followup_run import OUT, DISCOVERY, check, digest, read
from .report import write_csv
from ..pilot import COLORS


def mean(values):
    return float(np.mean(values))


def verified(root):
    plan=read(root/"plan.json")
    runtime=read(root/"raw/runtime.json")
    for name,key in (("plan.json","plan"),("raw/scores.jsonl","scores")):
        check(digest(root/name)==runtime[key],name)
    check(digest(root/"prompts.json")==plan["prompts_sha256"],"prompts")
    check(sha256(json.dumps(runtime["weights"],sort_keys=True).encode()).hexdigest()==plan["weights_sha256"],"weights")
    rows=read(root/"prompts.json")
    inputs="".join(json.dumps(dict(hash=r["prompt_hash"],ids=r["input_ids"],candidates=r["candidate_ids"],check=False))+"\n" for r in rows)
    check(sha256(inputs.encode()).hexdigest()==plan["inputs"],"input IDs")
    return plan,runtime,rows,list(map(json.loads,(root/"raw/scores.jsonl").read_text().splitlines()))


def confirmation_threshold():
    from .b31_confirm import OUT as CONFIRM
    plan,_,rows,scored=verified(CONFIRM)
    values=[]
    for i,case in enumerate(scored):
        row=rows[3*i+2]
        if row["gold"]==row["proposal"]:
            continue
        check(row["prompt_hash"]==case["hashes"][2],"confirmation alignment")
        base=np.array(case["native"][2]["logits"])
        patched=np.array(case["arms"]["Q"]["clamp"]["logits"])
        w=int(base.argmax())
        rival=np.arange(len(base))!=w
        gap=float(np.min(base[w]-base[rival]))
        lead_after=float(np.min(patched[w]-patched[rival]))
        d=patched-base
        # Compare each rival's own gain to its own original deficit.
        slack=float(np.max((d[rival]-d[w])-(base[w]-base[rival])))
        check(abs(slack+lead_after)<1e-9,"winner-gap identity")
        values.append(dict(original=row["original_id"],gap=gap,lead_after=lead_after,
                           changed=int(patched.argmax()!=w), max_rival_slack=slack))
    check(len(values)==384 and plan["originals"]==32,"confirmation coverage")
    write_csv("confirmation_decisions.csv",values,OUT)
    cutoffs=[0.,.05,.1,.25,.5,1.,np.inf]
    result=[]
    for lo,hi in zip(cutoffs,cutoffs[1:]):
        group=[r for r in values if lo<=r["gap"]<hi]
        result.append(dict(lo=lo,hi=hi if np.isfinite(hi) else None,n=len(group),changed=sum(r["changed"] for r in group)))
    return dict(bins=result,flips=[r for r in values if r["changed"]])


def main():
    plan,run,rows,raw=verified(OUT)
    check(len(rows)==384 and len(raw)==192,"coverage")
    check(digest(DISCOVERY/"raw/scores.jsonl")==plan["source_scores"],"reference")
    ref={r["prompt_hash"]:r["logits"] for r in map(json.loads,(DISCOVERY/"raw/scores.jsonl").read_text().splitlines())}
    contributions=[]
    late=[]
    decisions=[]
    drift=query_error=quadrature=precision=0.
    for i,item in enumerate(raw):
        n,q=rows[2*i:2*i+2]
        check(item["hashes"]==[n["prompt_hash"],q["prompt_hash"]],"row hashes")
        for h,z in zip(item["hashes"],item["native"]):
            check(np.argmax(z)==np.argmax(ref[h]),"native choice")
            drift=max(drift,float(abs(np.subtract(z,ref[h])).max()))
        status="right" if n["gold"]==n["proposal"] else "wrong"
        common=dict(original=n["original_id"],variant=n["variant_id"],status=status)
        z=item["query"]
        layers={name:np.asarray(z[name]) for name in ("attention","mlp","heads")}
        comparison=layers["attention"].sum(0)+layers["mlp"].sum(0)+z["rounding"]+np.array(z["quadrature"])+z["q_precision"]
        query_error=max(query_error,float(abs(comparison-z["observed"]).max()))
        quadrature=max(quadrature,float(np.max(abs(np.asarray(z["quadrature"])))))
        precision=max(precision,float(np.max(abs(np.asarray(z["q_precision"])))))
        for idx in range(19):
            for name in ("attention","mlp"):
                x=layers[name][idx]
                contributions.append(dict(**common,block=idx+1,branch=name,head=-1,margin=x[0],mass=x[1]))
            for h,x in enumerate(layers["heads"][idx]):
                contributions.append(dict(**common,block=idx+1,branch="head",head=h,margin=x[0],mass=x[1]))
        contributions.append(dict(**common,block=20,branch="total_Q",head=11,margin=z["observed"][0],mass=z["observed"][1]))
        options=n["candidate_order"]
        gi=options.index(n["gold"])
        ai=options.index(n["proposal"] if status=="wrong" else COLORS[(COLORS.index(n["gold"])+1)%4])
        def margin(z):
            return z[gi]-z[ai]
        base=item["native"][1]
        old_winner=int(np.argmax(base))
        gap=base[old_winner]-sorted(base)[-2]
        f30=margin(item["s30"][1])-margin(item["s30"][0])
        baseline=margin(base)
        control=margin(item["late"]["0.0"]["joint"]["logits"])-baseline
        for dose,arms in item["late"].items():
            a=margin(arms["native"]["logits"])-baseline
            ab=margin(arms["joint"]["logits"])-baseline
            late.append(dict(**common,dose=float(dose),f30=f30,b31=a,b32=control,joint=ab,interaction=ab-a-control,
                             **{k:margin(arms[k]) for k in ("input","attn","mlp","scale")}))
            for name in ("native","joint"):
                patched=arms[name]["logits"]
                new_winner=int(np.argmax(patched))
                displacement=max((patched[k]-patched[old_winner])-(base[k]-base[old_winner]) for k in range(4) if k!=old_winner)
                decisions.append(dict(**common,dose=float(dose),arm=name,gap=gap,displacement=displacement,
                                      changed=int(new_winner!=old_winner),helpful=int(new_winner==gi and old_winner!=gi),
                                      harmful=int(new_winner!=gi and old_winner==gi)))
    check(drift<=.02 and query_error<.001,"numerical integrity")
    write_csv("upstream.csv",contributions,OUT)
    write_csv("late.csv",late,OUT)
    write_csv("decisions.csv",decisions,OUT)
    rank={}
    late_results={}
    threshold={}
    for status in ("wrong","right"):
        by_node=defaultdict(list)
        for r in contributions:
            if r["status"]==status:
                by_node[r["block"],r["branch"],r["head"]].append(r)
        ranked=[dict(block=b,branch=arm,head=h,mean=mean([r["margin"] for r in group]),
                     mean_absolute=mean([abs(r["margin"]) for r in group]),attention=mean([r["mass"] for r in group]))
                for (b,arm,h),group in by_node.items()]
        rank[status]=dict(total=[r for r in ranked if r["branch"]=="total_Q"][0])
        for arm in ("attention","mlp","head"):
            rank[status][arm]=sorted([r for r in ranked if r["branch"]==arm],key=lambda r:-abs(r["mean"]))[:8]
        subset=[r for r in late if r["status"]==status]
        first={}
        for dose in (0.,.5,1.,2.):
            g=[r for r in subset if r["dose"]==dose]
            first[str(dose)]={k:mean([r[k] for r in g]) for k in ("b31","b32","joint","interaction","input","attn","mlp","scale")}
        first["bins"]=[]
        for lo,hi in zip([-np.inf]+plan["incoming_bins"],plan["incoming_bins"]+[np.inf]):
            g=[r for r in subset if r["dose"]==1 and lo<=r["f30"]<hi]
            first["bins"].append(dict(n=len(g),**{k:mean([r[k] for r in g]) if g else None for k in ("b31","b32","joint","interaction")}))
        late_results[status]=first
        threshold[status]={}
        for dose in (.5,1.,2.):
            for arm in ("native","joint"):
                g=[r for r in decisions if r["status"]==status and r["dose"]==dose and r["arm"]==arm]
                conditions=[(str(lo),[r for r in g if lo<=r["gap"]<hi])
                            for lo,hi in zip([0.]+plan["decision_bins"],plan["decision_bins"]+[np.inf])]
                threshold[status][f"{dose}/{arm}"]=dict(
                    changed=sum(r["changed"] for r in g),helpful=sum(r["helpful"] for r in g),harmful=sum(r["harmful"] for r in g),
                    max_changed_gap=max((r["gap"] for r in g if r["changed"]),default=None),
                    bins={k:[sum(r["changed"] for r in group),len(group)] for k,group in conditions})
    result=dict(audit=dict(drift=drift,query_error=query_error,quadrature=quadrature,precision=precision),
                gpu=run["gpu"],upstream=rank,late=late_results,decision=threshold,
                confirmation_decision=confirmation_threshold())
    (OUT/"report.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
