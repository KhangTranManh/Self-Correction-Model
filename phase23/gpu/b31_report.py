"""Validate R23-2, then summarize native feedback and MLP interventions."""
from collections import defaultdict
from hashlib import sha256
import json

import numpy as np

from ..pilot import COLORS
from .b31_run import OUT, DISCOVERY, check, digest, read
from .report import write_csv


def margin(logits, gold, alternative):
    return logits[gold]-logits[alternative]


def interval(group, key, draws=10000, seed=230217):
    by_item = defaultdict(list)
    strata = defaultdict(set)
    for r in group:
        by_item[r["original"]].append(r[key])
        strata[r["stratum"]].add(r["original"])
    values = np.array([np.mean(by_item[item]) for item in sorted(by_item)])
    if len(values)<2:
        return dict(mean=float(values.mean()),ci=None,originals=len(values))
    rng=np.random.default_rng(seed)
    distributions=[]
    for items in strata.values():
        pool=np.array([np.mean(by_item[item]) for item in sorted(items)])
        distributions.append(rng.choice(pool,size=(draws,len(pool)),replace=True))
    samples=np.concatenate(distributions,axis=1).mean(axis=1)
    return dict(mean=float(values.mean()), ci=np.quantile(samples,[.025,.975]).tolist(),originals=len(values))


def load():
    plan=read(OUT/"plan.json")
    meta=read(OUT/"raw/runtime.json")
    for file,key in (("plan.json","plan"),("raw/scores.jsonl","scores"),("raw/query.bin","activations")):
        check(digest(OUT/file)==meta[key],file)
    check((OUT/"raw/query.bin").stat().st_size==1152*97*4096*2,"activation size")
    check(sha256(json.dumps(meta["weights"],sort_keys=True).encode()).hexdigest()==plan["weights_sha256"],"weights")
    check(digest(OUT/"prompts.json")==plan["prompts_sha256"],"prompt archive")
    rows=read(OUT/"prompts.json")
    inputs="".join(json.dumps(dict(hash=r["prompt_hash"],ids=r["input_ids"],candidates=r["candidate_ids"],
                                  check=False))+"\n" for r in rows)
    check(sha256(inputs.encode()).hexdigest()==plan["inputs"],"input IDs")
    check(digest(DISCOVERY/"plan.json")==plan["discovery_plan"],"discovery plan")
    check(digest(DISCOVERY/"raw/scores.jsonl")==plan["discovery_scores"],"reference")
    refs={r["prompt_hash"]:r["logits"] for r in map(json.loads,(DISCOVERY/"raw/scores.jsonl").read_text().splitlines())}
    runs=list(map(json.loads,(OUT/"raw/scores.jsonl").read_text().splitlines()))
    check(len(runs)==384 and len(rows)==1152,"coverage")
    return plan,meta,rows,runs,refs


def summarize():
    plan,meta,rows,runs,refs=load()
    audited=dict(replay=0.,sham=0.,reconstruction=0.,noise_relative_norm=0.)
    effects, trajectory=[],[]
    for i, run in enumerate(runs):
        group=rows[3*i:3*i+3]
        check(run["hashes"]==[r["prompt_hash"] for r in group],"pair integrity")
        native=run["native"]
        for fingerprint,n in zip(run["hashes"],native):
            z=np.array(n["logits"])
            reference=np.array(refs[fingerprint])
            check(z.argmax()==reference.argmax(),"choice changed")
            audited["replay"]=max(audited["replay"],float(abs(z-reference).max()))
            audited["reconstruction"]=max(audited["reconstruction"],n["reconstruction"])
        r=group[0]
        options=r["candidate_order"]
        gi=options.index(r["gold"])
        pi=options.index(r["proposal"])
        alternative=r["proposal"] if gi!=pi else COLORS[(COLORS.index(r["gold"])+1)%4]
        ai=options.index(alternative)
        def m(z):
            return margin(z,gi,ai)
        pending=native[0]
        for index,label in enumerate(("P","Q"),1):
            verdict=native[index]
            arms=run["arms"][label]
            common=dict(original=r["original_id"],stratum=r["stratum"],variant=r["variant_id"],
                        proposal=r["proposal"],verdict=label,status="right" if gi==pi else "wrong")
            for name,reference in (("restore",verdict),("B30_self",verdict),("B32_self",verdict),("transfer_0",pending)):
                delta=np.array(arms[name]["logits"])-reference["logits"]
                audited["sham"]=max(audited["sham"],float(abs(delta).max()))
            k=m(arms["clamp"]["logits"])-m(verdict["logits"])-(m(arms["transfer_0"]["logits"])-m(pending["logits"]))
            norms=[arms[f"noise{j}"]["norm"] for j in range(1,6)]
            if arms["clamp"]["norm"]>0:
                audited["noise_relative_norm"]=max(audited["noise_relative_norm"],
                    max(abs(x/arms["clamp"]["norm"]-1) for x in norms))
            def change(name,base=verdict,site="logits"):
                return m(arms[name][site])-m(base["logits"])
            lens=np.array([m(v)-m(n) for v,n in zip(verdict["lens"],pending["lens"])])
            effective=m(verdict["logits"])-m(pending["logits"])
            data=dict(**common,feedback=effective,f30=lens[30],f31=lens[31],f32=lens[32],late=effective-lens[30],
                      k=k,b30=change("B30"),b32=change("B32"),
                      transfer_half=change("transfer_half",pending),transfer_1=change("transfer_1",pending),
                      transfer_half_S31=m(arms["transfer_half"]["local_logits"])-m(arms["transfer_0"]["local_logits"]),
                      transfer_1_S31=m(arms["transfer_1"]["local_logits"])-m(arms["transfer_0"]["local_logits"]),
                      noise=np.mean([change(f"noise{j}") for j in range(1,6)]),
                      noise_abs=np.mean([abs(change(f"noise{j}")) for j in range(1,6)]),
                      noise_norm=np.mean(norms),clamp_norm=arms["clamp"]["norm"],
                      correct_native=int(np.argmax(verdict["logits"])==gi),
                      correct_clamp=int(np.argmax(arms["clamp"]["logits"])==gi))
            data["k_minus_noise"]=data["k"]-data["noise"]
            effects.append(data)
            branch = {key:[m(v)-m(n) for v,n in zip(verdict[key],pending[key])]
                      for key in ("attention","mlp","rescale","rounding")}
            for s in range(33):
                trajectory.append(dict(**common,state=s,margin=lens[s],
                                       **{k:v[s-1] if s else 0. for k,v in branch.items()}))
    check(all(audited[k]<=v for k,v in plan["thresholds"].items()),audited)
    check(audited["noise_relative_norm"]<.05,"noise norms")
    write_csv("effects.csv",effects,OUT)
    write_csv("trajectory.csv",trajectory,OUT)
    results={}
    keys=("feedback","f30","f31","f32","late","k","k_minus_noise","b30","b32",
          "transfer_half","transfer_1","transfer_half_S31","transfer_1_S31","noise","noise_abs")
    for label in ("P","Q"):
        for status in ("right","wrong"):
            group=[r for r in effects if r["verdict"]==label and r["status"]==status]
            row={k:interval(group,k,plan["bootstrap_draws"],plan["seed"]) for k in keys}
            row.update(n=len(group),helpful=sum(r["correct_clamp"] and not r["correct_native"] for r in group),
                       harmful=sum(r["correct_native"] and not r["correct_clamp"] for r in group))
            row["bins"]={}
            for low,high,key in ((-np.inf,-.5,"strong_negative"),(-.5,-.1,"negative"),
                                 (-.1,.1,"near_zero"),(.1,.5,"positive"),(.5,np.inf,"strong_positive")):
                subset=[r for r in group if low<=r["f30"]<high]
                row["bins"][key]=dict(n=len(subset),mean_k=float(np.mean([r["k"] for r in subset])) if subset else None)
            results[f"{label}-N/{status}"]=row
    report=dict(gpu=meta["gpu"],audit=audited,results=results)
    (OUT/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    names=("plan.json","prompts.json","raw/scores.jsonl","raw/runtime.json","raw/query.bin","effects.csv","trajectory.csv","report.json")
    hashes=dict((name,digest(OUT/name)) for name in names if name!="raw/query.bin")
    hashes["raw/query.bin"]=meta["activations"]
    (OUT/"SHA256SUMS").write_text("".join(f"{hashes[name]}  {name}\n" for name in names))
    print(audited)
    for label, result in results.items():
        print(label, " ".join(f"{k}={result[k]['mean']:+.5f}" for k in keys), result["helpful"], result["harmful"])


if __name__=="__main__":
    summarize()
