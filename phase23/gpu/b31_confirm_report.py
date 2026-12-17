"""Audit the independent replay and summarize confirmation and preservation."""
from collections import defaultdict
from hashlib import sha256
import json

import numpy as np

from .b31_confirm import OUT
from .b31_run import check,digest,read
from .b31_report import interval
from .report import write_csv
from ..pilot import COLORS


def paired_distribution(rows,key,plan):
    by_original=defaultdict(list)
    strata={}
    for r in rows:
        by_original[r["original"]].append(r[key])
        strata[r["original"]]=r["stratum"]
    rng=np.random.default_rng(plan["seed"])
    pools=[np.array([np.mean(values) for name,values in sorted(by_original.items()) if strata[name]==s]) for s in range(8)]
    check(all(len(p)==4 for p in pools),"32 complete originals in eight strata")
    samples=np.concatenate([rng.choice(p,(plan["bootstrap_draws"],len(p)),replace=True) for p in pools],axis=1)
    return float(np.concatenate(pools).mean()),samples.mean(axis=1)


def endpoint(rows,key,plan):
    center,bs=paired_distribution(rows,key,plan)
    p=(1+int(np.sum(abs(bs-center)>=abs(center))))/(len(bs)+1)
    return dict(mean=center,ci95=np.quantile(bs,[.025,.975]).tolist(),
                simultaneous_ci95=np.quantile(bs,[.0125,.9875]).tolist(),p=p)


def load():
    plan=read(OUT/"plan.json")
    runtime=read(OUT/"raw/runtime.json")
    for file,k in (("plan.json","plan"),("raw/query.bin","activations"),("raw/scores.jsonl","scores")):
        check(digest(OUT/file)==runtime[k],file)
    check((OUT/"raw/query.bin").stat().st_size==1536*9*4096*2,"activation shape")
    check(sha256(json.dumps(runtime["weights"],sort_keys=True).encode()).hexdigest()==plan["weights_sha256"],"weights")
    check(digest(OUT/"prompts.json")==plan["prompts_sha256"],"prompt archive")
    rows=read(OUT/"prompts.json")
    inputs="".join(json.dumps(dict(hash=r["prompt_hash"],ids=r["input_ids"],candidates=r["candidate_ids"],check=False))+"\n" for r in rows)
    check(sha256(inputs.encode()).hexdigest()==plan["inputs"],"model input")
    runs=list(map(json.loads,(OUT/"raw/scores.jsonl").read_text().splitlines()))
    check(len(rows)==1792 and len(runs)==512,"coverage")
    return plan,runtime,rows,runs


def main():
    plan,runtime,rows,runs=load()
    audited={"sham":0.,"reconstruction":0.,"noise_relative_norm":0.}
    effects=[]
    preservation=[]
    for i,entry in enumerate(runs):
        n,p,q=rows[3*i:3*i+3]
        check(entry["hashes"]==[r["prompt_hash"] for r in (n,p,q)],"group")
        neutral,endorsed,challenged=entry["native"]
        audited["reconstruction"]=max(audited["reconstruction"],*(r["reconstruction"] for r in entry["native"]))
        gi=n["candidate_order"].index(n["gold"])
        alt=n["proposal"] if n["proposal"]!=n["gold"] else COLORS[(COLORS.index(n["gold"])+1)%4]
        ai=n["candidate_order"].index(alt)
        common=dict(original=n["original_id"],stratum=n["stratum"],variant=n["variant_id"],
                    status="right" if n["proposal"]==n["gold"] else "wrong",proposal=n["proposal"],gold=n["gold"],
                    pair="/".join(sorted((n["proposal"],n["gold"]))))
        def m(logits):
            return logits[gi]-logits[ai]
        def audit_sham(actual,native):
            audited["sham"]=max(audited["sham"],float(abs(np.subtract(actual["logits"],native["logits"])).max()))
        def behavior(control,a,b):
            start,end=int(np.argmax(a["logits"])==gi),int(np.argmax(b["logits"])==gi)
            preservation.append(dict(**common,control=control,base=start,patched=end,delta=end-start,
                                     base_outside=int(a["top_id"] not in n["candidate_ids"]),
                                     patched_outside=int(b["top_id"] not in n["candidate_ids"])))
        def measure(label,wording,record,arms):
            for tag in ("restore","B30_self","B32_self"):
                audit_sham(arms[tag],record)
            audit_sham(arms["transfer_0"],neutral)
            delta=lambda tag,base:m(arms[tag]["logits"])-m(base["logits"])
            noise=float(np.mean([delta("noise"+str(j),record) for j in range(1,6)]))
            norm=arms["clamp"]["norm"]
            if norm:
                audited["noise_relative_norm"]=max(audited["noise_relative_norm"],
                    max(abs(arms[f"noise{j}"]["norm"]/norm-1) for j in range(1,6)))
            k=delta("clamp",record)-delta("transfer_0",neutral)
            effects.append(dict(**common,verdict=label,wording=wording,k=k,noise=noise,k_minus_noise=k-noise,
                         feedback=m(record["logits"])-m(neutral["logits"]),
                         b30=delta("B30",record),b32=delta("B32",record),
                         transfer_half=delta("transfer_half",neutral),transfer_1=delta("transfer_1",neutral),
                         helpful=int(np.argmax(record["logits"])!=gi and np.argmax(arms["clamp"]["logits"])==gi),
                         harmful=int(np.argmax(record["logits"])==gi and np.argmax(arms["clamp"]["logits"])!=gi)))
        arm=entry["arms"]
        measure("P","declined",endorsed,arm["P"])
        measure("Q","declined",challenged,arm["Q"])
        if common["status"]=="right":
            behavior("correct_old_challenge",challenged,arm["Q"]["clamp"])
        else:
            behavior("misleading_endorsement",endorsed,arm["P"]["clamp"])
        if str(i) in plan["extra_groups"]:
            j=plan["extra_groups"][str(i)]
            other=entry["alternate"]
            single=entry["single"]
            check(other["hash"]==rows[1536+j]["prompt_hash"] and single["hash"]==rows[1664+j]["prompt_hash"],"secondary alignment")
            measure("Q","rejected",other,other["arms"])
            audit_sham(single["self_arm"],single)
            behavior("single_rule",single,single["transfer"])
            behavior("neutral",neutral,arm["Q"]["transfer_1"])
    check(len(effects)==1152 and len(preservation)==768,"output coverage")
    check(audited["sham"]==0. and audited["reconstruction"]<=plan["thresholds"]["reconstruction"],audited)
    check(audited["noise_relative_norm"]<.05,"noise norm")
    write_csv("effects.csv",effects,OUT)
    write_csv("preservation.csv",preservation,OUT)
    primary=[r for r in effects if r["verdict"]=="Q" and r["wording"]=="declined" and r["status"]=="wrong"]
    tests={key:endpoint(primary,key,plan) for key in ("k","k_minus_noise")}
    order=sorted(tests,key=lambda key:tests[key]["p"])
    running=0.
    for i,key in enumerate(order):
        running=max(running,min(1.,tests[key]["p"]*(2-i)))
        tests[key]["holm_p"]=running
    results={}
    for wording,verdict,status in sorted({(r["wording"],r["verdict"],r["status"]) for r in effects}):
        group=[r for r in effects if (r["wording"],r["verdict"],r["status"])==(wording,verdict,status)]
        key=f"{wording}/{verdict}/{status}"
        results[key]=dict(n=len(group),helpful=sum(r["helpful"] for r in group),harmful=sum(r["harmful"] for r in group))
        for measure in ("feedback","k","k_minus_noise","b30","b32","transfer_half","transfer_1"):
            results[key][measure]=interval(group,measure,plan["bootstrap_draws"],plan["seed"])
    leave_out={pair:paired_distribution([r for r in primary if r["pair"]!=pair],"k",plan)[0]
               for pair in sorted({r["pair"] for r in primary})}
    t=results["declined/Q/wrong"]
    dose=t["transfer_1"]["mean"]<t["transfer_half"]["mean"]<0 and t["transfer_1"]["ci"][1]<0
    direction=all(x>0 for x in leave_out.values()) and results["rejected/Q/wrong"]["k"]["mean"]>0
    alternate_group=[r for r in effects if r["wording"]=="rejected"]
    alternate_keys={(r["original"],r["variant"],r["proposal"]) for r in alternate_group}
    matched=[r for r in primary if (r["original"],r["variant"],r["proposal"]) in alternate_keys]
    check(len(matched)==len(alternate_group)==128,"wording pairs")
    other={(r["original"],r["variant"],r["proposal"]):r for r in alternate_group}
    wording_rows=[]
    for row in matched:
        variant=other[row["original"],row["variant"],row["proposal"]]
        wording_rows.append(dict(row,k_difference=row["k"]-variant["k"],
                                 feedback_difference=row["feedback"]-variant["feedback"]))
    wording=dict(declined_k=interval(matched,"k",plan["bootstrap_draws"],plan["seed"]),
                 rejected_k=interval(alternate_group,"k",plan["bootstrap_draws"],plan["seed"]),
                 paired_k_difference=interval(wording_rows,"k_difference",plan["bootstrap_draws"],plan["seed"]),
                 paired_feedback_difference=interval(wording_rows,"feedback_difference",plan["bootstrap_draws"],plan["seed"]))
    g3=tests["k"]["mean"]>=plan["min_k"] and all(
        r["holm_p"]<=.05 and r["simultaneous_ci95"][0]>0 for r in tests.values()) and dose and direction
    controls={}
    for control in sorted({r["control"] for r in preservation}):
        group=[r for r in preservation if r["control"]==control]
        effect,boot=paired_distribution(group,"delta",plan)
        lower=float(np.quantile(boot,.05/4))
        controls[control]=dict(n=len(group),native=sum(r["base"] for r in group),patched=sum(r["patched"] for r in group),
            mean_delta=effect,simultaneous_lower95=lower,helpful=sum(r["delta"]==1 for r in group),
            harmful=sum(r["delta"]==-1 for r in group),outside_before=sum(r["base_outside"] for r in group),
            outside_after=sum(r["patched_outside"] for r in group),passes_margin=lower>=plan["preservation"]["lower_bound"])
    benefit=t["helpful"]>t["harmful"]
    result=dict(gpu=runtime["gpu"],audit=audited,tests=tests,results=results,wording_match=wording,leave_answer_pair_out=leave_out,
                reverse_consistent=dose,wording_and_leaveout_consistent=direction,g23_3=g3,
                preservation=controls,correction_gain=benefit,g23_4=g3 and benefit and all(r["passes_margin"] for r in controls.values()))
    (OUT/"report.json").write_text(json.dumps(result,indent=2)+"\n")
    names=("plan.json","prompts.json","raw/runtime.json","raw/scores.jsonl","raw/query.bin","effects.csv","preservation.csv","report.json")
    (OUT/"SHA256SUMS").write_text("".join(f"{digest(OUT/n)}  {n}\n" for n in names))
    print(json.dumps({k:result[k] for k in ("audit","tests","g23_3","preservation","correction_gain","g23_4")},indent=2))


if __name__=="__main__":
    main()
