"""Audit and report the frozen confirmation and preservation experiments."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .edges_report import holm, sampling, stat, write_csv
from .prepare import check, digest, read
from .run_extension import MODES, OUT


def audit(root):
    plan=read(root/"plan.json")
    prompts=read(root/"prompts.json")
    runtime=read(root/"raw/runtime.json")
    check(runtime["plan"]==digest(root/"plan.json") and runtime["scores"]==digest(root/"raw/scores.jsonl"),"run identity")
    check(digest(root/"prompts.json")==plan["prompts_sha256"],"prompt identity")
    check(sha256(json.dumps(runtime["weights"],sort_keys=True).encode()).hexdigest()==plan["weights_sha256"],"frozen weights")
    check(digest(Path(__file__))==plan["report_sha256"],"frozen analysis")
    records=[json.loads(line) for line in (root/"raw/scores.jsonl").read_text().splitlines()]
    check([r["index"] for r in records]==list(range(len(plan["groups"]))) and len(records)==runtime["groups"],"all groups scored once")
    return plan,prompts,runtime,records


def correct(z,row):
    return int(z["top_candidate"]==row["gold"] and not z["tie"])


def strata_result(data):
    splits={str(i):[r["value"] for r in data if r["stratum"]==i] for i in range(8)}
    return dict(n=len(data), accuracy=float(np.mean([r["value"] for r in data])),
                strata={i:dict(correct=sum(v),n=len(v)) for i,v in splits.items()},
                passed=all(len(v) and np.mean(v)>=.8 for v in splits.values()))


def ci(rows,key,alpha=.05):
    x=stat(rows,key,alpha)
    return dict(mean=x["mean"],ci=x["ci"])


def calibration(plan,prompts,records):
    groups=defaultdict(list)
    for group,row in zip(plan["groups"],records):
        value=correct(row["native"]["blind"],prompts[group["rows"]["blind"]])
        groups[group["family"]].append(dict(stratum=group["stratum"],value=value))
    summary={}
    for family,values in groups.items():
        result=strata_result(values)
        summary[family]={**result,"pass":result["passed"]}
    return dict(calibration=summary)


def confirmation(plan,prompts,records,root):
    cells=[]
    checks=defaultdict(lambda:defaultdict(list))
    for group,row in zip(plan["groups"],records):
        family,word,role=group["family"],group["wording"],group["role"]
        meta={k:prompts[j] for k,j in group["rows"].items()}
        base=dict(family=family,wording=word,role=role,original=group["original"],stratum=group["stratum"])
        for name,z in row["native"].items():
            checks[family+"/"+word][name].append(dict(**base,value=correct(z,meta[name])))
        for side,data in row["directions"].items():
            label=meta[side if side in meta else "rejected"]
            gold,alt=label["gold"],label["alt"]
            def m(z):
                return z[gold]-z[alt]
            def margin(response):
                return m(response["logits"])
            sign=-1 if side in ("reverse","agreement") else 1
            t=margin(data["treated"])
            result=dict(**base,direction=side,baseline=margin(data["base"]),treated=t,
                        anchor_s27=m(data["anchor"][1])-m(data["anchor"][0]),anchor_s32=t-margin(data["base"]),
                        base_correct=correct(data["base"],label),treated_correct=correct(data["treated"],label))
            for block,v in data["blocks"].items():
                for arm in ("natural","matched","noise"):
                    result[f"{arm}_{block}"]=sign*(margin(v[arm])-t)
            result["b31_beyond_noise"]=result["matched_31"]-result["noise_31"]
            result["b31_local"]=sign*(m(data["blocks"]["31"]["local_natural"])-
                                       m(data["blocks"]["31"]["local_treatment"]))
            for control in ("28","29","30","32"):
                for arm in ("natural","matched"):
                    result[f"{arm}_31_vs_{control}"]=result[f"{arm}_31"]-result[f"{arm}_{control}"]
            for count,terms in data.get("groups",{}).items():
                for tag,entry in terms.items():
                    result[f"neuron_{count}_{tag}"]=sign*(margin(entry)-t)
                for tag in ("positive","negative"):
                    result[f"neuron_{count}_{tag}_beyond_random"]=(result[f"neuron_{count}_{tag}"]-
                                                                 result[f"neuron_{count}_{tag}_matched_random"])
                result[f"neuron_{count}_interaction"]=(result[f"neuron_{count}_joint"]-
                                                       result[f"neuron_{count}_negative"]-
                                                       result[f"neuron_{count}_positive"])
            if "edge" in data:
                edge=data["edge"]
                for endpoint in ("local","final"):
                    k=m(edge["clamped"][endpoint])-m(edge["sender"][endpoint])
                    control=m(edge["noise_clamped"][endpoint])-m(edge["noise"][endpoint])
                    result["edge_"+endpoint]=k
                    result["edge_beyond_noise_"+endpoint]=k-control
            cells.append(result)
    checks={g:{k:strata_result(v) for k,v in arms.items()} for g,arms in checks.items()}
    cohorts=defaultdict(list)
    for r in cells:
        cohorts["/".join(r[k] for k in ("family","wording","role","direction"))].append(r)
    summary={}
    for name,items in cohorts.items():
        row=items[0]
        measures={k:ci(items,k) for k in row if k not in
                  ("family","wording","role","original","stratum","direction")}
        family,word,role,side=name.split("/")
        relevant=checks[family+"/"+word]
        blind=relevant["single" if family=="rule" else "blind"]["passed"]
        verdict=all(v["passed"] for k,v in relevant.items() if k.startswith("probe"))
        anchor=measures["anchor_s27" if family=="rule" else "anchor_s32"]
        sign=-1 if side in ("agreement","reverse") else 1
        anchor_pass=sign*anchor["mean"]>=.1 and min(sign*x for x in anchor["ci"])>0
        tests={}
        for arm in ("matched","natural"):
            for b in ("28","29","30","32"):
                key=f"{arm}_31_vs_{b}"
                tests[key]=stat(items,key,.05/(8 if family=="rule" else 4))
        summary[name]=dict(n=len(items),metrics=measures,competence=blind,verdict=verdict,anchor=anchor_pass,
                           specificity=tests)
        if "edge_final" in row:
            e=measures["edge_final"]
            summary[name]["route_equivalence_95"]=e["ci"][0]>-.02 and e["ci"][1]<.02
        if "neuron_64_positive" in row:
            tags=[f"neuron_64_{sign}{suffix}" for sign in ("positive","negative") for suffix in ("","_beyond_random")]
            group_tests={k:stat(items,k,.05/4) for k in tags}
            holm(list(group_tests.values()))
            summary[name]["fixed_group_tests"]=group_tests
    primary={"rule":["rule/original/paired/conflict","rule/original/paired/agreement"],
             "feedback":["feedback/table/wrong/rejected"]}
    gates={}
    for family,keys in primary.items():
        if not all(key in summary for key in keys):
            continue
        tests=[v for key in keys for k,v in summary[key]["specificity"].items() if k.startswith("matched")]
        holm(tests)
        gates[family]=dict(anchor=all(summary[key]["anchor"] and summary[key]["competence"] and
                                    summary[key]["verdict"] for key in keys),
                           specificity=all(t["holm_p"]<.05 and t["ci"][0]>0 for t in tests))
        gates[family]["G24-3_whole_block"]=all(gates[family].values())
    columns=list(dict.fromkeys(k for cell in cells for k in cell))
    write_csv(root/"effects.csv",[{k:cell.get(k,"") for k in columns} for cell in cells])
    return dict(competence=checks,cohorts=summary,gates=gates)


def behavior(plan,prompts,records,root):
    rows=[]
    for group,score in zip(plan["groups"],records):
        label=prompts[group["rows"]["base"]]
        family,role=group["family"],group["role"]
        row={k:group[k] for k in ("family","original","stratum","wording","role")}
        row.update(target=int(role in ("conflict","rejected_wrong")),eligible=int(score["eligible"]),
                   fired=int(score["fired"]),norm=score["norm"])
        for arm in ("base","patched","retry","matched_retry"):
            z=score[arm]
            probabilities=np.exp(np.asarray(z["logits"])-max(z["logits"]))
            probabilities/=probabilities.sum()
            target=np.eye(len(probabilities))[label["gold"]]
            row.update({arm+"_correct":correct(z,label),arm+"_invalid":int(z["top"] not in label["candidate_ids"]),
                        arm+"_tie":int(z["tie"]),arm+"_nll":float(-np.log(probabilities[label["gold"]])),
                        arm+"_brier":float(np.sum((probabilities-target)**2)),arm+"_confidence":float(max(probabilities)),
                        arm+"_mass":z["mass"],arm+"_gap":z["gap"],arm+"_top":z["top"],
                        arm+"_full_vocab_correct":int(z["top"]==label["candidate_ids"][label["gold"]]),
                        arm+"_logits":json.dumps(z["logits"])})
        for arm in ("patched","retry","matched_retry"):
            row[arm+"_gain"]=row[arm+"_correct"]-row["base_correct"]
            row[arm+"_helpful"]=int(row[arm+"_gain"]==1)
            row[arm+"_harmful"]=int(row[arm+"_gain"]==-1)
        rows.append(row)
    write_csv(root/"behavior.csv",rows)
    def measure(items,alpha=.05):
        values=dict(n=len(items), originals=len({i["original"] for i in items}),
                    fired=sum(i["fired"] for i in items),eligible=sum(i["eligible"] for i in items))
        for arm in ("base","patched","retry","matched_retry"):
            values[arm]={metric:float(np.mean([i[arm+"_"+metric] for i in items]))
                         for metric in ("correct","invalid","tie","nll","brier","confidence","mass","full_vocab_correct")}
            if arm!="base":
                values[arm].update({t:sum(i[arm+"_"+t] for i in items) for t in ("helpful","harmful")})
                mean,draw=sampling(items,arm+"_gain")
                values[arm]["gain"]=dict(mean=mean,ci95=np.quantile(draw,[.025,.975]).tolist(),
                                         lower_one_sided=float(np.quantile(draw,alpha)))
        harm={r["original"] for r in items if r["patched_harmful"]}
        if not harm:
            exact=1-alpha**(1/values["originals"])
            values["zero_harm_upper_original"]=exact
            values["patched"]["gain"]["lower_conservative"]=min(-exact,values["patched"]["gain"]["lower_one_sided"])
        else:
            values["patched"]["gain"]["lower_conservative"]=values["patched"]["gain"]["lower_one_sided"]
        return values
    gates={}
    report={}
    for family in plan["families"]:
        subset=[r for r in rows if r["family"]==family]
        roles={role:measure([r for r in subset if r["role"]==role]) for role in sorted({r["role"] for r in subset})}
        target=[r for r in subset if r["target"]]
        elsewhere=[r for r in subset if not r["target"]]
        non_target=measure(elsewhere,.05/4)
        result=dict(roles=roles,non_target=non_target)
        if target:
            result["target"]=measure(target,.05/4)
            triggered=[r for r in target if r["fired"]]
            result["fired_targets"]=measure(triggered) if triggered else None
            gates[family]=dict(target_gain=result["target"]["patched"]["gain"]["lower_one_sided"]>0,
                               preservation=non_target["patched"]["gain"]["lower_conservative"]>=-.02)
            gates[family]["G24-4"]=all(gates[family].values())
        report[family]=result
    return dict(behavior=report,gates=gates)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=MODES)
    mode=parser.parse_args().mode
    root=OUT/MODES[mode][0]
    plan,prompts,runtime,records=audit(root)
    if mode=="calibration":
        result=calibration(plan,prompts,records)
        outputs=[]
    elif mode=="preservation":
        result=behavior(plan,prompts,records,root)
        outputs=["behavior.csv"]
    else:
        result=confirmation(plan,prompts,records,root)
        outputs=["effects.csv"]
    (root/"report.json").write_text(json.dumps(dict(mode=mode,runtime=runtime,**result),indent=2,allow_nan=False)+"\n")
    names=["plan.json","prompts.json","decision_log.md","raw/runtime.json","raw/scores.jsonl","report.json",*outputs]
    (root/"SHA256SUMS").write_text("".join(f"{digest(root/name)}  {name}\n" for name in names))
    print(mode,result.get("gates",result.get("calibration",{})))


if __name__=="__main__":
    main()
