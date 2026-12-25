"""Report the causal receiver screen and review confirmation power."""
from collections import defaultdict
import json
from math import ceil,sqrt
from pathlib import Path
from statistics import NormalDist,stdev

import numpy as np

from phase24.edges_report import archive,holm,stat,write_csv
from phase24.prepare import check,digest,verify_sums
from .cue_report import source
from .run_circuit import ROOT

DOC=Path(__file__).with_name("README.md")
START="<!-- phase25-circuit:start -->"
END="<!-- phase25-circuit:end -->"


def extract(plan,raw):
    rows=[]
    for group,r in zip(plan["groups"],raw):
        ref=dict(original=group["original"],stratum=group["stratum"],mode=group["mode"])
        for a,cell in r["results"].items():
            other="Y" if a=="X" else "X"
            def gating(values,base):
                delta={label:source(values,group["remap"][label],label)-source(base,group["remap"][label],label)
                       for label in ("X","Y")}
                return (delta[other]-delta[a])/2
            for entry in plan["candidates"]:
                b=str(entry["block"])
                m00={k:v[b]["m00"] for k,v in cell.items()}
                m10={k:v[b]["m10"] for k,v in cell.items()}
                stimulus=gating(m10,m00)
                for op in entry["operations"]:
                    adjusted={k:v[b]["arms"][op]["m11"] for k,v in cell.items()}
                    control={k:v[b]["arms"][op]["noise"] for k,v in cell.items()}
                    removed=-gating(adjusted,m10)
                    r_noise=-gating(control,m10)
                    norms=[v[b]["arms"][op]["norm"] for v in cell.values()]
                    rows.append(dict(**ref,active=a,block=int(b),operation=op,role=entry["role"],
                                     stimulus=stimulus,effect=removed,noise=r_noise,beyond_noise=removed-r_noise,
                                     norm=float(np.mean(norms))))
    return rows


def power_review(rows,family=2):
    groups=defaultdict(list)
    for r in rows:
        groups[r["original"]].append(r["effect"])
    sd=stdev([float(np.mean(v)) for v in groups.values()])
    normal=NormalDist()
    z=normal.inv_cdf(1-.05/(2*family))+normal.inv_cdf(.8)
    required=(z*sd/.02)**2
    # Half the balanced roster is conflict. Power refers to that primary subset.
    return dict(sd=sd,conflict_required=ceil(required),minimum_required=max(192,32*ceil(required/16)),
                mde_at_192=z*sd/sqrt(96),effect=.02)


def analyze():
    plan,runtime,raw=archive(ROOT)
    check(digest(Path(__file__))==plan["report_sha256"],"frozen circuit analysis")
    check([r["index"] for r in raw]==list(range(len(plan["groups"]))) and runtime["drift"]<=.02,"complete circuit")
    rows=extract(plan,raw)
    write_csv(ROOT/"causal_cells.csv",rows)
    tests=[]
    combined={}
    alpha=.05/(2*sum(len(c["operations"]) for c in plan["candidates"]))
    for c in plan["candidates"]:
        for op in c["operations"]:
            matching=[r for r in rows if r["mode"]=="conflict" and r["block"]==c["block"] and r["operation"]==op]
            scores={k:stat(matching,k,alpha if k in ("effect","beyond_noise") else .05)
                    for k in ("stimulus","effect","beyond_noise","noise","norm")}
            tests.extend((scores["effect"],scores["beyond_noise"]))
            directions={a:stat([r for r in matching if r["active"]==a],"effect") for a in ("X","Y")}
            combined[f'B{c["block"]}/{op}']=dict(candidate=c,operation=op,metrics=scores,directions=directions,
                                                  power=power_review(matching))
    holm(tests)
    passing=[]
    for name,item in combined.items():
        d=item["metrics"]
        good=all(d[k]["ci"][0]>0 and d[k]["holm_p"]<.05 for k in ("effect","beyond_noise"))
        item["screen_pass"]=bool(good and d["effect"]["mean"]>=plan["gates"]["material"] and
                                 d["stimulus"]["ci"][0]>0 and
                                 all(r["ci"][0]>0 for r in item["directions"].values()))
        if item["screen_pass"] and item["candidate"]["role"]=="discovery":
            passing.append(name)
    locked=sorted(passing,key=lambda k:-combined[k]["metrics"]["beyond_noise"]["mean"])[:2]
    result=dict(runtime=runtime,summary=combined,confirmable=locked,
                gate=dict(screen=bool(locked),screen_candidates=locked),
                caveat="The discovery screen is not G25-3 confirmation.")
    (ROOT/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    names=("plan.json","prompts.json","manifest.json","decision_log.md","raw/runtime.json","raw/scores.jsonl",
           "causal_cells.csv","report.json")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/n)}  {n}\n" for n in names))
    render("verified")
    print(result["gate"])


def render(status):
    lines=[START,"### Receiver circuit screen","",
           "The passing selector transfer is the sender. A receiving branch, head, Q/K/V slice, or inherited late MLP "
           "group is held to its recipient-native value while recomputing the rest of the path. Source-remap slopes "
           "measure how much selector gating is removed. Matched-norm noise, reverse orientations and exact shams "
           "are recorded separately.","",
           f"**Run status.** {status}. [GPU run](https://www.kaggle.com/code/khangkxcp/phase-25-r25-3-circuit)"]
    if status=="verified":
        verify_sums(ROOT)
        result=json.loads((ROOT/"report.json").read_text())
        lines+=["","| Receiver | Gating removed | Beyond noise | Screen |","| --- | ---: | ---: | --- |"]
        for key,row in result["summary"].items():
            def fmt(k):
                d=row["metrics"][k]
                return f'{d["mean"]:+.5f} [{d["ci"][0]:+.5f}, {d["ci"][1]:+.5f}]'
            lines.append(f'| {key} | {fmt("effect")} | {fmt("beyond_noise")} | '
                         f'{"Passed" if row["screen_pass"] else "Below criterion"} |')
        lines+=["", "[Full report](../outputs/phase25/scig/r25-3/circuit/report.json) · "
                  "[Receiver cells](../outputs/phase25/scig/r25-3/circuit/causal_cells.csv)"]
    lines.append(END)
    doc=DOC.read_text(encoding="utf8")
    text="\n".join(lines)
    if START in doc:
        head,tail=doc.split(START,1)
        _,after=tail.split(END,1)
        doc=head+text+after
    else:
        doc=doc.replace("## Preparation",text+"\n\n## Preparation",1)
    DOC.write_text(doc,encoding="utf8")


if __name__=="__main__":
    import sys
    if len(sys.argv)>1:
        render(sys.argv[1])
    else:
        analyze()
