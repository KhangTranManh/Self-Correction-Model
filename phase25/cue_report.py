"""Audit selector × content effects and enforce the R25-3 gate."""
import json
from pathlib import Path

from phase24.edges_report import archive,holm,stat,write_csv
from phase24.prepare import check,digest,verify_sums
from .run_cue import ROOT

DOC=Path(__file__).with_name("README.md")
START="<!-- phase25-cue:start -->"
END="<!-- phase25-cue:end -->"
ROUTES=("cue","query")


def m(logits,pair):
    old,new=pair
    return logits[new]-logits[old]


def source(scores,pair,label):
    own,other=("x_remap","y_remap") if label=="X" else ("y_remap","x_remap")
    return ((m(scores[own],pair)-m(scores["base"],pair))+
            (m(scores["both"],pair)-m(scores[other],pair)))/2


def extract(plan,raw):
    rows=[]
    content=[]
    for g,record in zip(plan["groups"],raw):
        ref=dict(original=g["original"],stratum=g["stratum"],mode=g["mode"])
        for active,blocks in record["results"].items():
            other="Y" if active=="X" else "X"
            for panel in blocks:
                cells=panel["cue"]
                native={k:v["native"] for k,v in cells.items()}
                full={k:v["full"] for k,v in cells.items()}
                check(all(v["native"]==v["before"] for v in cells.values()),"pre-cue negative control")
                ej=[source(native,g["remap"][a],a) for a in (active,other)]
                block=panel["boundary"]
                positive=(source(full,g["remap"][other],other)-ej[1]-
                          source(full,g["remap"][active],active)+ej[0])/2
                for route in ROUTES:
                    data={k:v[route]["patch"] for k,v in cells.items()}
                    noise={k:v[route]["noise"] for k,v in cells.items()}
                    ks,ki=[source(data,g["remap"][a],a)-base for a,base in zip((active,other),ej)]
                    ns,ni=[source(noise,g["remap"][a],a)-base for a,base in zip((active,other),ej)]
                    values=dict(gating=(ki-ks)/2,control=(ni-ns)/2,selected=ks,ignored=ki,
                                baseline_selected=ej[0],baseline_ignored=ej[1],full_positive=positive,
                                norm=cells["base"][route]["norm"],noise_norm=cells["base"][route]["noise_norm"])
                    values["beyond_noise"]=values["gating"]-values["control"]
                    rows.append(dict(**ref,active=active,boundary=block,route=route,**values))
                for label,experiment in panel["content"].items():
                    pair=g["remap"][label]
                    effect=m(experiment["patch"],pair)-m(experiment["native"],pair)
                    noise=m(experiment["noise"],pair)-m(experiment["native"],pair)
                    full_effect=m(experiment["full"],pair)-m(experiment["native"],pair)
                    content.append(dict(**ref,active=active,boundary=block,label=label,
                                        role="selected" if label==active else "ignored",effect=effect,
                                        noise=noise,beyond_noise=effect-noise,full=full_effect,
                                        norm=experiment["norm"]))
    return rows,content


def analyze():
    plan,runtime,raw=archive(ROOT)
    check(digest(Path(__file__))==plan["report_sha256"],"frozen cue analysis")
    check([r["index"] for r in raw]==list(range(len(plan["groups"]))) and runtime["drift"]<=.02,
          "complete causal screen")
    rows,content=extract(plan,raw)
    write_csv(ROOT/"cue_content_cells.csv",rows)
    write_csv(ROOT/"source_value_cells.csv",content)
    summary={}
    primary=[]
    alpha=.05/(len(plan["blocks"])*len(ROUTES)*2)
    for b in plan["blocks"]:
        for route in ROUTES:
            cases=[r for r in rows if r["boundary"]==b and r["route"]==route and r["mode"]=="conflict"]
            metrics={k:stat(cases,k,alpha if k in ("gating","beyond_noise") else .05)
                     for k in ("gating","beyond_noise","control","selected","ignored","full_positive","norm")}
            primary.extend((metrics["gating"],metrics["beyond_noise"]))
            directions={a:stat([r for r in cases if r["active"]==a],"gating") for a in ("X","Y")}
            summary[f"S{b}/{route}"]=dict(metrics=metrics,directions=directions)
    holm(primary)
    passed=[]
    for name,item in summary.items():
        d=item["metrics"]
        ok=all(d[k]["mean"]>0 and d[k]["ci"][0]>0 and d[k]["holm_p"]<.05 for k in ("gating","beyond_noise"))
        item["passed"]=bool(ok and d["gating"]["mean"]>=plan["gates"]["material"] and
                            d["full_positive"]["ci"][0]>0 and
                            all(x["mean"]>0 and x["ci"][0]>0 for x in item["directions"].values()))
        if item["passed"]:
            passed.append(name)
    transferred={}
    for b in plan["blocks"]:
        transferred[str(b)]={}
        for role in ("selected","ignored"):
            examples=[r for r in content if r["boundary"]==b and r["role"]==role and r["mode"]=="conflict"]
            transferred[str(b)][role]={k:stat(examples,k) for k in ("effect","noise","beyond_noise","full","norm")}
    result=dict(runtime=runtime,blocks=plan["blocks"],summary=summary,source_value_transfer=transferred,
                gate=dict(passed=bool(passed),passing=passed),originals=len(plan["groups"]))
    (ROOT/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    files=("plan.json","prompts.json","manifest.json","decision_log.md","raw/runtime.json","raw/scores.jsonl",
           "report.json","cue_content_cells.csv","source_value_cells.csv")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/n)}  {n}\n" for n in files))
    render("verified")
    print(result["gate"])


def render(status):
    lines=[START,"## R25-3 | Cue × content intervention","",
           "On a locked 48-original discovery screen, swap residual values from the opposite selector while keeping both "
           "tables fixed. Recompute each of the four content remaps. Patch both cue token positions or only the final query. "
           "The positive control transfers the full opposite state. The pre-cue position, noise and restoration are controls. "
           "A separate value-token patch estimates content transfer for each role while holding the cue fixed.","",
           f"**Run status.** {status}. [GPU run](https://www.kaggle.com/code/khangkxcp/phase-25-r25-3-cue-content)"]
    if status=="verified":
        verify_sums(ROOT)
        d=json.loads((ROOT/"report.json").read_text())
        lines+=["","| Boundary and patch | Selector × remap | Beyond noise | G25-2 |","| --- | ---: | ---: | --- |"]
        def fmt(a):
            return f'{a["mean"]:+.5f} [{a["ci"][0]:+.5f}, {a["ci"][1]:+.5f}]'
        for name,r in d["summary"].items():
            lines.append(f'| {name} | {fmt(r["metrics"]["gating"])} | {fmt(r["metrics"]["beyond_noise"])} | '
                         f'{"Passed" if r["passed"] else "Below criterion"} |')
        lines+=["","[Full report](../outputs/phase25/scig/r25-3/cue-content/report.json) · "
                  "[Cue/content cells](../outputs/phase25/scig/r25-3/cue-content/cue_content_cells.csv)"]
    lines.append(END)
    old=DOC.read_text(encoding="utf8")
    section="\n".join(lines)
    if START in old:
        prefix,trail=old.split(START,1)
        _,tail=trail.split(END,1)
        doc=prefix+section+tail
    else:
        doc=old.replace("## Preparation",section+"\n\n## Preparation",1)
    DOC.write_text(doc,encoding="utf8")


if __name__=="__main__":
    import sys
    if len(sys.argv)>1:
        render(sys.argv[1])
    else:
        analyze()
