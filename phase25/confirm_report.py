"""Confirm receiver effects on the held-out Phase 25 originals."""
import json
from pathlib import Path

from phase24.edges_report import archive,holm,stat,write_csv
from phase24.extension_report import correct
from phase24.prepare import check,digest,read,verify_sums
from .circuit_report import extract
from .run_confirm import ROOT

DOC=Path(__file__).with_name("README.md")
START="<!-- phase25-confirm:start -->"
END="<!-- phase25-confirm:end -->"


def analyze():
    plan,runtime,raw=archive(ROOT)
    check(digest(Path(__file__))==plan["report_sha256"],"frozen confirmation analysis")
    check([r["index"] for r in raw]==list(range(plan["n"])),"held-out coverage")
    prompts=read(ROOT/"prompts.json")
    cells=[]
    for g,r in zip(plan["groups"],raw):
        for a,checks in r["checks"].items():
            data={k:correct(score,prompts[g["checks"][a][k]]) for k,score in checks.items()}
            cells.append(dict(original=g["original"],stratum=g["stratum"],active=a,alternate=g["alternate"],**data))
    competence={}
    for field in ("isolated","select"):
        result={}
        for alternate in (False,True):
            scores=[x for x in cells if x["alternate"]==alternate]
            minima=[sum(r[field] for r in scores if r["stratum"]==s and r["active"]==a)/
                    sum(1 for r in scores if r["stratum"]==s and r["active"]==a)
                    for s in range(8) for a in ("X","Y")]
            result[str(alternate)]=dict(accuracy=stat(scores,field),minimum=min(minima))
        competence[field]=result
    comp=all(data["minimum"]>=.8 for field in competence.values() for data in field.values())
    rows=extract(plan,raw)
    write_csv(ROOT/"competence.csv",cells)
    write_csv(ROOT/"causal_cells.csv",rows)
    local=[]
    for row in raw:
        results={}
        for active,items in row["results"].items():
            results[active]={}
            for cell,blocks in items.items():
                results[active][cell]={}
                for b,panel in blocks.items():
                    results[active][cell][b]=dict(m00=panel["local_m00"],m10=panel["local_m10"],
                        arms={op:dict(v,m11=v["local_m11"],noise=v["local_noise"])
                              for op,v in panel["arms"].items()})
        local.append(dict(results=results))
    local_rows=extract(plan,local)
    write_csv(ROOT/"local-cells.csv",local_rows)
    alternate={g["original"]:g["alternate"] for g in plan["groups"]}
    summary={}
    primary=[]
    alpha=.05/(2*len(plan["locked"]))
    for name in plan["locked"]:
        b,op=name.split("/")
        subjects=[r for r in rows if r["block"]==int(b[1:]) and r["operation"]==op and r["mode"]=="conflict"]
        endpoints={k:stat(subjects,k,alpha if k in ("effect","beyond_noise") else .05)
                   for k in ("effect","beyond_noise","stimulus","control") if k in subjects[0]}
        primary.extend((endpoints["effect"],endpoints["beyond_noise"]))
        roles={a:stat([r for r in subjects if r["active"]==a],"effect") for a in ("X","Y")}
        wording={str(variant):stat([r for r in subjects if alternate[r["original"]]==variant],"effect")
                 for variant in (False,True)}
        local_subset=[r for r in local_rows if r["block"]==int(b[1:]) and r["operation"]==op and r["mode"]=="conflict"]
        summary[name]=dict(endpoints=endpoints,roles=roles,wording=wording,
                           local=stat(local_subset,"effect"))
    holm(primary)
    passing=[]
    for name,values in summary.items():
        t=values["endpoints"]
        checks=all(t[k]["ci"][0]>0 and t[k]["holm_p"]<.05 for k in ("effect","beyond_noise"))
        if comp and checks and t["effect"]["mean"]>=plan["gates"]["material"] and (
                all(x["ci"][0]>0 for x in values["roles"].values()) and
                all(x["ci"][0]>0 for x in values["wording"].values())):
            passing.append(name)
    report=dict(runtime=runtime,n=plan["n"],competence=competence,primary=summary,
                gate=dict(passed=bool(passing),confirmation=passing,competence=comp))
    (ROOT/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    names=("plan.json","manifest.json","prompts.json","decision_log.md","raw/runtime.json","raw/scores.jsonl",
           "competence.csv","causal_cells.csv","local-cells.csv","report.json")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/n)}  {n}\n" for n in names))
    render("verified")
    print(report["gate"])


def render(status):
    title=[START,"## R25-4 | Independent circuit confirmation","",
           "The held-out roster retains the locked boundary, route and receiver interventions. "
           "The alternate condition changes X/Y to J/K and changes the lookup wording. "
           "Original-level competence, both causal directions and matched noise contribute to the confirmation gate.","",
           f"**Run status.** {status}. [GPU run](https://www.kaggle.com/code/khangkxcp/phase-25-r25-4-circuit-confirmation)"]
    if status=="verified":
        verify_sums(ROOT)
        result=json.loads((ROOT/"report.json").read_text())
        title+=["",f'G25-3 {"passed" if result["gate"]["passed"] else "fell below criterion"} on '
                  f'{result["n"]} fresh originals. [Independent report](../outputs/phase25/scig/r25-4/report.json)']
    title.append(END)
    previous=DOC.read_text(encoding="utf8")
    block="\n".join(title)
    if START in previous:
        head,tail=previous.split(START,1)
        _,after=tail.split(END,1)
        value=head+block+after
    else:
        value=previous.replace("## Preparation",block+"\n\n## Preparation",1)
    DOC.write_text(value,encoding="utf8")


if __name__=="__main__":
    import sys
    if len(sys.argv)>1:
        render(sys.argv[1])
    else:
        analyze()
