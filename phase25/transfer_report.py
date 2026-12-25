"""Audit transfer competence and source influence on the fresh families."""
import json
from pathlib import Path

from phase24.edges_report import archive,holm,stat,write_csv
from phase24.extension_report import correct
from phase24.prepare import check,digest,read,verify_sums
from .run_transfer import ROOT

DOC=Path(__file__).with_name("README.md")
START="<!-- phase25-transfer:start -->"
END="<!-- phase25-transfer:end -->"


def extract(plan,prompts,raw):
    rows=[]
    for g,r in zip(plan["groups"],raw):
        for a,mapping in g["arms"].items():
            def score(k):
                key=a+"_"+k
                return correct(r["native"][key],prompts[g["rows"][key]])
            def influence(source,own,other):
                old,new=g["pairs"][source]
                def m(cell):
                    return r["native"][a+"_"+cell]["logits"][new]-r["native"][a+"_"+cell]["logits"][old]
                return ((m(own)-m("base"))+(m("both")-m(other)))/2
            old=mapping["ignored"]
            rows.append(dict(original=g["original"],stratum=g["stratum"],family=g["family"],active=a,
                             select=score("select"),isolated=score("isolated"),joined=score("base"),
                             selected=influence(a,"selected","ignored"),ignored=influence(old,"ignored","selected")))
    return rows


def analyze():
    plan,runtime,raw=archive(ROOT)
    check(digest(Path(__file__))==plan["report_sha256"] and [r["index"] for r in raw]==list(range(len(plan["groups"]))),
          "locked transfer analysis and coverage")
    rows=extract(plan,read(ROOT/"prompts.json"),raw)
    write_csv(ROOT/"transfer-cells.csv",rows)
    families={}
    primary=[]
    for family in ("three_tables","feedback"):
        x=[v for v in rows if v["family"]==family]
        labels=sorted({v["active"] for v in x})
        minima={}
        for key in ("select","isolated"):
            cells=[[r[key] for r in x if r["stratum"]==k and r["active"]==a] for k in range(8) for a in labels]
            minima[key]=min(sum(v)/len(v) for v in cells)
        estimates={k:stat(x,k,.05/2 if k=="selected" else .05)
                   for k in ("select","isolated","joined","selected","ignored")}
        primary.append(estimates["selected"])
        families[family]=dict(minimum=minima,metrics=estimates)
    holm(primary)
    qualified=[]
    for name,f in families.items():
        anchor=f["metrics"]["selected"]
        f["passed"]=(all(x>=plan["thresholds"]["competence"] for x in f["minimum"].values()) and
                     anchor["mean"]>=plan["thresholds"]["min_anchor"] and anchor["ci"][0]>0 and anchor["holm_p"]<.05)
        if f["passed"]:
            qualified.append(name)
    report=dict(runtime=runtime,families=families,
                gate=dict(passed=bool(qualified),qualified=qualified))
    (ROOT/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    files=("plan.json","prompts.json","decision_log.md","manifest.json","raw/runtime.json","raw/scores.jsonl",
           "report.json","transfer-cells.csv")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/n)}  {n}\n" for n in files))
    render("verified")
    print(report["gate"])


def render(status):
    lines=[START,"## R25-5 | Transfer to new families","",
           "Three-table lookup and proposal-versus-evidence feedback use separate 48-original calibration panels. "
           "Check selection and isolated lookup before using either family for preservation. "
           "The calibration leaves the checkpoint and receiver interventions fixed.","",
           f"**Run status.** {status}. [GPU run](https://www.kaggle.com/code/khangkxcp/phase-25-r25-5-transfer)"]
    if status=="verified":
        verify_sums(ROOT)
        d=read(ROOT/"report.json")
        lines+=["","| Family | Lowest selector cell | Lowest isolated cell | Selected effect | Ignored effect | Gate |",
                "| --- | ---: | ---: | ---: | ---: | --- |"]
        for name,row in d["families"].items():
            m=row["metrics"]
            lines.append(f'| {name.replace("_"," ")} | {row["minimum"]["select"]:.1%} | '
                         f'{row["minimum"]["isolated"]:.1%} | {m["selected"]["mean"]:+.5f} | '
                         f'{m["ignored"]["mean"]:+.5f} | {"Passed" if row["passed"] else "Below criterion"} |')
        lines+=["","[Full transfer calibration](../outputs/phase25/scig/r25-5/transfer/report.json)"]
    lines.append(END)
    text=DOC.read_text(encoding="utf8")
    section="\n".join(lines)
    if START in text:
        head,tail=text.split(START,1)
        _,remaining=tail.split(END,1)
        result=head+section+remaining
    else:
        result=text.replace("## Preparation",section+"\n\n## Preparation",1)
    DOC.write_text(result,encoding="utf8")


if __name__=="__main__":
    import sys
    if len(sys.argv)>1:
        render(sys.argv[1])
    else:
        analyze()
