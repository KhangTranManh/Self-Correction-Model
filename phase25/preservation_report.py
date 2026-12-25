"""Measure correction, harm, calibration and the G25-5 bounds."""
import json
from pathlib import Path

import numpy as np

from phase24.edges_report import archive,sampling,stat,write_csv
from phase24.extension_report import correct
from phase24.prepare import check,digest,read,verify_sums
from .run_preservation import ROOT

DOC=Path(__file__).with_name("README.md")
START="<!-- phase25-preserve:start -->"
END="<!-- phase25-preserve:end -->"


def analyze():
    plan,runtime,raw=archive(ROOT)
    check(digest(Path(__file__))==plan["report_sha256"] and [r["index"] for r in raw]==list(range(len(plan["groups"]))),
          "frozen report and preservation coverage")
    prompts=read(ROOT/"prompts.json")
    rows=[]
    arms=("native","patch","retry","router")
    for group,r in zip(plan["groups"],raw):
        target=prompts[group["rows"]["base"]]
        j=target["gold"]
        row={k:group[k] for k in ("original","stratum","family","role")}
        row.update(fired=int(r["fired"]),norm=r["norm"])
        for method in arms:
            z=r[method]
            prob=np.exp(np.asarray(z["logits"])-max(z["logits"]))
            prob/=prob.sum()
            row[method]=correct(z,target)
            row[method+"_invalid"]=int(z["top"] not in target["candidate_ids"])
            row[method+"_loss"]=float(-np.log(prob[j]))
            row[method+"_confidence"]=float(max(prob))
            row[method+"_mass"]=z["mass"]
        row["gain"]=row["patch"]-row["native"]
        row["helped"]=int(row["gain"]==1)
        row["harmed"]=int(row["gain"]==-1)
        rows.append(row)
    write_csv(ROOT/"preservation.csv",rows)
    summaries={}
    gates={}
    roles={}
    bound_alpha=.05/(2*len(plan["families"]))
    for family in plan["families"]:
        x=[r for r in rows if r["family"]==family]
        roles[family]={}
        for role in dict.fromkeys(r["role"] for r in x):
            cohort=[r for r in x if r["role"]==role]
            roles[family][role]=dict(
                n=len(cohort),helped=sum(r["helped"] for r in cohort),harmed=sum(r["harmed"] for r in cohort),
                metrics={k:stat(cohort,k) for k in (*arms,"gain","fired","native_invalid","patch_invalid")},
            )
        bucket={}
        for scope,cells in (("target",[r for r in x if r["role"]=="target"]),
                            ("non_target",[r for r in x if r["role"]!="target"])):
            point,draw=sampling(cells,"gain")
            lower=float(np.quantile(draw,bound_alpha))
            count=len({r["original"] for r in cells})
            harm=sum(r["harmed"] for r in cells)
            if scope=="non_target" and not harm:
                lower=min(lower,-(1-bound_alpha**(1/count)))
            metrics={k:stat(cells,k) for k in (*arms,"fired",*(m+"_"+s for m in arms
                                                              for s in ("invalid","loss","confidence","mass")))}
            bucket[scope]=dict(mean=point,lower=lower,originals=count,metrics=metrics,
                               helped=sum(r["helped"] for r in cells),harmed=harm)
        pass_target=bucket["target"]["lower"]>0
        pass_non_target=bucket["non_target"]["lower"]>=plan["threshold"]["non_target_lower"]
        gates[family]=dict(passed=pass_target and pass_non_target,target_gain=pass_target,preserved=pass_non_target)
        summaries[family]=bucket
    result=dict(runtime=runtime,summary=summaries,roles=roles,gate=gates,policy=plan["policy"])
    (ROOT/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    names=("plan.json","prompts.json","manifest.json","decision_log.md","raw/runtime.json","raw/scores.jsonl",
           "report.json","preservation.csv")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/n)}  {n}\n" for n in names))
    render("verified")
    print(gates)


def render(status):
    lines=[START,"### Selective intervention and preservation","",
           "The policy uses only the declared source label and the model's candidate gap. It extrapolates the "
           "confirmed receiver component away from its opposite-cue value. Compare native scoring, retry, "
           "external routing and the patch. Preservation includes agreement, misleading selectors, single sources, "
           "neutral controls and unrelated addition.","",
           f"**Run status.** {status}. [GPU run](https://www.kaggle.com/code/khangkxcp/phase-25-r25-5-preservation)"]
    if status=="verified":
        verify_sums(ROOT)
        result=read(ROOT/"report.json")
        lines+=["","| Family and scope | Gain | Lower bound | Helpful / harmful |","| --- | ---: | ---: | ---: |"]
        for fam,panels in result["summary"].items():
            for name,p in panels.items():
                lines.append(f'| {fam.replace("_"," ")}, {name.replace("_"," ")} | '
                             f'{100*p["mean"]:+.2f} pp | {100*p["lower"]:+.2f} pp | {p["helped"]}/{p["harmed"]} |')
        lines+=["","| Family and control | Native | Patch | Triggered | Helpful / harmful |",
                "| --- | ---: | ---: | ---: | ---: |"]
        for fam,roles in result["roles"].items():
            for role,p in roles.items():
                m=p["metrics"]
                lines.append(f'| {fam.replace("_"," ")}, {role} | {m["native"]["mean"]:.1%} | '
                             f'{m["patch"]["mean"]:.1%} | {m["fired"]["mean"]:.1%} | {p["helped"]}/{p["harmed"]} |')
        lines+=["", "[Full preservation report](../outputs/phase25/scig/r25-5/preservation/report.json)"]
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
