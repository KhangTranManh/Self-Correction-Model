"""Score the standalone assessment and descriptive remap grids."""
import argparse
import json
from pathlib import Path
from statistics import mean

from phase23.pilot import Tokenizer
from phase24.edges_report import archive, holm, stat, write_csv
from phase24.extension_report import correct
from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from phase24.run_extension import source_for
from phase25.prepare import freeze
from .arbitration_design import ATTRIBUTES, FORMS, MAPS, PAIRS_OF_ATTRIBUTES, assessment, discovery

OUT=Path("outputs/phase27/saa")
RUNS={
    "assessment":("27a-assessment","Phase 27 Attribute Assessment","khangkxcp/phase-27-attribute-assessment"),
    "single":("27b","Phase 27 Single Attributes","khangkxcp/phase-27-single-attributes"),
    "competition":("27c","Phase 27 Attribute Competition","khangkxcp/phase-27-attribute-competition"),
}
DOC=Path(__file__).with_name("README.md")


def prepare(stage):
    source=verify_sums(OUT/"27a-repair")
    old=read(OUT/"27a-repair/plan.json")
    check(digest(TOKENIZER)==old["tokenizer"],"frozen tokenizer")
    if stage!="assessment":
        source=verify_sums(OUT/"27a-assessment")
    if stage=="competition":
        source=verify_sums(OUT/"27b")
    tokenizer=Tokenizer.from_file(str(TOKENIZER))
    rows,groups=assessment(tokenizer) if stage=="assessment" else discovery(tokenizer,stage)
    case_count={"assessment":24*82,"single":3520,"competition":12800}
    check(len(rows)==case_count[stage],"locked stimulus grid")
    check(len({r["prompt_hash"] for r in rows})==len(rows),"unique prompts")
    plan={k:old[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage=stage,mode="calibration",groups=groups,source=source,analysis_sha256=digest(Path(__file__)),
                thresholds=dict(assessment=.8,isolated=.8,oracle=.9,effect=.10),
                task="Descriptive source preference and content effects without a declared policy"
                if stage!="assessment" else "Independent attribute checks with balanced Yes/No answers")
    folder,title,_=RUNS[stage]
    root=OUT/folder
    package(root,rows,plan,source_for("calibration"),title)
    freeze(root/"manifest.json",dict(source=source,groups=groups,prompts=[r["prompt_hash"] for r in rows]))


def assessment_report(plan, raw, prompts):
    cells=[]
    for g,r in zip(plan["groups"],raw):
        for name,z in r["native"].items():
            row=prompts[g["rows"][name]]
            meta=g["cases"].get(name,dict(family="control",wording="control",layout=name,label=None,positive=None))
            cells.append(dict(original=g["original"],stratum=g["stratum"],**meta,
                              correct=correct(z,row),choice=z["top_candidate"],invalid=int(z["top"] not in row["candidate_ids"])))
    profiles={}
    controls={k:stat([r for r in cells if r["layout"]==k],"correct") for k in ("isolated","oracle")}
    for family,wording in ((f,w) for f in ATTRIBUTES for w in FORMS):
        cohort=[x for x in cells if (x["family"],x["wording"])==(family,wording)]
        profiles.setdefault(family,{})[wording]={k:stat([r for r in cohort if r["layout"]==k],"correct")
                                                 for k in ("single","paired")}
    threshold=plan["thresholds"]
    ready=[f for f in profiles if all(v["single"]["mean"]>=threshold["assessment"] for v in profiles[f].values())
           and controls["isolated"]["mean"]>=threshold["isolated"] and controls["oracle"]["mean"]>=threshold["oracle"]]
    return cells,dict(profiles=profiles,controls=controls,ready=ready,assessment_pass=len(ready)==len(ATTRIBUTES))


def effects(cases, pair, labels):
    def delta(key,a,b):
        row=cases[key]
        j,k=(row["candidates"].index(z) for z in (a,b))
        return row["logits"][j]-row["logits"][k]
    z={p:delta(p,*pair) for p in MAPS}
    x=mean(z[1,b]-z[-1,b] for b in (-1,1))
    y=mean(z[a,1]-z[a,-1] for a in (-1,1))
    p=delta("source",*labels)
    q=(z[1,-1]-z[-1,1])/2
    check(abs((x-y)-2*q)<1e-10,"D=2Q invariant")
    return dict(P=p,D=x-y,Q=q,E_X=x,E_Y=y,joint=z[1,1]-z[1,-1]-z[-1,1]+z[-1,-1])


def remap_report(stage, plan, raw, prompts, root):
    traces=[]
    per_prompt=[]
    for group,record in zip(plan["groups"],raw):
        runs={}
        for key,z in record["native"].items():
            m=group["cases"][key]
            row=prompts[group["rows"][key]]
            index="source" if m["task"]=="source" else (m["x"],m["y"])
            block=runs.setdefault((m["setting"],m["mirror"]),dict(meta=m,values={}))
            block["values"][index]=dict(candidates=row["candidate_order"],logits=z["logits"])
            per_prompt.append(dict(original=group["original"],stratum=group["stratum"],
                                   **{k:json.dumps(v) if isinstance(v,list) else v for k,v in m.items()},
                                   prompt_hash=row["prompt_hash"],candidate_ids=json.dumps(row["candidate_ids"]),
                                   logits=json.dumps(z["logits"]),choice=z["top_candidate"],top_token=z["top"],
                                   invalid=int(z["top"] not in row["candidate_ids"])))
        for (setting,mirror),block in runs.items():
            meta=block["meta"]
            traces.append(dict(original=group["original"],stratum=group["stratum"],mirror=mirror,
                               wording=meta["form"],setting=setting,**effects(block["values"],group["pair"],list(meta["labels"]))))
    write_csv(root/"behavior.csv",per_prompt)
    write_csv(root/"remap-effects.csv",traces)
    index={(r["original"],r["mirror"],r["setting"]):r for r in traces}
    primary=[]
    results={}
    if stage=="single":
        for f in ATTRIBUTES:
            rows=[]
            for r in traces:
                if r["setting"]!=f+":+1":
                    continue
                other=index[r["original"],r["mirror"],f+":-1"]
                rows.append(dict(r,**{f"d_{k}":r[k]-other[k] for k in ("P","D","Q","E_X","E_Y")}))
            stats={k:stat(rows,"d_"+k,alpha=.05/10 if k in ("P","D") else .05)
                   for k in ("P","D","Q","E_X","E_Y")}
            primary.extend(stats[k] for k in ("P","D"))
            results[f]=stats
    else:
        with (OUT/"27b/remap-effects.csv").open(encoding="utf8") as stream:
            import csv
            single={(r["original"],int(r["mirror"]),r["setting"]):float(r["D"]) for r in csv.DictReader(stream)}
        pair_rows=[]
        for a,b in PAIRS_OF_ATTRIBUTES:
            rows=[]
            for r in traces:
                if r["setting"]!=f"{a}:+1,{b}:+1":
                    continue
                key=(r["original"],r["mirror"])
                ff={(p,q):index[key+(f"{a}:{p:+d},{b}:{q:+d}",)]["D"] for p,q in MAPS}
                beta=lambda name:(single[key+(f"{name}:+1",)]-single[key+(f"{name}:-1",)])/2
                conf=(ff[1,-1]-ff[-1,1])/2
                agree=(ff[1,1]-ff[-1,-1])/2
                rows.append(dict(original=r["original"],stratum=r["stratum"],mirror=r["mirror"],pair=f"{a} × {b}",
                                 K=conf,L_conf=conf-(beta(a)-beta(b)),L_agree=agree-(beta(a)+beta(b)),
                                 gamma=(ff[1,1]-ff[1,-1]-ff[-1,1]+ff[-1,-1])/4))
            stats={k:stat(rows,k,alpha=.05/20 if k.startswith("L") else .05)
                   for k in ("K","L_conf","L_agree","gamma")}
            primary.extend(stats[k] for k in ("L_conf","L_agree"))
            results[f"{a} × {b}"]=stats
            pair_rows.extend(rows)
        write_csv(root/"interaction-cells.csv",pair_rows)
    holm(primary)
    threshold=plan["thresholds"]["effect"]
    for tests in results.values():
        for value in tests.values():
            if "holm_p" in value:
                value["material"]=(abs(value["mean"])>=threshold and value["ci"][0]*value["ci"][1]>0
                                   and value["holm_p"]<.05)
    return results


def analyze(stage):
    root=OUT/RUNS[stage][0]
    plan,runtime,raw=archive(root)
    prompts=read(root/"prompts.json")
    check(plan["analysis_sha256"]==digest(Path(__file__)) and len(raw)==len(plan["groups"])==runtime["groups"],
          "frozen analysis and roster")
    for i,(g,r) in enumerate(zip(plan["groups"],raw)):
        check(r["index"]==i and set(g["rows"])==set(r["native"]), "complete score identity")
    extra=[]
    if stage=="assessment":
        rows,summary=assessment_report(plan,raw,prompts)
        write_csv(root/"behavior.csv",rows)
    else:
        summary=remap_report(stage,plan,raw,prompts,root)
        extra=["remap-effects.csv"]+["interaction-cells.csv"]*(stage=="competition")
    result=dict(stage=stage,originals=len(raw),prompts=len(prompts),runtime=runtime,summary=summary)
    freeze(root/"report.json",result)
    files=("plan.json","prompts.json","manifest.json","raw/runtime.json","raw/scores.jsonl",
           "report.json","behavior.csv",*extra)
    (root/"SHA256SUMS").write_text("".join(f"{digest(root/n)}  {n}\n" for n in files),encoding="utf8")
    verify_sums(root)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","analyze"))
    parser.add_argument("stage",choices=tuple(RUNS))
    args=parser.parse_args()
    {"prepare":prepare,"analyze":analyze}[args.action](args.stage)
