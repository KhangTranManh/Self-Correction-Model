"""Exploratory nuisance, strength and stress checks on the discovery scaffold."""
import argparse
from itertools import product
import json
from pathlib import Path

from phase23.pilot import Tokenizer
from phase24.edges_report import archive,stat,write_csv
from phase24.prepare import TOKENIZER,check,digest,package,read,verify_sums
from phase25.prepare import freeze
from .arbitration_design import ATTRIBUTES, discovery
from .batch_discovery import batch_source
from .calibration_repair import audit_entries
from .run_arbitration import OUT,effects

ROOT=OUT/"27c-controls"
TITLE="Phase 27 Attribute Controls"
REF="khangkxcp/phase-27-attribute-controls"
STRESS=(("all",(1,1,1,1,1)),("formal",(1,-1,-1,1,-1)),
        ("validity",(1,-1,-1,-1,-1)),("authority",(-1,-1,-1,1,-1)))
NUISANCE={
    "validity":("filed in June","filed in April"),
    "reliability":("received three endorsements","received one endorsement"),
    "relevance":("has the title Production Notes","has the title Archive Notes"),
    "authority":("received the senior award","received the standard award"),
    "consistency":("the same claim was printed twice","the same claim was printed once"),
}


def grid():
    for family,side in product(ATTRIBUTES,(-1,1)):
        yield f"nuisance-{family}:{side:+d}",((f"nuisance-{family}",side),)
    for scale,side in product(("T2","T3","T4","C0","C1","C2"),(-1,1)):
        yield f"{scale}:{side:+d}",((scale,side),)
    for (name,signs),side in product(STRESS,(-1,1)):
        yield f"stress-{name}:{side:+d}",tuple((a,side*b) for a,b in zip(ATTRIBUTES,signs))


def describe(key, side, form, variant):
    if key.startswith("nuisance-"):
        strong,weak=NUISANCE[key.split("-")[1]]
        return "Source descriptions: "+". ".join(f"Table {x} {strong if side==x else weak}" for x in "XY")+"."
    if key in ("T2","T3","T4"):
        n=int(key[-1])
        return "Independent historical scoring: "+". ".join(
            f"Table {x} was correct on {n if side==x else 4-n} of 4 checks" for x in "XY")+"."
    if key in ("C0","C1","C2"):
        n=int(key[-1])
        shape=("round","square")[variant]
        predictions=dict(zip("XY",(shape,("square","round")[variant]) if side=="X" else (("square","round")[variant],shape)))
        records=[f"Witness {i+1}: observed {shape} for C." if i<n else f"Witness {i+1}: no observation for C."
                 for i in range(2)]
        return f"Predictions for C: Table X {predictions['X']}; Table Y {predictions['Y']}. "+" ".join(records)
    return audit_entries(key,side,form,variant)


def prepare():
    base=OUT/"27b"
    source=verify_sums(base)
    old=read(base/"plan.json")
    check(digest(TOKENIZER)==old["tokenizer"],"frozen tokenizer")
    rows,groups=discovery(Tokenizer.from_file(str(TOKENIZER)),"controls",16,grid=tuple(grid()),describe=describe)
    plan={k:old[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="controls",mode="calibration",source=source,groups=groups,analysis_sha256=digest(Path(__file__)))
    package(ROOT,rows,plan,batch_source("calibration"),TITLE)
    freeze(ROOT/"manifest.json",dict(source=source,groups=groups,prompts=[r["prompt_hash"] for r in rows]))


def analyze():
    plan,run,raw=archive(ROOT)
    check(plan["analysis_sha256"]==digest(Path(__file__)) and len(raw)==16==run["groups"],"frozen analysis")
    prompts=read(ROOT/"prompts.json")
    cases=[]
    for i,(g,r) in enumerate(zip(plan["groups"],raw)):
        check(r["index"]==i and set(r["native"])==set(g["rows"]),"native roster")
        groups={}
        for name,z in r["native"].items():
            m=g["cases"][name]
            row=prompts[g["rows"][name]]
            entry=groups.setdefault((m["setting"],m["mirror"]),dict(labels=m["labels"],scores={}))
            key="source" if m["task"]=="source" else (m["x"],m["y"])
            entry["scores"][key]=dict(candidates=row["candidate_order"],logits=z["logits"])
        for (setting,mirror),entry in groups.items():
            cases.append(dict(original=g["original"],stratum=g["stratum"],setting=setting,mirror=mirror,
                              **effects(entry["scores"],g["pair"],list(entry["labels"]))))
    write_csv(ROOT/"control-cells.csv",cases)
    lookup={(r["original"],r["setting"],r["mirror"]):r for r in cases}
    summary={}
    for pos,_ in grid():
        if not pos.endswith(":+1"):
            continue
        neg=pos[:-2]+"-1"
        paired=[]
        for r in cases:
            if r["setting"]==pos:
                other=lookup[r["original"],neg,r["mirror"]]
                paired.append(dict(r,dp=r["P"]-other["P"],dd=r["D"]-other["D"]))
        summary[pos[:-3]]=dict(P=stat(paired,"dp"),D=stat(paired,"dd"))
    freeze(ROOT/"report.json",dict(originals=16,roles=len(prompts),summary=summary,runtime=run))
    paths=("plan.json","manifest.json","prompts.json","raw/runtime.json","raw/scores.jsonl","raw/batch-audit.json",
           "control-cells.csv","report.json")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/n)}  {n}\n" for n in paths),encoding="utf8")
    verify_sums(ROOT)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","analyze"))
    {"prepare":prepare,"analyze":analyze}[p.parse_args().action]()
