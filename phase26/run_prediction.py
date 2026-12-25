"""Freeze 26E development and 26F independent prediction with paired tests."""
import argparse
from collections import defaultdict
import json
from math import ceil, sqrt
from pathlib import Path
from statistics import NormalDist, mean, stdev

import numpy as np

from phase23.pilot import Tokenizer
from phase24.edges_report import archive, holm, stat, write_csv
from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from phase25.design import build
from phase25.prepare import freeze
from phase25.run_confirm import transform
from .run_dose import ROOT as DOSE, scorer as dose_scorer

OUT=DOSE.parent
PRIMARY="B18H21_head"
BASELINES=("norm","early","retained","mean")
MATERIAL=.01
DEV_N=32
MAX_N=192


def root_for(stage):
    return OUT/("r26-4" if stage=="development" else "r26-5")


def scorer():
    old=dose_scorer()
    helpers=Path(__file__).with_name("prediction_gpu.py").read_text(encoding="utf8")
    old=old.replace("def main():",helpers+"\n\ndef main():")
    left=old.index("    with sdpa_kernel",old.index("def main():"))
    right=old.index("    audit=",left)
    return old[:left]+"""
    with sdpa_kernel(SDPBackend.MATH),(output/"scores.jsonl").open("w") as stream:
        for index,group in enumerate(plan["groups"]):
            with torch.no_grad():
                captured={side:capture_boundaries(model,rows[arm["row"]],[9])
                          for side,arm in group["arms"].items()}
            results={}
            for side,other in (("X","Y"),("Y","X")):
                ref,native=captured[side]
                arm=group["arms"][side]
                results[side]=prediction_trial(model,ref,captured[other][0],native,arm,
                                                rows[arm["row"]]["candidates"])
            print(json.dumps(dict(index=index,original=group["original"],arms=results),allow_nan=False),file=stream)
            stream.flush()
            if (index+1)%4==0: print(f"Verified {index+1}/{len(plan['groups'])} prediction originals",flush=True)
"""+old[right:]


def new_prompts(tokenizer,n,seed):
    original,groups=build(tokenizer,"confirmation",n,replacement_seeds={25380+i:seed+i for i in range(n)})
    rows, panel=[],[]
    for i,g in enumerate(groups):
        alternate=(i//16+g["stratum"])%2==1
        selected={side:transform(tokenizer,original[g[side]["base"]],g["queried_code"],alternate) for side in "XY"}
        a,b=(selected[side] for side in "XY")
        ax,bx=a["input_ids"],b["input_ids"]
        cue=sorted({p for lo,hi in a["spans"]["cues"] for p in range(lo,hi)})
        check(len(ax)==len(bx) and cue==[j for j,(x,y) in enumerate(zip(ax,bx)) if x!=y]
              and a["candidate_ids"]==b["candidate_ids"],"matched cue tokens")
        arms={}
        for side,other in (("X","Y"),("Y","X")):
            prompt=selected[side]
            competitor=selected[other]["gold"] if g["mode"]=="conflict" else g["remap"][other][1]
            check(prompt["gold"]!=competitor,"distinct margin answers")
            arms[side]=dict(row=len(rows),cue=cue,margin=[prompt["gold"],competitor])
            rows.append(prompt)
        panel.append(dict(original=g["subject"],stratum=g["stratum"],mode=g["mode"],alternate=alternate,arms=arms))
    return rows,panel


def affine(x,y,intercept):
    x=np.array(x,dtype=float)
    y=np.array(y,dtype=float)
    if intercept:
        variance=np.square(x-x.mean()).sum()
        slope=float(((x-x.mean())*(y-y.mean())).sum()/variance) if variance else 0.
        return [slope,float(y.mean()-slope*x.mean())]
    norm=x@x
    return [float((x@y)/norm) if norm else 0.,0.]


def fit(rows):
    result={}
    for route in (PRIMARY,"S19_remainder"):
        cohort=[r for r in rows if r["route"]==route]
        y=[r["exact"] for r in cohort]
        result[route]=dict(gradient=affine([r["gradient"] for r in cohort],y,True),
                           norm=affine([r["norm"] for r in cohort],y,True),
                           early=[1.,0.],retained=affine([r["local"] for r in cohort],y,False),
                           mean=[0.,mean(y)])
    return result


def error_rows(rows,model):
    for row in rows:
        features=dict(gradient=row["gradient"],norm=row["norm"],early=row["local"],retained=row["local"],mean=0.)
        for name,(slope,intercept) in model[row["route"]].items():
            predict=slope*features[name]+intercept
            row[name+"_prediction"]=predict
            row[name+"_error"]=abs(predict-row["exact"])
            row[name+"_flip"]=int((row["before"]>0)!=(row["before"]+predict>0))
        row["true_flip"]=int((row["before"]>0)!=(row["after"]>0))
        for name in BASELINES:
            row[name+"_gain"]=row[name+"_error"]-row["gradient_error"]
    return rows


def prepare(stage):
    provenance={"dose":verify_sums(DOSE)}
    old=read(DOSE/"plan.json")
    check(digest(TOKENIZER)==old["tokenizer"],"locked tokenizer")
    n,seed=DEV_N,268100
    if stage=="confirmation":
        development=root_for("development")
        provenance["development"]=verify_sums(development)
        review=read(development/"report.json")
        n,seed=review["power"]["n"],269100
    rows,groups=new_prompts(Tokenizer.from_file(str(TOKENIZER)),n,seed)
    check(len({g["original"] for g in groups})==n and len({r["prompt_hash"] for r in rows})==2*n,
          "unique fresh originals and prompts")
    keys=("repo","commit","revision","weights_sha256","tokenizer")
    plan={k:old[k] for k in keys}
    plan.update(stage=stage,groups=groups,sources=provenance,seed=seed,primary=PRIMARY,baselines=BASELINES,
                material=MATERIAL,analysis_sha256=digest(Path(__file__)))
    if stage=="confirmation":
        prior=read(development/"manifest.json")
        check(not set(prior["subjects"]) & {g["original"] for g in groups}
              and not set(prior["prompts"]) & {r["prompt_hash"] for r in rows},"independent confirmation")
        plan.update(model=review["model"],power=review["power"])
    root=root_for(stage)
    code=scorer()
    compile(code,"score.py","exec")
    package(root,rows,plan,code,"Phase 26 R26 " + ("4 Prediction" if stage=="development" else "5 Confirmation"))
    freeze(root/"manifest.json",dict(subjects=[g["original"] for g in groups],prompts=[r["prompt_hash"] for r in rows],
                                    sources=provenance,seed=seed))


def collect(plan,raw):
    rows=[]
    check(len(plan["groups"])==len(raw),"score coverage")
    for i,(g,r) in enumerate(zip(plan["groups"],raw)):
        check(r["index"]==i and r["original"]==g["original"] and set(r["arms"])=={"X","Y"},"score identity")
        for side,arms in r["arms"].items():
            check(set(arms)=={PRIMARY,"S19_remainder"},"route coverage")
            for route,result in arms.items():
                rows.append(dict(original=g["original"],stratum=g["stratum"],mode=g["mode"],
                                 alternate=g["alternate"],side=side,route=route,**result))
    return rows


def analyze(stage):
    root=root_for(stage)
    plan,runtime,raw=archive(root)
    check(digest(Path(__file__))==plan["analysis_sha256"] and len(raw)==runtime["groups"],
          "locked analysis and complete scores")
    rows=collect(plan,raw)
    model=fit(rows) if stage=="development" else plan["model"]
    evaluated=error_rows(rows,model)
    write_csv(root/"predictions.csv",evaluated)
    names=("gradient",*BASELINES)
    summary={}
    for route in (PRIMARY,"S19_remainder"):
        subset=[r for r in evaluated if r["route"]==route]
        summary[route]={}
        for name in names:
            estimates=[r[name+"_prediction"]-r["exact"] for r in subset]
            calibration=affine([r[name+"_prediction"] for r in subset],[r["exact"] for r in subset],True)
            summary[route][name]=dict(mae=mean(abs(x) for x in estimates),rmse=sqrt(mean(x*x for x in estimates)),
                                     bias=mean(estimates),calibration_slope=calibration[0],
                                     calibration_intercept=calibration[1],
                                     sign=sum(bool(np.sign(r[name+"_prediction"])==np.sign(r["exact"])) for r in subset),
                                     directions=len(subset),flip_matches=sum(r[name+"_flip"]==r["true_flip"] for r in subset),
                                     flips=sum(r[name+"_flip"] for r in subset),observed_flips=sum(r["true_flip"] for r in subset))
    focal=[r for r in evaluated if r["route"]==PRIMARY]
    result=dict(stage=stage,runtime=runtime,originals=len(raw),model=model,summary=summary)
    if stage=="development":
        grouped=defaultdict(list)
        baseline=min(BASELINES,key=lambda name:summary[PRIMARY][name]["mae"])
        for r in focal:
            grouped[r["original"]].append(r[baseline+"_gain"])
        sd=stdev(mean(v) for v in grouped.values())
        normal=NormalDist()
        z=normal.inv_cdf(1-.05/(2*len(BASELINES)))+normal.inv_cdf(.8)
        required=max(64,32*ceil((z*sd/MATERIAL)**2/32))
        result["power"]=dict(baseline=baseline,sd=sd,minimum_effect=MATERIAL,
                             n=min(required,MAX_N),required=required,capped=required>MAX_N)
    else:
        tests={name:stat(focal,name+"_gain",alpha=.05/len(BASELINES)) for name in BASELINES}
        holm(tests.values())
        wording={str(alt):{name:mean(r[name+"_gain"] for r in focal if r["alternate"]==alt)
                           for name in BASELINES} for alt in (False,True)}
        passed=all(t["mean"]>=MATERIAL and t["ci"][0]>0 and t["holm_p"]<.05 for t in tests.values())
        passed=passed and all(v>0 for split in wording.values() for v in split.values())
        result["gate"]=dict(passed=passed,paired=tests,wording=wording,power=plan["power"])
    freeze(root/"report.json",result)
    paths=("plan.json","prompts.json","manifest.json","raw/runtime.json","raw/scores.jsonl","predictions.csv","report.json")
    (root/"SHA256SUMS").write_text("".join(f"{digest(root/name)}  {name}\n" for name in paths),encoding="utf8")
    verify_sums(root)
    print(json.dumps({k:v for k,v in result.items() if k!="runtime"},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","analyze"))
    parser.add_argument("stage",choices=("development","confirmation"))
    args=parser.parse_args()
    {"prepare":prepare,"analyze":analyze}[args.action](args.stage)
