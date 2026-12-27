"""Lock fresh Phase 27F contrasts and predictive baselines after discovery."""
import argparse
from collections import Counter
import csv
from itertools import product
import json
from math import ceil,sqrt
from pathlib import Path
from statistics import NormalDist,mean,stdev

import numpy as np

from phase23.pilot import Tokenizer
from phase24.edges_report import archive,holm,stat,write_csv
from phase24.prepare import TOKENIZER,check,digest,package,read,verify_sums
from phase25.prepare import freeze
from .arbitration_design import ATTRIBUTES,MAPS,discovery
from .batch_discovery import batch_source
from .run_arbitration import OUT,effects
from .runtime_parity import compare as compare_runtime, panel as runtime_panel

ROOT=OUT/"27f"
REF="khangkxcp/phase-27-confirmation"
TITLE="Phase 27 Confirmation"


def csv_rows(path):
    with path.open(encoding="utf8") as stream:
        return [dict(r,mirror=int(r["mirror"]),stratum=int(r["stratum"]),P=float(r["P"]),D=float(r["D"]))
                for r in csv.DictReader(stream)]


def indexes(rows):
    return {(r["original"],r["mirror"],r["setting"]):r for r in rows}


def variant(f,s):
    return f"{f}:{s:+d}"


def differences(rows, main, pairs):
    index=indexes(rows)
    items={}
    for base in rows:
        if base["setting"]!="neutral":
            continue
        k=base["original"],base["mirror"]
        common=dict(original=base["original"],stratum=base["stratum"],wording=base["wording"],mirror=base["mirror"])
        def v(setting,endpoint):
            return index[k+(setting,)][endpoint]
        for f,endpoints in main.items():
            for e in endpoints:
                value=v(variant(f,1),e)-v(variant(f,-1),e)
                items.setdefault(f"{f}/{e}",[]).append(dict(**common,value=value))
        for a,b in pairs:
            for e in ("P","D"):
                values={(x,y):v(variant(a,x)+","+variant(b,y),e) for x,y in MAPS}
                beta=lambda f:(v(variant(f,1),e)-v(variant(f,-1),e))/2
                conf=(values[1,-1]-values[-1,1])/2-(beta(a)-beta(b))
                agree=(values[1,1]-values[-1,-1])/2-(beta(a)+beta(b))
                for t,z in (("L_conf",conf),("L_agree",agree)):
                    items.setdefault(f"{a} × {b}/{e}/{t}",[]).append(dict(**common,value=z))
    return items


def features(row,pairs,level):
    # The same features and ordering are used on the development and fresh panels.
    nuisance=[1.,float(row["wording"]=="prose"),float(row["mirror"]),*(float(row["stratum"]==s) for s in range(1,8))]
    factors=dict((name,int(sign)) for part in row["setting"].split(",") if ":" in part
                 for name,sign in (part.split(":"),))
    values=[factors.get(f,0) for f in ATTRIBUTES]
    if level=="null":
        return [1.]
    if level=="nuisance":
        return nuisance
    if level=="additive":
        return nuisance+values
    interaction=[]
    for a,b in pairs:
        x,y=factors.get(a,0),factors.get(b,0)
        interaction.extend((x*y,x*abs(y),abs(x)*y))
    return nuisance+values+interaction


def predictor(rows,pairs):
    return {level:{e:np.linalg.lstsq(np.array([features(r,pairs,level) for r in rows]),
                                    np.array([r[e] for r in rows]),rcond=None)[0].tolist()
                   for e in ("P","D")} for level in ("null","nuisance","additive","interaction")}


def prediction_report(predictions,has_pairs):
    levels=("null","nuisance","additive","interaction") if has_pairs else ("null","nuisance","additive")
    tested_levels=levels[2:]
    observations={}
    comparisons={}
    for endpoint in ("P","D"):
        panel=[r for r in predictions if r["endpoint"]==endpoint]
        observations[endpoint]={}
        comparisons[endpoint]={}
        for level in levels:
            residuals=[r[f"{level}_prediction"]-r[endpoint] for r in panel]
            observations[endpoint][level]=dict(mae=mean(abs(e) for e in residuals),
                                               rmse=sqrt(mean(e*e for e in residuals)),
                                               mean_bias=mean(residuals),
                                               sign_agreement=mean(int(np.sign(r[f"{level}_prediction"])==np.sign(r[endpoint]))
                                                                   for r in panel))
        for level in tested_levels:
            gains=[dict(r,gain=r["nuisance_error"]-r[f"{level}_error"]) for r in panel]
            comparisons[endpoint][level]=stat(gains,"gain",alpha=.05/(2*len(tested_levels)))
    holm([items[level] for items in comparisons.values() for level in tested_levels])
    return observations,comparisons


def decision():
    calibrated=read(OUT/"27a-assessment/report.json")["summary"]
    b=read(OUT/"27b/report.json")["summary"]
    c=read(OUT/"27c/report.json")["summary"]
    ready=set(calibrated["ready"])
    primary={f:[e for e in ("P","D") if b[f][e]["material"]] for f in sorted(ready)}
    primary={f:e for f,e in primary.items() if e}
    pairs=[]
    for name,tests in c.items():
        pair=name.split(" × ")
        if set(pair)<=ready and any(tests[k]["material"] for k in ("L_conf","L_agree")):
            pairs.append((max(abs(tests[k]["mean"]) for k in ("L_conf","L_agree")),pair))
    ranked=[p for _,p in sorted(pairs,key=lambda row:(-row[0],row[1]))[:3]]
    return primary,ranked


def prepare():
    sources={name:verify_sums(OUT/name) for name in ("27a-assessment","27b","27c")}
    main,pairs=decision()
    check(main or pairs,"no gated contrast for confirmation")
    training=csv_rows(OUT/"27b/remap-effects.csv")+csv_rows(OUT/"27c/remap-effects.csv")
    prior=differences(training,main,pairs)
    sigma=[]
    for rows in prior.values():
        per={}
        for r in rows:
            per.setdefault(r["original"],[]).append(r["value"])
        sigma.append(stdev(mean(v) for v in per.values()))
    normal=NormalDist()
    z=normal.inv_cdf(1-.05/(2*len(sigma)))+normal.inv_cdf(.8)
    required=max(64,32*ceil((z*max(sigma)/.10)**2/32))
    n=min(192,required)
    grid=[("neutral",())]
    for f,s in product(sorted(set(main)|{f for p in pairs for f in p}),(-1,1)):
        grid.append((variant(f,s),((f,s),)))
    for (a,b),(x,y) in product(pairs,MAPS):
        grid.append((variant(a,x)+","+variant(b,y),((a,x),(b,y))))
    old=read(OUT/"27b/plan.json")
    check(digest(TOKENIZER)==old["tokenizer"],"locked tokenizer")
    rows,groups=discovery(Tokenizer.from_file(str(TOKENIZER)),"confirmation",n,288100,grid=grid)
    check(not {g["original"] for g in groups}&{r["original"] for r in training},"new confirmation subjects")
    parity_source,parity_rows,parity_groups=runtime_panel()
    check(sources["27b"]==parity_source,"same discovery archive for runtime reference")
    for g in groups:
        g["rows"]={case:row+len(parity_rows) for case,row in g["rows"].items()}
    expected={k:1 if mean(r["value"] for r in v)>0 else -1 for k,v in prior.items()}
    plan={k:old[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="27F",mode="calibration",groups=parity_groups+groups,parity_groups=len(parity_groups),
                sources=sources,primary=main,pairs=pairs,
                expected_sign=expected,power=dict(required=required,achieved=n,sd=max(sigma)),
                predictor=predictor(training,pairs),analysis_sha256=digest(Path(__file__)))
    package(ROOT,parity_rows+rows,plan,batch_source("calibration"),TITLE)
    freeze(ROOT/"manifest.json",dict(primary=main,pairs=pairs,sources=sources,power=plan["power"],
                                    originals=[g["original"] for g in groups],prompt_hashes=[r["prompt_hash"] for r in rows],
                                    parity_prompt_hashes=[r["prompt_hash"] for r in parity_rows]))


def analyze():
    plan,runtime,raw=archive(ROOT)
    offset=plan["parity_groups"]
    check(digest(Path(__file__))==plan["analysis_sha256"] and len(raw)==runtime["groups"]==len(plan["groups"])
          and len(raw)-offset==plan["power"]["achieved"],
          "frozen confirmation coverage")
    parity=compare_runtime(plan["groups"][:offset],raw[:offset],runtime["gpu"])
    prompts=read(ROOT/"prompts.json")
    traces=[]
    counts=Counter()
    outside=Counter()
    for i,(g,r) in enumerate(zip(plan["groups"][offset:],raw[offset:]),start=offset):
        check(r["index"]==i and set(r["native"])==set(g["rows"]),"score identity")
        blocks={}
        for key,z in r["native"].items():
            m=g["cases"][key]
            prompt=prompts[g["rows"][key]]
            counts[g["wording"],m["task"]]+=1
            outside[g["wording"],m["task"]]+=int(z["top"] not in prompt["candidate_ids"])
            block=blocks.setdefault((m["setting"],m["mirror"]),dict(labels=m["labels"],data={}))
            arm="source" if m["task"]=="source" else (m["x"],m["y"])
            block["data"][arm]=dict(candidates=prompt["candidate_order"],logits=z["logits"])
        for (setting,mirror),block in blocks.items():
            traces.append(dict(original=g["original"],stratum=g["stratum"],mirror=mirror,wording=g["wording"],
                               setting=setting,**effects(block["data"],g["pair"],list(block["labels"]))))
    write_csv(ROOT/"remap-effects.csv",traces)
    contrasts=differences(traces,plan["primary"],plan["pairs"])
    summary={}
    tests=[]
    for name,rows in contrasts.items():
        family=[k for k in contrasts if (" × " in k)==(" × " in name)]
        confidence=stat(rows,"value",alpha=.05/len(family))
        summary[name]=dict(confidence,by_wording={w:mean(r["value"] for r in rows if r["wording"]==w)
                                                 for w in ("registry","prose")})
        tests.append(summary[name])
    for pair_level in (False,True):
        holm([v for k,v in summary.items() if (" × " in k)==pair_level])
    passed=[]
    for name,s in summary.items():
        direction=plan["expected_sign"][name]
        if s["mean"]*direction>=.1 and s["ci"][0]*s["ci"][1]>0 and s["holm_p"]<.05 and (
                all(x*direction>0 for x in s["by_wording"].values())):
            passed.append(name)
    predictions=[]
    for r in traces:
        for endpoint in ("P","D"):
            errors={}
            pred={}
            for level,fit in plan["predictor"].items():
                z=float(np.array(features(r,plan["pairs"],level))@np.array(fit[endpoint]))
                pred[level]=z
                errors[level]=abs(z-r[endpoint])
            predictions.append(dict(**r,endpoint=endpoint,**{f"{k}_prediction":v for k,v in pred.items()},
                                    **{f"{k}_error":v for k,v in errors.items()}))
    write_csv(ROOT/"predictions.csv",predictions)
    prediction_metrics,prediction_comparisons=prediction_report(predictions,bool(plan["pairs"]))
    prediction={e:tests["additive"] for e,tests in prediction_comparisons.items()}
    unrestricted=[dict(wording=wording,task=task,total=total,outside=outside[wording,task])
                  for (wording,task),total in sorted(counts.items())]
    result=dict(runtime=runtime,parity=parity,originals=len(raw)-offset,power=plan["power"],contrasts=summary,
                passed=passed if parity["passed"] else [],
                unrestricted_first_token=unrestricted,
                prediction=prediction,prediction_metrics=prediction_metrics,prediction_comparisons=prediction_comparisons,
                additive_gate=parity["passed"] and all(v["mean"]>=.01 and v["ci"][0]>0 and v["holm_p"]<.05
                                  for v in prediction.values()))
    freeze(ROOT/"report.json",result)
    files=("plan.json","prompts.json","manifest.json","raw/scores.jsonl","raw/runtime.json","raw/batch-audit.json",
           "remap-effects.csv","predictions.csv","report.json")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/f)}  {f}\n" for f in files),encoding="utf8")
    verify_sums(ROOT)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","analyze"))
    {"prepare":prepare,"analyze":analyze}[p.parse_args().action]()
