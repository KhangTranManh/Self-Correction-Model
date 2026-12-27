"""Trace B18H21 downstream responses and test locked receivers on fresh lookups."""
import argparse
from pathlib import Path
from statistics import mean
import time

from phase23.pilot import Tokenizer
from phase24.edges_report import archive, holm, stat, write_csv
from phase24.extension_data import PAIRS, Panel
from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from phase24.run_extension import source_for
from phase25.prepare import freeze
from .arbitration_design import relabel
from .calibration_repair import QUESTIONS, audit_entries
from .colab_workflow import download, launch, require, wait
from .continue_phase import STATE
from .design import ATTRIBUTES, FORMS
from .head_path import ROOT as PRIOR
from .run_arbitration import OUT
from .runtime_parity import compare, panel as parity_panel

ROOT=OUT/"27-sender-trace"
SESSION="phase27-sender-trace-t4"


def holdout(tokenizer):
    panel=Panel(tokenizer,"sender-trace")
    for i in range(48):
        s,cycle=i%8,i//8
        pair=PAIRS[s][::1 if (cycle+s)%2==0 else -1]
        family=ATTRIBUTES[(cycle+2*s+1)%5]
        form=FORMS[(cycle+s//2)%2]
        labels=("UV","RS")[(cycle+s//4)%2]
        k=(cycle//2+s)%2
        target,other=labels[k],labels[1-k]
        audit=relabel(audit_entries(family,"XY"[k],form,(cycle+s//2)%2),labels)
        values={target:pair[0],other:pair[1]}
        name=f"dispatch relay {294211+i}"
        panel.start(family,i,form,"sender-trace-holdout")
        panel.group.update(original=name,gold={})
        for position,order in (("first",(target,other)),("last",(other,target))):
            for agreement in (False,True):
                tables=[f"Table {label}: Q has value {values[target if agreement else label]}." for label in order]
                evidence=[audit,*tables] if (cycle//2+s//2)%2==0 else [*tables,audit]
                text="\n".join([f"Dispatch: {name}.",*evidence,QUESTIONS[family],
                                f"Using Table {target}, Q means"])
                key=f"agree_{position}" if agreement else position
                options=list(pair if (cycle+s//4)%2==0 else pair[::-1])
                panel.add(key,text,options,values[target])
                panel.group["gold"][key]=options.index(values[target])
        panel.aligned("first","last",4)
        panel.aligned("agree_first","agree_last",2)
    return panel


def scorer():
    source=source_for("calibration")
    code=Path(__file__).with_name("sender_trace_gpu.py").read_text(encoding="utf8")
    source=source.replace("def main():",code+"\n\ndef main():")
    start=source.index("    with torch.inference_mode()",source.index("def main():"))
    end=source.index("    audit=",start)
    result=source[:start]+"""    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        score_sender_trace(model,plan,rows,output)
"""+source[end:]
    compile(result,"score.py","exec")
    return result


def prepare():
    parent=verify_sums(PRIOR)
    old,_,raw=archive(PRIOR)
    previous=read(PRIOR/"prompts.json")
    sentinel,rows,groups=parity_panel()
    n=len(groups)
    start=old["parity_groups"]
    for g,r in zip(old["groups"][start:],raw[start:]):
        indices={}
        for k in ("first","last"):
            indices[k]=len(rows)
            rows.append(previous[g["rows"][k]])
        groups.append(dict(original=g["original"],stratum=g["stratum"],gold=g["gold"],rows=indices,
                           reference=dict(native=r["native"]["last"],total=r["routes"]["last"]["query"]["total"])))
    check(digest(TOKENIZER)==old["tokenizer"],"locked tokenizer")
    panel=holdout(Tokenizer.from_file(str(TOKENIZER)))
    for g in panel.groups:
        g["rows"]={k:v+len(rows) for k,v in g["rows"].items()}
    check(len(groups)==n+48 and len(panel.groups)==48,"complete discovery and test pairs")
    check(not {r["prompt_hash"] for r in previous}&{r["prompt_hash"] for r in panel.rows},"fresh prompts")
    plan={k:old[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="27 B18H21 downstream trace",groups=groups+panel.groups,parity_groups=n,discovery=48,
                test=48,parent=parent,sentinel=sentinel,analysis_sha256=digest(Path(__file__)),
                rank="Top two and bottom two heads and MLPs by mean signed response to query sender swap "
                     "at native final normalization scale, B19 through B32",
                primary="Isolated receiver minus norm-matched orthogonal noise, named last. Absolute mean >=0.02 "
                        "logit, Bonferroni interval excludes zero and Holm p<0.05 across eight receivers",
                secondary="Receiver clamp, direct residual to receiver, reciprocal order, agreement, joint edits "
                          "and all downstream query branches fixed at native, descriptive paired estimates")
    package(ROOT,rows+panel.rows,plan,scorer(),"Phase 27 Sender Trace")


def tag(site):
    b,h=site
    return f"B{b}H{h}" if h>=0 else f"B{b} MLP"


def verify_lock(lock,discovery):
    points=[[b,h] for b in range(19,33) for h in (*range(32),-1)]
    rank=lock["rank"]
    check(points==lock["points"] and len(rank)==462 and
          all(len(r["contributions"])==462 for r in discovery),"all downstream components")
    scan=[]
    for j,site in enumerate(points):
        x=[r["contributions"][j] for r in discovery]
        check(abs(mean(x)-rank[j])<1e-6,"replayed ranking input")
        scan.append(dict(component=tag(site),block=site[0],mean_projection=mean(x),mean_absolute=mean(map(abs,x)),
                         positive=sum(v>0 for v in x),negative=sum(v<0 for v in x),selected=int(site in lock["selected"])))
    chosen=[]
    for sign in (-1,1):
        for mlp in (False,True):
            order=sorted((j for j,c in enumerate(points) if (c[1]<0)==mlp),key=lambda j:(-sign*rank[j],j))
            chosen.extend(points[j] for j in order[:2])
    check(chosen==lock["selected"] and len(set(map(tuple,chosen)))==8,"independent shortlist replay")
    write_csv(ROOT/"component-trace.csv",scan)
    return {f"{b}:{h}":tag((b,h)) for b,h in chosen}


def summarize(cells,metrics,arms):
    effects={m:stat(cells,m,alpha=.05/8 if m=="beyond_noise" else .05) for m in metrics}
    accuracy={}
    for arm in arms:
        def counts(old,new):
            return sum(r["native_correct"]==old and r[arm+"_correct"]==new for r in cells)
        accuracy[arm]=dict(correct=sum(r[arm+"_correct"] for r in cells),helpful=counts(0,1),harmful=counts(1,0),
                           ties=sum(r[arm+"_tie"] for r in cells))
    return dict(effects=effects,accuracy=accuracy)


def analyze():
    plan,rt,raw=archive(ROOT)
    check(plan["analysis_sha256"]==digest(Path(__file__)) and plan["parent"]==verify_sums(PRIOR)
          and len(raw)==len(plan["groups"])==rt["groups"],"locked analysis and roster")
    check(all(i==r["index"] for i,r in enumerate(raw)),"ordered records")
    n=plan["parity_groups"]
    end=n+plan["discovery"]
    replay=compare(plan["groups"][:n],raw[:n],rt["gpu"])
    audit=read(ROOT/"raw/batch-audit.json")
    check(replay["passed"] and audit["shams"]==17 and
          audit["component_lock_sha256"]==digest(ROOT/"raw/component-lock.json"),"runtime and exact shams")
    for g,r in zip(plan["groups"][n:end],raw[n:end]):
        check(all(g["reference"][k]["logits"]==r[k]["logits"] for k in ("native","total")),"sender replay")
    sites=verify_lock(read(ROOT/"raw/component-lock.json"),raw[n:end])
    cases=[]
    paths=[]
    for g,r in zip(plan["groups"][end:],raw[end:]):
        check(set(r["trials"])=={"last","first","agree_last"},"three conditions")
        for condition,t in r["trials"].items():
            check(set(t["components"])==set(sites),"receiver coverage")
            gold=g["gold"][condition]
            def margin(z):
                return z["logits"][gold]-z["logits"][1-gold]
            base=margin(t["native"])
            def arm(row,k,z):
                row[k]=margin(z)-base
                row[k+"_correct"]=int(z["top_candidate"]==gold)
                row[k+"_tie"]=int(z["tie"])
            item=dict(original=g["original"],stratum=g["stratum"],condition=condition,native_margin=base)
            arm(item,"native",t["native"])
            arm(item,"total",t["total"])
            case=item.copy()
            for site,name in sites.items():
                p=t["components"][site]
                row=dict(**item,component=name)
                arm(row,"path",p["path"])
                if condition=="last":
                    for k in ("clamp","noise","strict"):
                        arm(row,k,p[k])
                    row.update(beyond_noise=row["path"]-row["noise"],clamp_removed=row["total"]-row["clamp"],
                               signal_norm=p["norms"][0],noise_norm=p["norms"][1])
                paths.append(row)
            if condition=="last":
                for k in ("residual_only","joint","joint_clamp"):
                    arm(case,k,t[k])
                case.update(downstream=case["total"]-case["residual_only"],
                            joint_removed=case["total"]-case["joint_clamp"])
            cases.append(case)
    write_csv(ROOT/"sender-cases.csv",cases)
    write_csv(ROOT/"path-cases.csv",paths)
    results={}
    for c in ("last","first","agree_last"):
        subset=[r for r in cases if r["condition"]==c]
        check(len(subset)==plan["test"]==len({r["original"] for r in subset}),"paired test originals")
        arms=["total"]+(["residual_only","joint","joint_clamp"] if c=="last" else [])
        metrics=arms+(["downstream","joint_removed"] if c=="last" else [])
        results[c]=dict(sender=summarize(subset,metrics,["native"]+arms),receivers={})
        for name in sites.values():
            cells=[r for r in paths if r["condition"]==c and r["component"]==name]
            a=["path"]+(["clamp","noise","strict"] if c=="last" else [])
            m=a+(["beyond_noise","clamp_removed","signal_norm","noise_norm"] if c=="last" else [])
            results[c]["receivers"][name]=summarize(cells,m,a)
    primary={k:z["effects"]["beyond_noise"] for k,z in results["last"]["receivers"].items()}
    holm(list(primary.values()))
    passed=[k for k,z in primary.items() if abs(z["mean"])>=.02 and z["ci"][0]*z["ci"][1]>0 and z["holm_p"]<.05]
    freeze(ROOT/"report.json",dict(runtime=rt,replay=replay,audit=audit,discovery=plan["discovery"],
                                   test=plan["test"],results=results,qualified=passed))
    files=("plan.json","prompts.json","raw/runtime.json","raw/scores.jsonl","raw/batch-audit.json",
           "raw/component-lock.json","component-trace.csv","path-cases.csv","sender-cases.csv","report.json")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/f)}  {f}\n" for f in files),encoding="utf8")
    verify_sums(ROOT)


def run():
    launch(ROOT,SESSION)
    wait(ROOT,SESSION,read(STATE))
    for attempt in range(3):
        code,out=download(ROOT,SESSION,"raw/component-lock.json",ROOT/"raw/component-lock.json")
        if code==0:
            break
        time.sleep(5)
    check(code==0,out)
    analyze()
    require("colab","stop","-s",SESSION)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","analyze","run"))
    {"prepare":prepare,"analyze":analyze,"run":run}[parser.parse_args().action]()
