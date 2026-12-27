"""Trace and intervene on separate downstream routes from B18H21."""
import argparse
from pathlib import Path
from statistics import mean
import time

from phase23.pilot import Tokenizer
from phase24.edges_report import archive,holm,stat,write_csv
from phase24.extension_data import Panel,PAIRS
from phase24.prepare import TOKENIZER,check,digest,package,read,verify_sums
from phase24.run_extension import source_for
from phase25.prepare import freeze
from .arbitration_design import relabel
from .calibration_repair import QUESTIONS,audit_entries
from .colab_workflow import launch,wait,download,require
from .continue_phase import STATE
from .design import ATTRIBUTES,FORMS
from .directions import ROOT as PRIOR
from .runtime_parity import compare,panel as parity_panel
from .sender_trace import tag

ROOT=PRIOR.parent/"27-direction-routes"
SESSION="phase27-routes-t4"
ROUTES=("answer","other")
POINTS=[(b,h) for b in range(19,33) for h in (*range(32),-1)]


def holdout(tokenizer):
    panel=Panel(tokenizer,"direction-routes")
    for i in range(48):
        s,c=i%8,i//8
        pair=PAIRS[s][::1 if (c+s//2)%2 else -1]
        family=ATTRIBUTES[(c+3*s+2)%5]
        form=FORMS[(c+s//4+1)%2]
        labels=("UV","RS")[(s+c)%2]
        k=(s//2+c//2)%2
        target,other=labels[k],labels[1-k]
        audit=relabel(audit_entries(family,"XY"[k],form,(c//2+s)%2),labels)
        values={target:pair[0],other:pair[1]}
        name=f"transfer docket {305320+i}"
        panel.start(family,i,form,"independent-route-test")
        options=list(pair if (s//2+c//2+s)%2 else pair[::-1])
        panel.group.update(original=name,labels=labels,gold=options.index(pair[0]))
        for key,order in (("first",(target,other)),("last",(other,target))):
            tables=[f"Table {x}: Q has value {values[x]}." for x in order]
            evidence=[audit,*tables] if (c+s//2+s//4)%2 else [*tables,audit]
            text="\n".join([f"Dispatch: {name}.",*evidence,QUESTIONS[family],f"Using Table {target}, Q means"])
            panel.add(key,text,options,values[target])
        panel.aligned("first","last",4)
    return panel


def scorer():
    source=source_for("calibration")
    def module(name):
        return Path(__file__).with_name(name+".py").read_text(encoding="utf8")
    code="\n".join([module("sender_trace_gpu").split("def sender_trial")[0],
                    module("directions_gpu").split("def patch_directions")[0],module("direction_routes_gpu")])
    source=source.replace("def main():",code+"\n\ndef main():")
    start=source.index("    with torch.inference_mode()",source.index("def main():"))
    end=source.index("    audit=",start)
    result=source[:start]+"""    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        score_routes(model,plan,rows,output)
"""+source[end:]
    compile(result,"score.py","exec")
    return result


def prepare():
    parent=verify_sums(PRIOR)
    old,_,data=archive(PRIOR)
    prompts=read(PRIOR/"prompts.json")
    sentinel,rows,groups=parity_panel()
    n=len(groups)
    start=old["parity_groups"]+old["fit"]
    for g,r in zip(old["groups"][start:],data[start:]):
        indices={}
        for key in ("first","last"):
            indices[key]=len(rows)
            rows.append(prompts[g["rows"][key]])
        ref=r["trials"]["last"]["scores"]
        groups.append(dict(original=g["original"],stratum=g["stratum"],labels=g["labels"],rows=indices,
                           gold=g["gold"]["last"],reference={k:ref[k]["logits"] for k in
                           ("native","answer","other","fixed_answer","fixed_other")}))
    check(digest(TOKENIZER)==old["tokenizer"],"tokenizer")
    panel=holdout(Tokenizer.from_file(str(TOKENIZER)))
    check(len(groups)==n+48 and len(panel.groups)==48,"cohort sizes")
    check(not {x["prompt_hash"] for x in panel.rows}&{x["prompt_hash"] for x in prompts},"no prompt overlap")
    for g in panel.groups:
        g["rows"]={k:j+len(rows) for k,j in g["rows"].items()}
    plan={k:old[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="27 B18H21 directional pathways",groups=groups+panel.groups,parity_groups=n,
                discovery=48,test=48,parent=parent,sentinel=sentinel,analysis_sha256=digest(Path(__file__)),
                source_axes=read(PRIOR/"raw/batch-audit.json")["source_axes"],
                selection="For answer (+) and remainder (-), rank by mean projected change over discovery. "
                          "Per class (heads and MLPs), take two largest in predicted direction plus opposite extreme.",
                primary="Isolated receiver change minus norm-matched orthogonal noise, Holm and Bonferroni "
                        "over 12 comparisons. Material if abs(mean)>=.02, adjusted interval excludes zero, "
                        "Holm p<.05 and mean loss on clamping has matching sign.",
                secondary="Compare all downstream attention vs MLP branches under a 2x2 freeze. "
                          "Test single clamps, direct paths with intervening writes fixed and group patches "
                          "on the two leading sites per class. Paired descriptive 95% intervals.")
    package(ROOT,rows+panel.rows,plan,scorer(),"Phase 27 Direction Routes")


def locked_sites(raw,lock,route):
    sign=1 if route=="answer" else -1
    rank=lock[route]["means"]
    check(len(rank)==462 and all(len(r["routes"][route]["scan"])==462 for r in raw),"scan width")
    for j,value in enumerate(rank):
        check(abs(value-mean(r["routes"][route]["scan"][j] for r in raw))<1e-9,"rank replay")
    selected=[]
    for mlp in (False,True):
        order=sorted((i for i,(_,h) in enumerate(POINTS) if (h<0)==mlp),key=lambda i:(-sign*rank[i],i))
        selected.extend(POINTS[j] for j in order[:2]+order[-1:])
    check(selected==[tuple(x) for x in lock[route]["selected"]],"recomputed shortlist")
    return {f"{b}:{h}":tag((b,h)) for b,h in selected}


def metrics(rows,cols,arms):
    out={k:stat(rows,k,alpha=.05/12 if k=="net" else .05) for k in cols}
    counts={}
    for arm in arms:
        check(len(rows)==len({r["original"] for r in rows})==48,"48 paired originals")
        base="free" if arm.endswith("clamp") else "native"
        counts[arm]=dict(correct=sum(r[arm+"_correct"] for r in rows),ties=sum(r[arm+"_tie"] for r in rows),
                         helped=sum(r[arm+"_correct"]>r[base+"_correct"] for r in rows),
                         hurt=sum(r[arm+"_correct"]<r[base+"_correct"] for r in rows))
    return dict(effects=out,counts=counts)


def analyze():
    plan,rt,raw=archive(ROOT)
    check(plan["analysis_sha256"]==digest(Path(__file__)) and plan["parent"]==verify_sums(PRIOR)
          and len(raw)==rt["groups"]==len(plan["groups"]) and all(i==r["index"] for i,r in enumerate(raw)),
          "analysis, parent and roster")
    audit=read(ROOT/"raw/batch-audit.json")
    lock=read(ROOT/"raw/route-lock.json")
    n=plan["parity_groups"]
    end=n+plan["discovery"]
    parity=compare(plan["groups"][:n],raw[:n],rt["gpu"])
    check(parity["passed"] and audit["replays"]==240 and audit["controls"]==24
          and audit["lock_hash"]==digest(ROOT/"raw/route-lock.json"),"controls and lock")
    scan,paths,branch=[],[],[]
    report={}
    base_arms=["native","free","fixed","attention_only","mlp_only"]
    tests=["heads_clamp","mlps_clamp","joint_clamp","joint_isolate"]
    derived=["downstream","attention","mlp","interaction","attention_share","mlp_share"]
    for route in ROUTES:
        sites=locked_sites(raw[n:end],lock,route)
        for j,point in enumerate(POINTS):
            a=[r["routes"][route]["scan"][j] for r in raw[n:end]]
            b=[r["routes"][route]["scan"][j] for r in raw[end:]]
            scan.append(dict(route=route,block=point[0],component=tag(point),selected=int(tag(point) in sites.values()),
                             discovery=mean(a),test=mean(b),test_absolute=mean(map(abs,b)),positive=sum(x>0 for x in b)))
        for i in range(n,len(raw)):
            g,r=plan["groups"][i],raw[i]
            t=r["routes"][route]
            scores={"native":r["native"],**t["arms"]}
            if i<end:
                for arm,k in (("native","native"),("free",route),("fixed","fixed_"+route)):
                    check(scores[arm]["logits"]==g["reference"][k],"prior logit replay")
            gold=g["gold"]
            def margin(z):
                return z["logits"][gold]-z["logits"][1-gold]
            def record(row,k,z):
                row[k]=margin(z)-margin(scores["native"])
                row[k+"_correct"]=int(z["top_candidate"]==gold)
                row[k+"_tie"]=int(z["tie"])
            item=dict(route=route,cohort="discovery" if i<end else "test",original=g["original"],
                      stratum=g["stratum"],native_margin=margin(scores["native"]))
            for arm,z in scores.items():
                record(item,arm,z)
            effect=item["free"]-item["fixed"]
            att=item["attention_only"]-item["fixed"]
            mlp=item["mlp_only"]-item["fixed"]
            interaction=effect-att-mlp
            item.update(downstream=effect,attention=att,mlp=mlp,interaction=interaction,
                        attention_share=att+interaction/2,mlp_share=mlp+interaction/2)
            branch.append(item)
            if i<end:
                continue
            for kind in ("heads","mlps","joint"):
                item[kind+"_removed"]=item["free"]-item[kind+"_clamp"]
            check(set(t["paths"])==set(sites),"all selected paths")
            for site,name in sites.items():
                node=t["paths"][site]
                row=dict(original=g["original"],stratum=g["stratum"],route=route,component=name,
                         native_margin=item["native_margin"],signal_norm=node["norms"][0],noise_norm=node["norms"][1])
                for k in ("native","free"):
                    record(row,k,scores[k])
                for k in ("isolate","clamp","noise","direct"):
                    record(row,k,node[k])
                row.update(net=row["isolate"]-row["noise"],removed=row["free"]-row["clamp"])
                paths.append(row)
        result=dict(sites={})
        for cohort in ("discovery","test"):
            rows=[x for x in branch if x["cohort"]==cohort and x["route"]==route]
            arms=base_arms+(tests if cohort=="test" else [])
            cols=arms[1:]+derived+(["heads_removed","mlps_removed","joint_removed"] if cohort=="test" else [])
            result[cohort]=metrics(rows,cols,arms)
        for name in sites.values():
            rows=[x for x in paths if x["component"]==name and x["route"]==route]
            result["sites"][name]=metrics(rows,["isolate","noise","net","direct","clamp","removed","signal_norm","noise_norm"],
                                          ["isolate","clamp","noise","direct"])
        report[route]=result
    primary=[z["effects"]["net"] for entry in report.values() for z in entry["sites"].values()]
    check(len(primary)==12,"two separate tests for shared sites")
    holm(primary)
    passed=[]
    for route,result in report.items():
        for name,z in result["sites"].items():
            v=z["effects"]["net"]
            if (abs(v["mean"])>=.02 and v["ci"][0]*v["ci"][1]>0 and v["holm_p"]<.05
                    and v["mean"]*z["effects"]["removed"]["mean"]>0):
                passed.append([route,name])
    write_csv(ROOT/"component-scan.csv",scan)
    write_csv(ROOT/"branch-cases.csv",sorted(branch,key=lambda x:-len(x)))
    write_csv(ROOT/"path-cases.csv",paths)
    freeze(ROOT/"report.json",dict(runtime=rt,parity=parity,audit=audit,results=report,qualified=passed))
    files=("plan.json","prompts.json","raw/runtime.json","raw/scores.jsonl","raw/batch-audit.json",
           "raw/route-lock.json","component-scan.csv","branch-cases.csv","path-cases.csv","report.json")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/f)}  {f}\n" for f in files),encoding="utf8")
    verify_sums(ROOT)


def run():
    launch(ROOT,SESSION)
    wait(ROOT,SESSION,read(STATE))
    for attempt in range(3):
        code,out=download(ROOT,SESSION,"raw/route-lock.json",ROOT/"raw/route-lock.json")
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
