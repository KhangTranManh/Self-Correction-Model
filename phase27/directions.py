"""Split B18H21's order-induced write into answer, named-source and remaining directions."""
import argparse
import re
from pathlib import Path
from statistics import mean

import numpy as np

from phase23.pilot import Tokenizer
from phase24.edges_report import archive, holm, stat, write_csv
from phase24.extension_data import PAIRS, Panel
from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from phase24.run_extension import source_for
from phase25.prepare import freeze
from .colab_workflow import launch, require, wait
from .continue_phase import STATE
from .runtime_parity import compare, panel as parity_panel
from .sender_trace import ROOT as PRIOR

ROOT=PRIOR.parent/"27-directions"
SESSION="phase27-directions-t4"
PARTS=("answer","source","other")
CONDITIONS=("last","first","agree_last")


def scorer():
    source=source_for("calibration")
    capture=Path(__file__).with_name("sender_trace_gpu.py").read_text(encoding="utf8").split("def receiver_noise")[0]
    code=Path(__file__).with_name("directions_gpu.py").read_text(encoding="utf8")
    source=source.replace("def main():",capture+"\n"+code+"\n\ndef main():")
    start=source.index("    with torch.inference_mode()",source.index("def main():"))
    end=source.index("    audit=",start)
    result=source[:start]+"""    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        score_directions(model,plan,rows,output)
"""+source[end:]
    compile(result,"score.py","exec")
    return result


def prepare():
    parent=verify_sums(PRIOR)
    old,_,scored=archive(PRIOR)
    prompts=read(PRIOR/"prompts.json")
    sentinel,rows,groups=parity_panel()
    n=len(groups)
    tok=Tokenizer.from_file(str(TOKENIZER))
    check(digest(TOKENIZER)==old["tokenizer"],"tokenizer")
    panel=Panel(tok,"source-direction")
    for labels in ("UV","RS"):
        for pair in PAIRS:
            for value in pair:
                for order in (labels,labels[::-1]):
                    i=len(panel.groups)
                    panel.start("named-source",i,"agreement","fit")
                    panel.group.update(labels=labels)
                    for key,label in zip(("left","right"),labels):
                        text="\n".join([f"Dispatch: reference set {301000+i}.",
                            *(f"Table {x}: Q has value {value}." for x in order),
                            f"Using Table {label}, Q means"])
                        panel.add(key,text,list(pair),value)
                    panel.aligned("left","right",1)
    for g in panel.groups:
        g["rows"]={k:v+len(rows) for k,v in g["rows"].items()}
    check(not {r["prompt_hash"] for r in panel.rows}&{r["prompt_hash"] for r in prompts},"independent fit")
    rows.extend(panel.rows)
    groups.extend(panel.groups)
    start=old["parity_groups"]+old["discovery"]
    for g,record in zip(old["groups"][start:],scored[start:]):
        indices={}
        refs={}
        for key,j in g["rows"].items():
            p=prompts[j]
            indices[key]=len(rows)
            rows.append(p)
            if key not in CONDITIONS:
                continue
            name=re.search(r"Using Table ([UVRS]), Q means$",p["prompt"])[1]
            labels="UV" if name in "UV" else "RS"
            alt=labels[1-labels.index(name)]
            text=p["prompt"].removesuffix(f"Using Table {name}, Q means")+f"Using Table {alt}, Q means"
            swap=Panel(tok,"label-control")
            swap.start("label",0,"control","control")
            idx=p["gold"] if key=="agree_last" else 1-p["gold"]
            swap.add("switched",text,p["candidate_order"],p["candidate_order"][idx])
            other=swap.rows[0]
            a,b=p["input_ids"],other["input_ids"]
            check(len(a)==len(b) and sum(x!=y for x,y in zip(a,b))==1,"one label changed")
            indices["switch_"+key]=len(rows)
            rows.append(other)
            t=record["trials"][key]
            refs[key]={k:t[k]["logits"] for k in ("native","total")}
            if key=="last":
                refs[key]["fixed_total"]=t["residual_only"]["logits"]
        groups.append(dict(original=g["original"],stratum=g["stratum"],rows=indices,labels=labels,
                           sign=1 if name==labels[0] else -1,gold=g["gold"],reference=refs))
    check(len(panel.groups)==64 and len(groups)==n+64+48,"fit and replay cohorts")
    plan={k:old[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="27 B18H21 output directions",groups=groups,parity_groups=n,fit=64,test=48,
                parent=parent,sentinel=sentinel,analysis_sha256=digest(Path(__file__)),
                split="QR of B18H21 output map. Project answer contrast at fixed final normalization into write "
                      "space, then remove answer from the label contrast. Other is the orthogonal remainder.",
                source="Mean query-name swap on separate agreeing tables balanced by value and order. Check "
                       "paired ordering on test name swaps. A name contrast is not a reliability direction.",
                primary="Named last, isolated minus equal-norm random orthogonal control per component. "
                        "Bonferroni intervals and Holm p<.05 across three, absolute mean >=.02 logit.",
                secondary="Factorial subsets, exact Shapley means, fixed downstream writes, swapped axis priority, "
                          "reciprocal first and agreement controls. Archived test prompts reused.")
    package(ROOT,rows,plan,scorer(),"Phase 27 Output Directions")


def analyze():
    plan,rt,raw=archive(ROOT)
    check(plan["analysis_sha256"]==digest(Path(__file__)) and plan["parent"]==verify_sums(PRIOR)
          and len(raw)==len(plan["groups"])==rt["groups"] and all(j==r["index"] for j,r in enumerate(raw)),
          "locked analysis and roster")
    n=plan["parity_groups"]
    end=n+plan["fit"]
    parity=compare(plan["groups"][:n],raw[:n],rt["gpu"])
    audit=read(ROOT/"raw/batch-audit.json")
    check(parity["passed"] and audit["shams"]==48 and audit["archived"]==336 and audit["basis_error"]<1e-10,
          "exact controls")
    for label in ("UV","RS"):
        xs=[r["contrast"] for g,r in zip(plan["groups"][n:end],raw[n:end]) if g["labels"]==label]
        avg=np.mean(xs,axis=0)
        check(len(xs)==32 and np.allclose(avg/np.linalg.norm(avg),audit["source_axes"][label]),"source fit")
    cases=[]
    paths=[]
    for g,r in zip(plan["groups"][end:],raw[end:]):
        check(set(r["trials"])==set(CONDITIONS),"controls present")
        for condition,t in r["trials"].items():
            scores,info=t["scores"],t["info"]
            gold=g["gold"][condition]
            check(all(scores[k]["logits"]==v for k,v in g["reference"][condition].items()),"archived logits")
            check(info["reconstruction"]<1e-9 and abs(sum(p["fraction"] for p in info["parts"].values())-1)<1e-8,
                  "reconstruction and energy")
            def margin(z):
                return z["logits"][gold]-z["logits"][1-gold]
            native=margin(scores["native"])
            gains={k:margin(z)-native for k,z in scores.items()}
            item=dict(original=g["original"],stratum=g["stratum"],labels=g["labels"],condition=condition,
                      native_margin=native,source_correct=int(g["sign"]*info["label_delta"]>0),
                      source_raw_correct=int(g["sign"]*info["label_raw"]>0),
                      source_difference=g["sign"]*info["label_delta"],cosine=abs(info["axis_cosine"]),
                      reconstruction=info["reconstruction"],delta_norm=info["delta_norm"])
            cases.append(item)
            for key,z in scores.items():
                paths.append(dict(original=g["original"],stratum=g["stratum"],condition=condition,arm=key,
                                  native_margin=native,margin=margin(z),gain=gains[key],tie=int(z["tie"]),
                                  correct=int(z["top_candidate"]==gold),
                                  native_correct=int(scores["native"]["top_candidate"]==gold),
                                  full_choice_match=int(scores["total"]["top_candidate"]==z["top_candidate"])))
            for key in PARTS:
                p=info["parts"][key]
                item["energy_"+key]=p["fraction"]
                item["size_"+key]=p["norm"]
                item["realized_"+key]=p["realized_norm"]
                if condition!="last":
                    continue
                item["noise_size_"+key]=p["noise_norm"]
                item["net_"+key]=gains[key]-gains["noise_"+key]
                item["removed_"+key]=gains["total"]-gains["without_"+key]
                a,b=[x for x in PARTS if x!=key]
                item["shapley_"+key]=(gains[key]+item["removed_"+key])/3+(
                    gains["without_"+a]-gains[b]+gains["without_"+b]-gains[a])/6
            if condition=="last":
                check(abs(sum(item["shapley_"+k] for k in PARTS)-gains["total"])<1e-8,"factorial sum")
                item["interaction"]=gains["total"]-sum(gains[k] for k in PARTS)
    write_csv(ROOT/"directions.csv",cases)
    write_csv(ROOT/"patches.csv",paths)
    results={}
    for c in CONDITIONS:
        rows=[r for r in cases if r["condition"]==c]
        arms=[r for r in paths if r["condition"]==c]
        check(len(rows)==len({x["original"] for x in rows})==48,"complete paired cases")
        out=dict(source_pairs=sum(x["source_correct"] for x in rows),raw_pairs=sum(x["source_raw_correct"] for x in rows),
                 source_mean=stat(rows,"source_difference"),mean_axis_overlap=mean(x["cosine"] for x in rows),
                 parts={},arms={})
        for k in sorted({x["arm"] for x in arms}):
            cells=[x for x in arms if x["arm"]==k]
            check(len(cells)==48,"arm coverage")
            out["arms"][k]=dict(stat(cells,"gain"),correct=sum(x["correct"] for x in cells),
                                helpful=sum(x["correct"]>x["native_correct"] for x in cells),
                                harmful=sum(x["correct"]<x["native_correct"] for x in cells),
                                ties=sum(x["tie"] for x in cells),match=sum(x["full_choice_match"] for x in cells))
        for k in PARTS:
            part=dict(energy=mean(x["energy_"+k] for x in rows),size=mean(x["size_"+k] for x in rows),
                      realized=mean(x["realized_"+k] for x in rows))
            if c=="last":
                part.update(net=stat(rows,"net_"+k,alpha=.05/3),removed=stat(rows,"removed_"+k),
                            shapley=stat(rows,"shapley_"+k),noise_size=mean(x["noise_size_"+k] for x in rows))
            out["parts"][k]=part
        results[c]=out
    last=results["last"]["parts"]
    holm([z["net"] for z in last.values()])
    passed=[k for k,v in last.items() if abs(v["net"]["mean"])>=.02 and v["net"]["holm_p"]<.05
            and v["net"]["ci"][0]*v["net"]["ci"][1]>0]
    freeze(ROOT/"report.json",dict(runtime=rt,replay=parity,results=results,qualified=passed,
                                   test=plan["test"],fit=plan["fit"],shams=audit["shams"],replays=audit["archived"],
                                   max_reconstruction=max(x["reconstruction"] for x in cases)))
    files=("plan.json","prompts.json","raw/runtime.json","raw/scores.jsonl","raw/batch-audit.json",
           "directions.csv","patches.csv","report.json")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/f)}  {f}\n" for f in files),encoding="utf8")
    verify_sums(ROOT)


def run():
    launch(ROOT,SESSION)
    wait(ROOT,SESSION,read(STATE))
    analyze()
    require("colab","stop","-s",SESSION)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","analyze","run"))
    {"prepare":prepare,"analyze":analyze,"run":run}[parser.parse_args().action]()
