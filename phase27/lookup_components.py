"""Scan all Pythia heads and MLPs and patch a locked shortlist on new cases."""
import argparse
from pathlib import Path
from statistics import mean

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
from .run_arbitration import OUT
from .runtime_parity import compare, panel as parity_panel
from .yang_steering import ROOT as PRIOR

ROOT=OUT/"27-lookup-components"
SESSION="phase27-components-t4"


def holdout(tokenizer):
    panel=Panel(tokenizer,"lookup-components")
    for i in range(48):
        s,cycle=i%8,i//8
        pair=PAIRS[s][::1 if (cycle+s//2)%2==0 else -1]
        family=ATTRIBUTES[(cycle+s)%5]
        form=FORMS[(cycle+s//4)%2]
        labels=("AB","MN")[(cycle+s//2)%2]
        k=(cycle//2+s)%2
        target,other=labels[k],labels[1-k]
        audit=relabel(audit_entries(family,"XY"[k],form,(cycle+s)%2),labels)
        values={target:pair[0],other:pair[1]}
        name=f"routing file {291100+i}"
        panel.start(family,i,form,"independent-patch")
        panel.group.update(original=name,gold={})
        for position,order in (("first",(target,other)),("last",(other,target))):
            for agreement in (False,True):
                tables=[f"Table {label}: Q has value {values[target if agreement else label]}." for label in order]
                evidence=[audit,*tables] if (cycle+s)%2==0 else [*tables,audit]
                text="\n".join([f"Dispatch: {name}.",*evidence,QUESTIONS[family],
                                 f"Using Table {target}, Q means"])
                key=f"agree_{position}" if agreement else position
                options=list(pair if (cycle+s)%2==0 else pair[::-1])
                panel.add(key,text,options,values[target])
                panel.group["gold"][key]=options.index(values[target])
    return panel


def scorer():
    source=source_for("calibration")
    code=Path(__file__).with_name("lookup_components_gpu.py").read_text(encoding="utf8")
    source=source.replace("def main():",code+"\n\ndef main():")
    left=source.index("    with torch.inference_mode()",source.index("def main():"))
    right=source.index("    audit=",left)
    result=source[:left]+"""    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        score_parts(model,plan,rows,output)
"""+source[right:]
    compile(result,"score.py","exec")
    return result


def prepare():
    prior_hash=verify_sums(PRIOR)
    prior,_,data=archive(PRIOR)
    prompts=read(PRIOR/"prompts.json")
    sentinel_hash,rows,groups=parity_panel()
    sentinel_count=len(groups)
    start=prior["parity_groups"]+prior["fit"]
    for old,scored in zip(prior["groups"][start:],data[start:]):
        indexes,reference,gold={},{},{}
        for key in ("first","last"):
            name="named_"+key
            p=prompts[old["rows"][name]]
            indexes[key]=len(rows)
            rows.append(p)
            gold[key]=p["gold"]
            reference[key]=scored["scores"][name]["native"]
        groups.append(dict(original=old["original"],stratum=old["stratum"],family=old["family"],
                           wording=old["wording"],rows=indexes,gold=gold,reference=reference))
    tok=Tokenizer.from_file(str(TOKENIZER))
    check(digest(TOKENIZER)==prior["tokenizer"],"same frozen tokenizer")
    panel=holdout(tok)
    for g in panel.groups:
        g["rows"]={k:i+len(rows) for k,i in g["rows"].items()}
    check(len(groups)==sentinel_count+64 and len(panel.groups)==48,"full paired cohorts")
    check(not {r["prompt_hash"] for r in rows}&{r["prompt_hash"] for r in panel.rows},"fresh prompts")
    plan={k:prior[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="27 lookup head and MLP scan",groups=groups+panel.groups,parity_groups=sentinel_count,
                discovery=64,test=48,head_count=4,mlp_count=3,prior_hash=prior_hash,sentinel_hash=sentinel_hash,
                analysis_sha256=digest(Path(__file__)),
                rank="largest first-minus-last signed contributions among first-correct/last-wrong discovery pairs",
                gate="Last-position margin gain >=0.02 over matched noise, adjusted interval >0, reverse mean <0")
    package(ROOT,rows+panel.rows,plan,scorer(),"Phase 27 Lookup Components")


def tag(index):
    return f"B{index//32+1}H{index%32}" if index<1024 else f"B{index-1024+1} MLP"


def analyze():
    plan,rt,data=archive(ROOT)
    check(digest(Path(__file__))==plan["analysis_sha256"] and len(data)==len(plan["groups"])==rt["groups"],
          "locked analysis and roster")
    check(all(i==r["index"] for i,r in enumerate(data)),"ordered records")
    n=plan["parity_groups"]
    end=n+plan["discovery"]
    replay=compare(plan["groups"][:n],data[:n],rt["gpu"])
    check(replay["passed"],"parity replay")
    locked=read(ROOT/"raw/component-lock.json")
    audit=read(ROOT/"raw/batch-audit.json")
    chosen=locked["selected"]
    check(audit["shams"]==3*len(chosen)
          and audit["component_lock_sha256"]==digest(ROOT/"raw/component-lock.json"),"locked shortlist and exact shams")
    scans=data[n:end]
    scan_summary=[]
    for i in range(1056):
        a=[r["contributions"]["first"][i] for r in scans]
        b=[r["contributions"]["last"][i] for r in scans]
        scan_summary.append(dict(index=i,component=tag(i),first=mean(a),last=mean(b),
                                 first_minus_last=mean(a)-mean(b),discovery_error_gap=locked["rank"][i],
                                 patched=int(i in chosen)))
    write_csv(ROOT/"component-scan.csv",scan_summary)
    rows=[]
    for g,record in zip(plan["groups"][end:],data[end:]):
        check(set(record["effects"])=={str(j) for j in chosen},"all shortlisted interventions")
        for index in chosen:
            arms=record["effects"][str(index)]
            item=dict(original=g["original"],stratum=g["stratum"],family=g["family"],wording=g["wording"],
                      component=tag(index),vulnerable=int(record["native"]["last"]["top_candidate"]!=g["gold"]["last"]
                                                        and record["native"]["first"]["top_candidate"]==g["gold"]["first"]))
            for mode,condition in (("last","last"),("noise","last"),("first","first"),("agree_last","agree_last")):
                gold=g["gold"][condition]
                base=record["native"][condition]
                patch=arms[mode]
                def margin(a):
                    return a["logits"][gold]-a["logits"][1-gold]
                item[f"{mode}_gain"]=margin(patch)-margin(base)
                item[f"{mode}_native_correct"]=int(base["top_candidate"]==gold)
                item[f"{mode}_patched_correct"]=int(patch["top_candidate"]==gold)
            item["beyond_noise"]=item["last_gain"]-item["noise_gain"]
            rows.append(item)
    write_csv(ROOT/"patch-cases.csv",rows)
    results={}
    measures=("last_gain","noise_gain","beyond_noise","first_gain","agree_last_gain")
    for index in chosen:
        label=tag(index)
        cells=[r for r in rows if r["component"]==label]
        vulnerable=[r for r in cells if r["vulnerable"]]
        results[label]=dict(margins={k:stat(cells,k,alpha=.05/len(chosen)) for k in measures},
                            accuracy={k:{a:sum(r[f"{k}_{a}_correct"] for r in cells) for a in ("native","patched")}
                                      for k in ("last","first","agree_last","noise")},
                            vulnerable=dict(n=len(vulnerable),recovered=sum(r["last_patched_correct"] for r in vulnerable)))
    holm([r["margins"]["beyond_noise"] for r in results.values()])
    passed=[]
    for label,r in results.items():
        m=r["margins"]
        if m["beyond_noise"]["mean"]>=.02 and m["beyond_noise"]["ci"][0]>0 and m["beyond_noise"]["holm_p"]<.05 and m["first_gain"]["mean"]<0:
            passed.append(label)
    freeze(ROOT/"report.json",dict(runtime=rt,replay=replay,audit=audit,discovery=plan["discovery"],test=plan["test"],
                                   screened_errors=locked["screened_cases"],selected=results,qualified=passed))
    paths=("plan.json","prompts.json","raw/runtime.json","raw/scores.jsonl","raw/batch-audit.json",
           "raw/component-lock.json","component-scan.csv","patch-cases.csv","report.json")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/f)}  {f}\n" for f in paths),encoding="utf8")
    verify_sums(ROOT)


def run():
    launch(ROOT,SESSION)
    wait(ROOT,SESSION,read(STATE))
    code,out=download(ROOT,SESSION,"raw/component-lock.json",ROOT/"raw/component-lock.json")
    check(code==0,out)
    analyze()
    require("colab","stop","-s",SESSION)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","analyze","run"))
    {"prepare":prepare,"analyze":analyze,"run":run}[parser.parse_args().action]()
