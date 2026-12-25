"""Gate and report 26G on fresh target and preservation controls."""
import argparse
import json
from pathlib import Path
from random import Random
import re
from statistics import mean

import numpy as np

from phase23.gpu.lookup import demonstrations,rule_block
from phase23.pilot import COLORS,Tokenizer
from phase24.edges_report import archive,sampling,write_csv
from phase24.extension_data import Panel
from phase24.extension_report import correct
from phase24.prepare import TOKENIZER,check,digest,package,read,verify_sums
from phase25.design import examples,format_question,table
from phase25.prepare import freeze
from phase25.selector_design import repeat_cue
from .run_prediction import PRIMARY,root_for,scorer as prediction_scorer

CONFIRMATION=root_for("confirmation")
ROOT=CONFIRMATION.parent/"r26-6"
TITLE="Phase 26 R26 6 Preservation"
REF="khangkxcp/phase-26-r26-6-preservation"
N=224
ROLES=("target","agreement","misleading","single","neutral","unrelated")


def build(tokenizer,n):
    panel=Panel(tokenizer,"p26-controller")
    rows=[]
    prefix="\n\n".join(repeat_cue(p) for p in examples().strip().split("\n\n"))+"\n\n"
    solo_prefix=demonstrations("table")+"\n\n"
    for i in range(n):
        seed=271100+i
        rng=Random(seed)
        subject=f"registry parcel {seed}"
        j=(i//8+i)%4
        code="ABCD"[j]
        colors=rng.sample(COLORS,4)
        options=rng.sample(COLORS,4)
        active="XY"[(i//8+i)%2]
        inactive="YX"[(i//8+i)%2]
        order=rng.sample(list("XY"),2)
        alt=(i//16+i%8)%2==1

        def joined(maps,chosen):
            tables={label:table(label,maps[label],"ABCD") for label in order}
            body=format_question(tables,order,chosen,code,i%2==0)
            if chosen is not None:
                body=repeat_cue(body)
            text=prefix+f"Registry item: {subject}.\n"+body
            if alt:
                text=re.sub(r"\b[XY]\b",lambda m:{"X":"J","Y":"K"}[m[0]],text)
                text=re.sub(r"Color for ([ABCD]):",r"Color from the chosen table for \1:",text)
            return text

        for role in ROLES:
            panel.start("lookup",i,"table",role)
            maps={"X":colors,"Y":colors if role=="agreement" else [colors[k^2] for k in range(4)]}
            supplied=inactive if role=="misleading" else active
            opposite=active if supplied==inactive else inactive
            eligible=role in ("target","agreement","misleading")
            gold=maps[active][j]
            solo=solo_prefix+rule_block("table",subject,"ABCD",maps[supplied])+f"\nCurrent code: {code}.\nColor for {code}:"
            candidates=options
            if role=="unrelated":
                left,right=15+i%17,1+(i//17)%8
                value=left+right
                base=f"Independent calculation {subject}.\nCompute {left} + {right}.\n{left} + {right} ="
                solo=base
                gold=str(value)
                candidates=list(map(str,(value-1,value,value+1,value+2)))
            elif role=="single":
                base=solo
            else:
                base=joined(maps,None if role=="neutral" else supplied)
            lead,query=base.rsplit("\n",1)
            panel.add("base",base,candidates,gold)
            panel.add("router",solo,candidates,gold)
            panel.add("retry",lead+"\nCheck the answer again.\n"+query,candidates,gold)
            if eligible:
                panel.add("donor",joined(maps,opposite),candidates,gold)
                panel.aligned("base","donor",2)
            rows.append(dict(original=subject,stratum=i%8,role=role,eligible=eligible,rows=dict(panel.group["rows"])))
    return panel.rows,rows


def scorer():
    old=prediction_scorer()
    helpers=Path(__file__).with_name("controller_gpu.py").read_text(encoding="utf8")
    old=old.replace("def main():",helpers+"\n\ndef main():")
    left=old.index("    with sdpa_kernel",old.index("def main():"))
    right=old.index("    audit=",left)
    return old[:left]+"""
    with sdpa_kernel(SDPBackend.MATH),(output/"scores.jsonl").open("w") as stream:
        for index,group in enumerate(plan["groups"]):
            values=controller_trial(model,{a:rows[j] for a,j in group["rows"].items()},
                                    group["eligible"],plan["policy"])
            print(json.dumps(dict(index=index,**values),allow_nan=False),file=stream)
            stream.flush()
            if (index+1)%32==0: print(f"Verified {index+1}/{len(plan['groups'])} controller cases",flush=True)
"""+old[right:]


def prepare():
    source=verify_sums(CONFIRMATION)
    passed=read(CONFIRMATION/"report.json")["gate"]["passed"]
    check(passed,"26F prerequisite for 26G")
    old=read(CONFIRMATION/"plan.json")
    check(digest(TOKENIZER)==old["tokenizer"],"controller tokenizer")
    rows,groups=build(Tokenizer.from_file(str(TOKENIZER)),N)
    ids={g["original"] for g in groups}
    check(len(ids)==N and not ids&{g["original"] for g in old["groups"]},"independent 26G roster")
    plan={k:old[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="26G controller preservation",groups=groups,source=source,analysis_sha256=digest(Path(__file__)),
                policy=dict(dose=.5,max_deficit=.1875,reserve=.02,non_target_bound=-.02,
                            gradient_scale=old["model"][PRIMARY]["gradient"][0]))
    code=scorer()
    compile(code,"score.py","exec")
    package(ROOT,rows,plan,code,TITLE)
    freeze(ROOT/"manifest.json",dict(subjects=sorted(ids),source=source,roles=ROLES,policy=plan["policy"]))


def analyze():
    plan,runtime,raw=archive(ROOT)
    check(digest(Path(__file__))==plan["analysis_sha256"] and len(raw)==runtime["groups"]==N*len(ROLES),
          "locked complete controller scores")
    prompts=read(ROOT/"prompts.json")
    rows=[]
    methods=("native","patch","router","retry")
    for i,(g,r) in enumerate(zip(plan["groups"],raw)):
        check(r["index"]==i,"controller record order")
        p=prompts[g["rows"]["base"]]
        item={k:g[k] for k in ("original","stratum","role")}
        item.update(fired=int(r["fired"]),trigger_reason=r["trigger_reason"],predicted_gain=r["predicted_gain"])
        for method in methods:
            item[method]=correct(r[method],p)
            item[method+"_invalid"]=int(r[method]["top"] not in p["candidate_ids"])
        item["gain"]=item["patch"]-item["native"]
        rows.append(item)
    write_csv(ROOT/"preservation.csv",rows)
    def metrics(items):
        return dict(n=len(items),helped=sum(r["gain"]==1 for r in items),harmed=sum(r["gain"]==-1 for r in items),
                    **{k:mean(r[k] for r in items) for k in (*methods,"fired","gain",*(m+"_invalid" for m in methods))})
    roles={k:metrics([r for r in rows if r["role"]==k]) for k in ROLES}
    tests={}
    for scope in ("target","non_target","misleading"):
        cohort=[r for r in rows if (r["role"]!="target" if scope=="non_target" else r["role"]==scope)]
        score=metrics(cohort)
        _,draws=sampling(cohort,"gain")
        alpha=.05/3
        lower=float(np.quantile(draws,alpha))
        if scope!="target" and not score["harmed"]:
            lower=min(lower,-(1-alpha**(1/N)))
        tests[scope]=dict(**score,lower=lower)
    passed=tests["target"]["lower"]>0 and all(
        tests[role]["lower"]>=plan["policy"]["non_target_bound"] for role in ("non_target","misleading")
    )
    result=dict(runtime=runtime,originals=N,roles=roles,tests=tests,gate=dict(passed=passed),policy=plan["policy"])
    freeze(ROOT/"report.json",result)
    paths=("plan.json","prompts.json","manifest.json","raw/runtime.json","raw/scores.jsonl","report.json","preservation.csv")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/name)}  {name}\n" for name in paths),encoding="utf8")
    verify_sums(ROOT)
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","analyze"))
    {"prepare":prepare,"analyze":analyze}[parser.parse_args().action]()
