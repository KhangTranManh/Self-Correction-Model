"""Collect and continue the locked Phase 27 behavioral sequence."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from phase24.prepare import check,read,verify_sums
from .run_arbitration import OUT,RUNS,DOC

STATE=OUT/"followups-state.json"
START="<!-- phase27-followups:start -->"
END="<!-- phase27-followups:end -->"


def call(*args):
    result=subprocess.run(args,capture_output=True,encoding="utf8",errors="replace",timeout=210,
                          env={**os.environ,"PYTHONIOENCODING":"utf-8"})
    return result.returncode,result.stdout+result.stderr


def render(state):
    lines=[START,"## 27A follow-up and descriptive grids","",
           "| Run | Status |","| --- | --- |"]
    for name,(folder,_,slug) in RUNS.items():
        step=state.get(name,"waiting")
        link=f"../outputs/phase27/saa/{folder}/report.json"
        if step=="verified":
            lines.append(f"| {folder} | [Verified]({link}) |")
        else:
            lines.append(f"| {folder} | {step} |")
    if state.get("assessment")=="verified":
        r=read(OUT/"27a-assessment/report.json")["summary"]
        lines.extend(["",f"Isolated accuracy {r['controls']['isolated']['mean']:.1%}. "
                      f"Oracle accuracy {r['controls']['oracle']['mean']:.1%}.",
                      "", "| Attribute | Registry single / paired | Prose single / paired | Isolated assessment gate |",
                      "| --- | ---: | ---: | --- |"])
        for family,forms in r["profiles"].items():
            cells=[f"{forms[w]['single']['mean']:.1%} / {forms[w]['paired']['mean']:.1%}" for w in ("registry","prose")]
            lines.append(f"| {family} | {' | '.join(cells)} | {'Passed' if family in r['ready'] else 'Below criterion'} |")
        lines.extend(["","The single-source question checks whether the attribute can be read in isolation. "
                      "The paired question keeps both evidence records and asks about one table at a time."])
    for key,metrics in (("single",("P","D")),("competition",("L_conf","L_agree"))):
        if state.get(key)!="verified":
            continue
        folder=RUNS[key][0]
        data=read(OUT/folder/"report.json")
        names={"single":"27B single-attribute contrasts","competition":"27C pair nonadditivity"}
        a,b=metrics
        lines.extend(["",f"### {names[key]}","",
                      f"{data['originals']} originals and {data['prompts']:,} scored prompts. "
                      "Effects use native logits with original-level resampling.","",
                      f"| Contrast | {a} | Adjusted interval | {b} | Adjusted interval |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for label,record in data["summary"].items():
            values=[]
            for metric in metrics:
                item=record[metric]
                values.extend([f"{item['mean']:+.4f}",f"[{item['ci'][0]:+.4f}, {item['ci'][1]:+.4f}]"])
            lines.append(f"| {label} | "+" | ".join(values)+" |")
        lines.extend(["",f"[Native behavior](../outputs/phase27/saa/{folder}/behavior.csv) · "
                      f"[Remap effects](../outputs/phase27/saa/{folder}/remap-effects.csv)"])
    lines.append(END)
    doc=DOC.read_text(encoding="utf8")
    head,tail=doc.split(START,1)
    DOC.write_text(head+"\n".join(lines)+tail.split(END,1)[1],encoding="utf8")


def update(state,name,status):
    if state.get(name)==status:
        return
    state[name]=status
    tmp=STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state,indent=2)+"\n",encoding="utf8")
    tmp.replace(STATE)
    render(state)
    print(name,status,flush=True)


def monitor():
    state=read(STATE) if STATE.exists() else {}
    for name,(folder,_,slug) in RUNS.items():
        root=OUT/folder
        module="phase27.run_arbitration" if name=="assessment" else "phase27.batch_discovery"
        if (root/"SHA256SUMS").exists():
            verify_sums(root)
            update(state,name,"verified")
            continue
        submission=root/"submission.log"
        if not submission.exists():
            code,out=call(sys.executable,"-m",module,"prepare",name)
            check(code==0,out)
            code,out=call("kaggle","kernels","push","-p",str(root/"kaggle"),"--accelerator","NvidiaTeslaT4")
            check(code==0 and "successfully pushed" in out,out)
            submission.write_text(out,encoding="utf8")
            update(state,name,"submitted")
        while not ((root/"raw/runtime.json").exists() and (root/"raw/scores.jsonl").exists()):
            _,out=call("kaggle","kernels","status",slug)
            match=re.search(r"KernelWorkerStatus\.(\w+)",out)
            if match:
                status=match[1].lower()
                update(state,name,status)
                if status in ("error","failed","cancelled","canceled","aborted"):
                    _,logs=call("kaggle","kernels","logs",slug)
                    (root/"run.log").write_text(logs,encoding="utf8")
                    raise RuntimeError(f"{name} {status}: {root/'run.log'}")
                if status=="complete":
                    code,out=call("kaggle","kernels","output",slug,"-p",str(root/"raw"),"--quiet")
                    if code==0 and (root/"raw/runtime.json").exists() and (root/"raw/scores.jsonl").exists():
                        break
                    print(out,flush=True)
            time.sleep(40)
        code,out=call(sys.executable,"-m",module,"analyze",name)
        (root/"analysis.log").write_text(out,encoding="utf8")
        check(code==0,out)
        verify_sums(root)
        update(state,name,"verified")


if __name__=="__main__":
    monitor()
