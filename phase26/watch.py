"""Run the locked 26D–G sequence and update the phase README from verified outputs."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from phase24.prepare import check,read,verify_sums
from . import run_controller,run_dose,run_prediction

OUT=run_dose.ROOT.parent
DOC=Path(__file__).with_name("README.md")
STATE=OUT/"followups-state.json"
START="<!-- phase26-followups:start -->"
END="<!-- phase26-followups:end -->"
RUNS=(
    ("26D",run_dose.ROOT,run_dose.REF,"phase26.run_dose",()),
    ("26E",run_prediction.root_for("development"),"khangkxcp/phase-26-r26-4-prediction",
     "phase26.run_prediction",("development",)),
    ("26F",run_prediction.root_for("confirmation"),"khangkxcp/phase-26-r26-5-confirmation",
     "phase26.run_prediction",("confirmation",)),
    ("26G",run_controller.ROOT,run_controller.REF,"phase26.run_controller",()),
)


def run(*args):
    result=subprocess.run(args,capture_output=True,encoding="utf8",errors="replace",
                          timeout=210,env={**os.environ,"PYTHONIOENCODING":"utf-8"})
    return result.returncode,result.stdout,result.stderr


def render(state):
    lines=[START,"## 26D–G results","",
           "| Stage | Run status |","| --- | --- |"]
    for name,root,slug,_,_ in RUNS:
        phase=state.get(name,"waiting")
        local=f"../{root.as_posix()}/report.json"
        status=f"[{phase}]({local})" if phase=="verified" else phase
        lines.append(f"| {name} | {status} |")
    if state.get("26D")=="verified":
        result=read(run_dose.ROOT/"report.json")
        lines.extend(["","### 26D signed dose response","",
                      f"{result['measurements']} finite patches and {result['controls']} matched-norm controls "
                      "on the archived cohort. The error is per-direction MAE in logit units.","",
                      "| Direction | MAE at −1 | MAE at −0.25 | MAE at +0.25 | MAE at +1 | Mean effect at +1 | Noise effect |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for name,x in result["summary"].items():
            error=[x[d]["mae"] for d in ("-1.0","-0.25","0.25","1.0")]
            lines.append(f"| {name} | "+" | ".join(f"{e:.4f}" for e in error)
                         +f" | {x['1.0']['exact']:+.4f} | {x['noise']:+.4f} |")
        lines.extend(["","[All doses](../outputs/phase26/iir/r26-3/dose-cells.csv) · "
                      "[Matched-norm controls](../outputs/phase26/iir/r26-3/matched-noise.csv)"])
    for label,stage in (("26E","development"),("26F","confirmation")):
        if state.get(label)!="verified":
            continue
        r=read(run_prediction.root_for(stage)/"report.json")
        lines.extend(["",f"### {label} {stage}","",f"{r['originals']} original subjects.","",
                      "| Direction | Predictor | MAE | RMSE | Signed bias |",
                      "| --- | --- | ---: | ---: | ---: |"])
        for route,record in r["summary"].items():
            for name,x in record.items():
                lines.append(f"| {route} | {name} | {x['mae']:.4f} | {x['rmse']:.4f} | {x['bias']:+.4f} |")
        if label=="26E":
            p=r["power"]
            lines.extend(["",f"The development power review locked {p['n']} confirmation originals. "
                          f"The calculation requested {p['required']} at a 0.01-logit material improvement. "
                          f"The paired development SD was {p['sd']:.4f} logit."])
        else:
            gate=r["gate"]
            verdict="Passed" if gate["passed"] else "Below criterion"
            lines.extend(["",f"**26F gate.** {verdict}. The primary endpoint is the B18H21 head clamp.",
                          "Positive gain favors the gradient predictor over the named baseline.","",
                          "| Baseline | Paired MAE gain | Adjusted interval | Holm p |",
                          "| --- | ---: | ---: | ---: |"])
            for name,x in gate["paired"].items():
                lines.append(f"| {name} | {x['mean']:+.4f} | [{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}] | {x['holm_p']:.4f} |")
    if state.get("26G")=="gate closed":
        lines.extend(["","26G stayed closed under the locked 26F prerequisite."])
    if state.get("26G")=="verified":
        r=read(run_controller.ROOT/"report.json")
        verdict="Passed" if r["gate"]["passed"] else "Below criterion"
        lines.extend(["","### 26G preservation","",f"**Gate.** {verdict}. The policy was evaluated on "
                      f"{r['originals']} new originals.","",
                      "| Role | Native | Intervention | Fired | Helpful | Harmful |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for name,x in r["roles"].items():
            lines.append(f"| {name} | {x['native']:.2%} | {x['patch']:.2%} | {x['fired']:.2%} | "
                         f"{x['helped']} | {x['harmed']} |")
    lines.append(END)
    doc=DOC.read_text(encoding="utf8")
    head,tail=doc.split(START,1)
    updated=head+"\n".join(lines)+tail.split(END,1)[1]
    if updated!=doc:
        DOC.write_text(updated,encoding="utf8")


def update(state,name,phase):
    if state.get(name)==phase:
        return
    state[name]=phase
    temp=STATE.with_suffix(".tmp")
    temp.write_text(json.dumps(state,indent=2)+"\n",encoding="utf8")
    temp.replace(STATE)
    render(state)
    print(name,phase,flush=True)


def monitor():
    state=read(STATE) if STATE.exists() else {}
    for name,root,slug,module,flags in RUNS:
        if (root/"SHA256SUMS").exists():
            verify_sums(root)
            update(state,name,"verified")
            continue
        if name=="26G" and not read(run_prediction.root_for("confirmation")/"report.json")["gate"]["passed"]:
            update(state,name,"gate closed")
            return
        submission=root/"submission.log"
        if not submission.exists():
            code,out,err=run(sys.executable,"-m",module,"prepare",*flags)
            check(code==0,out+err)
            code,out,err=run("kaggle","kernels","push","-p",str(root/"kaggle"),"--accelerator","NvidiaTeslaT4")
            check(code==0 and "successfully pushed" in out+err,out+err)
            submission.write_text(out+err,encoding="utf8")
            update(state,name,"submitted")
        while True:
            if (root/"raw/runtime.json").exists() and (root/"raw/scores.jsonl").exists():
                break
            _,out,err=run("kaggle","kernels","status",slug)
            match=re.search(r"KernelWorkerStatus\.(\w+)",out+err)
            if match:
                status=match[1].lower()
                update(state,name,status)
                if status in ("error","failed","cancelled","canceled","aborted"):
                    _,logs,err=run("kaggle","kernels","logs",slug)
                    (root/"run.log").write_text(logs+err,encoding="utf8")
                    raise RuntimeError(f"{name} Kaggle {status}: {root/'run.log'}")
                if status=="complete":
                    code,out,err=run("kaggle","kernels","output",slug,"-p",str(root/"raw"),"--quiet")
                    if code==0 and (root/"raw/runtime.json").exists() and (root/"raw/scores.jsonl").exists():
                        break
                    print(out+err,flush=True)
            time.sleep(40)
        code,out,err=run(sys.executable,"-m",module,"analyze",*flags)
        (root/"analysis.log").write_text(out+err,encoding="utf8")
        check(code==0,out+err)
        verify_sums(root)
        update(state,name,"verified")


if __name__=="__main__":
    monitor()
