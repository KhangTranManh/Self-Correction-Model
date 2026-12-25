"""Collect verified Phase 25 runs and open discovery after both gates."""
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from phase24.prepare import read, verify_sums
from phase24.track_extension import invoke
from .prepare import OUT

RUNS={"integrity":("r25-0","phase-25-r25-0-integrity"),
      "calibration":("r25-1/calibration","phase-25-a-calibration"),
      "discovery":("r25-1/discovery","phase-25-a-discovery"),
      "selector_recovery":("r25-1/selector-recovery","phase-25-selector-recovery"),
      "trace":("r25-2","phase-25-r25-2-source-trace"),
      "cue_content":("r25-3/cue-content","phase-25-r25-3-cue-content"),
      "circuit":("r25-3/circuit","phase-25-r25-3-circuit"),
      "circuit_early":("r25-3/early-circuit","phase-25-r25-3-early-circuit"),
      "confirmation":("r25-4","phase-25-r25-4-circuit-confirmation"),
      "transfer":("r25-5/transfer","phase-25-r25-5-transfer"),
      "preservation":("r25-5/preservation","phase-25-r25-5-preservation")}
FOLLOWUPS={
    "cue_content":("trace",None,"phase25.run_cue","phase25.cue_report"),
    "circuit":("cue_content","passed","phase25.run_circuit","phase25.circuit_report"),
    "circuit_early":("cue_content","passed","phase25.run_circuit","phase25.early_circuit_report"),
    "confirmation":("circuit","screen","phase25.run_confirm","phase25.confirm_report"),
    "transfer":("confirmation","passed","phase25.run_transfer","phase25.transfer_report"),
    "preservation":("transfer","passed","phase25.run_preservation","phase25.preservation_report"),
}
STATE=OUT/"run-state.json"
DOC=Path(__file__).with_name("README.md")
START="<!-- phase25-run:start -->"
END="<!-- phase25-run:end -->"


def record(mode,status,message=""):
    row=dict(time=datetime.now(timezone.utc).isoformat(),run=mode,state=status,message=message)
    root=OUT/RUNS[mode][0]
    root.mkdir(parents=True,exist_ok=True)
    with (root/"attempts.jsonl").open("a",encoding="utf8") as log:
        print(json.dumps(row,ensure_ascii=True),file=log)
    print(mode,status,message,flush=True)


def render(state):
    lines=[START,"## Run status","",
           "| Run | Status |","| --- | --- |"]
    for mode,(path,slug) in RUNS.items():
        if mode not in state:
            continue
        label=state[mode].replace("_"," ").capitalize()
        url="https://www.kaggle.com/code/khangkxcp/"+slug
        lines.append(f"| {mode.capitalize()} | {label} |" if state[mode] in ("waiting_for_gates","gate_closed")
                     else f"| [{mode.capitalize()}]({url}) | {label} |")
        if state[mode]=="verified":
            root=OUT/path
            verify_sums(root)
    if state["integrity"]=="verified":
        d=read(OUT/"r25-0/report.json")["gate"]
        lines+=["",f'R25-0 reproduced all 768 archived prompts. Maximum candidate logit drift was '
                  f'{d["max_drift"]:.5f}, with {d["choice_changes"]} choice changes and '
                  f'{d["exact_shams"]} exact GPU shams. [Integrity report](../outputs/phase25/scig/r25-0/report.json)']
    for mode in ("calibration","discovery"):
        if state[mode]!="verified":
            continue
        d=read(OUT/RUNS[mode][0]/"report.json")
        gate=d["gate"]
        competence=", ".join(f'{key} {v["minimum"]:.1%}' for key,v in d["competence"].items())
        verdict="passed" if gate["passed"] else "fell below criterion"
        msg=f"{mode.capitalize()} {verdict}. Minimum accuracy across arms and strata was {competence}."
        if mode=="discovery":
            ratio=gate["ignored_ratio"]
            rendered=f"{ratio:.3f}" if ratio is not None else "undefined at a weak selected anchor"
            stats=d["conflict"]
            msg+=(f' On conflict originals, the filler-minus-retained accuracy gap was '
                  f'{100*gate["same_format_gap"]:+.2f} pp. The selected and ignored remaps moved their '
                  f'own margins by {stats["selected"]["mean"]:+.4f} and '
                  f'{stats["ignored"]["mean"]:+.4f} logit. Their ignored-to-selected ratio was {rendered}.')
        lines+=["",msg+f" [Report](../outputs/phase25/scig/{RUNS[mode][0]}/report.json)"]
    lines.append(END)
    old=DOC.read_text(encoding="utf8")
    section="\n".join(lines)
    if START in old:
        before,rest=old.split(START,1)
        _,after=rest.split(END,1)
        new=before+section+after
    else:
        new=old.replace("## Preparation",section+"\n\n## Preparation",1)
    if new!=old:
        DOC.write_text(new,encoding="utf8")


def save(state):
    tmp=STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state,indent=2)+"\n",encoding="utf8")
    tmp.replace(STATE)
    render(state)


def remote_state(mode):
    slug="khangkxcp/"+RUNS[mode][1]
    _,message=invoke("kaggle","kernels","status",slug)
    if "KernelWorkerStatus." in message:
        return message.split("KernelWorkerStatus.",1)[1].split('"',1)[0].strip().lower()
    record(mode,"status_retry",message.strip())
    return None


def fetch(mode):
    path,slug=RUNS[mode]
    root=OUT/path
    ref="khangkxcp/"+slug
    if mode=="trace":
        download=subprocess.run(["kaggle","kernels","output",ref,"-p",str(root/"raw"),"--quiet"],
                                capture_output=True,encoding="utf8",errors="replace",timeout=900)
        code,message=download.returncode,download.stdout+download.stderr
    else:
        code,message=invoke("kaggle","kernels","output",ref,"-p",str(root/"raw"),"--quiet")
    if code or not (root/"raw/runtime.json").is_file():
        record(mode,"output_retry",message.strip())
        return "complete"
    _,logs=invoke("kaggle","kernels","logs",ref)
    (root/"run.log").write_text(logs,encoding="utf8")
    analysis=({"selector_recovery":["phase25.selector_report"],"trace":["phase25.trace_stream"],
               "cue_content":["phase25.cue_report"],"circuit":["phase25.circuit_report"],
               "circuit_early":["phase25.early_circuit_report"],
               "confirmation":["phase25.confirm_report"],"transfer":["phase25.transfer_report"],
               "preservation":["phase25.preservation_report"]}
              .get(mode,["phase25.report",mode]))
    result=subprocess.run([sys.executable,"-m",*analysis],capture_output=True,
                          encoding="utf8",errors="replace")
    state="verified" if result.returncode==0 else "report_error"
    record(mode,state,(result.stdout+result.stderr).strip())
    if mode=="confirmation" and state=="verified":
        atlas=subprocess.run([sys.executable,"-m","phase25.pathway_atlas"],capture_output=True,
                             encoding="utf8",errors="replace")
        if atlas.returncode:
            record(mode,"atlas_error",(atlas.stdout+atlas.stderr).strip())
    return state


def launch_discovery(state):
    prerequisites=("integrity","calibration")
    if any(state[x] in ("error","failed","cancelled","report_error") for x in prerequisites):
        return "gate_closed"
    if not all(state[x]=="verified" for x in prerequisites):
        return "waiting_for_gates"
    if not all(read(OUT/RUNS[x][0]/"report.json")["gate"]["passed"] for x in prerequisites):
        record("discovery","gate_closed","A prerequisite fell below the locked gate.")
        return "gate_closed"
    result=subprocess.run([sys.executable,"-m","phase25.prepare","discovery"],capture_output=True,
                          encoding="utf8",errors="replace")
    if result.returncode:
        record("discovery","report_error",(result.stdout+result.stderr).strip())
        return "report_error"
    path=OUT/RUNS["discovery"][0]/"kaggle"
    _,message=invoke("kaggle","kernels","push","-p",str(path),"--accelerator","NvidiaTeslaT4")
    record("discovery","push",message.strip())
    return "submitted" if "successfully pushed" in message else "waiting_for_gates"


def launch_followup(state,mode):
    prerequisite,gate,prepare,analysis=FOLLOWUPS[mode]
    if mode=="confirmation":
        screens=("circuit_early","circuit")
        pending={"submitted","queued","running","complete","waiting_for_gates"}
        if any(state[name] in pending for name in screens):
            return "waiting_for_gates"
        qualified=[name for name in screens if state[name]=="verified" and
                   read(OUT/RUNS[name][0]/"report.json")["gate"]["screen"]]
        if not qualified:
            return "gate_closed"
        prerequisite=qualified[0]
    upstream=state[prerequisite]
    if upstream in ("error","failed","cancelled","report_error","gate_closed"):
        return "gate_closed"
    if upstream!="verified":
        return "waiting_for_gates"
    if gate and not read(OUT/RUNS[prerequisite][0]/"report.json")["gate"][gate]:
        record(mode,"gate_closed",f"The locked {prerequisite} gate did not pass.")
        return "gate_closed"
    target=OUT/RUNS[mode][0]
    if mode=="circuit_early" and not any(x.endswith("/cue") for x in
            read(OUT/RUNS["cue_content"][0]/"report.json")["gate"]["passing"]):
        return "gate_closed"
    if not (target/"kaggle/kernel-metadata.json").exists():
        flags=["--early"] if mode=="circuit_early" else []
        result=subprocess.run([sys.executable,"-m",prepare,*flags],capture_output=True,
                              encoding="utf8",errors="replace")
        if result.returncode:
            record(mode,"report_error",(result.stdout+result.stderr).strip())
            return "report_error"
    _,message=invoke("kaggle","kernels","push","-p",str(target/"kaggle"),"--accelerator","NvidiaTeslaT4")
    record(mode,"push",message.strip())
    if "successfully pushed" in message:
        from importlib import import_module
        import_module(analysis).render("submitted to Kaggle")
        return "submitted"
    return "waiting_for_gates"


def main():
    os.environ["PYTHONIOENCODING"]="utf-8"
    state=read(STATE) if STATE.exists() else dict(integrity="submitted",calibration="submitted",
                                                   discovery="waiting_for_gates")
    for mode in ("selector_recovery","trace"):
        if (OUT/RUNS[mode][0]/"plan.json").exists():
            state.setdefault(mode,"submitted")
    if "trace" in state:
        for mode in FOLLOWUPS:
            state.setdefault(mode,"waiting_for_gates")
    active={"submitted","queued","running","complete","waiting_for_gates"}
    save(state)
    while any(v in active for v in state.values()):
        for mode,before in list(state.items()):
            if before not in active:
                continue
            try:
                if before=="waiting_for_gates":
                    state[mode]=launch_followup(state,mode) if mode in FOLLOWUPS else launch_discovery(state)
                elif before=="complete":
                    state[mode]=fetch(mode)
                else:
                    now=remote_state(mode)
                    if now and now!=before:
                        state[mode]=now
                        record(mode,now)
                if state[mode]!=before:
                    save(state)
            except subprocess.TimeoutExpired:
                record(mode,"timeout","Retrying on the next monitor cycle.")
        if any(v in active for v in state.values()):
            time.sleep(40)


if __name__=="__main__":
    main()
