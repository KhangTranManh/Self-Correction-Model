"""Collect each Kaggle result and launch the next frozen Phase 24 package."""
from datetime import datetime, timezone
import json
import subprocess
import sys
import time

from .run_extension import MODES as BASE_MODES, OUT, read
from .composition_followup import MODES as COMPOSITION_MODES
from .extension_status import render

MODES = BASE_MODES | COMPOSITION_MODES
MODES["reverse-route"] = ("r24-3/reverse-route", "Phase 24 Reverse Route")
MODES["p0-validity"] = ("p0-strength-validity", "Phase 24 P0 Strength Validity")
MODES["p0-retry"] = ("p0-validity-retry", "Phase 24 P0 Explicit Selector")
MODES["p0-split"] = ("p0-split-rules", "Phase 24 P0 Split Rules")
MODES["p0-binding"] = ("p0-source-binding", "Phase 24 P0 Source Binding")


def folder(mode):
    return OUT/MODES[mode][0]


def record(mode, message):
    entry=dict(time=datetime.now(timezone.utc).isoformat(),mode=mode,message=message)
    with (OUT/"extension-attempts.jsonl").open("a",encoding="utf8") as stream:
        print(json.dumps(entry),file=stream)
    print(mode,message,flush=True)


def invoke(*args):
    result=subprocess.run(args,capture_output=True,encoding="utf8",errors="replace",timeout=55)
    return result.returncode,result.stdout+result.stderr


def ref(mode):
    return "khangkxcp/"+MODES[mode][1].lower().replace(" ","-")


def status(mode):
    code,message=invoke("kaggle","kernels","status",ref(mode))
    if "KernelWorkerStatus." in message:
        return message.split("KernelWorkerStatus.",1)[1].split('"',1)[0].strip()
    if "404" in message or "not found" in message.lower():
        return "UNSUBMITTED"
    if code:
        record(mode,message.strip())
    return "UNKNOWN"


def prepare_generalization():
    target=folder("generalization")
    if (target/"plan.json").exists():
        return True
    result=read(folder("calibration")/"report.json")["calibration"]
    if not any(v["pass"] for v in result.values()):
        return False
    code,message=invoke(sys.executable,"-m","phase24.run_extension","generalization")
    record("generalization",message.strip())
    if code:
        raise RuntimeError("Could not freeze generalization")
    return True


def main():
    modes={"calibration":"submitted","core":"submitted","preservation":"ready"}
    saved=OUT/"extension-status.json"
    if saved.exists():
        modes.update(read(saved))
    if (folder("composition-calibration")/"plan.json").exists():
        modes.setdefault("composition-calibration","ready")
    if (folder("reverse-route")/"plan.json").exists():
        modes.setdefault("reverse-route","submitted")
    if (folder("p0-validity")/"plan.json").exists():
        modes.setdefault("p0-validity","submitted")
    if (folder("p0-retry")/"plan.json").exists():
        modes.setdefault("p0-retry","submitted")
    if (folder("p0-split")/"plan.json").exists():
        modes.setdefault("p0-split","submitted")
    if (folder("p0-binding")/"plan.json").exists():
        modes.setdefault("p0-binding","submitted")
    observed={}
    while any(value in {"ready","submitted"} for value in modes.values()):
        for mode,state in list(modes.items()):
            try:
                if state=="ready":
                    code,message=invoke("kaggle","kernels","push","-p",str(folder(mode)/"kaggle"),
                                        "--accelerator","NvidiaTeslaT4")
                    if "successfully pushed" in message:
                        modes[mode]="submitted"
                        record(mode,message.strip())
                    elif "Maximum batch GPU session" not in message:
                        record(mode,message.strip() or f"push returned {code}")
                    continue
                if state!="submitted":
                    continue
                remote=status(mode)
                if remote!=observed.get(mode):
                    record(mode,remote)
                    observed[mode]=remote
                if remote in ("ERROR","FAILED","CANCELLED"):
                    modes[mode]="failed"
                    continue
                if remote!="COMPLETE":
                    continue
                root=folder(mode)
                code,message=invoke("kaggle","kernels","output",ref(mode),"-p",str(root/"raw"),"--quiet")
                if code or not (root/"raw/runtime.json").exists():
                    record(mode,message.strip() or "outputs pending")
                    continue
                _,logs=invoke("kaggle","kernels","logs",ref(mode))
                (root/"run.log").write_text(logs,encoding="utf8")
                # Original-cluster bootstrap can run for several minutes on the workstation.
                if mode=="reverse-route":
                    analysis=["phase24.reverse_route","analyze"]
                elif mode=="p0-validity":
                    analysis=["phase24.validity_report"]
                elif mode=="p0-retry":
                    analysis=["phase24.validity_retry","analyze"]
                elif mode=="p0-split":
                    analysis=["phase24.split_rule_report"]
                elif mode=="p0-binding":
                    analysis=["phase24.binding_report"]
                elif mode in COMPOSITION_MODES:
                    analysis=["phase24.composition_followup","analyze",mode]
                else:
                    analysis=["phase24.extension_report",mode]
                report=subprocess.run([sys.executable,"-m",*analysis],capture_output=True,
                                      encoding="utf8",errors="replace")
                record(mode,(report.stdout+report.stderr).strip())
                if report.returncode:
                    modes[mode]="report_error"
                    continue
                modes[mode]="verified"
                if mode=="calibration" and "generalization" not in modes:
                    modes["generalization"]="ready" if prepare_generalization() else "calibration_failed"
                if mode=="composition-calibration":
                    followup="composition-confirmation"
                    result=read(root/"report.json")["calibration"]["composition"]
                    if result["pass"]:
                        code,message=invoke(sys.executable,"-m","phase24.composition_followup","prepare",followup)
                        record(followup,message.strip())
                        modes[followup]="report_error" if code else "ready"
                    else:
                        modes[followup]="calibration_failed"
            except subprocess.TimeoutExpired:
                record(mode,"Temporary command timeout")
        temp=saved.with_suffix(".tmp")
        temp.write_text(json.dumps(modes,indent=2)+"\n")
        temp.replace(saved)
        render()
        if any(value in {"ready","submitted"} for value in modes.values()):
            time.sleep(40)


if __name__=="__main__":
    main()
