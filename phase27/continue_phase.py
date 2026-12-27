"""Collect the queued Phase 27 work, join 27C and launch fresh tests when eligible."""
import json
from pathlib import Path
import re
import sys
import time

from phase24.prepare import check, read, verify_sums
from . import competition_shards, run_confirmation, run_controls, run_mechanism, watch

OUT=watch.OUT
DOC=watch.DOC
STATE=OUT/"completion-state.json"
START="<!-- phase27-completion:start -->"
END="<!-- phase27-completion:end -->"
JOBS={
    "mechanism":(run_mechanism.ROOT,run_mechanism.REF,"phase27.run_mechanism"),
    "controls":(run_controls.ROOT,run_controls.REF,"phase27.run_controls"),
    **{f"competition-{s}":(competition_shards.shard(s),f"khangkxcp/phase-27-competition-{s}",None)
       for s in competition_shards.SHARDS},
    "confirmation":(run_confirmation.ROOT,run_confirmation.REF,"phase27.run_confirmation"),
}


def render(state):
    lines=[START,"## Mechanism, control and confirmation runs","",
           "| Run | Status |","| --- | --- |"]
    for name,(root,_,_) in JOBS.items():
        label=state.get(name,"waiting")
        if (root/"report.json").exists() and label=="verified":
            label=f"[Verified](../{root.as_posix()}/report.json)"
        lines.append(f"| {name} | {label} |")
    lines.extend(["",f"27C status is **{state.get('competition','waiting')}**. "
                      "The primary run uses the frozen cohort and all ten factorial pair grids."])
    for name,(root,_,_) in JOBS.items():
        if state.get(name)!="verified" or name.startswith("competition-"):
            continue
        r=read(root/"report.json")
        if name=="mechanism":
            lines.extend(["","### 27D–E attribute trace and intervention","",
                          "| Attribute / endpoint | S9 effect beyond norm-matched noise | Adjusted interval |",
                          "| --- | ---: | ---: |"])
            for key,v in r["summary"].items():
                s=v["beyond_noise"]
                lines.append(f"| {key} / {v['metric']} | {s['mean']:+.4f} | [{s['ci'][0]:+.4f}, {s['ci'][1]:+.4f}] |")
            lines.extend(["",f"Material effects passing the patch gate: {', '.join(r['qualified']) or 'none'}. "
                              f"The data comprise {r['trace_rows']} trace rows and {r['patch_rows']} patch rows.",
                          "", "[Layer traces](../outputs/phase27/saa/27d-e/trace-effects.csv) · "
                              "[Patch scores](../outputs/phase27/saa/27d-e/patch-effects.csv) · "
                              "[Effective influence terms](../outputs/phase27/saa/27d-e/effective-influence.csv)"])
        if name=="controls":
            lines.extend(["","### Nuisance, strength and stress controls","",
                          f"{r['originals']} originals and {r['roles']:,} scored prompts. These contrasts are exploratory.","",
                          "| Control | ΔP | ΔD |","| --- | ---: | ---: |"])
            for key,v in r["summary"].items():
                lines.append(f"| {key} | {v['P']['mean']:+.4f} | {v['D']['mean']:+.4f} |")
            lines.extend(["","[Case-level exploratory controls](../outputs/phase27/saa/27c-controls/control-cells.csv)"])
        if name=="confirmation":
            parity=r["parity"]
            lines.extend(["","### 27F independent confirmation","",
                          f"{r['originals']} fresh originals across both wordings. The power review requested "
                          f"{r['power']['required']} originals, with a cap of 192.","",
                          f"The runtime replay matched {parity['choice_matches']}/{parity['comparisons']} decisions "
                          f"with a maximum drift of {parity['maximum_delta']:.5f} logit on {parity['gpu']}.","",
                          "| Contrast | Observed effect | Adjusted interval | Holm p |",
                          "| --- | ---: | ---: | ---: |"])
            for key,s in r["contrasts"].items():
                lines.append(f"| {key} | {s['mean']:+.4f} | [{s['ci'][0]:+.4f}, {s['ci'][1]:+.4f}] | {s['holm_p']:.4f} |")
            lines.extend(["",f"Replicated contrasts: {', '.join(r['passed']) or 'none'}. "
                          f"The joint held-out additive-prediction gate {'passed' if r['additive_gate'] else 'fell below criterion'}.",
                          "", "| Endpoint | Model | MAE | RMSE | Mean bias | Sign agreement |",
                          "| --- | --- | ---: | ---: | ---: | ---: |"])
            for endpoint, models in r["prediction_metrics"].items():
                for model, metrics in models.items():
                    lines.append(f"| {endpoint} | {model} | {metrics['mae']:.4f} | {metrics['rmse']:.4f} | "
                                 f"{metrics['mean_bias']:+.4f} | {metrics['sign_agreement']:.1%} |")
            lines.extend(["","| Endpoint | Model | MAE gain over nuisance | Adjusted interval | Holm p |",
                          "| --- | --- | ---: | ---: | ---: |"])
            for endpoint,models in r["prediction_comparisons"].items():
                for model,s in models.items():
                    lines.append(f"| {endpoint} | {model} | {s['mean']:+.4f} | "
                                 f"[{s['ci'][0]:+.4f}, {s['ci'][1]:+.4f}] | {s['holm_p']:.4f} |")
            lines.extend(["", "[Held-out predictions](../outputs/phase27/saa/27f/predictions.csv)"])
    if "preservation" in state:
        lines.extend(["",state["preservation"]])
    lines.append(END)
    text=DOC.read_text(encoding="utf8")
    head,tail=text.split(START,1)
    DOC.write_text(head+"\n".join(lines)+tail.split(END,1)[1],encoding="utf8")


def update(state,name,value):
    if state.get(name)==value:
        return
    state[name]=value
    temp=STATE.with_suffix(".tmp")
    temp.write_text(json.dumps(state,indent=2)+"\n",encoding="utf8")
    temp.replace(STATE)
    render(state)
    print(name,value,flush=True)


def archive_job(name,root,module,slug,state):
    code,out=watch.call("kaggle","kernels","output",slug,"-p",str(root/"raw"),"--quiet")
    if code or not (root/"raw/runtime.json").is_file():
        print(out,flush=True)
        return
    if module:
        code,out=watch.call(sys.executable,"-m",module,"analyze")
        (root/"analysis.log").write_text(out,encoding="utf8")
        check(code==0,out)
        verify_sums(root)
    update(state,name,"verified")


def main():
    state=read(STATE) if STATE.is_file() else {}
    while True:
        for name,(root,slug,module) in JOBS.items():
            if state.get(name) in ("verified","gate closed"):
                continue
            if name=="confirmation" and state.get("competition")!="verified":
                continue
            if name=="confirmation" and not (root/"plan.json").is_file():
                main,pairs=run_confirmation.decision()
                if not main and not pairs:
                    update(state,name,"gate closed")
                    continue
                code,out=watch.call(sys.executable,"-m",module,"prepare")
                check(code==0,out)
            submission=root/"submission.log"
            previous=submission.read_text(encoding="utf-8-sig",errors="replace") if submission.is_file() else ""
            if "successfully pushed" not in previous:
                code,out=watch.call("kaggle","kernels","push","-p",str(root/"kaggle"),"--accelerator","NvidiaTeslaT4")
                if "Maximum batch GPU session count" in out:
                    update(state,name,"waiting for GPU slot")
                    continue
                check(code==0 and "successfully pushed" in out,out)
                submission.write_text(out,encoding="utf8")
                update(state,name,"submitted")
            _,out=watch.call("kaggle","kernels","status",slug)
            match=re.search(r"KernelWorkerStatus\.(\w+)",out)
            if not match:
                continue
            status=match[1].lower()
            update(state,name,status)
            if status=="complete":
                archive_job(name,root,module,slug,state)
            elif status in ("error","failed","cancelled","canceled","aborted"):
                _,log=watch.call("kaggle","kernels","logs",slug)
                (root/"run.log").write_text(log,encoding="utf8")
                raise RuntimeError(f"{name} {status}. See {root/'run.log'}")
        if all(state.get(f"competition-{s}")=="verified" for s in competition_shards.SHARDS):
            if state.get("competition")!="verified":
                code,out=watch.call(sys.executable,"-m","phase27.competition_shards","merge")
                check(code==0,out)
                verify_sums(competition_shards.ROOT)
                core=read(watch.STATE)
                watch.update(core,"competition","verified")
                update(state,"competition","verified")
        if all(state.get(name) in ("verified","gate closed") for name in JOBS):
            mechanic=read(run_mechanism.ROOT/"report.json")
            confirmation=read(run_confirmation.ROOT/"report.json") if state["confirmation"]=="verified" else None
            reasons=[]
            if not mechanic["qualified"]:
                reasons.append("no intervention passed the mechanism gate")
            if not confirmation or not confirmation["additive_gate"]:
                reasons.append("the held-out prediction gate fell below criterion")
            if reasons:
                update(state,"preservation","27G remained outside the intervention gate because "+" and ".join(reasons)+".")
            else:
                update(state,"preservation","27G remained optional under the specification. This run tested label preference and did not establish an answer-binding intervention.")
            return
        time.sleep(40)


if __name__=="__main__":
    main()
