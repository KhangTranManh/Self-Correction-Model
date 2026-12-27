"""Continue frozen Phase 27 scoring on the named Colab GPU sessions."""
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from phase24.prepare import check, read, verify_sums
from . import batch_discovery, colab_bundle, continue_phase, run_confirmation, runtime_parity, watch

OUT=watch.OUT
SESSION="phase27-saa"
L4="phase27-saa-l4"


def call(*args):
    completed=subprocess.run(args,capture_output=True,encoding="utf8",errors="replace",timeout=300,
                             env={**os.environ,"PYTHONIOENCODING":"utf-8"})
    output=re.sub(r"(colab-runtime-proxy-token=)[^&\s]+",r"\1[redacted]",completed.stdout+completed.stderr)
    return completed.returncode,output


def require(*args):
    code,out=call(*args)
    check(code==0,out)
    print(out.strip(),flush=True)
    return out


def module(name,*args):
    return require(sys.executable,"-m",name,*args)


def launch(root,session):
    code,_=download(root,session,"pid",root/"colab-remote-pid")
    if code==0:
        print("Attached to",root.name,"scorer on",session,flush=True)
        return
    remote=f"/content/phase27-{root.name}"
    runner=remote+"-runner.py"
    colab_bundle.prepare(root)
    require("colab","upload","-s",session,str(root/"colab_runner.py"),runner)
    program=f"""from pathlib import Path
import subprocess,sys
root=Path({remote!r})
status=subprocess.call([sys.executable,'-u',{runner!r}])
(root/'exit-code').write_text(str(status))
sys.exit(status)
"""
    launcher=f"""import os,sys,subprocess
from pathlib import Path
root=Path({remote!r})
root.mkdir(exist_ok=True)
pid=root/'pid'
if pid.exists():
    print('Already launched',pid.read_text())
else:
    with (root/'run.log').open('ab',buffering=0) as log:
        job=subprocess.Popen([sys.executable,'-u','-c',{program!r}],stdout=log,stderr=subprocess.STDOUT,
                             start_new_session=True,env={{**os.environ,'PYTHONUNBUFFERED':'1'}})
    pid.write_text(str(job.pid))
    print('Started',job.pid)
"""
    path=root/"colab_launch.py"
    path.write_text(launcher,encoding="utf8")
    require("colab","exec","-s",session,"-f",str(path),"--timeout","45")


def download(root,session,filename,destination):
    return call("colab","download","-s",session,f"/content/phase27-{root.name}/{filename}",str(destination))


def active_sessions():
    code,out=call("colab","sessions")
    check(code==0,out)
    return {name for name in (SESSION,L4) if f"[{name}]" in out}


def allocate(gpu,name):
    code,out=call("colab","new","-s",name,"--gpu",gpu)
    print(out.strip(),flush=True)
    return name in active_sessions() if code==0 else False


def confirmation_session(root):
    active=active_sessions()
    for name in (L4,SESSION):
        if name not in active:
            continue
        code,_=download(root,name,"pid",root/"colab-remote-pid")
        if code==0:
            return name
    if L4 in active:
        return L4
    if SESSION in active:
        return SESSION
    if allocate("L4",L4):
        return L4
    check(allocate("T4",SESSION),"Colab refused both L4 and T4 for independent confirmation")
    return SESSION


def collect_controls(state):
    name="controls"
    root,slug,analysis=continue_phase.JOBS[name]
    if state.get(name)=="verified":
        return
    if (root/"SHA256SUMS").is_file():
        verify_sums(root)
        continue_phase.update(state,name,"verified")
        return
    _,out=call("kaggle","kernels","status",slug)
    if "KernelWorkerStatus.COMPLETE" in out:
        continue_phase.archive_job(name,root,analysis,slug,state)
    elif any(f"KernelWorkerStatus.{s}" in out for s in ("ERROR","CANCELLED","FAILED")):
        continue_phase.update(state,name,"needs Colab retry")


def wait(root,session,state):
    marker=root/"colab-exit-code"
    log=root/"colab-live.log"
    missing=0
    while True:
        status,_=download(root,session,"exit-code",marker)
        log_status,_=download(root,session,"run.log",log)
        if log_status:
            missing+=1
            if missing>=2:
                code,sessions=call("colab","sessions")
                if code==0:
                    check(f"[{session}]" in sessions,
                          f"Colab released {session} before {root.name} finished. Local progress is in {root}.")
        else:
            missing=0
            partial=root/"colab-progress.jsonl"
            staged=root/"colab-progress.tmp"
            if download(root,session,"raw/scores.jsonl",staged)[0]==0:
                staged.replace(partial)
        if log.is_file():
            lines=[s for s in log.read_text(encoding="utf8",errors="replace").splitlines()
                   if any(w in s for w in ("Verified ","Fetching frozen weights","Traceback","Error:"))]
            if lines:
                print(root.name,lines[-1],flush=True)
        collect_controls(state)
        if status==0 and marker.is_file():
            check(marker.read_text().strip()=="0",f"Colab scorer failed: {log}")
            break
        time.sleep(60)
    raw=root/"raw"
    raw.mkdir(exist_ok=True)
    wanted=("runtime.json","scores.jsonl") if root==runtime_parity.ROOT else (
        "runtime.json","scores.jsonl","batch-audit.json")
    for name in wanted:
        for attempt in range(3):
            code,out=download(root,session,"raw/"+name,raw/name)
            if code==0:
                break
            if attempt<2:
                time.sleep(5*(attempt+1))
        check(code==0 and (raw/name).is_file(),out)


def main():
    state=read(continue_phase.STATE) if continue_phase.STATE.exists() else {}
    if (run_mechanism_root:=continue_phase.JOBS["mechanism"][0]).is_dir() and (run_mechanism_root/"SHA256SUMS").exists():
        verify_sums(run_mechanism_root)
        continue_phase.update(state,"mechanism","verified")
    for key in ("competition-first","competition-second"):
        continue_phase.update(state,key,"superseded by the single Colab package")
    root=OUT/"27c"
    if not (root/"SHA256SUMS").exists():
        check(SESSION in active_sessions(),"The Phase 27C Colab session expired before its complete archive was copied.")
        continue_phase.update(state,"competition","running on Colab T4")
        wait(root,SESSION,state)
        module("phase27.batch_discovery","analyze","competition")
    verify_sums(root)
    watch.update(read(watch.STATE),"competition","verified")
    continue_phase.update(state,"competition","verified")
    parity=runtime_parity.ROOT
    if not (parity/"SHA256SUMS").is_file():
        if not (parity/"plan.json").is_file():
            module("phase27.runtime_parity","prepare")
        active=active_sessions()
        parity_session=L4 if L4 in active else SESSION
        if not active:
            check(allocate("T4",SESSION),"Colab refused the T4 runtime replay")
        launch(parity,parity_session)
        wait(parity,parity_session,state)
        module("phase27.runtime_parity","analyze")
    verify_sums(parity)
    print("Cross-runtime parity",read(parity/"report.json"),flush=True)
    collect_controls(state)
    main_contrasts,pairs=run_confirmation.decision()
    if not main_contrasts and not pairs:
        continue_phase.update(state,"confirmation","gate closed")
        if SESSION in active_sessions():
            require("colab","stop","-s",SESSION)
        return
    confirmation=run_confirmation.ROOT
    if not (confirmation/"SHA256SUMS").is_file():
        if not (confirmation/"plan.json").is_file():
            module("phase27.run_confirmation","prepare")
        active=confirmation_session(confirmation)
        continue_phase.update(state,"confirmation",f"running on Colab {'L4' if active==L4 else 'T4'}")
        launch(confirmation,active)
        wait(confirmation,active,state)
        module("phase27.run_confirmation","analyze")
    verify_sums(confirmation)
    for active in active_sessions():
        code,_=download(confirmation,active,"pid",confirmation/"colab-remote-pid")
        if code==0:
            require("colab","stop","-s",active)
    continue_phase.update(state,"confirmation","verified")
    collect_controls(state)
    mechanism=read(continue_phase.JOBS["mechanism"][0]/"report.json")
    report=read(confirmation/"report.json")
    if not mechanism["qualified"]:
        decision="27G stayed closed because the attribute intervention did not pass the matched-noise gate."
    elif not report["additive_gate"]:
        decision="27G stayed closed because the independent prediction gate fell below criterion."
    else:
        decision="27G remained optional. This phase measured the qualified endpoints on a synthetic lookup task."
    continue_phase.update(state,"preservation",decision)


if __name__=="__main__":
    main()
