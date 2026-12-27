"""Resume Phase 27C from its last downloaded complete score and audit the overlap."""
import argparse
import base64
import json
from pathlib import Path
import re
import zlib

from phase24.edges_report import archive
from phase24.prepare import check, digest, package, read, verify_sums
from phase25.prepare import freeze
from . import batch_discovery, colab_workflow, continue_phase, runtime_parity, watch

ROOT=watch.OUT/"27c"
RESUME=watch.OUT/"27c-resume"
PREFIX=ROOT/"colab-partial.jsonl"


def complete_records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")]


def prepare():
    original=read(ROOT/"plan.json")
    rows=read(ROOT/"prompts.json")
    partial=complete_records(PREFIX)
    check(0<len(partial)<len(original["groups"]),"valid score checkpoint")
    for i,(g,r) in enumerate(zip(original["groups"],partial)):
        check(i==r["index"] and set(g["rows"])==set(r["native"]),"saved checkpoint group identity")
    start=len(partial)-1
    groups=original["groups"][start:]
    segment=[]
    for group in groups:
        positions={}
        for name,i in group["rows"].items():
            positions[name]=len(segment)
            segment.append(rows[i])
        group["rows"]=positions
    bundle=(ROOT/"kaggle/pilot_gpu.py").read_text(encoding="utf8")
    blob=re.search(r"b64decode\('([^']+)'\)",bundle)[1]
    scorer=json.loads(zlib.decompress(base64.b64decode(blob)))["score.py"]
    plan=dict(original,groups=groups,original_plan=digest(ROOT/"plan.json"),start=start,
              partial_sha256=digest(PREFIX))
    package(RESUME,segment,plan,scorer,"Phase 27C Colab Restart")


def overlap_audit(previous,current):
    check(set(previous)==set(current),"matching overlap prompts")
    comparisons=[(p,current[key]) for key,p in previous.items()]
    max_delta=max(abs(a-b) for p,q in comparisons for a,b in zip(p["logits"],q["logits"]))
    matches=sum(p["top_candidate"]==q["top_candidate"] and p["tie"]==q["tie"] for p,q in comparisons)
    return dict(overlap=len(comparisons),maximum_delta=max_delta,choice_matches=matches,
                passed=max_delta<=.02 and matches==len(comparisons))


def merge():
    plan,run,raw=archive(RESUME)
    original=read(ROOT/"plan.json")
    same_plan=plan["original_plan"]==digest(ROOT/"plan.json") and plan["partial_sha256"]==digest(PREFIX)
    check(same_plan and plan["weights_sha256"]==original["weights_sha256"],"resume archive integrity")
    prefix=complete_records(PREFIX)
    start=plan["start"]
    check(len(prefix)==start+1 and len(raw)==len(plan["groups"])==len(original["groups"])-start,
          "complete remaining roster")
    rows=read(RESUME/"prompts.json")
    old_rows=read(ROOT/"prompts.json")
    for i,(g,r,ref) in enumerate(zip(plan["groups"],raw,original["groups"][start:])):
        check(g["original"]==ref["original"] and i==r["index"] and set(r["native"])==set(ref["rows"]),
              "resumed group identity")
        check(all(rows[g["rows"][k]]==old_rows[j] for k,j in ref["rows"].items()),"same frozen resume prompts")
    audit=dict(overlap_audit(prefix[-1]["native"],raw[0]["native"]),saved_originals=len(prefix),
               remaining_originals=len(raw)-1,gpu=run["gpu"])
    freeze(RESUME/"overlap.json",audit)
    check(audit["passed"],f"competition overlap below integrity criterion: {audit}")
    records=prefix+[dict(record,index=start+i) for i,record in enumerate(raw) if i]
    target=ROOT/"raw"
    target.mkdir(exist_ok=True)
    (target/"scores.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records),encoding="utf8")
    freeze(target/"runtime.json",dict(plan=digest(ROOT/"plan.json"),scores=digest(target/"scores.jsonl"),
                                      weights=run["weights"],groups=len(records),dtype=run["dtype"],
                                      gpu=["Tesla T4",run["gpu"]],resume=audit))
    freeze(target/"batch-audit.json",dict(resume=audit,current=read(RESUME/"raw/batch-audit.json"),
                                         archived_prefix=digest(PREFIX),prefix_gpu="Tesla T4"))
    colab_workflow.module("phase27.batch_discovery","analyze","competition")
    verify_sums(ROOT)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","merge","run"))
    parser.add_argument("--session")
    args=parser.parse_args()
    if args.action!="run":
        {"prepare":prepare,"merge":merge}[args.action]()
        return
    check(args.session,"a Colab session is required")
    if not (RESUME/"plan.json").is_file():
        prepare()
    state=read(continue_phase.STATE)
    saved=read(RESUME/"plan.json")["start"]+1
    continue_phase.update(state,"competition",f"resuming from {saved} saved originals on {args.session}")
    colab_workflow.launch(RESUME,args.session)
    colab_workflow.wait(RESUME,args.session,state)
    merge()
    watch.update(read(watch.STATE),"competition","verified")
    continue_phase.update(state,"competition","verified")
    colab_workflow.main()


if __name__=="__main__":
    main()
