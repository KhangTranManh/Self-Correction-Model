"""Split the frozen 27C Kaggle package and verify its recombined scores."""
import argparse
import base64
import json
from pathlib import Path
import re
import zlib

from phase24.edges_report import archive
from phase24.prepare import check, digest, package, read, verify_sums
from phase25.prepare import freeze
from . import batch_discovery, run_arbitration

ROOT=run_arbitration.OUT/"27c"
SHARDS=("first","second")


def shard(name):
    return ROOT.parent/f"27c-{name}"


def prepare():
    old=read(ROOT/"plan.json")
    prompts=read(ROOT/"prompts.json")
    bundle=(ROOT/"kaggle/pilot_gpu.py").read_text(encoding="utf8")
    blob=re.search(r"b64decode\('([^']+)'\)",bundle)[1]
    source=json.loads(zlib.decompress(base64.b64decode(blob)))["score.py"]
    n=len(old["groups"])
    check(n==32,"frozen competition roster")
    for i,name in enumerate(SHARDS):
        range_start,range_end=i*16,(i+1)*16
        groups=old["groups"][range_start:range_end]
        rows=[]
        for group in groups:
            remapped={}
            for arm,j in group["rows"].items():
                remapped[arm]=len(rows)
                rows.append(prompts[j])
            group["rows"]=remapped
        plan=dict(old,groups=groups,original_plan=digest(ROOT/"plan.json"),shard=name,
                  original_range=[range_start,range_end])
        package(shard(name),rows,plan,source,f"Phase 27 Competition {name.title()}")


def merge():
    original=read(ROOT/"plan.json")
    original_rows=read(ROOT/"prompts.json")
    combined=[]
    summaries=[]
    parity=[]
    for i,name in enumerate(SHARDS):
        path=shard(name)
        plan,runtime,raw=archive(path)
        start,end=i*16,(i+1)*16
        check(plan["original_plan"]==digest(ROOT/"plan.json") and plan["original_range"]==[start,end]
              and len(raw)==runtime["groups"]==16,"verified shard range")
        prompts=read(path/"prompts.json")
        for j,(g,record) in enumerate(zip(plan["groups"],raw)):
            ref=original["groups"][start+j]
            check(g["original"]==ref["original"] and record["index"]==j and set(record["native"])==set(ref["rows"]),
                  "frozen original and record identity")
            check(all(prompts[g["rows"][k]]==original_rows[l] for k,l in ref["rows"].items()),"shard prompt identity")
            combined.append(dict(record,index=start+j))
        audit=read(path/"raw/batch-audit.json")
        summaries.append(runtime)
        parity.append(dict(audit,shard=name,runtime=digest(path/"raw/runtime.json"),scores=digest(path/"raw/scores.jsonl")))
    check(summaries[0]["weights"]==summaries[1]["weights"],"same frozen checkpoint on both shards")
    raw=ROOT/"raw"
    raw.mkdir(exist_ok=True)
    (raw/"scores.jsonl").write_text("".join(json.dumps(row)+"\n" for row in combined),encoding="utf8")
    freeze(raw/"runtime.json",dict(plan=digest(ROOT/"plan.json"),scores=digest(raw/"scores.jsonl"),
                                    weights=summaries[0]["weights"],groups=len(combined),dtype="float16",
                                    gpu=[r["gpu"] for r in summaries],source_shards=parity))
    freeze(raw/"batch-audit.json",dict(shards=parity))
    run_arbitration.analyze("competition")
    with (ROOT/"SHA256SUMS").open("a",encoding="utf8") as stream:
        stream.write(f"{digest(raw/'batch-audit.json')}  raw/batch-audit.json\n")
    verify_sums(ROOT)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","merge"))
    {"prepare":prepare,"merge":merge}[p.parse_args().action]()
