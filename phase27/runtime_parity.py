"""Check archived 27B candidate scores on the Colab runtime."""
import argparse
from pathlib import Path

from phase24.edges_report import archive
from phase24.prepare import check,digest,package,read,verify_sums
from phase24.run_extension import source_for
from phase25.prepare import freeze
from .run_arbitration import OUT

ROOT=OUT/"27-colab-parity"


def panel():
    old=OUT/"27b"
    source=verify_sums(old)
    frozen,_,scores=archive(old)
    previous=read(old/"prompts.json")
    rows,groups=[],[]
    for group,record in zip(frozen["groups"][:8],scores[:8]):
        cases={}
        reference={}
        for j,(name,row) in enumerate(group["rows"].items()):
            if j%19:
                continue
            cases[name]=len(rows)
            rows.append(previous[row])
            reference[name]=record["native"][name]
        groups.append(dict(original=group["original"],rows=cases,reference=reference))
    return source,rows,groups


def prepare():
    source,rows,groups=panel()
    frozen=read(OUT/"27b/plan.json")
    plan={k:frozen[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(mode="calibration",stage="27 Colab parity",source=source,groups=groups)
    package(ROOT,rows,plan,source_for("calibration"),"Phase 27 Colab Parity")


def compare(groups,raw,gpu):
    check(len(raw)==len(groups)==8,"complete runtime parity")
    deltas=[]
    parity=[]
    for g,r in zip(groups,raw):
        check(set(r["native"])==set(g["rows"]),"same runtime parity panel")
        for name,z in r["native"].items():
            prior=g["reference"][name]
            deltas.append(max(abs(a-b) for a,b in zip(z["logits"],prior["logits"])))
            parity.append(z["top_candidate"]==prior["top_candidate"] and z["tie"]==prior["tie"])
    return dict(gpu=gpu,comparisons=len(deltas),maximum_delta=max(deltas),
                choice_matches=sum(parity),passed=max(deltas)<=.02 and all(parity))


def analyze():
    plan,runtime,raw=archive(ROOT)
    check(len(raw)==runtime["groups"],"complete runtime parity run")
    report=compare(plan["groups"],raw,runtime["gpu"])
    freeze(ROOT/"report.json",report)
    paths=("plan.json","prompts.json","raw/runtime.json","raw/scores.jsonl","report.json")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/n)}  {n}\n" for n in paths),encoding="utf8")
    verify_sums(ROOT)
    print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","analyze"))
    {"prepare":prepare,"analyze":analyze}[p.parse_args().action]()
