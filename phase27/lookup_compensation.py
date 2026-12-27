"""Patch components whose discovery contribution opposed the position gap."""
import argparse
from pathlib import Path

from phase24.prepare import check, digest, package, read, verify_sums
from . import lookup_components as base
from .colab_workflow import download, launch, require, wait
from .continue_phase import STATE
from .run_arbitration import OUT

ROOT=OUT/"27-lookup-compensation"
PARENT=base.ROOT
SESSION="phase27-components-negative-t4"


def prepare():
    parent=verify_sums(PARENT)
    plan=read(PARENT/"plan.json")
    rows=read(PARENT/"prompts.json")
    ranking=read(PARENT/"raw/component-lock.json")["rank"]
    ids=sorted(range(1024),key=lambda j:(ranking[j],j))[:1]+sorted(range(1024,1056),key=lambda j:(ranking[j],j))[:3]
    code=base.scorer()
    start=code.index("                selection=(sorted")
    end=code.index("                (output/",start)
    code=code[:start]+"""                selection=plan["negative_shortlist"]
                assert selection==(sorted(range(1024),key=lambda j:(rank[j],j))[:1]
                                   +sorted(range(1024,1056),key=lambda j:(rank[j],j))[:3])
"""+code[end:]
    compile(code,"score.py","exec")
    plan.update(stage="27 lookup compensation",head_count=1,mlp_count=3,parent_hash=parent,
                negative_shortlist=ids,supplement_sha256=digest(Path(__file__)),
                rank="largest negative first-minus-last contribution on the locked discovery errors",
                compensation_gate="Last-position margin gain <=-0.02 over matched noise, adjusted interval <0, "
                                  "reverse mean >0 when replacing the compensating late-position output")
    package(ROOT,rows,plan,code,"Phase 27 Lookup Compensation")


def analyze():
    plan=read(ROOT/"plan.json")
    check(verify_sums(PARENT)==plan["parent_hash"] and digest(Path(__file__))==plan["supplement_sha256"],
          "frozen supplement and parent")
    lock=read(ROOT/"raw/component-lock.json")
    check(lock["selected"]==plan["negative_shortlist"],"opposite-direction shortlist")
    base.ROOT=ROOT
    base.analyze()


def run():
    launch(ROOT,SESSION)
    wait(ROOT,SESSION,read(STATE))
    code,out=download(ROOT,SESSION,"raw/component-lock.json",ROOT/"raw/component-lock.json")
    check(code==0,out)
    analyze()
    require("colab","stop","-s",SESSION)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","analyze","run"))
    {"prepare":prepare,"analyze":analyze,"run":run}[p.parse_args().action]()
