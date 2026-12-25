"""Freeze a receiver circuit screen after the causal cue gate."""
import argparse
import json
from pathlib import Path

from phase24.prepare import check,digest,package,read,verify_sums
from phase24.run_scan import OUT as P24_SCAN
from .prepare import OUT,freeze
from .run_cue import ROOT as CUE,scorer as cue_source
from .run_trace import ROOT as TRACE

ROOT=OUT/"r25-3/circuit"
TITLE="Phase 25 R25-3 Circuit"
REF="khangkxcp/phase-25-r25-3-circuit"
EARLY=OUT/"r25-3/early-circuit"
EARLY_TITLE="Phase 25 R25-3 Early Circuit"


def scorer():
    helpers=Path(__file__).with_name("circuit_gpu.py").read_text()
    code=cue_source().replace("def main():",helpers+"\n\ndef main():")
    start=code.index('    blocks=plan["blocks"]',code.index("def main():"))
    end=code.index("    audit=",start)
    main="""
    b=plan["boundary"]
    max_drift=0.
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH),(output/"scores.jsonl").open("w") as stream:
        for index,g in enumerate(plan["groups"]):
            saved={}
            for a,pair in g["cells"].items():
                for cell,j in pair.items():
                    item=capture_boundaries(model,rows[j],[b])
                    z=item[1][rows[j]["candidates"]]
                    truth=plan["meta"][j].get("reference")
                    if truth is not None:
                        previous=torch.tensor(truth,device=z.device)
                        max_drift=max(max_drift,(z-previous).abs().max().item())
                        assert max_drift<=.02 and int(z.argmax())==int(previous.argmax())
                    saved[a,cell]=item
            output_rows={}
            for a,other in (("X","Y"),("Y","X")):
                evaluated={}
                for k,j in g["cells"][a].items():
                    evaluated[k]=circuit_trial(model,saved[a,k],saved[other,k],b,plan["route"],
                                               plan["meta"][j],rows[j]["candidates"],plan["candidates"],
                                               plan["seed"]+index*11,index==0)
                output_rows[a]=evaluated
            print(json.dumps(dict(index=index,results=output_rows),allow_nan=False),file=stream)
            stream.flush()
            if (index+1)%8==0: print(f"Verified {index+1}/{len(plan['groups'])} circuit originals",flush=True)
"""
    script=code[:start]+main+code[end:]
    compile(script,"score.py","exec")
    return script


def prepare(early=False):
    cue=verify_sums(CUE)
    trace=verify_sums(TRACE)
    d=read(CUE/"report.json")
    check(d["gate"]["passed"],"G25-2 prerequisite")
    ranking=read(TRACE/"report.json")["heads"]
    if early:
        cues=[name for name in d["gate"]["passing"] if name.endswith("/cue")]
        check(bool(cues),"passing cue-token sender")
        winner=min(cues,key=lambda name:int(name.split("/")[0][1:]))
    else:
        winner=max(d["gate"]["passing"],key=lambda name:d["summary"][name]["metrics"]["beyond_noise"]["mean"])
    left,route=winner.split("/")
    b=int(left[1:])
    downstream=[r for r in ranking if r["block"]>b]
    candidates=[]
    if early:
        check(bool(downstream),"traced heads downstream of the cue")
        head=downstream[0]
        candidates.append(dict(block=head["block"],head=head["head"],role="discovery",
                               operations=["attention","mlp","head","Q","K","V"]))
        close=[r for r in downstream if r["block"]<=b+4 and r["block"]!=head["block"]]
        if close:
            r=close[0]
            candidates.append(dict(block=r["block"],head=r["head"],role="early_control",operations=["head"]))
    elif downstream:
        nearby=[r for r in downstream if r["block"]<=b+4]
        row=(nearby or downstream)[0]
        candidates.append(dict(block=row["block"],head=row["head"],role="discovery",operations=[
                               "attention","mlp","head","Q","K","V"]))
        global_head=downstream[0]
        if global_head["block"]!=row["block"]:
            candidates.append(dict(block=global_head["block"],head=global_head["head"],role="discovery",
                                   operations=["head","Q","K","V"]))
    else:
        candidates.append(dict(block=b+1,head=0,role="discovery",operations=["attention","mlp"]))
    control=32 if b>=31 or candidates[0]["block"]==31 else 31
    if not early and all(item["block"]!=control for item in candidates):
        ranks=read(P24_SCAN/"ranked_candidates.json")
        genes=ranks["p22/conflict/upstream"]["31"]["negative_neurons"][:64]
        candidates.append(dict(block=control,head=0,role="late_control",neurons=genes if control==31 else [],
                               operations=["attention","mlp","neurons"] if control==31 else ["attention","mlp"]))
    check(all(item["block"]>b for item in candidates),"acyclic receiver positions")
    previous=read(CUE/"plan.json")
    rows=read(CUE/"prompts.json")
    plan={k:previous[k] for k in ("repo","commit","revision","weights_sha256","tokenizer","groups","meta")}
    plan.update(stage="R25-3 fixed sender × receiver circuit screen",cue=cue,trace=trace,boundary=b,route=route,
                candidates=candidates,seed=253981,report_sha256=digest(Path(__file__).with_name("circuit_report.py")),
                main="Receiver necessity is the oriented difference in selector × source-remap gating between M10 "
                     "and M11. M00 is native, M01 is receiver self-clamp, M10 is sender cue transfer, and M11 holds "
                     "one receiving write or Q/K/V slice at the recipient value. Full recompute is retained elsewhere.",
                screen=("Earliest passing cue-token sender. Test the top-ranked downstream head and the best "
                        "nearby head in a distinct block as a control." if early else
                        "The highest ranked downstream head within four blocks, plus the highest ranked downstream "
                        "head if it is in a distinct block. B31/B32 is a separate late control."),
                gates=dict(material=.02,draws=10000))
    root,title=(EARLY,EARLY_TITLE) if early else (ROOT,TITLE)
    package(root,rows,plan,scorer(),title)
    freeze(root/"manifest.json",dict(groups=plan["groups"],boundary=b,route=route,candidates=candidates,
                                    prompts=[r["prompt_hash"] for r in rows]))
    (root/"decision_log.md").write_text("# R25-3 receiver lock\n\n"+json.dumps(
        {k:plan[k] for k in ("boundary","route","candidates","main","gates")},indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--early",action="store_true")
    prepare(parser.parse_args().early)
