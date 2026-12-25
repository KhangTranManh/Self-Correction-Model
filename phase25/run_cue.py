"""Package R25-3 selector × content interventions from R25-2 landmarks."""
import json
from pathlib import Path

from phase24.prepare import check,digest,package,read,verify_sums
from phase24.run_extension import source_for
from .prepare import OUT,freeze
from .run_trace import ROOT as TRACE,CELLS

ROOT=OUT/"r25-3/cue-content"
TITLE="Phase 25 R25-3 Cue Content"
REF="khangkxcp/phase-25-r25-3-cue-content"


def scorer():
    helpers=Path(__file__).with_name("cue_gpu.py").read_text()
    code=source_for("core").replace("def main():",helpers+"\n\ndef main():")
    start=code.index("    with torch.inference_mode()",code.index("def main():"))
    end=code.index("    audit=",start)
    script=code[:start]+"""
    blocks=plan["blocks"]
    max_drift=0.
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH),(output/"scores.jsonl").open("w") as stream:
        for index,g in enumerate(plan["groups"]):
            saved={}
            for active,items in g["cells"].items():
                for k,j in items.items():
                    data=capture_boundaries(model,rows[j],blocks)
                    opts=rows[j]["candidates"]
                    z=data[1][opts]
                    ref=torch.tensor(plan["meta"][j]["reference"],device=z.device)
                    max_drift=max(max_drift,(z-ref).abs().max().item())
                    assert max_drift<=.02 and int(z.argmax())==int(ref.argmax())
                    saved[active,k]=data
            result={}
            for a,b_label in (("X","Y"),("Y","X")):
                cells=[]
                for b in blocks:
                    outcomes={}
                    for k,j in g["cells"][a].items():
                        meta=plan["meta"][j]
                        seed=plan["seed"]+index*11+b
                        outcomes[k]=trial(model,saved[a,k],saved[b_label,k],b,meta,
                                          rows[j]["candidates"],seed)
                    j=g["cells"][a]["base"]
                    opts=rows[j]["candidates"]
                    tests={label:trial(model,saved[a,"base"],saved[a,label.lower()+"_remap"],b,
                                       plan["meta"][j],opts,plan["seed"]+index*11+b,content=label)
                           for label in ("X","Y")}
                    cells.append(dict(boundary=b,cue=outcomes,content=tests))
                result[a]=cells
            print(json.dumps(dict(index=index,results=result),allow_nan=False),file=stream)
            stream.flush()
            if (index+1)%8==0: print(f"Verified {index+1}/{len(plan['groups'])} cue-content originals",flush=True)
"""+code[end:]
    script=script.replace('dtype="float16", groups=len(plan["groups"]))',
                          'dtype="float16", groups=len(plan["groups"]), drift=max_drift)')
    compile(script,"score.py","exec")
    return script


def main():
    trace_hash=verify_sums(TRACE)
    report=read(TRACE/"report.json")
    landmarks=report["landmarks"]
    blocks=[]
    for k in ("first_D","first_ignored","peak_D","late_loss"):
        b=landmarks[k]
        if b is not None and b<32 and b not in blocks:
            blocks.append(b)
    check(bool(blocks),"trace landmarks below S32")
    # The paired discovery screen uses the first six originals per stratum
    # and the distinct internal boundaries selected by the pre-locked rules.
    old=read(TRACE/"plan.json")
    reference=[]
    with (TRACE/"raw/scores.jsonl").open(encoding="utf8") as stream:
        for i,line in enumerate(stream):
            record=json.loads(line)
            check(record["index"]==i,"trace score order")
            reference.append(record["native"])
    archived=read(TRACE/"prompts.json")
    groups,rows,meta=[],[],[]
    accounted={s:0 for s in range(8)}
    for g in old["groups"]:
        s=g["stratum"]
        if accounted[s]==6:
            continue
        accounted[s]+=1
        cells={}
        for a in ("X","Y"):
            indexes={}
            for cell in CELLS:
                idx=g["cells"][a][cell]
                row=archived[idx]
                indexes[cell]=len(rows)
                rows.append(row)
                meta.append(dict(spans=row["spans"],reference=reference[idx]))
            cells[a]=indexes
        groups.append(dict(**{k:g[k] for k in ("original","stratum","mode","remap")},cells=cells))
    check(len(groups)==48 and len(rows)==384,"stratified causal screen")
    plan={k:old[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="R25-3 cue/content factorial",trace_hash=trace_hash,blocks=blocks,groups=groups,
                meta=meta,seed=253712,report_sha256=digest(Path(__file__).with_name("cue_report.py")),
                primary="Swap both cue-token residuals or only the query between opposite selectors "
                        "while holding the physical tables fixed. The ignored-source gain minus selected-source gain, "
                        "divided by two, is the oriented selector × remap effect. Report both directions separately.",
                controls="Exact native replay, full opposite-state positive control, pre-cue negative control, "
                         "same-norm orthogonal noise, recipient restoration, and independent content value transfer.",
                gates=dict(material=.1,draws=10000))
    package(ROOT,rows,plan,scorer(),TITLE)
    freeze(ROOT/"manifest.json",dict(groups=groups,blocks=blocks,trace=trace_hash,
                                    prompts=[r["prompt_hash"] for r in rows]))
    (ROOT/"decision_log.md").write_text("# R25-3 causal screen\n\n"+json.dumps(
        {k:plan[k] for k in ("blocks","primary","controls","gates")},indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
