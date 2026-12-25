"""Prepare the passed R25-1 roster for the all-depth R25-2 trace."""
import json
from pathlib import Path

from phase24.edges_report import archive
from phase24.prepare import check,digest,package,read,verify_sums
from phase24.run_extension import source_for
from .prepare import OUT,freeze
from .run_selector import ROOT as DISCOVERY

ROOT=OUT/"r25-2"
REF="khangkxcp/phase-25-r25-2-source-trace"
TITLE="Phase 25 R25-2 Source Trace"
CELLS=("base","x_remap","y_remap","both")
SLOTS=("query","first_cue","last_cue","x_key","y_key","x_value","y_value")
SCAN=tuple(range(9,21))


def scorer():
    helpers=Path(__file__).with_name("trace_gpu.py").read_text()
    code=source_for("core").replace("def main():",helpers+"\n\ndef main():")
    start=code.index("    with torch.inference_mode()",code.index("def main():"))
    end=code.index("    audit=",start)
    prefix="""
    from contextlib import ExitStack
    generator=torch.Generator(device="cuda").manual_seed(plan["seed"])
    projection=torch.randn(cfg.hidden_size,plan["projection_dim"],device="cuda",generator=generator)
    projection/=plan["projection_dim"]**.5
    drift=0.
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH),ExitStack() as stack:
        stream=stack.enter_context((output/"scores.jsonl").open("w"))
        files={k:stack.enter_context((output/(k+".bin")).open("wb")) for k in ("query","projected","qkv")}
        for index,(row,meta) in enumerate(zip(rows,plan["meta"])):
            payload=trace_capture(model,row,meta,projection,files,plan["head_blocks"])
            ref=torch.tensor(meta["reference"])
            current=torch.tensor(payload["native"])
            err=(ref-current).abs().max().item()
            drift=max(drift,err)
            assert err<=.02 and int(ref.argmax())==int(current.argmax()),"R25-1 candidate replay"
            print(json.dumps(dict(index=index,error=err,**payload),allow_nan=False,separators=(",",":")),file=stream)
            if (index+1)%32==0: print(f"Verified {index+1}/{len(rows)} all-layer prompts",flush=True)
"""
    code=code[:start]+prefix+code[end:]
    code=code.replace('dtype="float16", groups=len(plan["groups"]))',
                      'dtype="float16", groups=len(plan["groups"]), rows=len(rows), drift=drift, '
                      'traces={k:digest(output/(k+".bin")) for k in ("query","projected","qkv")})')
    compile(code,"score.py","exec")
    return code


def main():
    upstream=verify_sums(DISCOVERY)
    answer=read(DISCOVERY/"report.json")
    check(answer["discovery"]["gate"],"G25-1 prerequisite")
    old,_,records=archive(DISCOVERY)
    old_rows=read(DISCOVERY/"prompts.json")
    mode=answer["discovery"]["kind"]
    raw=[row for row in records if row["split"]=="discovery"]
    source=[g for g in old["groups"] if g["split"]=="discovery"]
    check(len(raw)==len(source)==96,"discovery originals")
    rows,meta,groups=[],[],[]
    for j,(g,r) in enumerate(zip(source,raw)):
        cells={}
        for a in ("X","Y"):
            indexes={}
            for cell in CELLS:
                row=old_rows[g["arms"][a]["combined"][mode][cell]]
                ref=r["native"][a]["combined"][mode][cell]["logits"]
                check(len(row["spans"]["cues"])==2 and set(row["spans"]["sources"])=={"X","Y"},"source spans")
                indexes[cell]=len(rows)
                rows.append(row)
                meta.append(dict(original=g["original"],stratum=g["stratum"],active=a,cell=cell,
                                 spans=row["spans"],reference=ref,retain_qkv=j<8))
            check(len({len(rows[idx]["input_ids"]) for idx in indexes.values()})==1,"fixed query position")
            cells[a]=indexes
        groups.append(dict(original=g["original"],stratum=g["stratum"],mode=g["mode"],cells=cells,
                           remap=g["remap"],order=g["order"],cue_first=g["cue_first"],fold=(j//8)%4))
    check(len(rows)==768 and len({x["prompt_hash"] for x in rows})==768,"distinct trace panel")
    plan={k:old[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="R25-2 all-depth source trace",groups=groups,meta=meta,upstream=upstream,
                head_blocks=SCAN,slots=SLOTS,seed=251250,projection_dim=128,mode="trace",
                report_sha256=digest(Path(__file__).with_name("trace_report.py")),
                landmarks="First two consecutive states with |effect| >=0.10 and 95% CI excluding 0 for ignored and D; "
                          "then peak |D|; then strongest B28–32 loss of selected-source influence. "
                          "One block per distinct landmark. Layer intervals are descriptive.",
                heads_rank="Absolute mean change of fixed-scale head write in the source remap effect "
                           "when its physical source changes from ignored to selected.",
                storage="Full query states all depth, 128-dimensional fixed projection at seven positions all depth, "
                        "raw packed QKV at seven positions for B9–20 on the first original of each stratum, "
                        "and full query-to-source attention/OV summaries on all originals.")
    package(ROOT,rows,plan,scorer(),TITLE)
    freeze(ROOT/"manifest.json",dict(discovery=upstream,groups=groups,rows=[r["prompt_hash"] for r in rows],slots=SLOTS))
    (ROOT/"decision_log.md").write_text("# R25-2 trace lock\n\n"+json.dumps(
        {k:plan[k] for k in ("landmarks","heads_rank","storage")},indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
