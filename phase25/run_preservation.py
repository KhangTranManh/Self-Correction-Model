"""Lock the label-only receiver policy after the transfer calibration."""
import json
from pathlib import Path

from phase23.pilot import Tokenizer
from phase24.prepare import TOKENIZER,check,digest,package,read,verify_sums
from .prepare import OUT,freeze
from .preservation_design import N,build
from .run_circuit import scorer as circuit_source
from .run_confirm import ROOT as CONFIRM
from .run_transfer import ROOT as TRANSFER

ROOT=OUT/"r25-5/preservation"
TITLE="Phase 25 R25-5 Preservation"
REF="khangkxcp/phase-25-r25-5-preservation"


def scorer():
    source=Path(__file__).with_name("preservation_gpu.py").read_text()
    code=circuit_source().replace("def main():",source+"\n\ndef main():")
    start=code.index('    b=plan["boundary"]',code.index("def main():"))
    end=code.index("    audit=",start)
    code=code[:start]+"""
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH),(output/"scores.jsonl").open("w") as stream:
        for index,group in enumerate(plan["groups"]):
            cases={name:rows[j] for name,j in group["rows"].items()}
            values=evaluate_preservation(model,cases,group,plan["policy"])
            print(json.dumps(dict(index=index,**values),allow_nan=False),file=stream)
            stream.flush()
            if (index+1)%32==0: print(f"Verified {index+1}/{len(plan['groups'])} preservation cases",flush=True)
"""+code[end:]
    audit_field=", drift=max_drift)"
    check(code.count(audit_field)==1,"preservation audit footer")
    code=code.replace(audit_field,")")
    compile(code,"score.py","exec")
    return code


def main():
    transfer=verify_sums(TRANSFER)
    confirmation=verify_sums(CONFIRM)
    result=read(CONFIRM/"report.json")
    families=read(TRANSFER/"report.json")["gate"]["qualified"]
    check(result["gate"]["passed"] and bool(families),"confirmed receiver and competent transfer task")
    upstream=read(CONFIRM/"plan.json")
    best=max(result["gate"]["confirmation"],key=lambda k:result["primary"][k]["endpoints"]["beyond_noise"]["mean"])
    block,op=best.split("/")
    block=int(block[1:])
    entry=next(r for r in upstream["candidates"] if r["block"]==block)
    policy=dict(block=block,operation=op,head=entry["head"],neurons=entry.get("neurons"),
                dose=.5,max_gap=.1875,
                rule="At an explicitly labelled two- or three-source query with candidate gap <=0.1875, "
                     "extrapolate the confirmed receiver component away from its opposite-cue value. "
                     "The prompt's selector and candidate gap determine firing and direction.")
    check(digest(TOKENIZER)==upstream["tokenizer"],"preservation tokenizer")
    rows,groups=build(Tokenizer.from_file(str(TOKENIZER)),families,op)
    plan={k:upstream[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="R25-5 selective intervention and preservation",policy=policy,groups=groups,
                families=families,n_per_family=N,confirmation=confirmation,transfer=transfer,
                threshold=dict(non_target_lower=-.02,draws=10000),
                report_sha256=digest(Path(__file__).with_name("preservation_report.py")))
    package(ROOT,rows,plan,scorer(),TITLE)
    freeze(ROOT/"manifest.json",dict(groups=groups,confirmation=confirmation,transfer=transfer,
                                    prompts=[r["prompt_hash"] for r in rows]))
    (ROOT/"decision_log.md").write_text("# Inference policy lock\n\n"+
                                       json.dumps(policy,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
