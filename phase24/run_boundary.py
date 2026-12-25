"""Freeze the residual decomposition and joint late-block test for R24-2."""
from pathlib import Path

from .run_edges import ROOT
from .run_bridge import OUT as BRIDGE
from .run_scan import collector,read,check,digest,package
from .prepare import verify_sums

OUT=ROOT/"boundary-dose"


def main():
    lock=verify_sums(BRIDGE)
    old=read(BRIDGE/"plan.json")
    rows=read(BRIDGE/"prompts.json")
    check(digest(BRIDGE/"prompts.json")==old["prompts_sha256"],"integrity")
    helper="\n\n".join(Path(__file__).with_name(name).read_text() for name in ("edges.py","boundary.py"))
    code=collector().replace("def main():",helper+"\n\ndef main():")
    code=code[:code.index("    from contextlib import ExitStack")]+"""    output=Path(sys.argv[1])
    rows=list(map(json.loads,(root/"inputs.jsonl").read_text().splitlines()))
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH),(output/"scores.jsonl").open("w") as stream:
        for i,g in enumerate(plan["groups"]):
            indexes=g["inputs"]
            def fetch(j,head=None):
                return capture(model,torch.tensor([rows[j]["ids"]],device="cuda"),head18=head)
            native={label:fetch(j) for label,j in indexes.items()}
            comparisons=[("conflict","agreement"),("agreement","conflict")] if g["family"]=="p22" else [("N","Q")]
            for label,other in comparisons:
                j=indexes[label]
                donor=fetch(j,native[other]["head18"]) if g["family"]=="p22" else native[other]
                meta=plan["meta"][j]
                options=rows[j]["candidates"]
                scores,doses=boundary_panel(model,native[label],donor,options,meta["gold"],meta["alt"],plan["seed"]+i*2+(label=="agreement"))
                for boundary,arms in scores.items():
                    assert arms["sham"]["final"]==meta["reference"]["native"]
                    if g["family"]=="p22":
                        assert arms["full"]["final"]==meta["reference"]["upstream"]
                print(json.dumps(dict(group=i,side=label,states=scores,doses=doses),allow_nan=False),file=stream,flush=True)
            if i%8==0: print(f"Completed boundary group {i+1}/{len(plan['groups'])}",flush=True)
    result=dict(plan=digest(root/"plan.json"),scores=digest(output/"scores.jsonl"),weights=hashes,gpu=torch.cuda.get_device_name())
    (output/"runtime.json").write_text(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
"""
    compile(code,"score.py","exec")
    plan={k:old[k] for k in ("repo","commit","revision","weights_sha256","tokenizer","groups","meta")}
    plan.update(stage="R24-2 boundary",bridge_sha256=lock,seed=240218,
                boundary=[27,28,29,30,31],arms=["full","direct","remainder","sham","fixed_scale_direct","matched_remainder_noise"],
                treatments=["B30","B31","B32","B30+B32","B31+B32"],scope="query-only historical discovery",
                edge_doses=[0,.5,1])
    package(OUT,rows,plan,code,"Phase 24 Boundary Replay")


if __name__=="__main__":
    main()
