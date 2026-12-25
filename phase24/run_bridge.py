"""Package the targeted B28–32 residual carriage test."""
from pathlib import Path

from .run_scan import OUT as SCAN, collector, read, check, digest, package

OUT=SCAN.parent/"bridge"


def main():
    scan=read(SCAN/"plan.json")
    original=read(SCAN/"prompts.json")
    check(digest(SCAN/"prompts.json")==scan["prompts_sha256"],"frozen scan prompts")
    rows,groups=[],[]
    for group in scan["groups"]:
        family=group["family"]
        if family=="p23" and group["variant"]!=0:
            continue
        labels=("conflict","agreement") if family=="p22" else ("N","Q")
        indexes={}
        for label in labels:
            indexes[label]=len(rows)
            rows.append(original[group["inputs"][label]])
        groups.append(dict(group,inputs=indexes))
    check(len(rows)==144 and len(groups)==72,"bridge coverage")
    code=collector()
    code=code.replace("def main():",Path(__file__).with_name("bridge.py").read_text()+"\n\ndef main():")
    code=code[:code.index("    from contextlib import ExitStack")]+"""    output=Path(sys.argv[1])
    rows=list(map(json.loads,(root/"inputs.jsonl").read_text().splitlines()))
    meta=plan["meta"]
    drift=0.
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH),(output/"scores.jsonl").open("w") as stream:
        for i,g in enumerate(plan["groups"]):
            indexes=g["inputs"]
            def fetch(j,head=None):
                return capture(model,torch.tensor([rows[j]["ids"]],device="cuda"),head18=head)
            native={label:fetch(j) for label,j in indexes.items()}
            comparisons=[("conflict","agreement"),("agreement","conflict")] if g["family"]=="p22" else [("N","Q")]
            for side,donor in comparisons:
                j=indexes[side]
                options=rows[j]["candidates"]
                base=native[side]
                treat=fetch(j,native[donor]["head18"]) if g["family"]=="p22" else native[donor]
                for record,order,arm in ((base,j,"native"),(treat,j,"upstream") if g["family"]=="p22" else (treat,indexes[donor],"native")):
                    saved=torch.tensor(meta[order]["reference"][arm],device="cuda")
                    z=record["native"][options]
                    drift=max(drift,float((z-saved).abs().max()))
                    assert drift<=.02 and int(z.argmax())==int(saved.argmax())
                values=test_bridge(model,base,treat,options,24020+i*2+(side=="agreement"))
                print(json.dumps(dict(group=i,side=side,**values),allow_nan=False),file=stream)
            if i%8==0: print(f"Verified bridge group {i+1}/{len(plan['groups'])}",flush=True)
    audit=dict(plan=digest(root/"plan.json"),scores=digest(output/"scores.jsonl"),drift=drift,weights=hashes,
               gpu=torch.cuda.get_device_name(),dtype="float16")
    (output/"runtime.json").write_text(json.dumps(audit,indent=2))

if __name__=="__main__":
    main()
"""
    compile(code,"score.py","exec")
    plan={k:scan[k] for k in ("repo","commit","revision","weights_sha256","tokenizer","blocks")}
    plan.update(stage="R24 bridge diagnostic",groups=groups,scan_plan=digest(SCAN/"plan.json"),
                meta=[{k:r[k] for k in ("reference","gold","alt")} for r in rows],
                scope="historical exploratory query-only replacements",
                anchor="Phase 22 B18H21-induced S27 or Phase 23 neutral/challenge S27 difference",
                matched="minimum nonzero perturbation norm across blocks within each case; random MLP direction at that norm",
                bridge_test="both writes clamped while recipient input residual retained; compare all five blocks",
                seed=24020)
    package(OUT,rows,plan,code,"Phase 24 B31 Bridge")


if __name__=="__main__":
    main()
