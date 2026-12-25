"""Freeze R24-2 branch and restricted-route interventions by anchor family."""
import argparse
from pathlib import Path

from .run_bridge import OUT as BRIDGE
from .run_scan import OUT as SCAN,collector,read,check,digest,package,verify_sums

ROOT=SCAN.parent/"r24-2"


def prepare(family):
    archived=verify_sums(SCAN)
    bridge=verify_sums(BRIDGE)
    old=read(BRIDGE/"plan.json")
    inputs=read(BRIDGE/"prompts.json")
    rows,groups=[],[]
    for group in old["groups"]:
        if group["family"]!=family:
            continue
        slots={}
        for arm,idx in group["inputs"].items():
            slots[arm]=len(rows)
            rows.append(inputs[idx])
        groups.append(dict(group,inputs=slots))
    check(len(groups)==(24 if family=="p22" else 48),"archive selection")
    code=collector()
    code=code.replace("def main():",Path(__file__).with_name("edges.py").read_text()+"\n\ndef main():")
    code=code[:code.index("    from contextlib import ExitStack")]+"""    output=Path(sys.argv[1])
    rows=list(map(json.loads,(root/"inputs.jsonl").read_text().splitlines()))
    meta=plan["meta"]
    drift=0.
    count=0
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH),(output/"scores.jsonl").open("w") as stream:
        for i,g in enumerate(plan["groups"]):
            indexes=g["inputs"]
            def fetch(j,head=None):
                return capture(model,torch.tensor([rows[j]["ids"]],device="cuda"),head18=head)
            originals={label:fetch(j) for label,j in indexes.items()}
            links=[("conflict","agreement"),("agreement","conflict")] if g["family"]=="p22" else [("N","Q")]
            for side,other in links:
                j=indexes[side]
                options=rows[j]["candidates"]
                base=originals[side]
                donor=fetch(j,originals[other]["head18"]) if g["family"]=="p22" else originals[other]
                comparisons=[(base,j,"native"),(donor,j,"upstream") if g["family"]=="p22" else (donor,indexes[other],"native")]
                for record,idx,arm in comparisons:
                    saved=torch.tensor(meta[idx]["reference"][arm],device="cuda")
                    value=record["native"][options]
                    drift=max(drift,float((saved-value).abs().max()))
                    assert drift<=.02 and int(saved.argmax())==int(value.argmax()),"archive parity"
                def suffix(incoming):
                    state=base[28,"input"].clone()
                    state[0,-1]=incoming[28,"input"][0,-1]
                    return edge_pass(model,base,state,28)
                native=suffix(base)
                moved=suffix(donor)
                assert torch.equal(readout(model,native[32]["output"]),base["native"]),"native S27 replay"
                if g["family"]=="p22":
                    assert torch.equal(readout(model,moved[32]["output"]),donor["native"]),"B18 S27 replay"
                panels=[(side,native,moved)]
                if g["family"]=="p23" and g["proposal_status"]=="wrong":
                    panels.append(("Q_reverse",moved,native))
                for direction,clean,treatment in panels:
                    tests=edge_panel(model,base,clean,treatment,options,plan["seed"]+2*i+count)
                    payload=dict(group=i,side=side,direction=direction,tests=tests)
                    print(json.dumps(payload,allow_nan=False),file=stream,flush=True)
                    count+=1
            if i%4==0: print(f"Completed {i+1}/{len(plan['groups'])} groups",flush=True)
    result=dict(plan=digest(root/"plan.json"),scores=digest(output/"scores.jsonl"),weights=hashes,
                native_drift=drift,recipients=count,gpu=torch.cuda.get_device_name(),dtype="float16")
    (output/"runtime.json").write_text(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
"""
    compile(code,"score.py","exec")
    plan={k:old[k] for k in ("repo","commit","revision","weights_sha256","tokenizer","blocks")}
    plan.update(stage="R24-2",family=family,groups=groups,meta=[{k:r[k] for k in ("gold","alt","reference")} for r in rows],
                source_hashes=dict(scan=archived,bridge=bridge),seed=240217,
                adjacent=[[28,29],[29,30],[30,31],[31,32]], secondary=[[28,31],[29,31]],
                factorial="separate attention/MLP senders crossed with separate attention/MLP receiver clamps",
                restricted={"attention":"native K/V and receiver residual; replace only receiver query",
                            "mlp":"receiver MLP sees sender-induced input; other receiver paths native"},
                noise="two deterministic matched L2 sender-write directions per source case",
                restorer="exact recipient native clamp and induced write restoration",
                uncertain="historical discovery. Primary materiality threshold 0.02 logit at native S32",
                bootstrap_draws=10000)
    package(ROOT/family,rows,plan,code,"Phase 24 Edges "+family.upper())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family",choices=("p22","p23"))
    prepare(parser.parse_args().family)
