"""Freeze and submit the R23-2 intervention package after G23-2."""
from pathlib import Path

from .lookup_discovery import OUT as DISCOVERY
from .lookup import check, digest, package, read

OUT = DISCOVERY.parent/"r23-2"


def collector():
    source = Path(__file__).with_name("score.py").read_text()
    helper = Path(__file__).with_name("b31_capture.py").read_text()
    source = source.replace("def main():",helper+"\n\ndef main():")
    source = source[:source.index("    mlp = model")] + """    output = Path(sys.argv[1])
    rows = [json.loads(line) for line in (root/"inputs.jsonl").read_text().splitlines()]
    assert len(rows)==1152
    with (torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), (output/"scores.jsonl").open("w") as stream,
          (output/"query.bin").open("wb") as vectors):
        for i in range(0,len(rows),3):
            group = rows[i:i+3]
            candidates = group[0]["candidates"]
            captures = [capture_live(model,torch.tensor([row["ids"]],device="cuda"),candidates) for row in group]
            native = []
            for state in captures:
                trace, tensor = native_trace(model,state,candidates)
                tensor.cpu().numpy().tofile(vectors)
                logits = state["logits"]
                native.append(dict(logits=logits[candidates].tolist(),mass=logits.softmax(-1)[candidates].sum().item(),
                                   top_id=int(logits.argmax()),**trace))
            arms = interventions(model,captures,candidates,i//3)
            entry = dict(hashes=[row["hash"] for row in group],native=native,arms=arms)
            print(json.dumps(entry,allow_nan=False),file=stream)
            if i%48==0:
                print(f"Scored triplet {i//3+1}/{len(rows)//3}",flush=True)
    audit = dict(plan=digest(root/"plan.json"),scores=digest(output/"scores.jsonl"),activations=digest(output/"query.bin"),
                 weights=hashes,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),transformers=transformers.__version__)
    (output/"runtime.json").write_text(json.dumps(audit,indent=2))

if __name__=="__main__":
    main()
"""
    compile(source,"score.py","exec")
    return source


def main():
    plan = read(DISCOVERY/"plan.json")
    results = read(DISCOVERY/"report.json")
    for line in (DISCOVERY/"SHA256SUMS").read_text().splitlines():
        expected,name=line.split("  ",1)
        check(digest(DISCOVERY/name)==expected,name)
    check(results["g23_1"] and results["g23_2"],"R23-1 did not pass")
    rows = [r for r in read(DISCOVERY/"prompts.json") if r["treatment"] in ("N","P","Q")]
    check(len(rows)==1152,"triplets")
    for i in range(0,len(rows),3):
        triplet=rows[i:i+3]
        check([r["treatment"] for r in triplet]==["N","P","Q"],"arm order")
        for key in ("original_id","variant_id","proposal","gold","candidate_ids"):
            check(all(r[key]==triplet[0][key] for r in triplet),key)
    config = {k:plan[k] for k in ("repo","commit","revision","weights_sha256","tokenizer","selected")}
    config.update(stage="R23-2",originals=24,triplets=384,positions="final query only",
                  discovery_plan=digest(DISCOVERY/"plan.json"),discovery_scores=digest(DISCOVERY/"raw/scores.jsonl"),
                  f30_bins=[-.5,-.1,.1,.5],near_zero="abs(F30)<0.1; report separately",
                  activation_layout="FP16 little endian, 1152 x 97 x 4096; S0-S32, B1-B32 attention, B1-B32 MLP",
                  bootstrap_draws=10000,seed=230217,thresholds=dict(replay=.02,sham=0.,reconstruction=.001),
                  contrasts=["P-N/right","Q-N/wrong","P-N/wrong","Q-N/right"],
                  dose=[0,.5,1],noise_directions=5)
    package(OUT,rows,config,collector(),"Phase 23 B31 Intervention")


if __name__=="__main__":
    main()
