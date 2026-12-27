"""Score short, equally sized prompts together after archived-contract checks."""
import argparse
from pathlib import Path

from phase24.prepare import check,digest,verify_sums
from phase24.run_extension import source_for
from . import run_arbitration


def batch_source(mode):
    code=source_for(mode)
    left=code.index("    with torch.inference_mode()",code.index("def main():"))
    right=code.index("    audit=",left)
    return code[:left]+"""
    from collections import defaultdict
    batch_enabled=True
    comparisons=0
    max_delta=0.
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH),(output/"scores.jsonl").open("w") as stream:
        for index,group in enumerate(plan["groups"]):
            buckets=defaultdict(list)
            for key,j in group["rows"].items():
                buckets[len(rows[j]["ids"])].append((key,rows[j]))
            scored={}
            for cases in buckets.values():
                for offset in range(0,len(cases),8):
                    chunk=cases[offset:offset+8]
                    if batch_enabled and len(chunk)>1:
                        try:
                            ids=torch.tensor([row["ids"] for _,row in chunk],device="cuda")
                            generated=model(ids,use_cache=False,logits_to_keep=1).logits[:,0].float()
                        except torch.cuda.OutOfMemoryError:
                            batch_enabled=False
                        if batch_enabled and (index==0 or (index%4==0 and offset==0)):
                            for (_,row),z in zip(chunk,generated):
                                opts=row["candidates"]
                                individual=forward(model,row)
                                difference=(z[opts]-individual[opts]).abs().max().item()
                                max_delta=max(max_delta,difference)
                                comparisons+=1
                                if difference>.02 or int(z[opts].argmax())!=int(individual[opts].argmax()) or (
                                        int(z.argmax()) in opts)!=(int(individual.argmax()) in opts):
                                    batch_enabled=False
                                    break
                        if batch_enabled:
                            for (key,row),z in zip(chunk,generated):
                                scored[key]=observe_logits(z,row["candidates"])
                            del generated
                            continue
                    for key,row in chunk:
                        scored[key]=observe_logits(forward(model,row),row["candidates"])
            print(json.dumps(dict(index=index,native=scored),allow_nan=False),file=stream)
            stream.flush()
            if (index+1)%4==0:
                print(f"Verified {index+1}/{len(plan['groups'])} Phase 27 remap originals, batch={batch_enabled}",flush=True)
    (output/"batch-audit.json").write_text(json.dumps(dict(comparisons=comparisons,maximum_delta=max_delta,
                                                           batch_enabled_at_end=batch_enabled),indent=2))
"""+code[right:]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","analyze"))
    parser.add_argument("stage",choices=("single","competition"))
    args=parser.parse_args()
    if args.action=="prepare":
        run_arbitration.source_for=batch_source
        run_arbitration.prepare(args.stage)
    else:
        root=run_arbitration.OUT/run_arbitration.RUNS[args.stage][0]
        check((root/"raw/batch-audit.json").is_file(),"batch parity audit")
        run_arbitration.analyze(args.stage)
        with (root/"SHA256SUMS").open("a",encoding="utf8") as stream:
            stream.write(f"{digest(root/'raw/batch-audit.json')}  raw/batch-audit.json\n")
        verify_sums(root)


if __name__=="__main__":
    main()
