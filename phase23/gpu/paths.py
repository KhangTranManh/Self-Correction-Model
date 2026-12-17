"""Package a paired attention replay from the archived head scan."""
from pathlib import Path
from .heads import OUT as HEADS
from .trace import read, check, digest, package

OUT = HEADS.parent/"r23-0f-anchored"


def collector(rows):
    source = Path(__file__).with_name("score.py").read_text()
    helper = Path(__file__).with_name("path_capture.py").read_text()
    source = source.replace("def main():",helper+"\n\ndef main():")
    metadata = [[r["p"],r["candidate_order"].index(r["p"]),r["token_spans"]["p"][0],
                 r["token_spans"]["feedback"][0]] for r in rows]
    source = source[:source.index("    mlp = model")] + """    output = Path(sys.argv[1])
    metadata = METADATA
    rows = [json.loads(line) for line in (root/"inputs.jsonl").read_text().splitlines()]
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), (output/"scores.jsonl").open("w") as f:
        for j in range(0,len(rows),2):
            captures = []
            pair = rows[j:j+2]
            for row in pair:
                ids = torch.tensor([row["ids"]],device="cuda")
                def forward():
                    return model(ids,use_cache=False,logits_to_keep=1).logits[0,-1].float()
                captures.append(capture(model,forward))
            candidates = pair[0]["candidates"]
            _,index,proposal,verdict = metadata[j]
            inputs = dict(candidates=candidates,proposal_index=index,proposal_pos=proposal,verdict_pos=verdict)
            effects,error = analyze_pair(model,*captures,inputs)
            record = dict(hashes=[r["hash"] for r in pair],
                          logits=[a["logits"][candidates].tolist() for a in captures],
                          error=error,effects=effects)
            print(json.dumps(record,allow_nan=False),file=f)
            if j % 32 == 0:
                print(f"Completed pair {j//2+1}/{len(rows)//2}",flush=True)
    audit = dict(plan=digest(root/"plan.json"),scores=digest(output/"scores.jsonl"),weights=hashes,
                 gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),transformers=transformers.__version__)
    (output/"runtime.json").write_text(json.dumps(audit,indent=2))

if __name__=="__main__":
    main()
""".replace("METADATA",repr(metadata))
    compile(source,"score.py","exec")
    return source


def main():
    previous = read(HEADS/"plan.json")
    check(digest(HEADS/"prompts.json")==previous["prompts_sha256"],"prior prompts")
    rows = [r for r in read(HEADS/"prompts.json") if r["treatment"] in ("P","Q")]
    check(len(rows)==256,"coverage")
    for p,q in zip(rows[::2],rows[1::2]):
        check((p["treatment"],q["treatment"])==("P","Q") and
              all(p[k]==q[k] for k in ("p","candidate_ids","original_id","variant_id","token_spans")),"pair")
    plan = {k:previous[k] for k in ("repo","commit","revision","tokenizer","weights_sha256")}
    plan.update(stage="R23-0f",originals=8,pairs=128,reference=digest(HEADS/"raw/scores.jsonl"),
                scope="exploratory frozen local replay of attention at the query position",
                metrics=["proposal minus mean competing logit","proposal attention","verdict attention"],
                thresholds={"native":.02,"context":.01,"sham_margin":0.},
                paths=["B18H21 to B19H10 to B20H11","B18H21 to B20H11","B19H10 to B20H11","B20H7 and B20H11 to B21"])
    package(OUT,rows,plan,collector(rows),"Phase 23 Anchored Query Paths")


if __name__=="__main__":
    main()
