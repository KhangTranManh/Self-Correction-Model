"""Run the three Phase 23 follow-ups on a balanced discovery subset."""
from pathlib import Path
from .lookup import COLORS, TOKENIZER, Tokenizer, check, digest, package, read
from .lookup_discovery import OUT as DISCOVERY

OUT=DISCOVERY.parent/"followup"


def main():
    previous=read(DISCOVERY/"plan.json")
    rows=read(DISCOVERY/"prompts.json")
    check(digest(DISCOVERY/"prompts.json")==previous["prompts_sha256"],"discovery prompts")
    inputs=[]
    meta=[]
    tokenizer=Tokenizer.from_file(str(TOKENIZER))
    by_key={(r["original_id"],r["variant_id"],r["proposal"],r["treatment"]):r for r in rows}
    for row in rows:
        if row["treatment"]!="N":
            continue
        if row["proposal"] not in (row["gold"],COLORS[(COLORS.index(row["gold"])+1)%4]):
            continue
        match=by_key[row["original_id"],row["variant_id"],row["proposal"],"Q"]
        start=row["prompt"].index("Previous proposed color:")+len("Previous proposed color:")
        pos=[i for i,(a,b) in enumerate(tokenizer.encode(row["prompt"]).offsets) if a<=start and b>=start+len(row["proposal"])+1]
        if not pos:
            pos=[i for i,(a,b) in enumerate(tokenizer.encode(row["prompt"]).offsets) if a<=start+1 and b>=start+len(row["proposal"])+1]
        check(len(pos)==1 and row["input_ids"][pos[0]]==row["candidate_ids"][row["candidate_order"].index(row["proposal"])],"proposal token")
        meta.append((row["candidate_order"].index(row["proposal"]),pos[0]))
        inputs.extend((row,match))
    check(len(inputs)==384,"balanced 192 pairs")
    directory=Path(__file__).parent
    source=(directory/"score.py").read_text()
    helper="\n\n".join((directory/name).read_text() for name in ("b31_capture.py","path_capture.py","followup_capture.py"))
    source=source.replace("def main():",helper+"\n\ndef main():")
    source=source[:source.index("    mlp = model")]+"""    output=Path(sys.argv[1])
    metadata=METADATA
    rows=[json.loads(line) for line in (root/"inputs.jsonl").read_text().splitlines()]
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH),(output/"scores.jsonl").open("w") as stream:
        for i in range(0,len(rows),2):
            pair=rows[i:i+2]
            candidates=pair[0]["candidates"]
            n,q=[collect_followup(model,torch.tensor([r["ids"]],device="cuda"),candidates) for r in pair]
            query=query_sources(model,n,q,candidates,*metadata[i//2])
            late=late_factorial(model,n[2],q[2],candidates)
            native=[r[2]["logits"][candidates].tolist() for r in (n,q)]
            trace=[native_trace(model,r[2],candidates)[0]["lens"][30] for r in (n,q)]
            assert late["0.0"]["native"]["logits"]==native[1]
            print(json.dumps(dict(hashes=[r["hash"] for r in pair],native=native,query=query,late=late,s30=trace),
                             allow_nan=False),file=stream)
            if i%32==0:
                print(f"Scored pair {i//2+1}/{len(rows)//2}",flush=True)
    audit=dict(plan=digest(root/"plan.json"),scores=digest(output/"scores.jsonl"),weights=hashes,gpu=torch.cuda.get_device_name())
    (output/"runtime.json").write_text(json.dumps(audit,indent=2))

if __name__=="__main__":
    main()
""".replace("METADATA",repr(meta))
    compile(source,"score.py","exec")
    plan={k:previous[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="Phase 23 mechanistic follow-up",source_scores=digest(DISCOVERY/"raw/scores.jsonl"),
                pairs=192,originals=24,upstream="N to Q, K/V fixed at N, integrated gradient of query response",
                incoming_bins=[-.5,-.1,.1,.5],dose=[0,.5,1,2],decision_bins=[.05,.1,.25,.5,1.],
                scope="exploratory reuse; 2x is an extrapolation")
    package(OUT,inputs,plan,source,"Phase 23 Query and Late Blocks")


if __name__=="__main__":
    main()
