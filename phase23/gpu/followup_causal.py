"""Test whether upstream candidates change B20H11 through native recomputation."""
from pathlib import Path
from .followup_run import OUT as PRIOR, check, digest, package, read

OUT=PRIOR.parent/"followup-causal"


def main():
    previous=read(PRIOR/"plan.json")
    all_rows=read(PRIOR/"prompts.json")
    check(digest(PRIOR/"prompts.json")==previous["prompts_sha256"],"prompts")
    rows=[r for r in all_rows if r["variant_id"]==0]
    check(len(rows)==96,"48 matched pairs")
    from ..pilot import Tokenizer,TOKENIZER
    tok=Tokenizer.from_file(str(TOKENIZER))
    meta=[]
    for r in rows[::2]:
        cid=r["candidate_ids"][r["candidate_order"].index(r["proposal"])]
        before=r["prompt"].index("Previous proposed color:")+len("Previous proposed color:")
        pos=next(i for i,(a,b) in enumerate(tok.encode(r["prompt"]).offsets) if a<=before+1<b)
        check(r["input_ids"][pos]==cid,"token")
        meta.append((r["candidate_order"].index(r["proposal"]),pos))
    root=Path(__file__).parent
    source=(root/"score.py").read_text()
    helper=(root/"path_capture.py").read_text()
    source=source.replace("def main():",helper+"\n\ndef main():")
    source=source[:source.index("    mlp = model")]+"""    output=Path(sys.argv[1])
    meta=METADATA
    inputs=[json.loads(line) for line in (root/"inputs.jsonl").read_text().splitlines()]
    layers=model.gpt_neox.layers
    sites={"B14MLP":(layers[13].mlp,None),
           "B13H12":(layers[12].attention.dense,12),
           "B16H17":(layers[15].attention.dense,17),
           "B17attention":(layers[16].attention,None)}

    def forward(row, selected=None, replacement=None):
        saved={}
        handles=[]
        def hook_for(label,head):
            def collect(module,args,out=None):
                source=args[0] if head is not None else out[0] if isinstance(out,tuple) else out
                value=source[0,-1] if head is None else source[0,-1,head*128:(head+1)*128]
                saved[label]=value.clone()
                if label!=selected:
                    return None
                new=source.clone()
                if head is None:
                    new[0,-1]=replacement
                    return (new,*out[1:]) if isinstance(out,tuple) else new
                new[0,-1,head*128:(head+1)*128]=replacement
                return (new,*args[1:])
            return collect
        try:
            for name,(module,head) in sites.items():
                hook=hook_for(name,head)
                handles.append(module.register_forward_pre_hook(hook) if head is not None else module.register_forward_hook(hook))
            ids=torch.tensor([row["ids"]],device="cuda")
            cache=capture(model,lambda:model(ids,use_cache=False,logits_to_keep=1).logits[0,-1].float())
        finally:
            for h in handles:
                h.remove()
        return cache,saved

    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH),(output/"scores.jsonl").open("w") as f:
        for i in range(0,len(inputs),2):
            rows=inputs[i:i+2]
            candidate=rows[0]["candidates"]
            pos_index,pos=meta[i//2]
            weights=torch.full((4,),-1/3,device="cuda")
            weights[pos_index]=1.
            context=dict(candidates=candidate,proposal_pos=pos,verdict_pos=pos)
            runs=[forward(row) for row in rows]
            output_by_direction={}
            for which,direction in enumerate(("Q_into_N","N_into_Q")):
                base,own=runs[which]
                donor,writes=runs[1-which]
                replay=Replay(model,base,20,[11],weights,context)
                donor_q=Replay(model,donor,20,[11],weights,context).qkv[0]
                baseline=replay.observe(replay.qkv)[0]
                reference=replay.observe((donor_q,*replay.qkv[1:]))[0]-baseline
                result=dict(full_query=reference.tolist(),sham=0.)
                for label in sites:
                    cache,_=forward(rows[which],label,writes[label])
                    q=Replay(model,cache,20,[11],weights,context).qkv[0]
                    moved=replay.observe((q,*replay.qkv[1:]))[0]-baseline
                    result[label]=dict(query=moved.tolist(),logits=cache["logits"][candidate].tolist())
                sham,_=forward(rows[which],"B14MLP",own["B14MLP"])
                result["sham"]=float((sham["logits"][candidate]-base["logits"][candidate]).abs().max())
                output_by_direction[direction]=result
            print(json.dumps(dict(hashes=[r["hash"] for r in rows],native=[r[0]["logits"][candidate].tolist() for r in runs],
                                  **output_by_direction),allow_nan=False),file=f)
            if i%16==0: print(f"Scored pair {i//2+1}/{len(inputs)//2}",flush=True)
    report=dict(plan=digest(root/"plan.json"),scores=digest(output/"scores.jsonl"),weights=hashes,gpu=torch.cuda.get_device_name())
    (output/"runtime.json").write_text(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
""".replace("METADATA",repr(meta))
    compile(source,"score.py","exec")
    plan={k:previous[k] for k in ("repo","commit","revision","tokenizer","weights_sha256")}
    plan.update(stage="B20H11 upstream interventions",source_scores=digest(PRIOR/"raw/scores.jsonl"),
                pairs=48,originals=24,variant=0,scope="selected on the same discovery cohort, exploratory; target K/V fixed for Query readout")
    package(OUT,rows,plan,source,"Phase 23 B20 Query Sources")


if __name__=="__main__":
    main()
