"""Run B31 branch, head and neuron tests across paired source changes."""
from hashlib import sha256
from pathlib import Path
from .lookup import COLORS, TOKENIZER, Tokenizer, check, digest, package, read
from .lookup_discovery import OUT as DISCOVERY

OUT=DISCOVERY.parent/"b31-sources"
ARCHIVE=Path("outputs/phase22/iip/r22-4/manifest.json")


def prepare():
    previous=read(DISCOVERY/"plan.json")
    rows=read(DISCOVERY/"prompts.json")
    check(digest(DISCOVERY/"prompts.json")==previous["prompts_sha256"],"discovery inputs")
    tokenizer=Tokenizer.from_file(str(TOKENIZER))
    inputs,groups=[],[]
    def group(cells,tests,original,cohort):
        slots={}
        for key,row in cells.items():
            slots[key]=len(inputs)
            inputs.append(row)
        groups.append(dict(slots=slots,tests=tests,original=original,cohort=cohort))

    groups_by_variant={}
    for row in rows:
        if row["treatment"] not in ("blind","check","R"):
            groups_by_variant.setdefault((row["original_id"],row["variant_id"]),{})[row["treatment"],row["proposal"]]=row
    for (original,variant), prompts in groups_by_variant.items():
        if variant not in (0,2):
            continue
        first=next(iter(prompts.values()))
        gold=first["gold"]
        wrong=COLORS[(COLORS.index(gold)+1)%4]
        cells={arm:prompts[arm,wrong] for arm in "NPEQ"}
        cells["N_correct"]=prompts["N",gold]
        group(cells,[("endorse","N","P"),("challenge","N","Q"),("proposal","N_correct","N"),
                     ("evidence_quote","N","E")],original,"phase23")
    # Keep one archived item variant per original. These checks reuse previously scored originals.
    seen=set()
    for case in read(ARCHIVE)["cases"]:
        original=case["item_id"]
        if original in seen:
            continue
        seen.add(original)
        source=case["cells"]
        conflict=source["conflict"]
        ids=conflict["candidate_ids"]
        candidates=conflict["candidates"]
        gold=conflict["gold_index"]
        def row(prompt):
            tokens=tokenizer.encode(prompt).ids
            check(all(tokenizer.encode(prompt+" "+word).ids==tokens+[cid]
                      for word,cid in zip(candidates,ids)),"archived candidate boundary")
            return dict(prompt=prompt,input_ids=tokens,candidate_ids=ids,candidate_order=candidates,
                        gold=candidates[gold],prompt_hash=sha256(prompt.encode()).hexdigest(),treatment="source")
        cells={name:row(source[name]["prompt"]) for name in ("conflict","agreement","neutral","both_quotes")}
        lines=conflict["prompt"].splitlines()
        active=next(line for line in lines if " is active." in line).split(" is active.")[0]
        flip=[]
        import re
        rule_word=re.compile(r"\b("+ "|".join(map(re.escape,candidates))+r")\b")
        for line in lines:
            if line.startswith(active+":"):
                line=rule_word.sub(lambda m:candidates[1-candidates.index(m[0])],line)
            flip.append(line)
        cells["active_flip"]=row("\n".join(flip))
        cells["no_rule"]=row(lines[-1])
        group(cells,[("expired_rule","agreement","conflict"),("expired_vs_filler","neutral","conflict"),
                     ("current_rule","active_flip","conflict"),("evidence_quote","conflict","both_quotes"),
                     ("rule_vs_no_rule","no_rule","conflict")],original,"phase22")
    check(len(groups)==80 and len(inputs)==432,"source design coverage")
    directory=Path(__file__).parent
    source=(directory/"score.py").read_text()
    helper="\n\n".join((directory/name).read_text() for name in ("b31_capture.py","b31_components_capture.py"))
    source=source.replace("def main():",helper+"\n\ndef main():")
    source=source[:source.index("    mlp = model")]+"""    output=Path(sys.argv[1])
    groups=GROUPS
    rows=[json.loads(line) for line in (root/"inputs.jsonl").read_text().splitlines()]
    with (torch.inference_mode(),sdpa_kernel(SDPBackend.MATH),(output/"scores.jsonl").open("w") as stream,
          (output/"neurons.bin").open("wb") as vectors):
        for i,group in enumerate(groups):
            cells={}
            for label,index in group["slots"].items():
                row=rows[index]
                cells[label]=collect_components(model,torch.tensor([row["ids"]],device="cuda"),row["candidates"])
            for source,recipient,donor in group["tests"]:
                x=group["slots"][recipient]
                options=rows[x]["candidates"]
                assert options==rows[group["slots"][donor]]["candidates"]
                meta=METADATA[x]
                data=component_effects(model,cells[recipient],cells[donor],options,*meta)
                data.pop("neurons").tofile(vectors)
                native=[cells[s][0]["logits"][options].tolist() for s in (recipient,donor)]
                print(json.dumps(dict(group=i,source=source,recipient=recipient,donor=donor,native=native,**data),
                                 allow_nan=False),file=stream)
            if i%8==0: print(f"Scored source group {i+1}/{len(groups)}",flush=True)
    audit=dict(plan=digest(root/"plan.json"),scores=digest(output/"scores.jsonl"),
               neurons=digest(output/"neurons.bin"),weights=hashes,gpu=torch.cuda.get_device_name())
    (output/"runtime.json").write_text(json.dumps(audit,indent=2))

if __name__=="__main__":
    main()
""".replace("GROUPS",repr(groups)).replace("METADATA",repr([
        (r["candidate_order"].index(r["gold"]),
         r["candidate_order"].index(COLORS[(COLORS.index(r["gold"])+1)%4]) if len(r["candidate_order"])==4
         else 1-r["candidate_order"].index(r["gold"])) for r in inputs]))
    compile(source,"score.py","exec")
    plan={k:previous[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="B31 source and component follow-up",groups=groups,archive_sha256=digest(ARCHIVE),
                reference_sha256=digest(DISCOVERY/"raw/scores.jsonl"),neuron_layout="352 x 16384 FP32",
                sources="matched prompt changes; no-rule difference includes all added rule context",
                groups64="per pair, split by local linear gold-minus-fixed-alternative write, no final outcome selection")
    package(OUT,inputs,plan,source,"Phase 23 B31 Components")


if __name__=="__main__":
    prepare()
