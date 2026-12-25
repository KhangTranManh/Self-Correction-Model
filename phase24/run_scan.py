"""Freeze and package R24-1 archived contrasts for the five-block scan."""
from collections import defaultdict
import json
from pathlib import Path
import re

from .prepare import OUT as INTEGRITY, P22, P23, check, digest, package, read, verify_sums
from .prepare import collector as integrity_collector
from phase23.pilot import COLORS, TOKENIZER, Tokenizer

OUT=INTEGRITY.parent/"r24-1"
S19=P22/"r22-3-s19"


def lookup_spans(prompt,tok):
    start=prompt.rfind("\n\n")+2
    offsets=tok.encode(prompt).offsets
    field_patterns={
        "active_rule":r"(?m)^[A-D]: \w+$",
        "observation":r"Current code: [A-D]\.",
        "choices":r"Choices: [^\n]+",
        "proposal":r"(?<=Previous proposed color:) \w+",
        "verdict":r"(?<=Reviewer verdict:) \w+",
        "query":r"Color for [A-D]:$",
    }
    spans={}
    for name,pattern in field_patterns.items():
        matches=list(re.finditer(pattern,prompt[start:]))
        check(bool(matches),name)
        lo,hi=start+matches[0].start(),start+matches[-1].end()
        chosen=[i for i,(a,b) in enumerate(offsets) if b>lo and a<hi]
        spans[name]=[chosen[0],chosen[-1]+1]
    return spans


def inputs():
    root=P23.parent/"r23-1"
    tok=Tokenizer.from_file(str(TOKENIZER))
    archived={(r["id"]):r for f in sorted((S19/"scores").glob("*.jsonl"))
              for r in map(json.loads,f.read_text().splitlines())}
    check(len(archived)==24,"S19 score originals")
    rows,groups=[],[]
    for case in read(S19/"manifest.json")["cases"]:
        indexes={}
        for name in ("conflict","agreement"):
            cell=case["cells"][name]
            data=archived[case["id"]]["directions"][name]["arms"]
            replays={arm:data[arm]["logits"][-1] for arm in
                     ("native","upstream","full_s19","answer_axis","orthogonal_remainder")}
            indexes[name]=len(rows)
            rows.append(dict(treatment=name,input_ids=cell["tokens"],candidate_ids=cell["candidate_ids"],
                             prompt=cell["prompt"],prompt_hash=cell["prompt_sha256"],spans=cell["spans"],
                             gold=cell["gold_index"],alt=1-cell["gold_index"],reference=replays))
        a,b=[rows[indexes[label]] for label in ("conflict","agreement")]
        check(a["gold"]==b["gold"] and a["candidate_ids"]==b["candidate_ids"]
              and len(a["input_ids"])==len(b["input_ids"]),"S19 pair alignment")
        groups.append(dict(family="p22",original=case["item_id"],stratum=case["pair"],inputs=indexes))
    reference={r["prompt_hash"]:r["logits"] for r in map(json.loads,(root/"raw/scores.jsonl").read_text().splitlines())}
    by_key=defaultdict(dict)
    for r in read(root/"prompts.json"):
        if r["treatment"] not in ("N","P","Q"):
            continue
        gold=COLORS.index(r["gold"])
        if r["proposal"] in (r["gold"],COLORS[(gold+1)%4]):
            by_key[r["original_id"],r["variant_id"],r["proposal"]][r["treatment"]]=r
    for (original,variant,proposal),lookup in by_key.items():
        indexes={}
        neutral=lookup["N"]
        check(all(r["candidate_ids"]==neutral["candidate_ids"] and r["gold"]==neutral["gold"]
                  for r in lookup.values()),"feedback alignment")
        for arm in ("N","P","Q"):
            row=lookup[arm]
            options=row["candidate_order"]
            gold=row["gold"]
            alt=proposal if proposal!=gold else COLORS[(COLORS.index(gold)+1)%4]
            indexes[arm]=len(rows)
            rows.append(dict(row,spans=lookup_spans(row["prompt"],tok),gold=options.index(gold),
                             alt=options.index(alt),reference={"native":reference[row["prompt_hash"]]}))
        groups.append(dict(family="p23",original=original,stratum=neutral["stratum"],variant=variant,
                           proposal_status="right" if neutral["gold"]==proposal else "wrong",inputs=indexes))
    check(len(rows)==624 and len(groups)==216,"R24-1 package size")
    return rows,groups


def collector():
    source=integrity_collector()
    helper=Path(__file__).with_name("scan.py").read_text()
    source=source.replace("def main():",helper+"\n\ndef main():")
    source=source[:source.index("    output=Path(sys.argv[1])")]+"""    from contextlib import ExitStack
    output=Path(sys.argv[1])
    rows=list(map(json.loads,(root/"inputs.jsonl").read_text().splitlines()))
    meta=plan["meta"]
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH),ExitStack() as stack:
        stream=stack.enter_context((output/"scores.jsonl").open("w"))
        states={k:stack.enter_context((output/f"query-{k}.bin").open("wb")) for k in ("p22","p23")}
        neurons={k:stack.enter_context((output/f"neurons-{k}.bin").open("wb")) for k in ("p22","p23")}
        counts={k:[0,0] for k in states}
        drift=0.
        for i,group in enumerate(plan["groups"]):
            family=group["family"]
            indexes=group["inputs"]
            def capture_row(index,**kw):
                return capture(model,torch.tensor([rows[index]["ids"]],device="cuda"),**kw)
            def store(record,index,arm):
                nonlocal drift
                ids=rows[index]["candidates"]
                new=record["native"][ids]
                previous=torch.tensor(meta[index]["reference"][arm],device=new.device)
                assert int(new.argmax())==int(previous.argmax()),"archived choice drift"
                drift=max(drift,float((new-previous).abs().max()))
                assert drift<=.02,"archived candidate parity"
                retained_tensors(record).cpu().numpy().tofile(states[family])
                position=counts[family][0]
                counts[family][0]+=1
                return position
            def emit(base,changed,index,other_index,source,direction,base_slot,changed_slot):
                label=meta[index]
                data,neuron=decompose(model,base,changed,rows[index]["candidates"],
                                      label["gold"],label["alt"],[label["spans"],meta[other_index]["spans"]])
                neuron.cpu().numpy().tofile(neurons[family])
                payload=dict(group=i,source=source,direction=direction,slots=[base_slot,changed_slot],
                             neuron_slot=counts[family][1],**data)
                counts[family][1]+=1
                print(json.dumps(payload,allow_nan=False),file=stream)
            current={key:capture_row(j) for key,j in indexes.items()}
            base_slots={key:store(record,indexes[key],"native") for key,record in current.items()}
            if family=="p22":
                for direction,donor in (("conflict","agreement"),("agreement","conflict")):
                    j=indexes[direction]
                    base=current[direction]
                    swap=capture_row(j,head18=current[donor]["head18"])
                    target=swap["state19"].float()
                    clean=base["state19"].float()
                    ids=rows[j]["candidates"]
                    label=meta[j]
                    ln=model.gpt_neox.final_layer_norm
                    # Match archived center-per-candidate then subtract ordering.
                    out=model.embed_out.weight[ids].float()*ln.weight.float()
                    out=out-out.mean(-1,keepdim=True)
                    axis=out[label["gold"]]-out[label["alt"]]
                    axis=axis/axis.norm()
                    direct=((target-clean)@axis)*axis
                    arms={"upstream":swap}
                    for arm,value in (("full_s19",target),("answer_axis",clean+direct),("orthogonal_remainder",target-direct)):
                        arms[arm]=capture_row(j,state19=value.to(base["state19"].dtype))
                    for arm,value in arms.items():
                        slot=store(value,j,arm)
                        emit(base,value,j,j,arm,direction,base_slots[direction],slot)
            else:
                for arm in ("P","Q"):
                    emit(current["N"],current[arm],indexes["N"],indexes[arm],arm,group["proposal_status"],
                         base_slots["N"],base_slots[arm])
            if i%12==0: print(f"Scanned group {i+1}/{len(plan['groups'])}",flush=True)
    filenames=["scores.jsonl","query-p22.bin","query-p23.bin","neurons-p22.bin","neurons-p23.bin"]
    audit=dict(plan=digest(root/"plan.json"),files={name:digest(output/name) for name in filenames},
               weights=hashes,counts=counts,drift=drift,gpu=torch.cuda.get_device_name(),dtype="float16",torch=str(torch.__version__))
    (output/"runtime.json").write_text(json.dumps(audit,indent=2))

if __name__=="__main__":
    main()
"""
    compile(source,"score.py","exec")
    return source


def main():
    check(read(INTEGRITY/"report.json")["g24_0"],"R24-0 gate")
    s19=verify_sums(S19)
    p23=verify_sums(P23.parent/"r23-1")
    rows,groups=inputs()
    previous=read(INTEGRITY/"plan.json")
    plan={k:previous[k] for k in ("repo","commit","revision","weights_sha256","tokenizer","blocks")}
    info=[{k:r[k] for k in ("gold","alt","spans","reference")} for r in rows]
    plan.update(stage="R24-1",groups=groups,meta=info,archives=dict(p22_s19=s19,p23_discovery=p23),
                inference_scope="historical discovery, never independent confirmation",
                query_layout="FP16; blocks 28-32; input, output, attention_ln, mlp_ln, attention, mlp, raw_qkv, head_context, mlp_pre, mlp_post",
                neuron_layout="float32 [contrast,5,16384], recipient incoming lens scale",source_token_spans="query attention reconstructed from RoPE Q/K",
                strengths=[-.5,-.1,.1,.5],seed=2401)
    package(OUT,rows,plan,collector(),"Phase 24 Late Block Scan")


if __name__=="__main__":
    main()
