"""Audit the inherited archive and prepare Phase 25 R25-0 and R25-1."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from phase23.pilot import Tokenizer
from phase24.binding_report import factorial
from phase24.hooks import collect, integrity
from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from phase24.run_binding import ROOT as BINDING
from phase24.run_extension import source_for
from phase24.prepare import collector
from .design import COUNTS, build

OUT=Path("outputs/phase25/scig")
SPEC="2919a63709ef12f2855d0f8e88806633a2dee53ad85c11f3801308b9c909163e"
FIXTURE_SEED=25000


def freeze(path,value):
    data=(json.dumps(value,ensure_ascii=True,indent=2)+"\n").encode()
    path.parent.mkdir(parents=True,exist_ok=True)
    check(not path.exists() or path.read_bytes()==data,f"frozen artifact changed {path}")
    path.write_bytes(data)


def cpu_fixture():
    from transformers import GPTNeoXConfig,GPTNeoXForCausalLM
    torch.set_num_threads(2)
    with torch.random.fork_rng(devices=[]),torch.inference_mode():
        torch.manual_seed(FIXTURE_SEED)
        config=GPTNeoXConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=32,
                             num_attention_heads=4,use_parallel_residual=True,use_cache=False,
                             max_position_embeddings=32,rotary_pct=.5)
        model=GPTNeoXForCausalLM(config).float().eval()
        cases=[collect(model,torch.tensor([[1,5,k,8,9]]),1) for k in (3,4)]
        result=integrity(model,*cases,1)
    shams=[v for key in ("attention_sham","mlp_sham","residual_sham") for v in result[key].values()]
    check(len(shams)==96 and max(shams)==0 and result["reconstruction"]<=1e-6 and result["donor_active"]>0,
          "all-depth CPU fixture")
    trial={"base":[0,0],"selected":[0,2],"ignored":[0,1],"both":[0,4]}
    check(factorial(trial,[0,1],"selected")== (2.5,1.) and
          factorial(trial,[1,0],"selected")==(-2.5,-1.),"factorial orientation")
    return dict(blocks=32,shams=len(shams),max_sham=max(shams),parallel_error=result["reconstruction"],
                donor_active=result["donor_active"],factorial_normal=[2.5,1.],factorial_reverse=[-2.5,-1.])


def history():
    archive=verify_sums(BINDING)
    old_plan=read(BINDING/"plan.json")
    prompts=read(BINDING/"prompts.json")
    raw=[json.loads(line) for line in (BINDING/"raw/scores.jsonl").read_text().splitlines()]
    check(old_plan["tokenizer"]==digest(TOKENIZER),"source tokenizer")
    check(len(raw)==len(old_plan["groups"])==96,"binding archive coverage")
    check([r["index"] for r in raw]==list(range(96)),"binding archive index")
    projected=read(BINDING/"raw/runtime.json")
    check(projected["plan"]==digest(BINDING/"plan.json") and projected["scores"]==digest(BINDING/"raw/scores.jsonl")
          and projected["probes"]==digest(BINDING/"raw/probes.bin"),"binding raw envelope")
    check(sha256(json.dumps(projected["weights"],sort_keys=True).encode()).hexdigest()==old_plan["weights_sha256"],
          "binding checkpoint")
    rows,meta=[],[]
    for original,record in zip(old_plan["groups"],raw):
        for side,group in original["arms"].items():
            for arm in ("base","selected","ignored","both"):
                p=prompts[group[arm]]
                z=record["scores"][side]["native"][arm]["native"]
                rows.append(p)
                meta.append(dict(original=original["original"],side=side,cell=arm,logits=z["logits"],
                                 candidate_choice=z["top_candidate"],top=z["top"]))
    check(len(rows)==768 and len({r["prompt_hash"] for r in rows})==768,"technical replay roster")
    return archive,old_plan,rows,meta


def integrity_scorer():
    source=collector()
    source=source[:source.index('    output=Path(sys.argv[1])')]+"""
    output=Path(sys.argv[1])
    rows=list(map(json.loads,(root/"inputs.jsonl").read_text().splitlines()))
    audit_rows=plan["replay"]
    sentinels={}
    max_drift=0.
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH),(output/"scores.jsonl").open("w") as stream:
        for index,(row,old) in enumerate(zip(rows,audit_rows)):
            x=torch.tensor([row["ids"]],device="cuda")
            if index in plan["sentinels"]:
                sentinels[index]=collect(model,x,1)
                z=sentinels[index]["native"]
            else:
                z=model(x,use_cache=False,logits_to_keep=1).logits[0,-1].float()
            c=z[row["candidates"]]
            drift=(c-torch.tensor(old["logits"],device=c.device)).abs().max().item()
            max_drift=max(max_drift,drift)
            assert drift<=.02 and int(c.argmax())==old["candidate_choice"],"archival replay"
            print(json.dumps(dict(index=index,prompt_hash=row["hash"],logits=c.tolist(),
                                  top=int(z.argmax()),drift=drift),allow_nan=False),file=stream)
            if (index+1)%32==0: print(f"Verified replay {index+1}/{len(rows)}",flush=True)
        a,b=(sentinels[j] for j in plan["sentinels"])
        detail=[integrity(model,a,b,1),integrity(model,b,a,1)]
        for r in detail:
            assert r["reconstruction"]==0 and r["donor_active"]>0
            assert all(v==0 for k in ("attention_sham","mlp_sham","residual_sham") for v in r[k].values())
    audit=dict(plan=digest(root/"plan.json"),scores=digest(output/"scores.jsonl"),weights=hashes,
               gpu=torch.cuda.get_device_name(),dtype="float16",max_drift=max_drift,sentinels=detail,rows=len(rows))
    (output/"runtime.json").write_text(json.dumps(audit,indent=2))

if __name__=="__main__":
    main()
"""
    compile(source,"score.py","exec")
    return source


def decisions(folder,body):
    path=folder/"decision_log.md"
    data=("# Protocol locked before scoring\n\n"+body+"\n").encode()
    check(not path.exists() or path.read_bytes()==data,f"frozen decision log {path}")
    path.write_bytes(data)


def freeze_behavior():
    tokenizer=Tokenizer.from_file(str(TOKENIZER))
    overlaps=set()
    for split in COUNTS:
        rows,groups=build(tokenizer,split)
        ids={row["prompt_hash"] for row in rows}
        check(not ids.intersection(overlaps),"split leakage")
        overlaps.update(ids)
        root=OUT/"r25-1"/split
        freeze(root/"manifest.json",dict(stage="R25-1",split=split,originals=len(groups),groups=groups,
                                        rows=rows,provisional=split=="confirmation",tokenizer=digest(TOKENIZER),
                                        spec_sha256=SPEC))


def behavior_package(split,model):
    root=OUT/"r25-1"/split
    manifest=read(root/"manifest.json")
    calibration_hash=None
    if split=="discovery":
        calibration=OUT/"r25-1/calibration"
        calibration_hash=verify_sums(calibration)
        check(read(calibration/"report.json")["gate"]["passed"],"R25-1 competence calibration")
    plan={k:model[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="R25-1",split=split,mode="calibration",n=manifest["originals"],groups=manifest["groups"],
                manifest=digest(root/"manifest.json"),calibration=calibration_hash,
                analysis_sha256=digest(Path(__file__).with_name("report.py")),
                thresholds=dict(competence=.8,same_format_gap=.15,ignored_ratio=.75,min_anchor=.10,draws=10000),
                comparison="Retained factorial base versus same-format filler control. "
                           "Use conflict originals for the ratio gate, with agreement and all variants reported.",
                selection="Plain current-table cue is the fixed primary format. Other format/label controls are secondary.")
    label="Phase 25 A Calibration" if split=="calibration" else "Phase 25 A Discovery"
    package(root,manifest["rows"],plan,source_for("calibration"),label)
    decisions(root,"Keep the original roster intact. Apply the stored per-stratum competence and phenomenon criteria.")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",nargs="?",default="prepare",choices=("prepare","discovery"))
    mode=parser.parse_args().mode
    if mode=="discovery":
        technical=OUT/"r25-0"
        verify_sums(technical)
        check(read(technical/"report.json")["gate"]["passed"],"R25-0 integrity gate")
        behavior_package("discovery",read(technical/"plan.json"))
        return
    previous,model,rows,meta=history()
    fixture=cpu_fixture()
    freeze_behavior()
    root=OUT/"r25-0"
    plan={k:model[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="R25-0",spec_sha256=SPEC,phase24_archive=previous,
                replay=meta,sentinels=[0,4],cpu=fixture,blocks=list(range(1,33)),
                audit_report_sha256=digest(Path(__file__).with_name("report.py")))
    package(root,rows,plan,integrity_scorer(),"Phase 25 R25-0 Integrity")
    freeze(root/"audit.json",dict(status="preflight",source_archive=previous,prompt_count=len(rows),cpu=fixture,
                                 checkpoint=model["weights_sha256"],tokenizer=model["tokenizer"],spec_sha256=SPEC))
    freeze(root/"manifest.json",dict(rows=[dict(prompt_hash=r["prompt_hash"],**m) for r,m in zip(rows,meta)],
                                    rows_sha256=digest(root/"prompts.json"),sentinels=plan["sentinels"]))
    decisions(root,"Replay the Phase 24 source archive as technical data. Check individual restoration at all 32 blocks.")
    behavior_package("calibration",model)
    print("Frozen splits",COUNTS)


if __name__=="__main__":
    main()
