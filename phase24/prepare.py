"""Audit prior archives and freeze R24-0 on the existing Pythia snapshot."""
import json
from pathlib import Path

from phase22.closeout import ROOT as P22, verified
from phase23.gpu.calibrate import package
from phase23.gpu.lookup import build
from phase23.pilot import ROOT as P23, TOKENIZER, TOKENIZER_HASH, check, digest, read
from .hooks import cpu_fixture

OUT=Path("outputs/phase24/lrcm/r24-0")
SPEC="871dd485c42d8528671f84c27fc2e09e844762beae50ac469aee19e33305c3ec"
PILOT=("goblet","cobblestone","mortar","sickle","spindle","clapper","lectern","skillet")


def verify_sums(folder):
    entries=(folder/"SHA256SUMS").read_text().splitlines()
    check(bool(entries),folder)
    for line in entries:
        expected,name=line.split("  ",1)
        check(digest(folder/name)==expected,folder/name)
    return digest(folder/"SHA256SUMS")


def collector():
    directory=Path(__file__).parents[1]/"phase23"/"gpu"
    code=(directory/"score.py").read_text()
    code=code.replace("def main():",Path(__file__).with_name("hooks.py").read_text()+"\n\ndef main():")
    code=code[:code.index("    mlp = model")]+"""    cfg=model.config
    assert (cfg.num_hidden_layers,cfg.num_attention_heads,cfg.intermediate_size)==(32,32,16384)
    assert cfg.use_parallel_residual and cfg.hidden_size==4096
    output=Path(sys.argv[1])
    rows=list(map(json.loads,(root/"inputs.jsonl").read_text().splitlines()))
    assert len(rows)==48
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH),(output/"scores.jsonl").open("w") as f:
        for i in range(0,len(rows),2):
            pair=rows[i:i+2]
            cached=[collect(model,torch.tensor([r["ids"]],device="cuda"),28) for r in pair]
            for j,row in enumerate(pair):
                values=integrity(model,cached[j],cached[1-j],28)
                print(json.dumps(dict(prompt_hash=row["hash"],logits=cached[j]["native"][row["candidates"]].tolist(),
                                      **values),allow_nan=False),file=f)
            if i%8==0: print(f"Verified pair {i//2+1}/{len(rows)//2}",flush=True)
    audit=dict(plan=digest(root/"plan.json"),scores=digest(output/"scores.jsonl"),weights=hashes,
               gpu=torch.cuda.get_device_name(),dtype="float16",torch=str(torch.__version__),
               geometry=[cfg.num_hidden_layers,cfg.num_attention_heads,cfg.intermediate_size,cfg.hidden_size])
    (output/"runtime.json").write_text(json.dumps(audit,indent=2))

if __name__=="__main__":
    main()
"""
    compile(code,"score.py","exec")
    return code


def prepare():
    check(digest(TOKENIZER)==TOKENIZER_HASH,"tokenizer")
    folder=P23.parent
    archive_ids={run:verify_sums(folder/run) for run in (
        "r23-1","r23-2","r23-3","followup","followup-causal","b31-sources")}
    p22_ledger={}
    archive22={}
    for run in ("r22-3-i","r22-4"):
        _,score=verified(run)
        p22_ledger[run]=dict(sha256=digest(P22/run/"manifest.json"), rows=len(score),
                             originals=len({r["item_id"] for r in score}))
        archive22[run]={r["id"]:r for r in score}
    previous=read(folder/"r23-1/plan.json")
    want=("N","Q")
    prompts=[]
    found=set()
    phase22=read(P22/"r22-4/manifest.json")
    for case in phase22["cases"]:
        if case["pair"] in found:
            continue
        sides=archive22["r22-4"][case["id"]]["sides"]
        for arm in ("agreement","conflict"):
            cell=case["cells"][arm]
            expect=sides[arm]["arms"]["native"]["logits"][-1]
            if cell["gold_index"]:
                expect=expect[::-1]
            prompts.append(dict(origin="phase22",original_id=case["item_id"],treatment=arm,
                                input_ids=cell["tokens"],candidate_ids=cell["candidate_ids"],
                                prompt_hash=cell["prompt_sha256"],prompt=cell["prompt"],expected=expect))
        found.add(case["pair"])
    check(len(found)==8,"eight Phase 22 answer pairs")
    frozen_rows=read(folder/"r23-1/prompts.json")
    saved={r["prompt_hash"]:r["logits"] for r in map(json.loads,(folder/"r23-1/raw/scores.jsonl").read_text().splitlines())}

    def select(rows, origin):
        buckets={}
        for row in rows:
            if row["variant_id"]==0 and row["treatment"] in want and row["gold"]!=row["proposal"]:
                buckets.setdefault(row["stratum"],{}).setdefault(row["treatment"],row)
        check(len(buckets)==8,origin)
        for stratum,group in sorted(buckets.items()):
            selected=[group[arm] for arm in want]
            check(len({(r["original_id"],r["proposal"],tuple(r["candidate_ids"])) for r in selected})==1,origin)
            for row in selected:
                prompts.append(dict(row,origin=origin,expected=saved.get(row["prompt_hash"])))

    select(frozen_rows,"phase23")
    tech=build(PILOT,("table",),id_prefix="p24-tech")
    select(tech,"new_technical")
    check(len(prompts)==48 and len({r["prompt_hash"] for r in prompts})==48,"technical cohort")
    archived_hashes=set()
    for file in folder.glob("r23-*/prompts.json"):
        archived_hashes.update(r["prompt_hash"] for r in read(file))
    check(not any(r["prompt_hash"] in archived_hashes for r in prompts if r["origin"]=="new_technical"),"technical overlap")
    fixture=cpu_fixture()
    plan={k:previous[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="R24-0",spec_sha256=SPEC,scope="technical only",anchors={"Phase22":["B18H21 swap","S19 full/direct/remainder"],
                "Phase23":["pending","endorse","challenge"]},phase22_archive=p22_ledger,phase23_archive=archive_ids,
                cpu_fixture=fixture,technical_originals=PILOT,conditions=48,reference_rows=32,
                blocks=[28,29,30,31,32],start_state=27,thresholds=dict(cpu=1e-6,gpu_replay=.02,gpu_reconstruction=0.,sham=0.),
                used_confirmation_reserves="Phase 22 and 23 historical only")
    package(OUT,prompts,plan,collector(),"Phase 24 LRCM Integrity")
    print(fixture)


if __name__=="__main__":
    prepare()
