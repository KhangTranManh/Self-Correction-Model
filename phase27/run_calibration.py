"""Freeze, score and report Phase 27A integrity and task competence."""
import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from phase22.fixture import check_hook
from phase23.pilot import Tokenizer
from phase24.edges_report import archive, stat, write_csv
from phase24.extension_report import correct
from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from phase25.prepare import freeze
from phase26.integrity import ROOT as REPLAY, scorer as integrity_scorer
from phase26.run_source_trust import ROOT as TRUST
from .design import ATTRIBUTES, FORMS, calibration

ROOT=Path("outputs/phase27/saa/27a")
TITLE="Phase 27 Calibration"
REF="khangkxcp/phase-27-calibration"
SPEC="c8eda1e543b95d352df2f498edce579d8275cbc7d02ac4fc94b70e1c646431d7"
N=24
DOC=Path(__file__).with_name("README.md")
START="<!-- phase27-calibration:start -->"
END="<!-- phase27-calibration:end -->"


def scorer():
    old=integrity_scorer()
    start=old.index("    max_drift=0.",old.index("def main():"))
    end=old.index("    audit=",start)
    return old[:start]+"""
    max_drift=0.
    replay=[]
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH),(output/"scores.jsonl").open("w") as stream:
        for pair in plan["replay"]:
            saved=[capture_boundaries(model,rows[arm["row"]],[19]) for arm in pair]
            for i,arm in enumerate(pair):
                ref,native=saved[i]
                donor,other=saved[1-i]
                opts=rows[arm["row"]]["candidates"]
                z=native[opts]
                expected=torch.tensor(arm["logits"],device=z.device)
                drift=(z-expected).abs().max().item()
                max_drift=max(max_drift,drift)
                assert drift<=.02 and int(z.argmax())==int(expected.argmax()),"archived candidate parity"
                state=ref[19][0]
                edit=state.clone()
                assert torch.equal(replay_suffix(model,ref,19,edit),native),"self-sham"
                edit.copy_(donor[19][0])
                assert torch.equal(replay_suffix(model,ref,19,edit),other),"full donor"
                edit.copy_(state)
                assert torch.equal(replay_suffix(model,ref,19,edit),native),"exact restore"
                replay.append(dict(row=arm["row"],logits=z.tolist(),drift=drift,self_sham=True,
                                   full_donor=True,restore=True))
        for i,group in enumerate(plan["groups"]):
            cache={}
            scores={}
            for key,j in group["rows"].items():
                if j not in cache:
                    row=rows[j]
                    cache[j]=observe_logits(forward(model,row),row["candidates"])
                scores[key]=cache[j]
            print(json.dumps(dict(index=i,original=group["original"],scores=scores),allow_nan=False),file=stream)
            stream.flush()
            if (i+1)%4==0: print(f"Verified {i+1}/{len(plan['groups'])} Phase 27 calibration originals",flush=True)
    (output/"replay.json").write_text(json.dumps(replay))
"""+old[end:].replace("drift=max_drift)","drift=max_drift,replay=digest(output/'replay.json'))")


def prepare():
    archives={k:verify_sums(p) for k,p in (("26A",REPLAY),("26H",TRUST))}
    old,_,verified=archive(REPLAY)
    check(read(REPLAY/"report.json")["passed"],"verified replay")
    check(digest(TOKENIZER)==old["tokenizer"],"frozen tokenizer")
    rows,groups=calibration(Tokenizer.from_file(str(TOKENIZER)),N)
    # Collapse identical prompt/candidate pairs for inference while retaining every scored role.
    unique,indices,roster=[],{},[]
    for row in rows:
        key=row["prompt_hash"],tuple(row["candidate_ids"])
        if key not in indices:
            indices[key]=len(unique)
            unique.append(row)
        roster.append(indices[key])
        check(unique[indices[key]]["gold"]==row["gold"],"duplicate must keep the same label")
    check(len(groups)==N and len(rows)==N*120,"full competence roster")
    for group in groups:
        group["rows"]={key:roster[j] for key,j in group["rows"].items()}
        for family in ATTRIBUTES:
            for form in FORMS:
                for task in ("attribute","answer"):
                    x,y=(unique[group["rows"][f"{family}_{form}_{side}_{task}"]]["input_ids"] for side in ("X","Y"))
                    group["cases"][f"{family}_{form}_X_{task}"]["assignment_token_lengths"]=[len(x),len(y)]
                    group["cases"][f"{family}_{form}_X_{task}"]["positional_patch_ready"]=False
    prior=read(REPLAY/"prompts.json")
    replay=[]
    for group,record in zip(old["groups"][:2],verified[:2]):
        arms=[]
        for side in ("X","Y"):
            arms.append(dict(row=len(unique),logits=record["arms"][side]["native"]))
            unique.append(prior[group["arms"][side]["row"]])
        replay.append(arms)
    torch.set_num_threads(2)
    fixture=check_hook()
    check(fixture["self_sham_logit_max_error"]<=1e-6,"integrity fixture")
    plan={k:old[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="27A",spec=SPEC,sources=archives,groups=groups,replay=replay,analysis_sha256=digest(Path(__file__)),
                thresholds=dict(attribute=.8,isolated=.8,oracle=.9),cpu_fixture=fixture)
    code=scorer()
    compile(code,"score.py","exec")
    package(ROOT,unique,plan,code,TITLE)
    freeze(ROOT/"manifest.json",dict(groups=groups,replay=replay,scored_roles=len(rows),
                                    calibration_unique=len(unique)-len(replay)*2,sources=archives))
    freeze(ROOT/"audit.json",dict(spec=SPEC,tokenizer=plan["tokenizer"],sources=archives,cpu_fixture=fixture,
                                note="Behavioral calibration only. Positional span alignment is deferred to the patch panel."))


def analyze():
    plan,run,raw=archive(ROOT)
    check(digest(Path(__file__))==plan["analysis_sha256"] and len(raw)==N==run["groups"],"frozen analysis")
    check(digest(ROOT/"raw/replay.json")==run["replay"] and run["drift"]<=.02,"archived replay identity")
    replay=read(ROOT/"raw/replay.json")
    check(len(replay)==4 and all(r["restore"] and r["self_sham"] and r["full_donor"] for r in replay),
          "replay checks")
    prompts=read(ROOT/"prompts.json")
    cases=[]
    for i,(group,record) in enumerate(zip(plan["groups"],raw)):
        check(record["index"]==i and record["original"]==group["original"]
              and set(record["scores"])==set(group["rows"]),"complete original")
        for key,z in record["scores"].items():
            row=prompts[group["rows"][key]]
            meta=group["cases"][key]
            gold=row["gold"]
            scores=z["logits"]
            margin=scores[gold]-max(value for j,value in enumerate(scores) if j!=gold)
            cases.append(dict(original=group["original"],stratum=group["stratum"],run="27A",dtype=run["dtype"],
                              family=meta["family"],wording=meta["wording"],task=meta["task"],favored=meta["favored"],
                              answer_pair=" / ".join(meta["pair"]),map_X=meta["map_X"],map_Y=meta["map_Y"],
                              truth=meta["truth"],policy=meta["family"] if meta["truth"] is not None else None,
                              order="".join(meta["order"]),attribute_first=meta["attribute_first"],
                              prompt_hash=row["prompt_hash"],candidate_ids=json.dumps(row["candidate_ids"]),
                              candidate_order=json.dumps(row["candidate_order"]),logits=json.dumps(scores),
                              choice=z["top_candidate"],top_token=z["top"],margin=margin,
                              correct=correct(z,row),invalid=int(z["top"] not in row["candidate_ids"])))
    write_csv(ROOT/"behavior.csv",cases)
    profile={}
    for family in ATTRIBUTES:
        profile[family]={}
        for form in FORMS:
            subset=[r for r in cases if (r["family"],r["wording"])==(family,form)]
            results={}
            for task in sorted({r["task"] for r in subset}):
                rows=[r for r in subset if r["task"]==task]
                results[task]=dict(stat(rows,"correct"),n=len(rows),correct=sum(r["correct"] for r in rows),
                                  invalid=mean(r["invalid"] for r in rows))
            results["passed"]=all(results[t]["mean"]>=value for t,value in plan["thresholds"].items())
            profile[family][form]=results
    passed=all(s["passed"] for f in profile.values() for s in f.values())
    result=dict(originals=N,scored_roles=len(cases),runtime=run,profile=profile,
                gate=dict(integrity=True,assessment=passed))
    freeze(ROOT/"report.json",result)
    report=["# Phase 27A calibration","",
            f"Integrity passed. Archived drift {run['drift']:.5f} logit. Assessment {'passed' if passed else 'fell below criterion'}.","",
            "| Attribute | Wording | Attribute | Cue only | Isolated | Oracle | Joined | Passed |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for family,forms in profile.items():
        for form,m in forms.items():
            values=" | ".join(f"{m[t]['correct']}/{m[t]['n']}" for t in ("attribute","cue_only","isolated","oracle","answer"))
            report.append(f"| {family} | {form} | {values} | {'Yes' if m['passed'] else 'No'} |")
    report.extend(["","The no-evidence arm is scored against a hidden reference for nuisance analysis. It has no policy gold.",""])
    (ROOT/"report.md").write_text("\n".join(report),encoding="utf8")
    files=("plan.json","manifest.json","audit.json","prompts.json","raw/scores.jsonl","raw/replay.json",
           "raw/runtime.json","behavior.csv","report.json","report.md")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/n)}  {n}\n" for n in files),encoding="utf8")
    verify_sums(ROOT)
    text=DOC.read_text(encoding="utf8")
    head,tail=text.split(START,1)
    rendered="\n".join(report[2:]+["[Run artifacts](../outputs/phase27/saa/27a/report.md) · "
                                  "[Case scores](../outputs/phase27/saa/27a/behavior.csv)"])
    DOC.write_text(head+START+"\n"+rendered+"\n"+END+tail.split(END,1)[1],encoding="utf8")
    print("\n".join(report))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","analyze"))
    {"prepare":prepare,"analyze":analyze}[parser.parse_args().action]()
