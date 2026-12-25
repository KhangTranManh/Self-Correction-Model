"""Lock an independent R25-4 confirmation after the circuit discovery screen."""
import json
from pathlib import Path
import re

from phase23.pilot import Tokenizer
from phase24.prepare import TOKENIZER,check,digest,package,read,verify_sums
from .design import build
from .prepare import OUT,freeze
from .run_circuit import EARLY, ROOT as CIRCUIT,scorer as circuit_source
from .run_trace import CELLS
from .selector_design import make_row,repeat_cue

ROOT=OUT/"r25-4"
TITLE="Phase 25 R25-4 Circuit Confirmation"
REF="khangkxcp/phase-25-r25-4-circuit-confirmation"


def transform(tokenizer,row,code,alternate,with_cue=True):
    text=row["prompt"]
    labels=("X","Y")
    options=row["candidate_order"]
    if with_cue:
        chunks=text.split("\n\n")
        text="\n\n".join(repeat_cue(chunk) for chunk in chunks)
    if alternate:
        text=re.sub(r"\b[XY]\b",lambda m:{"X":"J","Y":"K"}[m[0]],text)
        text=re.sub(r"Color for ([ABCD]):",r"Color from the chosen table for \1:",text)
        labels=("J","K")
        options=[{"X":"J","Y":"K"}.get(word,word) for word in options]
    result=make_row(tokenizer,text,options,row["gold"],row["treatment"],code,labels=labels)
    if alternate and result["spans"]["sources"]:
        result["spans"]["sources"]={k:result["spans"]["sources"][v] for k,v in zip("XY",labels)}
    return result


def scorer():
    code=circuit_source()
    anchor='            print(json.dumps(dict(index=index,results=output_rows),allow_nan=False),file=stream)'
    insert="""            probes={}
            for a,checks in g["checks"].items():
                probes[a]={}
                for name,j in checks.items():
                    row=rows[j]
                    probes[a][name]=observe_logits(forward(model,row),row["candidates"])
            print(json.dumps(dict(index=index,results=output_rows,checks=probes),allow_nan=False),file=stream)"""
    check(code.count(anchor)==1,"confirmation report injection point")
    result=code.replace(anchor,insert).replace('plan["seed"]+index*11,index==0)',
                                               'plan["seed"]+index*11,index==0,with_local=True)')
    compile(result,"score.py","exec")
    return result


def independent_roster(tokenizer,n,manifest):
    candidates,originals=build(tokenizer,"confirmation",n)
    check(n>=manifest["originals"] and originals[:manifest["originals"]]==manifest["groups"]
          and candidates[:len(manifest["rows"])]==manifest["rows"],"keep frozen reserve as the starting roster")
    prefix=OUT/"r25-1"
    prior_subjects=set()
    prior_hashes=set()
    sources={}
    for split in ("calibration","discovery","selector-recovery"):
        source=prefix/split
        path=source/"manifest.json"
        data=read(path)
        sources[split]=digest(path)
        if split=="selector-recovery":
            prompts_path=source/"prompts.json"
            prompts=read(prompts_path)
            sources["selector-recovery-prompts"]=digest(prompts_path)
            ids={int(re.search(r"^Registry item: registry parcel (\d+)\.$",
                               prompts[g["arms"]["X"]["combined"]["plain"]["base"]]["prompt"],
                               re.MULTILINE)[1]) for g in data["groups"]}
        else:
            prompts=data["rows"]
            ids={int(g["subject"].split()[-1]) for g in data["groups"]}
        check(len(ids)==len(data["groups"]),f"unique subjects in {split}")
        prior_subjects.update(ids)
        prior_hashes.update(r["prompt_hash"] for r in prompts)
    original_ids=[int(g["subject"].split()[-1]) for g in originals]
    replacement_seeds={seed:260400+i for i,seed in enumerate(original_ids) if seed in prior_subjects}
    if replacement_seeds:
        candidates,updated=build(tokenizer,"confirmation",n,replacement_seeds=replacement_seeds)
        check(all({k:v for k,v in g.items() if k not in ("subject","remap")}==
                  {k:v for k,v in u.items() if k not in ("subject","remap")}
                  for g,u in zip(originals,updated)),"replacement preserves experimental design")
        originals=updated
    final_ids={int(g["subject"].split()[-1]) for g in originals}
    check(len(final_ids)==n and not final_ids & prior_subjects,"subject independence from all prior cohorts")
    check(not prior_hashes.intersection(r["prompt_hash"] for r in candidates),"prompt independence")
    audit=dict(prior_cohorts=sources,prior_subjects=len(prior_subjects),
               unchanged=n-len(replacement_seeds),replacement_seeds=replacement_seeds)
    return candidates,originals,audit,prior_hashes


def main():
    screened=next((root for root in (EARLY,CIRCUIT) if (root/"report.json").is_file()
                   and read(root/"report.json")["gate"]["screen"]),None)
    check(screened is not None,"passing receiver screen")
    archive=verify_sums(screened)
    report=read(screened/"report.json")
    locked=report["confirmable"]
    check(bool(locked),"receiver discovery prerequisite")
    review={k:report["summary"][k]["power"] for k in locked}
    n=max(x["minimum_required"] for x in review.values())
    check(n>=192 and n%32==0,"powered balanced sample")
    old=read(screened/"plan.json")
    tok=Tokenizer.from_file(str(TOKENIZER))
    check(digest(TOKENIZER)==old["tokenizer"],"frozen tokenizer")
    manifest=read(OUT/"r25-1/confirmation/manifest.json")
    extended=n>manifest["originals"]
    candidates,originals,audit,prior_hashes=independent_roster(tok,n,manifest)
    rows,groups,meta=[],[],[]
    for i,g in enumerate(originals):
        alt=(i//16+g["stratum"])%2==1
        result=dict(original=g["original"],subject=g["subject"],stratum=g["stratum"],mode=g["mode"],
                    alternate=alt,cells={},checks={},remap=g["remap"])
        for a in ("X","Y"):
            result["cells"][a]={}
            result["checks"][a]={}
            for k in CELLS:
                r=transform(tok,candidates[g[a][k]],g["queried_code"],alt)
                result["cells"][a][k]=len(rows)
                rows.append(r)
                meta.append(dict(spans=r["spans"]))
            for name in ("select","isolated"):
                r=transform(tok,candidates[g["rows"][a+"_"+name]],g["queried_code"],alt,with_cue=name=="select")
                result["checks"][a][name]=len(rows)
                rows.append(r)
                meta.append(dict(spans=r["spans"]))
        groups.append(result)
    hashes={r["prompt_hash"] for r in rows}
    check(len(groups)==n and len(hashes)==len(rows) and not hashes & prior_hashes,"fresh confirmation roster")
    receivers={}
    for key in locked:
        r=report["summary"][key]
        entry=r["candidate"]
        b=entry["block"]
        receivers.setdefault(b,dict(entry,operations=[]))["operations"].append(r["operation"])
    plan={k:old[k] for k in ("repo","commit","revision","weights_sha256","tokenizer","boundary","route","gates")}
    plan.update(stage="R25-4 independent circuits",n=n,groups=groups,meta=meta,candidates=list(receivers.values()),
                seed=254390,locked=locked,power_review=review,circuit_archive=archive,circuit_screen=screened.name,
                confirmation_reserve=digest(OUT/"r25-1/confirmation/manifest.json"),
                extended=extended,independence=audit,gold=[r["gold"] for r in rows],
                report_sha256=digest(Path(__file__).with_name("confirm_report.py")),
                criterion="Native S32 receiver effect >=0.02, paired CI above zero, Holm under sham and equal-norm noise, "
                          "positive reverse effect, original-level competence on standard/alternate wording and labels.")
    package(ROOT,rows,plan,scorer(),TITLE)
    freeze(ROOT/"manifest.json",dict(groups=groups,locked=locked,source=archive,
                                    prompts=[r["prompt_hash"] for r in rows]))
    (ROOT/"decision_log.md").write_text("# Independent circuit lock\n\n"+json.dumps(
        {k:plan[k] for k in ("locked","power_review","extended","independence","criterion")},
        indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
