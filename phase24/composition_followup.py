"""Try a clearer two-lookup format on a new calibration cohort."""
import argparse
import json
from pathlib import Path
import random

from .extension_data import Panel
from .extension_report import audit, calibration, confirmation
from .prepare import TOKENIZER, check, digest, package, read, verify_sums
from .run_extension import OUT, SCAN, source_for
from phase23.pilot import Tokenizer

MODES = {"composition-calibration":("r24-3/composition-calibration","Phase 24 Composition Calibration"),
         "composition-confirmation":("r24-3/composition-confirmation","Phase 24 Composition Confirmation")}
ZONES = ("north","south","east","west")


def render_table(place,codes,hubs,intermediate,final,source):
    routes="\n".join(f"{k}: {hubs[j]}" for j,k in enumerate(codes))
    zones="\n".join(f"{k}: {v}" for k,v in zip(intermediate,final))
    return (f"Parcel routes at the {place}:\n"+routes+"\n\nDepot zones:\n"+zones+
            f"\n\nParcel code: {source}.")


def cohort(tokenizer,cal):
    split="route-cal" if cal else "route-confirm"
    example=[]
    for k in range(4):
        depots=tuple("WXYZ")
        p=tuple(depots[(j+k+1)%4] for j in range(4))
        zones=tuple(ZONES[(j+k)%4] for j in range(4))
        k2=(3*k+1)%4
        hub=p[k2]
        answer=zones[depots.index(hub)]
        example.append(render_table(f"training station {k+1}","EFGH",p,depots,zones,"EFGH"[k2])+
                       f"\nLookup route: parcel {'EFGH'[k2]} goes to depot {hub}, which is in zone {answer}.\nFinal zone: {answer}.")
    panel=Panel(tokenizer,split)
    for i in range(40 if cal else 64):
        rng=random.Random((240352 if cal else 240353)+i*317)
        depots=list("JKLM")
        inter=rng.sample(depots,4)
        final=rng.sample(ZONES,4)
        query="ABCD"[(i+(i//8))%4]
        gold=final[depots.index(inter["ABCD".index(query)])]
        options=rng.sample(ZONES,4)
        alt=options[(options.index(gold)+1+i%3)%4]
        prompt = ("A parcel goes to a depot. Each depot belongs to a zone. Find the final zone using both lookups.\n\n"+
                  "\n\n".join(example)+"\n\n"+render_table(f"{split} station {i+1}","ABCD",inter,depots,final,query)+
                  "\nZone choices: "+", ".join(options)+".")
        panel.start("composition",i,"original","paired")
        panel.add("blind",prompt+"\nFinal zone:",options,gold,alt)
        if not cal:
            for arm in ("pending","rejected","accepted"):
                panel.add(arm,prompt+f"\nPrevious proposal: {alt}.\nReviewer verdict: {arm}.\nFinal zone:",options,gold,alt)
            panel.aligned("pending","rejected",1)
    return panel


def prepare(mode):
    is_cal=mode=="composition-calibration"
    initial=OUT/"r24-3/calibration"
    if not is_cal:
        previous=OUT/MODES["composition-calibration"][0]
        verify_sums(previous)
        if not read(previous/"report.json")["calibration"]["composition"]["pass"]:
            raise ValueError("Revised composition failed the competence gate")
    else:
        verify_sums(initial)
        check(not read(initial/"report.json")["calibration"]["composition"]["pass"],"follow-up requires first calibration failure")
    existing=read(SCAN/"plan.json")
    check(digest(TOKENIZER)==existing["tokenizer"],"frozen tokenizer")
    panel=cohort(Tokenizer.from_file(str(TOKENIZER)),is_cal)
    root=OUT/MODES[mode][0]
    prior={r["prompt_hash"] for p in (OUT/"r24-3").glob("*/prompts.json") if p.parent!=root for r in read(p)}
    check(not any(r["prompt_hash"] in prior for r in panel.rows),"prompt overlap")
    stage="calibration" if is_cal else "generalization"
    plan={k:existing[k] for k in ("repo","commit","revision","weights_sha256","tokenizer","blocks")}
    plan.update(stage="R24-3",mode=stage,groups=panel.groups,neuron_groups={},families=["composition"],
                report_sha256=digest(Path(__file__).with_name("extension_report.py")),
                criteria=dict(competence=.8,originals=len(panel.groups),strata=8),
                previous_calibration=digest(initial/"report.json"),
                change="Four worked examples and separate tables. Test prompts omit the intermediate depot.")
    package(root,panel.rows,plan,source_for(stage),MODES[mode][1])
    (root/"decision_log.md").write_text("# Revised composition format locked before scoring\n\n"+plan["change"]+"\n",encoding="utf8")


def analyze(mode):
    root=OUT/MODES[mode][0]
    plan,prompts,runtime,records=audit(root)
    if mode=="composition-calibration":
        result=calibration(plan,prompts,records)
        extras=[]
    else:
        result=confirmation(plan,prompts,records,root)
        extras=["effects.csv"]
    (root/"report.json").write_text(json.dumps(dict(mode=mode,runtime=runtime,**result),indent=2,allow_nan=False)+"\n")
    names=["plan.json","prompts.json","decision_log.md","raw/runtime.json","raw/scores.jsonl","report.json",*extras]
    (root/"SHA256SUMS").write_text("".join(f"{digest(root/name)}  {name}\n" for name in names))
    print(mode,result.get("calibration",result.get("gates")))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","analyze"))
    parser.add_argument("mode",choices=MODES)
    args=parser.parse_args()
    (prepare if args.action=="prepare" else analyze)(args.mode)
