"""Freeze and launch the Phase 24 P0 strength-by-validity panel."""
import json
from pathlib import Path

from phase23.pilot import Tokenizer
from .prepare import TOKENIZER, check, digest, package, read, verify_sums
from .run_extension import OUT, SCAN, source_for
from .validity_data import COUNTS, FORMATS, build

ROOT=OUT/"p0-strength-validity"
TITLE="Phase 24 P0 Strength Validity"
REF="khangkxcp/phase-24-p0-strength-validity"


def scorer():
    source=source_for("core")
    helper=Path(__file__).with_name("validity_gpu.py").read_text()
    source=source.replace("def main():",helper+"\n\ndef main():")
    start=source.index('        for index, group in enumerate(plan["groups"]):')
    end=source.index("    audit=",start)
    result=source[:start]+"""
        calibration=[g for g in plan["groups"] if g["split"]=="calibration"]
        formats=plan["formats"]
        calibration_results={}
        for style in formats:
            values=evaluate_format(model,calibration,rows,plan,style)
            calibration_results[style]=competence(calibration,values,plan,style)
            for index, row in enumerate(values):
                print(json.dumps(dict(index=index,format=style,split="calibration",native=row),
                                 allow_nan=False),file=stream)
        style=choose_format(calibration_results,formats,plan["criteria"]["competence"])
        print("Calibration summary",json.dumps(calibration_results),flush=True)
        print("Locked selection procedure chose",style,flush=True)
        fresh=[g for g in plan["groups"] if g["split"]=="fresh"]
        for index, group in enumerate(fresh):
            group_rows={k:rows[j] for k,j in group["formats"][style].items()}
            payload=dose_panel(model,group_rows,index,plan["blocks"],plan["doses"])
            print(json.dumps(dict(index=index,format=style,split="fresh",**payload),allow_nan=False),file=stream)
            stream.flush()
            if (index+1)%8==0 or index+1==len(fresh):
                print(f"Verified {index+1}/{len(fresh)} P0 groups",flush=True)
"""+source[end:]
    compile(result,"score.py","exec")
    return result


def main():
    previous=OUT/"r24-3/core"
    history=verify_sums(previous)
    model=read(SCAN/"plan.json")
    check(digest(TOKENIZER)==model["tokenizer"],"frozen tokenizer")
    rows,groups=build(Tokenizer.from_file(str(TOKENIZER)))
    previous_hashes={r["prompt_hash"] for folder in (SCAN,previous,OUT/"r24-4")
                     for r in read(folder/"prompts.json")}
    check(not previous_hashes.intersection(r["prompt_hash"] for r in rows),"fresh prompts")
    plan={k:model[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="Phase 24 P0 strength by validity",groups=groups,counts=COUNTS,formats=FORMATS,
                blocks=[30,31,32],doses=[-1,-.5,0,.5,1],gold=[r["gold"] for r in rows],
                report_sha256=digest(Path(__file__).with_name("validity_report.py")),
                history=history, criteria=dict(competence=.8,min_signal=.1,material=.02,bootstrap=10000),
                primary="B31 S32 K slope with A active minus B active. K is the change under holding the "
                        "two writes at their 0-dose values, and its slope is [K(+1)-K(-1)]/2 in the A-minus-B "
                        "answer orientation. Holm over B31 interaction and its differences vs noise, B30 and B32.",
                direction="Single-rule A minus single-rule B final-query state at the input of each block. "
                          "Common 1x norm is the original S30 direction norm. Same vector for both validity prompts.",
                selection="Highest calibration gate status, minimum cell accuracy, mean accuracy, then form order. "
                          "If calibration or fresh competence fails, retain all data and describe mechanisms exploratorily.",
                gate="80% in all strata and arms for single-rule task, validity probe and dual-rule application.")
    package(ROOT,rows,plan,scorer(),TITLE)
    (ROOT/"decision_log.md").write_text("# P0 lock before scoring\n\n"+json.dumps(
        {k:plan[k] for k in ("counts","criteria","primary","direction","selection","gate")},indent=2)+"\n",
        encoding="utf8")


if __name__=="__main__":
    main()
