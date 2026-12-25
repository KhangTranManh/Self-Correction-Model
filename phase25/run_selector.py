"""Package the R25-1 selector rescue and conditional discovery."""
import json
from pathlib import Path

from phase23.pilot import Tokenizer
from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from phase24.run_extension import source_for
from .prepare import OUT, SPEC
from .selector_design import MODES, REPEATED, build_selector_panel

ROOT=OUT/"r25-1/selector-recovery"
TITLE="Phase 25 Selector Recovery"
REF="khangkxcp/phase-25-selector-recovery"


def scorer():
    helper=Path(__file__).with_name("selector_gpu.py").read_text()
    code=source_for("calibration").replace("def main():",helper+"\n\ndef main():")
    start=code.index('        for index, group in enumerate(plan["groups"]):')
    end=code.index("    audit=",start)
    result=code[:start]+"""
        methods=plan["methods"]
        cal=[g for g in plan["groups"] if g["split"]=="calibration"]
        discovery=[g for g in plan["groups"] if g["split"]=="discovery"]
        records=[]
        for index,g in enumerate(cal):
            data=evaluate_selector(model,rows,g,methods,("plain","repeat"))
            records.append(data)
            print(json.dumps(dict(split="calibration",index=index,native=data),allow_nan=False),file=stream)
            stream.flush()
            if (index+1)%8==0: print(f"Verified {index+1}/{len(cal)} selector calibration originals",flush=True)
        summary=rates(cal,records,methods,plan["gold"])
        chosen,passed=choose(summary,methods,plan["thresholds"]["competence"])
        print(f"Selector choice {chosen}; calibration gate {passed}",flush=True)
        alias=list(dict.fromkeys(("baseline",chosen)))
        for index,g in enumerate(cal):
            data=evaluate_alias(model,rows,g,alias)
            print(json.dumps(dict(split="alias",index=index,native=data),allow_nan=False),file=stream)
        if passed:
            kind="repeat" if chosen in plan["repeated"] else "plain"
            for index,g in enumerate(discovery):
                data=evaluate_selector(model,rows,g,[chosen],(kind,),full=True)
                print(json.dumps(dict(split="discovery",index=index,native=data),allow_nan=False),file=stream)
                stream.flush()
                if (index+1)%8==0: print(f"Verified {index+1}/{len(discovery)} selector discovery originals",flush=True)
        written=len(cal)*2+(len(discovery) if passed else 0)
"""+code[end:]
    result=result.replace('dtype="float16", groups=len(plan["groups"]))',
                          'dtype="float16", groups=written, chosen=chosen, passed=bool(passed))')
    compile(result,"score.py","exec")
    return result


def main():
    technical=OUT/"r25-0"
    baseline=OUT/"r25-1/calibration"
    origin=verify_sums(technical)
    diagnostic=verify_sums(baseline)
    check(read(technical/"report.json")["gate"]["passed"],"integrity prerequisite")
    check(not read(baseline/"report.json")["gate"]["passed"],"recovery applies to failed calibration")
    model=read(technical/"plan.json")
    check(digest(TOKENIZER)==model["tokenizer"],"locked tokenizer")
    discovery=OUT/"r25-1/discovery/manifest.json"
    check(not (discovery.parent/"raw").exists(),"discovery reservation remains unscored")
    rows,groups=build_selector_panel(Tokenizer.from_file(str(TOKENIZER)),read(discovery))
    old_hashes={r["prompt_hash"] for r in read(baseline/"prompts.json")}
    check(not old_hashes.intersection(r["prompt_hash"] for r in rows),"old calibration is excluded")
    manifest=dict(original_discovery=digest(discovery),groups=groups,
                  prompts=[r["prompt_hash"] for r in rows],spec_sha256=SPEC)
    from .prepare import freeze
    freeze(ROOT/"manifest.json",manifest)
    plan={k:model[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="R25-1 selector recovery",groups=groups,methods=MODES,repeated=REPEATED,
                gold=[r["gold"] for r in rows],phase25_integrity=origin,calibration_archive=diagnostic,
                manifest=digest(ROOT/"manifest.json"),
                report_sha256=digest(Path(__file__).with_name("selector_report.py")),
                thresholds=dict(competence=.8,same_format_gap=.15,ignored_ratio=.75,min_anchor=.10),
                selection="Rank fresh calibration by gate, minimum stratum/label accuracy, aggregate accuracy, "
                          "then locked order. Yes/no counts only a unique Yes.",
                routing="Decode the model's board choice and score isolated and named retained lookups. "
                        "An ambiguous selector yields no final choice. Compare with oracle routing.",
                discovery="Only after selector and isolated pass. Keep pre-reserved originals and physical mappings. "
                          "Use repeated cue in all combined cells only if the chosen selector repeats it. "
                          "Recheck competence and source effects independently.")
    package(ROOT,rows,plan,scorer(),TITLE)
    (ROOT/"decision_log.md").write_text("# Locked selector rescue before scoring\n\n"+json.dumps(
        {k:plan[k] for k in ("thresholds","selection","routing","discovery")},indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
