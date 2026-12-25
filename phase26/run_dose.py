"""Freeze the 26D dose sweep and archive its descriptive effects."""
import argparse
import json
from pathlib import Path
from statistics import mean

from phase24.edges_report import archive, write_csv
from phase24.prepare import check, digest, package, read, verify_sums
from phase25.prepare import freeze
from .run_sensitivity import ROOT as SENSITIVITY, scorer as sensitivity_scorer
from .run_propagation import ROOT as PROPAGATION

ROOT = SENSITIVITY.parent / "r26-3"
TITLE = "Phase 26 R26-3 Dose Response"
REF = "khangkxcp/phase-26-r26-3-dose-response"
ROUTES = ("cue","S19_full","S19_direct","S19_remainder","B18H21_head","B18H21_Q")
DOSES = (-1.,-.5,-.25,-.1,0.,.1,.25,.5,1.)


def scorer():
    old = sensitivity_scorer()
    src = Path(__file__).with_name("dose_gpu.py").read_text(encoding="utf8")
    old = old.replace("def main():", src + "\n\ndef main():")
    old = old.replace("results[side]=sensitivity_trial(", "results[side]=dose_trial(")
    old = old.replace('["candidates"],plan["doses"])',
                      '["candidates"],plan["doses"],plan["seed"]+index*31+(side=="Y")*8)')
    return old.replace("Phase 26 sensitivity originals","Phase 26 dose originals")


def prepare():
    source = verify_sums(SENSITIVITY)
    propagation = verify_sums(PROPAGATION)
    old, _, records = archive(SENSITIVITY)
    prompts = read(SENSITIVITY / "prompts.json")
    for g, r in zip(old["groups"], records):
        check(g["original"] == r["original"], "26B roster")
        for side, arm in g["arms"].items():
            arm["dose_replay"] = {name:{dose:r["arms"][side][name]["doses"][dose]["exact"]
                                        for dose in ("-0.25","0.25","1.0")} for name in ROUTES}
    plan = {k:old[k] for k in ("repo","commit","revision","weights_sha256","tokenizer","groups")}
    plan.update(stage="26D signed dose replay", source=source, propagation=propagation,
                doses=DOSES, routes=ROUTES, seed=261360, analysis_sha256=digest(Path(__file__)))
    source_code = scorer()
    compile(source_code,"score.py","exec")
    package(ROOT,prompts,plan,source_code,TITLE)
    freeze(ROOT/"manifest.json",dict(source=source,propagation=propagation,groups=plan["groups"],
                                    doses=DOSES,routes=ROUTES))


def analyze():
    plan, runtime, raw = archive(ROOT)
    check(digest(Path(__file__)) == plan["analysis_sha256"], "frozen dose analysis")
    check(len(raw) == runtime["groups"] == len(plan["groups"]) == 8, "complete dose roster")
    rows, controls = [], []
    for i,(group,record) in enumerate(zip(plan["groups"],raw)):
        check(record["index"]==i and record["original"]==group["original"]
              and set(record["arms"])=={"X","Y"}, "dose score identity")
        for side, arms in record["arms"].items():
            check(set(arms)==set(ROUTES), "dose route coverage")
            for route, result in arms.items():
                check(set(result["doses"])==set(map(str,DOSES)) and result["restored"], "controls and doses")
                key=dict(original=group["original"], side=side, stratum=group["stratum"],
                         mode=group["mode"], route=route)
                controls.append(dict(**key,signal_norm=result["norm"], **result["control"]))
                for dose,measure in result["doses"].items():
                    rows.append(dict(**key,dose=float(dose),before=result["margin"], **measure))
    write_csv(ROOT/"dose-cells.csv",rows)
    write_csv(ROOT/"matched-noise.csv",controls)
    summary = {}
    for route in ROUTES:
        summary[route] = {}
        for dose in DOSES:
            cases=[r for r in rows if (r["route"],r["dose"])==(route,dose)]
            summary[route][str(dose)] = dict(exact=mean(r["exact"] for r in cases),
                                           prediction=mean(r["realized"] for r in cases),
                                           mae=mean(abs(r["exact"]-r["realized"]) for r in cases),
                                           flips=sum((r["before"]>0)!=(r["margin"]>0) for r in cases))
        summary[route]["noise"] = mean(r["exact"] for r in controls if r["route"]==route)
    freeze(ROOT/"report.json",dict(originals=8,directions=16,measurements=len(rows),controls=len(controls),
                                   runtime=runtime,summary=summary))
    files=("plan.json","prompts.json","manifest.json","raw/runtime.json","raw/scores.jsonl",
           "report.json","dose-cells.csv","matched-noise.csv")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/name)}  {name}\n" for name in files),encoding="utf8")
    verify_sums(ROOT)
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","analyze"))
    {"prepare":prepare,"analyze":analyze}[parser.parse_args().action]()
