"""Audit the recovery study and report each selector and routing comparison."""
import json
from pathlib import Path

from phase24.edges_report import archive, holm, stat, write_csv
from phase24.prepare import check, digest, read, verify_sums
from .run_selector import ROOT
from .selector_gpu import choose, hit, rates, selected

DOC=Path(__file__).with_name("README.md")
START="<!-- phase25-selector:start -->"
END="<!-- phase25-selector:end -->"


def routed(groups,records,methods,gold):
    cases=[]
    for group,case in zip(groups,records):
        for label,record in case.items():
            for method in methods:
                choice=selected(record["selectors"][method])
                # Each candidate score was produced on its own prompt. The
                # reported pipeline selects the matching scored lookup.
                attributes=dict(original=group["original"],stratum=group["stratum"],active=label,
                                table_first=group["order"][0],cue_first=group["cue_first"],method=method,
                                selected=choice or "",select_correct=int(choice==label),
                                abstained=int(choice is None))
                for route in ("isolated","named"):
                    target=gold[group["arms"][label][route]]
                    attributes[route+"_oracle"]=hit(record[route],target)
                    attributes[route+"_routed"]=hit(case[choice][route],target) if choice else 0
                for kind,combined in record["combined"].items():
                    for cell,score in combined.items():
                        index=group["arms"][label]["combined"][kind][cell]
                        attributes[f"{kind}_{cell}"]=hit(score,gold[index])
                cases.append(attributes)
    return cases


def combine_discovery(groups,records,kind):
    output=[]
    for group,result in zip(groups,records):
        for label,arms in result.items():
            other="Y" if label=="X" else "X"
            scores=arms["combined"][kind]
            row=dict(original=group["original"],stratum=group["stratum"],mode=group["mode"],active=label)
            for role,source in (("selected",label),("ignored",other)):
                own=source.lower()+"_remap"
                cross=("y_remap" if own=="x_remap" else "x_remap")
                old,new=group["remap"][source]
                def margin(k):
                    z=scores[k]["logits"]
                    return z[new]-z[old]
                first=margin(own)-margin("base")
                second=margin("both")-margin(cross)
                row[role]=(first+second)/2
                row[role+"_interaction"]=second-first
            row["D"]=row["selected"]-row["ignored"]
            row["ignored_flip"]=int(scores[other.lower()+"_remap"]["top_candidate"]!=scores["base"]["top_candidate"])
            output.append(row)
    return output


def summarize_routes(rows,methods):
    panels={}
    for method in methods:
        batch=[r for r in rows if r["method"]==method]
        panels[method]={k:stat(batch,k) for k in batch[0] if k not in
                       ("original","stratum","active","table_first","cue_first","method","selected")}
        panels[method]["conditioned"]={}
        for cue in (False,True):
            for label in ("X","Y"):
                for first in ("X","Y"):
                    cells=[r["select_correct"] for r in batch if r["cue_first"]==cue and
                           r["active"]==label and r["table_first"]==first]
                    panels[method]["conditioned"][f"{cue}/{label}/{first}"]={"correct":sum(cells),"n":len(cells)}
    return panels


def analyze():
    plan,run,raw=archive(ROOT)
    check(digest(Path(__file__))==plan["report_sha256"] and digest(ROOT/"manifest.json")==plan["manifest"],
          "frozen report and roster")
    check(len(raw)==run["groups"],"all records")
    panels={}
    for split in ("calibration","alias","discovery"):
        rows=[r for r in raw if r["split"]==split]
        check([r["index"] for r in rows]==list(range(len(rows))),"sequence coverage "+split)
        panels[split]=[r["native"] for r in rows]
    cal=[g for g in plan["groups"] if g["split"]=="calibration"]
    discovery=[g for g in plan["groups"] if g["split"]=="discovery"]
    check(len(cal)==len(panels["calibration"])==len(panels["alias"])==48,"fresh calibration roster")
    methods=plan["methods"]
    gold=plan["gold"]
    threshold=plan["thresholds"]
    competence=rates(cal,panels["calibration"],methods,gold)
    chosen,passed=choose(competence,methods,threshold["competence"])
    check(run["passed"]==passed and run["chosen"]==chosen,"frozen selector decision")
    check(len(panels["discovery"])==(len(discovery) if passed else 0),"conditional discovery")
    cases=routed(cal,panels["calibration"],methods,gold)
    write_csv(ROOT/"calibration-cases.csv",cases)
    aliases={}
    alias_rows=[]
    for group,data in zip(cal,panels["alias"]):
        for label,score in data.items():
            for method,result in score.items():
                alias_rows.append(dict(original=group["original"],stratum=group["stratum"],active=label,
                                       method=method,correct=int(selected(result)==label)))
    for method in dict.fromkeys(("baseline",chosen)):
        alias_cases=[r for r in alias_rows if r["method"]==method]
        aliases[method]=stat(alias_cases,"correct")
        aliases[method]["minimum"]=min(sum(r["correct"] for r in alias_cases if r["stratum"]==s and r["active"]==a)/
                                        sum(1 for r in alias_cases if r["stratum"]==s and r["active"]==a)
                                        for s in range(8) for a in ("X","Y"))
    write_csv(ROOT/"alias-cases.csv",alias_rows)
    results=dict(runtime=run,competence=competence,methods=summarize_routes(cases,methods),
                 aliases=aliases,chosen=chosen,calibration_pass=passed)
    artifacts=["calibration-cases.csv","alias-cases.csv"]
    if passed:
        kind="repeat" if chosen in plan["repeated"] else "plain"
        routes=routed(discovery,panels["discovery"],[chosen],gold)
        source=combine_discovery(discovery,panels["discovery"],kind)
        write_csv(ROOT/"discovery-cases.csv",routes)
        write_csv(ROOT/"discovery-source-effects.csv",source)
        artifacts+=["discovery-cases.csv","discovery-source-effects.csv"]
        chk=rates(discovery,panels["discovery"],[chosen],gold)
        prereq=all(v["minimum"]>=threshold["competence"] for v in chk.values())
        conflicts=[r for r in source if r["mode"]=="conflict"]
        readouts={k:stat(conflicts,k,.05/3) for k in ("selected","ignored","D")}
        holm(list(readouts.values()))
        route_map={g["original"]:g["mode"] for g in discovery}
        conflict_routes=[dict(r,gap=r[kind+"_filler"]-r[kind+"_base"])
                         for r in routes if route_map[r["original"]]=="conflict"]
        gap=stat(conflict_routes,"gap")
        act=readouts["selected"]["mean"]
        ratio=readouts["ignored"]["mean"]/act if act>=threshold["min_anchor"] else None
        phenomenon=prereq and gap["mean"]>=threshold["same_format_gap"] and (
            ratio is not None and ratio>=threshold["ignored_ratio"] and readouts["ignored"]["ci"][0]>0
            and readouts["ignored"]["holm_p"]<.05)
        results["discovery"]=dict(competence=chk,kind=kind,n=len(discovery),
                                  routes=summarize_routes(routes,[chosen])[chosen],source=readouts,
                                  same_format_gap=gap,ratio=ratio,gate=bool(phenomenon))
    (ROOT/"report.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    files=("plan.json","prompts.json","manifest.json","decision_log.md","raw/runtime.json","raw/scores.jsonl",
           "report.json",*artifacts)
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/n)}  {n}\n" for n in files))
    render("verified")
    print("Calibrated selector",chosen,passed,"Discovery gate",results.get("discovery",{}).get("gate"))


def render(status):
    lines=[START,"## R25-1 selector recovery","",
           "The original failed calibration remains frozen. The new 48-original panel compares a direct question, "
           "an explicit table question, a repeated cue, the combined explicit question with repetition, and paired Yes/No "
           "questions with and without repetition. It tests isolated and retained-table lookups with model and oracle routing. "
           "For Yes/No, both questions must yield exactly one Yes. The locked selection rule opens the separate 96-original roster "
           "only if the selector and isolated lookup reach 80% in every stratum and active-label cell.","",
           f"**Run status.** {status}. [GPU run](https://www.kaggle.com/code/khangkxcp/phase-25-selector-recovery) · "
           "[Frozen plan](../outputs/phase25/scig/r25-1/selector-recovery/plan.json)"]
    if status=="verified":
        verify_sums(ROOT)
        d=read(ROOT/"report.json")
        lines+=["","| Method | Selector accuracy | Lowest cell | Isolated routed lookup | Retained routed lookup |",
                "| --- | ---: | ---: | ---: | ---: |"]
        for method,r in d["methods"].items():
            ctrl=d["competence"][method]
            lines.append(f'| {method.replace("_"," ")} | {ctrl["accuracy"]:.2%} | {ctrl["minimum"]:.2%} | '
                         f'{r["isolated_routed"]["mean"]:.2%} | {r["named_routed"]["mean"]:.2%} |')
        lines+=["",f'The locked procedure chose **{d["chosen"].replace("_"," ")}**. Its calibration '
                  f'{"passed" if d["calibration_pass"] else "fell below criterion"}. '
                  f'The oracle-routed isolated lookup scored {d["methods"][d["chosen"]]["isolated_oracle"]["mean"]:.2%}, '
                  f'and the oracle-routed retained lookup scored {d["methods"][d["chosen"]]["named_oracle"]["mean"]:.2%}.']
        for method,r in d["aliases"].items():
            lines.append(f'The J/K label control for {method.replace("_"," ")} scored {r["mean"]:.2%} '
                         f'with a minimum cell of {r["minimum"]:.2%}.')
        if "discovery" in d:
            result=d["discovery"]
            ratio=result["ratio"]
            ratio_text=f"{ratio:.3f}" if ratio is not None else "undefined for a weak anchor"
            label="passed" if result["gate"] else "fell below criterion"
            lines+=["",f'Discovery G25-1 {label} on {result["n"]} separate originals. The conflict filler-minus-retained '
                      f'gap was {result["same_format_gap"]["mean"]*100:+.2f} pp. '
                      f'The ignored-to-selected effect ratio was {ratio_text}.']
        else:
            lines+=["","The discovery roster stayed unscored."]
        lines+=["","[Recovery report](../outputs/phase25/scig/r25-1/selector-recovery/report.json) · "
                  "[Matched calibration cases](../outputs/phase25/scig/r25-1/selector-recovery/calibration-cases.csv)"]
    lines.append(END)
    text=DOC.read_text(encoding="utf8")
    section="\n".join(lines)
    if START in text:
        head,trail=text.split(START,1)
        _,tail=trail.split(END,1)
        text=head+section+tail
    else:
        text=text.replace("## Preparation",section+"\n\n## Preparation",1)
    DOC.write_text(text,encoding="utf8")


if __name__=="__main__":
    import sys
    if len(sys.argv)>1:
        render(sys.argv[1])
    else:
        analyze()
