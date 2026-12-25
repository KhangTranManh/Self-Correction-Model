"""Audit the staged task and compare B31 effects on the same originals."""
from collections import defaultdict
import json
from pathlib import Path

from .edges_report import archive, holm, stat, write_csv
from .extension_report import correct
from .prepare import check, digest, read, verify_sums
from .run_split_rules import ROOT

DOC=Path(__file__).with_name("README.md")
START="<!-- phase24-p0-split:start -->"
END="<!-- phase24-p0-split:end -->"


def effect_cell(group,stage,label,result):
    index=0 if stage=="select" else group["x_index"]
    def margin(values):
        return values[index]-values[1-index]
    arms=result["runs"]
    row={k:group[k] for k in ("original","stratum")}
    row.update(stage=stage,label=label,
               input_axis=(margin(arms["signal+1"]["incoming"])-margin(arms["signal-1"]["incoming"]))/2,
               input_noise=(margin(arms["noise+1"]["incoming"])-margin(arms["noise-1"]["incoming"]))/2,
               signal_norm=arms["signal+1"]["norm"],noise_norm=arms["noise+1"]["norm"],
               donor_norm=arms["donor"]["norm"])
    # Orient the natural donor by the answer predicted by its table. A positive
    # K means that fixing the two B31 writes recovers some of the donor signal.
    sign=1 if label=="Y" else -1
    for end in ("local","final"):
        for kind,key in (("signal","both"),("signal","attention"),("signal","mlp"),("noise","both")):
            def k(polarity):
                datum=arms[kind+polarity]
                return margin(datum[key][end])-margin(datum["native"][end])
            field=f"{end}_{kind}_{key}"
            row[field]=(k("+1")-k("-1"))/2
            row[field+"_plus"]=k("+1")
            row[field+"_minus"]=k("-1")
        positive=margin(arms["signal+1"]["native"][end])
        negative=margin(arms["signal-1"]["native"][end])
        row[f"{end}_natural_axis"]=(positive-negative)/2
        stimulus=arms["donor"]
        exposed=margin(stimulus["native"][end])
        row[f"{end}_donor_effect"]=sign*(exposed-margin(result["clean"][end]))
        for key in ("both","attention","mlp"):
            row[f"{end}_donor_{key}"]=sign*(margin(stimulus[key][end])-exposed)
        row[f"{end}_axis_beyond_noise"]=row[f"{end}_signal_both"]-row[f"{end}_noise_both"]
    return row


def outcomes(group,record,prompts):
    payload=record["stages"]
    meta={k:prompts[j] for k,j in group["rows"].items()}
    values=[]
    for label in ("X","Y"):
        native_select=payload["select"][label]["native"]
        routed="XY"[native_select["top_candidate"]]
        result={k:group[k] for k in ("original","stratum")}
        result.update(label=label,routed=routed)
        for stage,arm in payload.items():
            expected=meta[stage+"_"+label]
            z=arm[label]["native"]
            result[stage]=correct(z,expected)
            result[stage+"_invalid"]=int(z["top"] not in expected["candidate_ids"])
            replaced=arm[label]["runs"]["donor"]
            candidate=correct(replaced["native"]["behavior"],expected)
            clamped=correct(replaced["both"]["behavior"],expected)
            result[stage+"_donor_helpful"]=int(clamped>candidate)
            result[stage+"_donor_harmful"]=int(clamped<candidate)
        result["joined"]=correct(record["joined"][label],meta["joined_"+label])
        for stage in ("isolated","retained"):
            lookup=payload[stage][routed]["native"]
            desired=meta[stage+"_"+label]
            result[stage+"_pipeline"]=int(not native_select["tie"] and correct(lookup,desired))
            result[stage+"_routed_lookup"]=correct(lookup,meta[stage+"_"+routed])
            result[stage+"_both_steps"]=result["select"]*result[stage+"_routed_lookup"]
        values.append(result)
    return values


def analyze():
    plan,runtime,raw=archive(ROOT)
    prompts=read(ROOT/"prompts.json")
    check(digest(Path(__file__))==plan["report_sha256"],"frozen analysis")
    check([r["index"] for r in raw]==list(range(plan["n"])) and runtime["groups"]==plan["n"],"complete coverage")
    behavior,effects=[],[]
    for g,r in zip(plan["groups"],raw):
        behavior.extend(outcomes(g,r,prompts))
        for stage,labels in r["stages"].items():
            effects.extend(effect_cell(g,stage,label,z) for label,z in labels.items())
    write_csv(ROOT/"behavior.csv",behavior)
    write_csv(ROOT/"stage-effects.csv",effects)
    stages=plan["stages"]
    thresholds=plan["gates"]
    by_stage={s:[r for r in effects if r["stage"]==s] for s in stages}
    checks={}
    for stage in (*stages,"joined"):
        strata=[]
        for i in range(8):
            for label in ("X","Y"):
                group=[r[stage] for r in behavior if r["stratum"]==i and r["label"]==label]
                strata.append(dict(stratum=i,label=label,correct=sum(group),n=len(group)))
        checks[stage]=dict(accuracy=sum(r["correct"] for r in strata)/sum(r["n"] for r in strata),
                           minimum=min(r["correct"]/r["n"] for r in strata),cells=strata)
    grouped=defaultdict(dict)
    for r in effects:
        grouped[r["original"],r["label"]][r["stage"]]=r
    paired=[]
    for key,values in grouped.items():
        a,b=values["select"],values["isolated"]
        paired.append(dict(original=key[0],stratum=a["stratum"],select_minus_isolated=
                           a["final_signal_both"]-b["final_signal_both"]))
    family_alpha=.05/3
    primary=dict(select_minus_isolated=stat(paired,"select_minus_isolated",family_alpha),
                 select_beyond_noise=stat(by_stage["select"],"final_axis_beyond_noise",family_alpha),
                 isolated_beyond_noise=stat(by_stage["isolated"],"final_axis_beyond_noise",family_alpha))
    holm(list(primary.values()))
    report=dict(runtime=runtime,n=plan["n"],accuracy=checks,primary=primary)
    report["behavior"]={k:stat(behavior,k) for k in behavior[0]
                        if k not in ("original","stratum","label","routed")}
    report["flip_counts"]={k:sum(r[k] for r in behavior) for k in behavior[0] if k.endswith(("helpful","harmful"))}
    report["stage_effects"]={s:{k:stat(rows,k) for k in rows[0]
                              if k not in ("original","stratum","stage","label")} for s,rows in by_stage.items()}
    comp=report["stage_effects"]
    evidence=primary["select_minus_isolated"]
    input_ready=all(comp[s]["input_axis"]["mean"]>=thresholds["min_input_logit"] and comp[s]["input_axis"]["ci"][0]>0
                    for s in ("select","isolated"))
    stages_ready=all(checks[s]["minimum"]>=thresholds["competence"] for s in ("select","isolated"))
    material=abs(evidence["mean"])>=thresholds["material_logit"]
    selected="select" if evidence["mean"]>0 else "isolated"
    adjusted=bool(evidence["holm_p"]<.05 and
                  evidence["ci"][0]*evidence["ci"][1]>0 and primary[selected+"_beyond_noise"]["holm_p"]<.05)
    report["gates"]=dict(compared_stages_competent=stages_ready,input_ready=input_ready,
                         material_stage_difference=material,difference_beyond_controls=adjusted,
                         supported_stage_difference=all((stages_ready,input_ready,material,adjusted)))
    (ROOT/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    files=("plan.json","prompts.json","decision_log.md","raw/runtime.json","raw/scores.jsonl","behavior.csv",
           "stage-effects.csv","report.json")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/name)}  {name}\n" for name in files))
    verify_sums(ROOT)
    render("verified")
    print(report["gates"],report["primary"])


def fmt(d):
    lo,hi=d["ci"]
    return f'{d["mean"]:+.5f} [{lo:+.5f}, {hi:+.5f}]'


def render(status):
    lines=[START,"### Split the table choice from color lookup","",
           "The same 96 originals are scored with table selection alone, lookup in an isolated supplied table, "
           "lookup with both tables retained and an explicit supplied table, and the joined task. "
           "A deterministic router feeds the model's selected table into each lookup format. "
           "Oracle routing supplies the active table.","",
           "For each separately measured stage, the final-query intervention applies positive and negative answer directions "
           "at S30 with a target 0.25-logit input slope. B31 attention, MLP and both writes are held at their zero-dose values "
           "on separate passes. Perpendicular matched-norm noise and opposite-context residual transfer are separate controls.","",
           f"**Run status.** {status}. [GPU run](https://www.kaggle.com/code/khangkxcp/phase-24-p0-split-rules) · "
           "[Frozen plan](../outputs/phase24/lrcm/p0-split-rules/plan.json)"]
    if status=="verified":
        verify_sums(ROOT)
        data=read(ROOT/"report.json")
        lines+=["","| Behavior | Accuracy |","| --- | ---: |"]
        behavior=data["behavior"]
        for key,label in (("select","Table selection"),("isolated","Isolated lookup with oracle table"),
                          ("isolated_pipeline","Isolated lookup with model-selected table"),
                          ("retained","Both tables retained with oracle table named"),
                          ("retained_pipeline","Both tables retained with model-selected table named"),
                          ("joined","One-pass joint choice and lookup")):
            lines.append(f'| {label} | {behavior[key]["mean"]:.2%} |')
        lines+=["","| Stage | Realized S30 dose | B31 clamp at S31 | B31 clamp at S32 |",
                "| --- | ---: | ---: | ---: |"]
        for key,label in (("select","Selection"),("isolated","Isolated lookup"),("retained","Lookup with both tables")):
            d=data["stage_effects"][key]
            lines.append(f'| {label} | {fmt(d["input_axis"])} | {fmt(d["local_signal_both"])} | {fmt(d["final_signal_both"])} |')
        difference=data["primary"]["select_minus_isolated"]
        lines+=["",f'The selection-minus-isolated lookup S32 contrast was {fmt(difference)} logit '
                f'with a simultaneous interval and Holm p = {difference["holm_p"]:.4f}.',
                "", "Gate outcomes are "+", ".join(f'{k.replace("_"," ")} {"passed" if v else "below criterion"}'
                                                       for k,v in data["gates"].items())+".",
                "", "[Full report](../outputs/phase24/lrcm/p0-split-rules/report.json) · "
                "[Per-case behavior](../outputs/phase24/lrcm/p0-split-rules/behavior.csv) · "
                "[Branch effects](../outputs/phase24/lrcm/p0-split-rules/stage-effects.csv)"]
    lines.append(END)
    doc=DOC.read_text(encoding="utf8")
    section="\n".join(lines)
    if START in doc:
        before,trail=doc.split(START,1)
        _,after=trail.split(END,1)
        text=before+section+after
    else:
        text=doc.replace("## Measurement plan",section+"\n\n## Measurement plan",1)
    DOC.write_text(text,encoding="utf8")


if __name__=="__main__":
    import sys
    if len(sys.argv)>1:
        render(sys.argv[1])
    else:
        analyze()
