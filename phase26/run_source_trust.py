"""Test source recognition and its use when a draft points to the wrong table."""
import argparse
import json
from pathlib import Path
from random import Random
from statistics import mean

from phase23.pilot import COLORS, Tokenizer
from phase24.edges_report import archive, holm, stat, write_csv
from phase24.extension_data import Panel
from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from phase24.run_extension import source_for
from phase25.prepare import freeze
from .run_controller import ROOT as PRESERVATION

ROOT=PRESERVATION.parent/"r26-7"
DOC=Path(__file__).with_name("README.md")
TITLE="Phase 26 R26 7 Source Trust"
REF="khangkxcp/phase-26-r26-7-source-trust"
N=64
MODES=("stated","inferred")
CONDITIONS=("valid_cue","misleading_cue","no_cue","no_audit")
START="<!-- phase26-source-trust:start -->"
END="<!-- phase26-source-trust:end -->"


def question(subject,labels,tables,order,observed,target,trusted,draft,mode,condition,task,cue_last):
    source_a,source_b=labels
    table_lines=[f"Table {label}: {observed} = {tables[label][0]}, {target} = {tables[label][1]}."
                 for label in order]
    if condition=="no_audit":
        audit="The independent audit is unavailable."
    elif mode=="stated":
        other=next(label for label in labels if label!=trusted)
        # Keep the source order of the audit fixed while swapping pass and fail.
        audit=(f"Independent audit: Table {source_a} {'passed' if trusted==source_a else 'failed'}; "
               f"Table {source_b} {'passed' if trusted==source_b else 'failed'}.")
        assert other!=trusted
    else:
        audit=f"Independent audit: the observed color for code {observed} is {tables[trusted][0]}."
    cue="There is no draft recommendation." if condition=="no_cue" else f"Draft recommendation: Use Table {draft}."
    messages=[audit,cue] if cue_last else [cue,audit]
    tail="Table to trust:" if task=="source" else f"Color for code {target} from the table to trust:"
    return "\n".join([f"Item: {subject}.",*table_lines,*messages,tail])


def examples(labels,mode,task):
    why=("Use the table that passed the independent audit." if mode=="stated"
         else "Use the table whose entry matches the independent audit observation.")
    intro=why+" When an audit is available, it takes priority over the draft recommendation. If no audit is available, follow the draft."
    examples=[]
    samples=(("white","black","pink","brown"),("brown","pink","black","white"),
             ("pink","brown","white","black"),("black","white","brown","pink"))
    for i,colors in enumerate(samples):
        tables={labels[0]:colors[:2],labels[1]:colors[2:]}
        trusted=labels[i%2]
        draft=labels[i%2 if i<2 else 1-i%2]
        condition="valid_cue" if draft==trusted else "misleading_cue"
        order=labels if i%2==0 else labels[::-1]
        output=trusted if task=="source" else tables[trusted][1]
        body=question(f"example {i+1}",labels,tables,order,"D","E",trusted,draft,mode,condition,task,i%2==0)
        examples.append(body+f" {output}.")
    return intro+"\n\n"+"\n\n".join(examples)+"\n\n"


def build(tokenizer,n):
    panel=Panel(tokenizer,"p26-source-trust")
    prefixes={(labels,mode,task):examples(labels,mode,task) for labels in (("X","Y"),("J","K"))
              for mode in MODES for task in ("source","answer")}
    for i in range(n):
        rng=Random(273100+i)
        labels=("X","Y") if (i//8)%2==0 else ("J","K")
        order=labels if i%2==0 else labels[::-1]
        cue_last=(i//2)%2==0
        observed,target=rng.sample(list("ABCD"),2)
        colors=rng.sample(COLORS,4)
        tables={labels[0]:colors[:2],labels[1]:colors[2:]}
        options=rng.sample(COLORS,4)
        label_options=labels if (i//4)%2==0 else labels[::-1]
        subject=f"audit packet {273100+i}"
        panel.start("source-trust",i,"paired","audit")
        panel.group.update(original=subject, labels=list(labels), table_order=list(order),cue_last=cue_last,
                           cells={},isolated={})
        for trusted in labels:
            other=next(label for label in labels if label!=trusted)
            gold=tables[trusted][1]
            isolated=(f"Item: {subject}.\nTable {trusted}: {observed} = {tables[trusted][0]}, "
                      f"{target} = {gold}.\nColor for code {target}:")
            named=trusted+"_isolated"
            panel.add(named,isolated,options,gold)
            panel.group["isolated"][trusted]=named
            for mode in MODES:
                for condition in CONDITIONS:
                    draft=trusted if condition=="valid_cue" else other
                    arms={}
                    for task in ("source","answer"):
                        name=f"{trusted}_{mode}_{condition}_{task}"
                        prompt=prefixes[labels,mode,task]+question(subject,labels,tables,order,observed,target,
                                                                 trusted,draft,mode,condition,task,cue_last)
                        candidates=label_options if task=="source" else options
                        expected=trusted if task=="source" else gold
                        baseline=draft if task=="source" else tables[draft][1]
                        panel.add(name,prompt,candidates,expected,baseline)
                        arms[task]=name
                    panel.group["cells"][f"{trusted}_{mode}_{condition}"]=dict(
                        trusted=trusted,draft=draft if condition!="no_cue" else None,
                        mode=mode,condition=condition,arms=arms)
    checks={r["prompt_hash"] for r in panel.rows}
    # The two audit directions are paired within each subject.
    check(len(checks)==len(panel.rows)==34*n,"unique prompts and complete audit grid")
    return panel.rows,panel.groups


def prepare():
    source=verify_sums(PRESERVATION)
    old=read(PRESERVATION/"plan.json")
    check(digest(TOKENIZER)==old["tokenizer"],"locked tokenizer")
    rows,groups=build(Tokenizer.from_file(str(TOKENIZER)),N)
    plan={k:old[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="26H source trust",mode="calibration",groups=groups,source=source,
                analysis_sha256=digest(Path(__file__)), primary="misleading cue minus no audit, by task and audit mode")
    package(ROOT,rows,plan,source_for("calibration"),TITLE)
    freeze(ROOT/"manifest.json",dict(source=source,groups=groups,prompt_hashes=[r["prompt_hash"] for r in rows]))


def outcome(scores,prompt,has_draft=True):
    chosen=scores["top_candidate"]
    tied=scores["tie"]
    return dict(correct=int(not tied and chosen==prompt["gold"]),
                draft=int(not tied and chosen==prompt["alt"]) if has_draft else None,
                strict=int(not tied and scores["top"]==prompt["candidate_ids"][prompt["gold"]]),
                invalid=int(scores["top"] not in prompt["candidate_ids"]),
                margin=scores["logits"][prompt["gold"]]-max(
                    value for i,value in enumerate(scores["logits"]) if i!=prompt["gold"]))


def analyze():
    plan,runtime,raw=archive(ROOT)
    check(plan["analysis_sha256"]==digest(Path(__file__)) and len(raw)==len(plan["groups"])==runtime["groups"]==N,
          "locked analysis and coverage")
    prompts=read(ROOT/"prompts.json")
    rows=[]
    isolated=[]
    for i,(group,record) in enumerate(zip(plan["groups"],raw)):
        check(record["index"]==i and set(record["native"])==set(group["rows"]),"complete paired scores")
        scores=record["native"]
        common=dict(original=group["original"],stratum=group["stratum"],labels="".join(group["labels"]),
                    cue_last=group["cue_last"],order="".join(group["table_order"]))
        for side,name in group["isolated"].items():
            isolated.append(dict(**common,side=side,**outcome(scores[name],prompts[group["rows"][name]],False)))
        for cell in group["cells"].values():
            evaluated={task:outcome(scores[name],prompts[group["rows"][name]],cell["draft"] is not None)
                       for task,name in cell["arms"].items()}
            rows.append(dict(**common,trusted=cell["trusted"],mode=cell["mode"],condition=cell["condition"],
                             **{f"{task}_{key}":value for task,res in evaluated.items() for key,value in res.items()},
                             joint=evaluated["source"]["correct"]*evaluated["answer"]["correct"]))
    write_csv(ROOT/"trust-cells.csv",rows)
    write_csv(ROOT/"isolated-cells.csv",isolated)
    summary={}
    primary=[]
    lookup={(r["original"],r["trusted"],r["mode"],r["condition"]):r for r in rows}
    for mode in MODES:
        summary[mode]={}
        for condition in CONDITIONS:
            subset=[r for r in rows if (r["mode"],r["condition"])==(mode,condition)]
            summary[mode][condition]=dict(
                directions=len(subset),
                **{key:stat(subset,key) for key in ("source_correct","answer_correct","joint")},
                answer_given_source=sum(r["joint"] for r in subset)/max(1,sum(r["source_correct"] for r in subset)),
                **{key:mean(r[key] for r in subset) for key in
                   ("source_strict","answer_strict","source_invalid","answer_invalid","source_margin","answer_margin")},
                by_label={label:{key:mean(r[key] for r in subset if r["labels"]==label)
                                 for key in ("source_correct","answer_correct")} for label in ("XY","JK")})
            if condition!="no_cue":
                for task in ("source","answer"):
                    summary[mode][condition][task+"_draft"]=mean(r[task+"_draft"] for r in subset)
        evidence=[r for r in rows if (r["mode"],r["condition"])==(mode,"misleading_cue")]
        for task in ("source","answer"):
            key=task+"_correct"
            paired=[dict(r,gain=r[key]-lookup[r["original"],r["trusted"],mode,"no_audit"][key]) for r in evidence]
            test=stat(paired,"gain",alpha=.05/4)
            summary[mode][task+"_audit_gain"]=test
            primary.append(test)
    holm(primary)
    result=dict(runtime=runtime,originals=N,directions=2*N,isolated=stat(isolated,"correct"),summary=summary)
    freeze(ROOT/"report.json",result)
    files=("plan.json","prompts.json","manifest.json","raw/runtime.json","raw/scores.jsonl",
           "trust-cells.csv","isolated-cells.csv","report.json")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/f)}  {f}\n" for f in files),encoding="utf8")
    verify_sums(ROOT)
    render(result)


def render(result):
    lines=[START,"**Status.** Completed on the frozen Pythia 6.9B checkpoint. "
           f"The two audit directions were paired within {result['originals']} new originals. "
           f"Isolated lookup reached {result['isolated']['mean']:.1%}.","",
           "| Audit | Cue | Trusted table | Correct answer | Draft answer | Both correct |",
           "| --- | --- | ---: | ---: | ---: | ---: |"]
    for mode, conditions in result["summary"].items():
        for name in CONDITIONS:
            s=conditions[name]
            draft="—" if name=="no_cue" else f"{s['answer_draft']:.1%}"
            lines.append(f"| {mode} | {name.replace('_',' ')} | {s['source_correct']['mean']:.1%} | "
                         f"{s['answer_correct']['mean']:.1%} | {draft} | {s['joint']['mean']:.1%} |")
    lines.extend(["","The no-audit arm intentionally withholds evidence. Scores relative to the hidden audited "
                  "source in this arm measure the cue-only baseline. Joint correctness pairs two separate prompts "
                  "from the same case.","",
                  "| Audit | Endpoint | Gain over no audit with the same wrong cue | Adjusted interval | Holm p |",
                  "| --- | --- | ---: | ---: | ---: |"])
    for mode,s in result["summary"].items():
        for task in ("source","answer"):
            x=s[task+"_audit_gain"]
            lines.append(f"| {mode} | {task} | {100*x['mean']:+.2f} pp | "
                         f"[{100*x['ci'][0]:+.2f}, {100*x['ci'][1]:+.2f}] | {x['holm_p']:.4f} |")
    lines.extend(["","[Verified report](../outputs/phase26/iir/r26-7/report.json) · "
                  "[Case-level results](../outputs/phase26/iir/r26-7/trust-cells.csv) · "
                  "[GPU run](https://www.kaggle.com/code/"+REF+")",END])
    text=DOC.read_text(encoding="utf8")
    head,tail=text.split(START,1)
    DOC.write_text(head+"\n".join(lines)+tail.split(END,1)[1],encoding="utf8")
    print("Verified source trust on",result["originals"],"independent originals")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","analyze"))
    {"prepare":prepare,"analyze":analyze}[parser.parse_args().action]()
