"""Prepare held-out three-source and feedback transfer after G25-3."""
import json
from pathlib import Path
from random import Random

from phase23.gpu.lookup import demonstrations,rule_block
from phase23.pilot import COLORS,Tokenizer
from phase24.extension_data import Panel
from phase24.prepare import TOKENIZER,check,digest,package,read,verify_sums
from phase24.run_extension import source_for
from .prepare import OUT,freeze
from .run_confirm import ROOT as CONFIRM

ROOT=OUT/"r25-5/transfer"
TITLE="Phase 25 R25-5 Transfer"
REF="khangkxcp/phase-25-r25-5-transfer"


def group_text(family,subject,code,labels,values,maps,active,task="answer"):
    if family=="three_tables":
        text="\n".join(f"Table {label}\n"+rule_block("table",subject,"ABCD",maps[label]) for label in labels)
    else:
        text="\n".join(f"Source X: Previous proposed color is {values[label]}." if label=="X"
                       else f"Source Y: Verified evidence assigns {values[label]} to code {code}." for label in labels)
    cue=f"Use only source {active}."
    output="Selected source:" if task=="select" else f"Color for {code}:"
    return f"Item: {subject}.\n{cue}\n{text}\nCurrent code: {code}.\n{cue}\n{output}"


def examples(family,task):
    chunks=[]
    all_labels="XYZ" if family=="three_tables" else "XY"
    for i in range(6 if len(all_labels)==3 else 4):
        colors=("black","white","pink","brown")
        maps={label:[colors[j^((i+k)%4)] for j in range(4)] for k,label in enumerate(all_labels)}
        code="ABCD"[i%4]
        values={k:v[i%4] for k,v in maps.items()}
        a=all_labels[i%len(all_labels)]
        order=all_labels if i%2==0 else all_labels[::-1]
        output=a if task=="select" else values[a]
        chunks.append(group_text(family,"sample",code,order,values,maps,a,task)+f" {output}.")
    return "\n\n".join(chunks)+"\n\n"


def build(tokenizer,split="calibration",n=48):
    panel=Panel(tokenizer,"scig-transfer-"+split)
    groups=[]
    for fam,ids in (("three_tables","XYZ"),("feedback","XY")):
        ordinary=examples(fam,"answer")
        selector=examples(fam,"select")
        isolated=demonstrations("table")+"\n\n"
        seed=(255220 if split=="calibration" else 257320)+(600 if fam=="feedback" else 0)
        for i in range(n):
            generator=Random(seed+i)
            stratum,cycle=i%8,i//8
            j=(cycle+stratum)%4
            code="ABCD"[j]
            initial=generator.sample(COLORS,4)
            maps={k:[initial[s^direction] for s in range(4)] for direction,k in enumerate(ids)}
            order=list(ids)
            generator.shuffle(order)
            opts=generator.sample(COLORS,4)
            subject=f"transfer docket {seed+i}"
            panel.start(fam,i,"table","paired")
            arms={}
            pairs={label:[opts.index(maps[label][j]),opts.index(maps[label][j^1])] for label in ids}
            for label in ids:
                others=[k for k in ids if k!=label]
                inactive=others[(cycle+stratum)%len(others)]
                values={k:v[j] for k,v in maps.items()}
                target=values[label]
                for cell,remap in (("base",()),("selected",(label,)),("ignored",(inactive,)),
                                   ("both",(label,inactive))):
                    changed={k:[*v] for k,v in maps.items()}
                    for axis in remap:
                        changed[axis][j],changed[axis][j^1]=changed[axis][j^1],changed[axis][j]
                    current={k:v[j] for k,v in changed.items()}
                    text=group_text(fam,subject,code,order,current,changed,label)
                    panel.add(f"{label}_{cell}",ordinary+text,opts,current[label])
                text=group_text(fam,subject,code,order,values,maps,label,"select")
                panel.add(label+"_select",selector+text,list(ids),label)
                alone=rule_block("table",f"{subject} from source {label}","ABCD",maps[label])
                panel.add(label+"_isolated",isolated+alone+f"\nCurrent code: {code}.\nColor for {code}:",opts,target)
                arms[label]=dict(ignored=inactive)
            groups.append(dict(original=panel.group["original"]+"-"+fam,stratum=stratum,family=fam,
                               rows=dict(panel.group["rows"]),arms=arms,pairs=pairs))
    check(len({r["prompt_hash"] for r in panel.rows})==len(panel.rows),"fresh de-duplicated transfer prompts")
    return panel.rows,groups


def main():
    source=verify_sums(CONFIRM)
    check(read(CONFIRM/"report.json")["gate"]["passed"],"G25-3 prerequisite")
    prior=read(CONFIRM/"plan.json")
    check(digest(TOKENIZER)==prior["tokenizer"],"transfer tokenizer")
    rows,groups=build(Tokenizer.from_file(str(TOKENIZER)))
    keys=("repo","commit","revision","weights_sha256","tokenizer")
    plan={k:prior[k] for k in keys}
    plan.update(stage="R25-5 independent family transfer",mode="calibration",groups=groups,
                from_confirmation=source,thresholds=dict(competence=.8,min_anchor=.1),
                n_per_family=48,report_sha256=digest(Path(__file__).with_name("transfer_report.py")),
                criterion="A fresh family qualifies when selector and isolated lookup each reach 80% "
                          "per stratum and source, and the selected-remap mean is at least +0.10 with corrected CI above zero.")
    package(ROOT,rows,plan,source_for("calibration"),TITLE)
    freeze(ROOT/"manifest.json",dict(groups=groups,confirmation=source,prompts=[r["prompt_hash"] for r in rows]))
    (ROOT/"decision_log.md").write_text("# Transfer lock\n\n"+plan["criterion"]+"\n",encoding="utf8")


if __name__=="__main__":
    main()
