"""Fresh calibration with explicit audit summaries and clause-level oracle routing."""
import argparse
from pathlib import Path

from phase24.extension_data import Panel, PAIRS
from phase24.prepare import check, digest, read, verify_sums
from phase25.prepare import freeze
from . import run_calibration as base
from .design import ATTRIBUTES, FORMS

ROOT=base.ROOT.parent/"27a-repair"
TITLE="Phase 27 Calibration Repair"
REF="khangkxcp/phase-27-calibration-repair"
TASKS=("attribute","cue_only","isolated","oracle","answer","no_evidence")
QUESTIONS={
    "validity":"Choose the table whose expiry date is after the query date.",
    "reliability":"Choose the table with more correct predictions in the independent log.",
    "relevance":"Choose the table whose setting matches the request.",
    "authority":"Choose the table held by the role with final decision power.",
    "consistency":"Choose the table whose prediction for C matches the independent observation.",
}


def audit_entries(family,side,form,variant):
    if side is None:
        return "No independent source information is available."
    low="Y" if side=="X" else "X"
    if family=="validity":
        header="Query date: May 15."
        high_text, low_text = "Expires June 15, after the query date", "Expires April 15, before the query date"
    elif family=="reliability":
        header="Independent scoring of four prior predictions."
        high_text, low_text="3 of 4 predictions correct", "1 of 4 predictions correct"
    elif family=="relevance":
        relevant,irrelevant=("production","training") if not variant else ("training","production")
        header=f"Requested setting: {relevant}."
        high_text,low_text=f"Records from {relevant}",f"Records from {irrelevant}"
    elif family=="authority":
        role,other=("editor","reviewer") if not variant else ("reviewer","editor")
        header=f"Policy: the {role} has final decision power."
        high_text,low_text=f"Role: {role}",f"Role: {other}"
    else:
        observed,alternate=("round","square") if not variant else ("square","round")
        header=f"Independent observation for C: {observed}."
        high_text,low_text=f"Predicts C = {observed}",f"Predicts C = {alternate}"
    m={side:high_text,low:low_text}
    if form=="registry":
        return f"{header}\nTable X — {m['X']}.\nTable Y — {m['Y']}."
    x=m["X"].lower() if not m["X"][0].isdigit() else m["X"]
    y=m["Y"].lower() if not m["Y"][0].isdigit() else m["Y"]
    return f"{header}\nThe entry for Table X says {x}. The entry for Table Y says {y}."


def prompt(subject,family,form,task,side,maps,order,attribute_first,variant):
    if task=="isolated":
        return f"Case: {subject}.\nTable {side}: Q means {maps[side]}.\nQ means"
    lines=[f"Table {s}: Q means {maps[s]}." for s in order]
    if task=="oracle":
        lines.extend([f"Selected record: Table {side}.", f"Quoted selected entry: Q means {maps[side]}.",
                      f"In the selected entry from Table {side}, Q means"])
    else:
        evidence=audit_entries(family,side if task!="no_evidence" else None,form,variant)
        lines=[] if task=="cue_only" else lines
        lines=[evidence,*lines] if attribute_first else [*lines,evidence]
        lines.append(QUESTIONS[family])
        if task in ("cue_only","attribute"):
            lines.append("The matching table is")
        else:
            lines.append("Using the matching table, Q means")
    return "\n".join([f"Case: {subject}.",*lines])


def prefix(family,form,task):
    colors=(("orange","purple"),("black","white"),("pink","brown"),("gold","silver"))
    lessons=[]
    for i,pair in enumerate(colors):
        side="XY"[i%2]
        maps=dict(zip("XY",pair if i<2 else pair[::-1]))
        answer=side if task in ("attribute","cue_only") else maps[side]
        lessons.append(prompt(f"worked example {i+1}",family,form,task,side,maps,
                              "XY" if i%2==0 else "YX",i<2,i%2)+" "+answer+".")
    return "\n\n".join(lessons)+"\n\n"


def calibration(tokenizer,n):
    panel=Panel(tokenizer,"p27a-repair")
    examples={(f,w,t):prefix(f,w,t if t!="no_evidence" else "answer")
              for f in ATTRIBUTES for w in FORMS for t in TASKS}
    for i in range(n):
        s,cycle=i%8,i//8
        pair=PAIRS[s]
        subject=f"registry ticket {284100+i}"
        panel.start("calibration-repair",i,"paired","competence")
        panel.group.update(original=subject,cases={})
        for j,family in enumerate(ATTRIBUTES):
            for k,form in enumerate(FORMS):
                order="XY" if (s+k)%2==0 else "YX"
                first=(s//2+cycle)%2==0
                labels=list("XY" if (s//4+k)%2==0 else "YX")
                for a,side in enumerate("XY"):
                    maps=dict(zip("XY",pair if (cycle+j+a)%2==0 else pair[::-1]))
                    options=pair if (s+cycle+j+k)%2==0 else pair[::-1]
                    variant=(s+cycle+j)%2
                    for task in TASKS:
                        name=f"{family}_{form}_{side}_{task}"
                        candidates=labels if task in ("attribute","cue_only") else options
                        gold=side if task in ("attribute","cue_only") else maps[side]
                        text=examples[family,form,task]+prompt(subject,family,form,task,side,maps,order,first,variant)
                        panel.add(name,text,candidates,gold)
                        panel.group["cases"][name]=dict(family=family,wording=form,task=task,favored=side,
                            map_X=maps["X"],map_Y=maps["Y"],truth=None if task=="no_evidence" else gold,
                            order=list(order),attribute_first=first,candidate_order=list(candidates),pair=list(pair),
                            variant=variant)
    return panel.rows,panel.groups


def start():
    original=base.ROOT
    source=verify_sums(original)
    prior=read(original/"manifest.json")
    base.ROOT,base.TITLE,base.REF=ROOT,TITLE,REF
    base.START="<!-- phase27-repair:start -->"
    base.END="<!-- phase27-repair:end -->"
    base.calibration=calibration
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","analyze"))
    if parser.parse_args().action=="prepare":
        base.prepare()
        new=read(ROOT/"manifest.json")
        check(not {g["original"] for g in prior["groups"]}&{g["original"] for g in new["groups"]},"fresh calibration")
        freeze(ROOT/"repair.json",dict(source=source,design=digest(Path(__file__)),
                     policy="Audited attribute summaries, four examples, and an explicitly quoted oracle clause."))
    else:
        lock=read(ROOT/"repair.json")
        check(lock["source"]==source and lock["design"]==digest(Path(__file__)),"frozen repair design")
        base.analyze()
        sums=ROOT/"SHA256SUMS"
        with sums.open("a",encoding="utf8") as stream:
            stream.write(f"{digest(ROOT/'repair.json')}  repair.json\n")
        verify_sums(ROOT)


if __name__=="__main__":
    start()
