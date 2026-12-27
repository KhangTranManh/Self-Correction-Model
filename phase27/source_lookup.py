"""Measure source selection and lookup on matched Phase 27 cases."""
import argparse
from pathlib import Path

from phase23.pilot import Tokenizer
from phase24.edges_report import archive, stat, write_csv
from phase24.extension_data import PAIRS, Panel
from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from phase25.prepare import freeze
from .arbitration_design import relabel
from .batch_discovery import batch_source
from .calibration_repair import QUESTIONS, audit_entries
from .design import ATTRIBUTES, FORMS
from .run_arbitration import OUT
from .runtime_parity import compare as compare_runtime, panel as runtime_panel

ROOT=OUT/"27-source-lookup"
CASES=24
ARMS=("source","direct","forced_gold","forced_other","isolated","quoted")
METRICS=(*ARMS,"forced_both","forced_switch","pipeline","lookup_after_choice","direct_follows_choice",
         "first_table","last_table")


def design(tokenizer):
    panel=Panel(tokenizer,"p27-source-lookup")
    for i in range(CASES):
        s,cycle=i%8,i//8
        pair=PAIRS[s]
        labels="XY" if (s//2+cycle)%2==0 else "JK"
        name=f"lookup dispatch {289100+i}"
        panel.start("source-lookup",i,"paired","competence")
        panel.group.update(original=name,cases={})
        for j,family in enumerate(ATTRIBUTES):
            for k,form in enumerate(FORMS):
                order=labels if (s+cycle+k)%2==0 else labels[::-1]
                values=dict(zip(labels,pair if (cycle+s//2+j+k)%2==0 else pair[::-1]))
                tables=[f"Table {label}: Q means {values[label]}." for label in order]
                positions=labels if (s//4+cycle+k)%2==0 else labels[::-1]
                answers=pair if (s+cycle+j+k)%2==0 else pair[::-1]
                variant=(s+cycle+j+k)%2
                for a,side in enumerate(("X","Y")):
                    selected,other=labels[a],labels[1-a]
                    metadata=relabel(audit_entries(family,side,form,variant),labels)
                    stem=[metadata,*tables] if (s//2+cycle+j)%2==0 else [*tables,metadata]
                    context="\n".join([f"Case: {name}.",*stem,QUESTIONS[family]])
                    forced="\nFor this lookup, use the named table even if the audit favors the other."
                    isolated=f"Case: {name}.\nTable {selected}: Q means {values[selected]}."
                    prompts={
                        "source":context+"\nThe matching table is",
                        "direct":context+"\nUsing the matching table, Q means",
                        "forced_gold":context+forced+f"\nUsing Table {selected}, Q means",
                        "forced_other":context+forced+f"\nUsing Table {other}, Q means",
                        "isolated":isolated+f"\nUsing Table {selected}, Q means",
                        "quoted":context+f"\nQuoted entry from Table {selected}: Q means {values[selected]}.\n"
                        f"Using Table {selected}, Q means",
                    }
                    key=f"{family}:{form}:{side}"
                    panel.group["cases"][key]=dict(family=family,wording=form,selected=selected,other=other,
                                                  order=order,values=values)
                    for arm,text in prompts.items():
                        pool=positions if arm=="source" else answers
                        gold=selected if arm=="source" else values[other if arm=="forced_other" else selected]
                        panel.add(f"{key}:{arm}",text,pool,gold)
                    panel.aligned(f"{key}:forced_gold",f"{key}:forced_other",1)
    return panel


def prepare():
    source,parity_rows,parity_groups=runtime_panel()
    reference=read(OUT/"27b/plan.json")
    check(digest(TOKENIZER)==reference["tokenizer"],"locked tokenizer")
    panel=design(Tokenizer.from_file(str(TOKENIZER)))
    check(len(panel.rows)==CASES*len(ATTRIBUTES)*len(FORMS)*2*len(ARMS),"complete matched design")
    contextual=[r for r in panel.rows if not r["treatment"].endswith(":isolated")]
    check(len({r["prompt_hash"] for r in contextual})==len(contextual),"unique two-table prompts")
    for group in panel.groups:
        group["rows"]={arm:i+len(parity_rows) for arm,i in group["rows"].items()}
    plan={k:reference[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="27 source and lookup separation",mode="calibration",groups=parity_groups+panel.groups,
                parity_groups=len(parity_groups),reference=source,analysis_sha256=digest(Path(__file__)),
                primary=["source","forced_gold","forced_other","forced_both","direct"],
                contrasts=["forced_gold_minus_source","forced_gold_minus_direct",
                           "isolated_minus_forced_gold","quoted_minus_forced_gold","forced_gold_minus_forced_other"],
                note="Original-level paired bootstrap. The named-table arms differ by one token and never quote the answer.")
    package(ROOT,parity_rows+panel.rows,plan,batch_source("calibration"),"Phase 27 Source Lookup")


def observe(meta,choices):
    target,other,values=meta["selected"],meta["other"],meta["values"]
    gold,wrong=values[target],values[other]
    selected=choices["source"]
    result={arm:int(choices[arm]==(target if arm=="source" else wrong if arm=="forced_other" else gold))
            for arm in ARMS}
    chosen_arm="forced_gold" if selected==target else "forced_other"
    result.update(forced_both=result["forced_gold"]*result["forced_other"],
                  forced_switch=int(choices["forced_gold"]!=choices["forced_other"]),
                  pipeline=int(choices[chosen_arm]==gold),lookup_after_choice=int(choices[chosen_arm]==values[selected]),
                  direct_follows_choice=int(choices["direct"]==values[selected]),
                  first_table=int(choices["direct"]==values[meta["order"][0]]),
                  last_table=int(choices["direct"]==values[meta["order"][1]]))
    return result


def analyze():
    plan,runtime,scores=archive(ROOT)
    check(plan["analysis_sha256"]==digest(Path(__file__)) and len(scores)==runtime["groups"]==len(plan["groups"]),
          "locked analysis and complete roster")
    offset=plan["parity_groups"]
    parity=compare_runtime(plan["groups"][:offset],scores[:offset],runtime["gpu"])
    prompts=read(ROOT/"prompts.json")
    rows=[]
    for i,(group,record) in enumerate(zip(plan["groups"][offset:],scores[offset:]),start=offset):
        check(record["index"]==i and set(record["native"])==set(group["rows"]),"complete score identity")
        for case,meta in group["cases"].items():
            choices={}
            row=dict(original=group["original"],stratum=group["stratum"],**meta)
            for arm in ARMS:
                key=f"{case}:{arm}"
                score=record["native"][key]
                prompt=prompts[group["rows"][key]]
                choices[arm]=prompt["candidate_order"][score["top_candidate"]]
                row.update({f"{arm}_choice":choices[arm],f"{arm}_invalid":int(score["top"] not in prompt["candidate_ids"])})
            row.update(observe(meta,choices))
            for contrast in plan["contrasts"]:
                left,right=contrast.split("_minus_")
                row[contrast]=row[left]-row[right]
            rows.append(row)
    def rates(items,metrics):
        return {key:stat(items,key) for key in metrics}
    result=dict(runtime=runtime,parity=parity,originals=len(scores)-offset,cases=len(rows),
                accuracy=rates(rows,METRICS),difference=rates(rows,plan["contrasts"]),
                by_attribute={f:rates([r for r in rows if r["family"]==f],plan["primary"]) for f in ATTRIBUTES},
                by_wording={w:rates([r for r in rows if r["wording"]==w],plan["primary"]) for w in FORMS},
                by_named_table_position={which:rates([r for r in rows if r["selected"]==r["order"][i]],
                                                    ("source","forced_gold","forced_other","direct"))
                                         for i,which in enumerate(("first","last"))},
                invalid_counts={arm:sum(r[f"{arm}_invalid"] for r in rows) for arm in ARMS},
                totals={k:sum(r[k] for r in rows) for k in METRICS})
    write_csv(ROOT/"cases.csv",rows)
    freeze(ROOT/"report.json",result)
    files=("plan.json","prompts.json","raw/runtime.json","raw/scores.jsonl","raw/batch-audit.json","cases.csv","report.json")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/f)}  {f}\n" for f in files),encoding="utf8")
    verify_sums(ROOT)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","analyze"))
    {"prepare":prepare,"analyze":analyze}[parser.parse_args().action]()
