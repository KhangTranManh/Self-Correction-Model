"""Audit P0 source effects and held-out decoding over all transformer blocks."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .edges_report import archive, holm, stat, write_csv
from .extension_report import correct
from .prepare import check, digest, read, verify_sums
from .run_binding import ROOT

DOC=Path(__file__).with_name("README.md")
START="<!-- phase24-p0-binding:start -->"
END="<!-- phase24-p0-binding:end -->"


def margin(z,pair):
    old,new=pair
    return z[new]-z[old]


def factorial(scores,pair,source):
    other="ignored" if source=="selected" else "selected"
    a,b,c,d=(margin(scores[k],pair) for k in ("base",source,other,"both"))
    return ((b-a)+(d-c))/2,(d-c)-(b-a)


def extract(plan,prompts,records):
    effects=[]
    regulations=[]
    behavior=[]
    for group,record in zip(plan["groups"],records):
        for active,run in record["scores"].items():
            arms=group["arms"][active]
            ref=dict(original=group["original"],stratum=group["stratum"],active=active)
            native=run["native"]
            result=dict(ref)
            for k,value in native.items():
                result[k]=correct(value["native"],prompts[arms[k]])
                result[k+"_invalid"]=int(value["native"]["top"] not in prompts[arms[k]]["candidate_ids"])
            result["ignored_accuracy_delta"]=((result["ignored"]-result["base"])+
                                               (result["both"]-result["selected"]))/2
            result["ignored_flip"]=int(native["ignored"]["native"]["top_candidate"]!=
                                       native["base"]["native"]["top_candidate"])
            behavior.append(result)
            for state in range(27,33):
                scores={k:native[k]["lens"][str(state)] for k in ("base","selected","ignored","both")}
                row=dict(**ref,state=state)
                for source in ("selected","ignored"):
                    row[source],row[source+"_interaction"]=factorial(scores,arms[source+"_pair"],source)
                row["selected_minus_ignored"]=row["selected"]-row["ignored"]
                effects.append(row)
            row=dict(ref)
            for b,cell in run["regulation"].items():
                for source,scores in cell["sources"].items():
                    pair=arms[source+"_pair"]
                    prefix=f"b{b}_{source}"
                    row[prefix+"_input_norm"]=scores["actual_norm"]
                    row[prefix+"_target_norm"]=scores["requested_norm"]
                    row[prefix+"_natural_norm"]=scores["donor_norm"]
                    for end in ("local","final"):
                        perturbed=margin(scores["native"][end],pair)
                        row[f"{prefix}_{end}_donor"]=perturbed-margin(cell["native"][end],pair)
                        for arm in ("both","attention","mlp"):
                            if arm in scores:
                                row[f"{prefix}_{end}_{arm}"]=margin(scores[arm][end],pair)-perturbed
            for b in (30,31,32):
                row[f"b{b}_selected_minus_ignored"]=row[f"b{b}_selected_final_both"]-row[f"b{b}_ignored_final_both"]
            row["b31_mismatch_minus_b30"]=row["b31_selected_minus_ignored"]-row["b30_selected_minus_ignored"]
            row["b31_mismatch_minus_b32"]=row["b31_selected_minus_ignored"]-row["b32_selected_minus_ignored"]
            regulations.append(row)
    return behavior,effects,regulations


def decode(plan):
    groups=plan["groups"]
    path=ROOT/"raw/probes.bin"
    shape=(len(groups),2,32,2,plan["probe_dim"])
    check(path.stat().st_size==int(np.prod(shape))*2,"projected activation shape")
    data=np.memmap(path,dtype="<f2",mode="r",shape=shape)
    folds=np.asarray([g["fold"] for g in groups])
    output=[]
    details=[]
    for position,slot in enumerate(("cue","query")):
        for block in range(32):
            delta=(data[:,0,block,position].astype(float)-data[:,1,block,position].astype(float))
            delta/=np.maximum(np.linalg.norm(delta,axis=1,keepdims=True),1e-12)
            scores=np.zeros(len(groups))
            for fold in sorted(set(folds)):
                train,test=delta[folds!=fold],delta[folds==fold]
                coefficients=np.linalg.solve(train@train.T+.1*np.eye(len(train)),np.ones(len(train)))
                scores[folds==fold]=test@train.T@coefficients
            rows=[]
            for group,z in zip(groups,scores):
                rows.append(dict(original=group["original"],stratum=group["stratum"],fold=group["fold"],
                                 position=slot,block=block+1,score=float(z),
                                 correct=1. if z>0 else .5 if z==0 else 0.))
            details.extend(rows)
            output.append(dict(position=slot,block=block+1,**stat(rows,"correct")))
    write_csv(ROOT/"probe-items.csv",details)
    write_csv(ROOT/"persistence.csv",output)
    return output


def analyze():
    plan,runtime,records=archive(ROOT)
    check(digest(ROOT/"raw/probes.bin")==runtime["probes"],"probe integrity")
    check(digest(Path(__file__))==plan["report_sha256"],"frozen report analysis")
    check([r["index"] for r in records]==list(range(plan["n"])) and runtime["groups"]==plan["n"],"coverage")
    behavior,effects,reg=extract(plan,read(ROOT/"prompts.json"),records)
    write_csv(ROOT/"behavior.csv",behavior)
    write_csv(ROOT/"source-effects.csv",effects)
    write_csv(ROOT/"regulation.csv",reg)
    probes=decode(plan)
    how={key:stat(behavior,key) for key in behavior[0] if key not in ("original","stratum","active")}
    minimum={}
    for k in ("single","select"):
        minimum[k]=min(np.mean([x[k] for x in behavior if x["stratum"]==s and x["active"]==a])
                       for s in range(8) for a in ("X","Y"))
    accuracy_ready=all(v>=.8 for v in minimum.values())
    endpoints={str(b):{k:stat([r for r in effects if r["state"]==b],k)
                      for k in ("selected","ignored","selected_minus_ignored","selected_interaction","ignored_interaction")}
               for b in range(27,33)}
    r31={k:stat(reg,k) for k in reg[0] if k not in ("original","stratum","active")}
    primary={}
    alpha=.05/6
    final=[r for r in effects if r["state"]==32]
    for k in ("selected","ignored","selected_minus_ignored"):
        primary[k]=stat(final,k,alpha)
    for k in ("b31_selected_minus_ignored","b31_mismatch_minus_b30","b31_mismatch_minus_b32"):
        primary[k]=stat(reg,k,alpha)
    holm(list(primary.values()))
    result=dict(runtime=runtime,n=plan["n"],behavior=how,competence=dict(minimum=minimum,passed=accuracy_ready),
                endpoint=endpoints,primary=primary,regulation=r31,probes=probes,
                probe_limit="Cross-fitted diagnostic of cue encoding on matched prompts. Per-layer intervals are descriptive.",
                regulation_limit="Matched input norm does not match answer direction strength. K compares to zero-dose writes.")
    (ROOT/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    files=("plan.json","prompts.json","decision_log.md","raw/runtime.json","raw/scores.jsonl","raw/probes.bin",
           "behavior.csv","source-effects.csv","regulation.csv","persistence.csv","probe-items.csv","report.json")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/name)}  {name}\n" for name in files))
    render("verified")
    print(result["competence"],result["primary"])


def fmt(d):
    lo,hi=d["ci"]
    return f'{d["mean"]:+.5f} [{lo:+.5f}, {hi:+.5f}]'


def render(status):
    section=[START,"### Binding, leakage and persistence with both tables visible","",
             "On 96 fresh originals, the prompt either selects X or selects Y. Each table's answer for the queried code "
             "can be remapped independently by swapping two values within that table. The source identity, output vocabulary "
             "and table order stay fixed within a factorial set. The base, selected-only remap, ignored-only remap, "
             "and joint remap are scored for each selector.","",
             "The source effect is the change in that table's new-minus-old answer margin, averaging over the other table's "
             "setting. X versus Y is decoded on held-out originals across all 32 blocks at the selection cue and final query. "
             "Matched final-query remap transfers at B30–32 measure how freezing each block's writes changes source influence.","",
             f"**Run status.** {status}. [GPU run](https://www.kaggle.com/code/khangkxcp/phase-24-p0-source-binding) · "
             "[Frozen plan](../outputs/phase24/lrcm/p0-source-binding/plan.json)"]
    if status=="verified":
        verify_sums(ROOT)
        data=read(ROOT/"report.json")
        accuracy=data["behavior"]
        section+=["",f'Table selection was {accuracy["select"]["mean"]:.2%}. Isolated lookup was '
                  f'{accuracy["single"]["mean"]:.2%}. With both tables present, base accuracy was '
                  f'{accuracy["base"]["mean"]:.2%}. Remapping only the ignored table changed the chosen answer in '
                  f'{accuracy["ignored_flip"]["mean"]:.2%} of base comparisons.',"",
                  "| Native S32 contrast | Effect, logit | Simultaneous interval | Holm p |",
                  "| --- | ---: | ---: | ---: |"]
        for key,label in (("selected","Selected remap"),("ignored","Ignored remap"),
                          ("selected_minus_ignored","Selected minus ignored")):
            d=data["primary"][key]
            low,high=d["ci"]
            section.append(f'| {label} | {d["mean"]:+.5f} | [{low:+.5f}, {high:+.5f}] | {d["holm_p"]:.4f} |')
        section+=["","| Block | Selection cue decoder at cue | Selection cue decoder at query |",
                  "| --- | ---: | ---: |"]
        for b in (1,4,8,12,16,20,24,28,30,31,32):
            values={r["position"]:r["mean"] for r in data["probes"] if r["block"]==b}
            section.append(f'| B{b} | {values["cue"]:.1%} | {values["query"]:.1%} |')
        section+=["","| Matched clamp at S32 | Selected source | Ignored source | Selected minus ignored |",
                  "| --- | ---: | ---: | ---: |"]
        reg=data["regulation"]
        for b in (30,31,32):
            section.append(f'| B{b} | {fmt(reg[f"b{b}_selected_final_both"])} | '
                           f'{fmt(reg[f"b{b}_ignored_final_both"])} | {fmt(reg[f"b{b}_selected_minus_ignored"])} |')
        section+=["","A positive clamp effect means the natural block writes reduced the transferred source's "
                  "new-minus-old margin. Equal residual input norms can still yield different source margin changes.",
                  "", "[Full report](../outputs/phase24/lrcm/p0-source-binding/report.json) · "
                  "[All probe layers](../outputs/phase24/lrcm/p0-source-binding/persistence.csv) · "
                  "[Regulation cells](../outputs/phase24/lrcm/p0-source-binding/regulation.csv)"]
    section.append(END)
    text=DOC.read_text(encoding="utf8")
    if START in text:
        head,trail=text.split(START,1)
        _,tail=trail.split(END,1)
        text=head+"\n".join(section)+tail
    else:
        text=text.replace("## Measurement plan","\n".join(section)+"\n\n## Measurement plan",1)
    DOC.write_text(text,encoding="utf8")


if __name__=="__main__":
    import sys
    if len(sys.argv)>1:
        render(sys.argv[1])
    else:
        analyze()
