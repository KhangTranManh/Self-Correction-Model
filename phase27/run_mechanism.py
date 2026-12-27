"""Gate a bounded 27D–E replay on isolated competence and a material effect."""
import argparse
import json
from pathlib import Path
from statistics import mean

from phase24.edges_report import archive,holm,stat,write_csv
from phase24.prepare import check,digest,package,read,verify_sums
from phase25.prepare import freeze
from phase26.run_sensitivity import scorer as replay_scorer
from .run_arbitration import OUT

ROOT=OUT/"27d-e"
TITLE="Phase 27 Attribute Mechanism"
REF="khangkxcp/phase-27-attribute-mechanism"
STATES=(1,4,8,9,12,15,18,19,22,26,31,32)


def candidates():
    competent=read(OUT/"27a-assessment/report.json")["summary"]["ready"]
    contrast=read(OUT/"27b/report.json")["summary"]
    eligible=[]
    for f in competent:
        effects=[e for e in ("D","P") if contrast[f][e]["material"]]
        if effects:
            winner=max(effects,key=lambda k:abs(contrast[f][k]["mean"]))
            eligible.append((abs(contrast[f][winner]["mean"]),f,winner,contrast[f][winner]["mean"]))
    return [a[1:] for a in sorted(eligible,key=lambda r:(-r[0],r[1]))[:2]]


def scorer():
    base=replay_scorer()
    code=Path(__file__).with_name("mechanism_gpu.py").read_text(encoding="utf8")
    base=base.replace("def main():",code+"\n\ndef main():")
    left=base.index("    with sdpa_kernel",base.index("def main():"))
    right=base.index("    audit=",left)
    return base[:left]+"""
    with torch.no_grad(),sdpa_kernel(SDPBackend.MATH),(output/"scores.jsonl").open("w") as stream:
        for i,g in enumerate(plan["groups"]):
            result={}
            for j,arms in enumerate(g["pairs"]):
                captures=[capture_boundaries(model,rows[a["row"]],[s for s in plan["states"] if s<32])
                          for a in arms]
                for k,a in enumerate(arms):
                    ref,native=captures[k]
                    result[a["case"]]=mechanism_case(model,captures[k],captures[1-k],native,a,
                        rows[a["row"]]["candidates"],plan["states"],270891+i*67+j*2+k)
            print(json.dumps(dict(index=i,original=g["original"],cases=result),allow_nan=False),file=stream)
            stream.flush()
            print(f"Verified {i+1}/{len(plan['groups'])} Phase 27 mechanism originals",flush=True)
"""+base[right:].replace(", drift=max_drift)",")")


def prepare():
    sources={name:verify_sums(OUT/name) for name in ("27a-assessment","27b")}
    chosen=candidates()
    check(chosen,"no gated attribute route")
    old=read(OUT/"27b/plan.json")
    source=read(OUT/"27b/prompts.json")
    rows,groups=[],[]
    excluded=0
    for i,g in enumerate(old["groups"][:16]):
        mirror=(i//8+i%2)%2
        pairs=[]
        for family,metric,sign in chosen:
            cells=((1,-1,"source"),) if metric=="P" else ((1,1,"answer"),(1,-1,"answer"),(-1,1,"answer"),(-1,-1,"answer"))
            for x,y,task in cells:
                keys=[f"{mirror}:{family}:{v:+d}:{x}:{y}:{task}" for v in (1,-1)]
                a,b=(source[g["rows"][k]] for k in keys)
                u,v=a["input_ids"],b["input_ids"]
                # The table and query lines must remain byte-identical across the attribute swap.
                def scaffold(row):
                    return [x for x in row["prompt"].splitlines() if x.startswith(("Case:","For code","Which table"))
                            or ": Q means " in x]
                if len(u)!=len(v) or a["candidate_ids"]!=b["candidate_ids"] or scaffold(a)!=scaffold(b):
                    excluded+=1
                    continue
                positions=[j for j,(p,q) in enumerate(zip(u,v)) if p!=q]
                if not positions or min(positions)<len(positions):
                    excluded+=1
                    continue
                untouched=[j for j in range(min(positions)) if j not in positions][-len(positions):]
                entry=[]
                for side,row,key in zip((1,-1),(a,b),keys):
                    meta=g["cases"][key]
                    entry.append(dict(case=key,row=len(rows),family=family,metric=metric,side=side,x=x,y=y,
                                      mirror=mirror,positions=positions,unrelated=untouched,
                                      candidates=row["candidate_order"],labels=meta["labels"],pair=g["pair"]))
                    rows.append(row)
                pairs.append(entry)
        groups.append(dict(original=g["original"],stratum=g["stratum"],wording=g["wording"],pairs=pairs))
    # Keep complete four-cell families only. Report exclusions rather than mixing incomplete remaps.
    for group in groups:
        all_pairs=group["pairs"]
        good={f for f,e,_ in chosen if sum(p[0]["family"]==f for p in all_pairs)==(1 if e=="P" else 4)}
        group["pairs"]=[p for p in all_pairs if p[0]["family"] in good]
        excluded+=len(all_pairs)-len(group["pairs"])
    check(any(g["pairs"] for g in groups),"no token-aligned donor pairs")
    plan={k:old[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="27D-E",groups=groups,states=STATES,sources=sources,chosen=chosen,
                excluded_pairs=excluded,analysis_sha256=digest(Path(__file__)))
    code=scorer()
    compile(code,"score.py","exec")
    package(ROOT,rows,plan,code,TITLE)
    freeze(ROOT/"manifest.json",dict(sources=sources,chosen=chosen,groups=groups,states=STATES,excluded=excluded))


def contrast(records,arms,access,metric,side):
    def get(a):
        values=access(records[a["case"]])
        pair=list(a["labels"]) if metric=="P" else a["pair"]
        j,k=(a["candidates"].index(w) for w in pair)
        return values[j]-values[k]
    z={(a["x"],a["y"]):get(a) for a in arms if a["side"]==side}
    return next(iter(z.values())) if metric=="P" else z[1,-1]-z[-1,1]


def analyze():
    plan,runtime,raw=archive(ROOT)
    check(digest(Path(__file__))==plan["analysis_sha256"] and len(raw)==runtime["groups"]==len(plan["groups"]),
          "frozen trace roster")
    trace,patch,vjp=[],[],[]
    for index,(group,record) in enumerate(zip(plan["groups"],raw)):
        all_arms=[a for pair in group["pairs"] for a in pair]
        check(record["index"]==index and set(record["cases"])=={a["case"] for a in all_arms},"complete mechanism records")
        for family,metric,sign in plan["chosen"]:
            arms=[a for a in all_arms if a["family"]==family]
            if not arms:
                continue
            key=dict(original=group["original"],stratum=group["stratum"],wording=group["wording"],
                     family=family,metric=metric)
            def change(access):
                return contrast(record["cases"],arms,access,metric,1)-contrast(record["cases"],arms,access,metric,-1)
            for s in STATES:
                trace.append(dict(**key,state=s,effect=change(lambda x:x["lens"][str(s)])))
            for arm in arms:
                z=record["cases"][arm["case"]]
                vjp.append(dict(**key,case=arm["case"],side=arm["side"],x=arm["x"],y=arm["y"],
                                **{k:z[k] for k in ("norm","sensitivity","alignment","vjp")}))
            base=change(lambda x:x["outcome"]["0.0"]["logits"])
            expected=-1 if sign>0 else 1
            for dose in (0.,-.1,.1,-.25,.25,1.):
                value=change(lambda x:x["outcome"][str(dose)]["logits"])
                patch.append(dict(**key,arm=str(dose),effect=expected*(value-base)))
            for arm in ("noise","unrelated"):
                value=change(lambda x:x["control"][arm]["logits"])
                patch.append(dict(**key,arm=arm,effect=expected*(value-base)))
            for arm in ("head","Q"):
                value=change(lambda x:x["clamp"][arm])
                patch.append(dict(**key,arm=arm,effect=expected*(value-base)))
    write_csv(ROOT/"trace-effects.csv",trace)
    write_csv(ROOT/"patch-effects.csv",patch)
    write_csv(ROOT/"effective-influence.csv",vjp)
    summary={}
    tests=[]
    for family,metric,_ in plan["chosen"]:
        rows=[r for r in patch if r["family"]==family]
        if not rows:
            continue
        values={(r["original"],r["arm"]):r for r in rows}
        target=[dict(r,beyond=r["effect"]-values[r["original"],"noise"]["effect"])
                for r in rows if r["arm"]=="1.0"]
        evidence=stat(target,"beyond",alpha=.05/len(plan["chosen"]))
        tests.append(evidence)
        summary[family]=dict(metric=metric,beyond_noise=evidence,
                             doses={arm:stat([r for r in rows if r["arm"]==arm],"effect") for arm in
                                    ("1.0","0.25","-0.25","0.1","-0.1","0.0","noise","unrelated","head","Q")})
    holm(tests)
    qualified=[f for f,v in summary.items() if v["beyond_noise"]["mean"]>=.02
               and v["beyond_noise"]["ci"][0]>0 and v["beyond_noise"]["holm_p"]<.05]
    result=dict(runtime=runtime,chosen=plan["chosen"],summary=summary,qualified=qualified,trace_rows=len(trace),
                patch_rows=len(patch),excluded_pairs=plan["excluded_pairs"])
    freeze(ROOT/"report.json",result)
    files=("plan.json","manifest.json","prompts.json","raw/runtime.json","raw/scores.jsonl","trace-effects.csv",
           "patch-effects.csv","effective-influence.csv","report.json")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/n)}  {n}\n" for n in files),encoding="utf8")
    verify_sums(ROOT)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","analyze"))
    {"prepare":prepare,"analyze":analyze}[p.parse_args().action]()
