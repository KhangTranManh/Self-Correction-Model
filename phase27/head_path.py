"""Archive token-level head reads and B18H21 to B20H25 path patches."""
import argparse
from collections import defaultdict
from pathlib import Path
import re
from statistics import mean

from phase23.pilot import Tokenizer
from phase24.edges_report import archive, holm, stat, write_csv
from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from phase24.run_extension import source_for
from phase25.prepare import freeze
from .colab_workflow import launch, require, wait
from .continue_phase import STATE
from .lookup_components import ROOT as PRIOR
from .run_arbitration import OUT
from .runtime_parity import compare, panel as parity_panel

ROOT=OUT/"27-head-path"
SESSION="phase27-head-path-t4"
CONDITIONS=("last","first","agree_last")
SITES={"sender":"B18H21","receiver":"B20H25"}


def token_spans(tokenizer,row):
    text=row["prompt"]
    named=re.search(r"Using Table ([A-Z]), Q means$",text)[1]
    enc=tokenizer.encode(text)
    role={}
    spans={}
    for block in re.finditer(r"(?m)^Table ([A-Z]): (Q) has value (\w+)\.$",text):
        key="named" if block[1]==named else "other"
        chosen=[]
        for i,(a,b) in enumerate(enc.offsets):
            if a>=block.end() or b<=block.start():
                continue
            chosen.append(i)
            field="syntax"
            for j,name in ((1,"label"),(2,"code"),(3,"value")):
                lo,hi=block.span(j)
                if a<hi and b>lo:
                    field=name
                    break
            role[i]=[key,field]
        spans[key]=chosen
    check(set(spans)=={"named","other"} and sum(r[1]=="value" for r in role.values())==2,
          "two named table spans and single-token values")
    return dict(tokens=spans,roles=role,text=[tokenizer.decode([i]) for i in enc.ids])


def scorer():
    source=source_for("calibration")
    implementation=Path(__file__).with_name("head_path_gpu.py").read_text(encoding="utf8")
    source=source.replace("def main():",implementation+"\n\ndef main():")
    start=source.index("    with torch.inference_mode()",source.index("def main():"))
    end=source.index("    audit=",start)
    result=source[:start]+"""    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        score_head_path(model,plan,rows,output)
"""+source[end:]
    compile(result,"score.py","exec")
    return result


def prepare():
    parent=verify_sums(PRIOR)
    old=read(PRIOR/"plan.json")
    previous=read(PRIOR/"prompts.json")
    parity_source,rows,groups=parity_panel()
    n=len(groups)
    tokenizer=Tokenizer.from_file(str(TOKENIZER))
    check(digest(TOKENIZER)==old["tokenizer"],"locked tokenizer")
    for group in old["groups"][old["parity_groups"]+old["discovery"]:]:
        new=dict(group,rows={},spans={})
        for k,j in group["rows"].items():
            p=previous[j]
            new["rows"][k]=len(rows)
            new["spans"][k]=token_spans(tokenizer,p)
            rows.append(p)
        for a,b in (("first","last"),("agree_first","agree_last")):
            for role in ("named","other"):
                def identifiers(k):
                    p=rows[new["rows"][k]]
                    return [p["input_ids"][j] for j in new["spans"][k]["tokens"][role]]
                check(identifiers(a)==identifiers(b),"align by table identity and token IDs")
        groups.append(new)
    check(len(groups)==n+48 and len(rows)==48+48*4,"complete archived position pairs")
    plan={k:old[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="27 B18H21 to B20H25 path", groups=groups,parity_groups=n,test=48,parent=parent,
                parity_source=parity_source, analysis_sha256=digest(Path(__file__)),
                primary="isolated receiver write versus norm-matched orthogonal receiver noise, in late-named conflict, "
                        "for the query and table-span sender interventions, two-sided",
                confirmation="Reciprocal first-position transplant and agreement controls",
                direct="Carry the actual B18 residual delta to B20 with the B19 update fixed to native. "
                       "Transplant only the resulting B20H25 query write into the native recipient.")
    package(ROOT,rows,plan,scorer(),"Phase 27 Head Path")


def token_rows(group,trace):
    for condition,sites in trace.items():
        meta=group["spans"][condition]
        for site,value in sites.items():
            n=len(meta["text"])
            check(len(value["attention"])==len(value["signed_ov"])==n,"one trace row per token")
            for i,surface in enumerate(meta["text"]):
                table,field=meta["roles"].get(str(i),("outside","outside"))
                yield dict(original=group["original"],stratum=group["stratum"],condition=condition,
                           head=SITES[site],token_index=i,token=surface,table=table,field=field,
                           attention=value["attention"][i],signed_ov=value["signed_ov"][i])


def analyze():
    plan,runtime,raw=archive(ROOT)
    check(plan["analysis_sha256"]==digest(Path(__file__)) and plan["parent"]==verify_sums(PRIOR)
          and len(raw)==runtime["groups"]==len(plan["groups"]),"locked analysis and complete roster")
    check(all(i==r["index"] for i,r in enumerate(raw)),"ordered records")
    n=plan["parity_groups"]
    replay=compare(plan["groups"][:n],raw[:n],runtime["gpu"])
    audit=read(ROOT/"raw/batch-audit.json")
    check(replay["passed"] and audit["shams"]==12 and audit["max_attention_error"]<=.02,
          "parity, exact sham and attention reconstruction audit")
    traces=[]
    scores=[]
    margins=[]
    for group,record in zip(plan["groups"][n:],raw[n:]):
        traces.extend(token_rows(group,record["trace"]))
        check(set(record["routes"])==set(CONDITIONS),"both positions and agreement")
        for cond,paths in record["routes"].items():
            g=group["gold"][cond]
            native=record["native"][cond]
            def margin(z):
                return z["logits"][g]-z["logits"][1-g]
            for sender, arms in paths.items():
                diag=arms["diagnostics"]
                if sender=="query":
                    check(diag["max_source_kv_delta"]==0.,"query write cannot alter earlier source K/V")
                item=dict(original=group["original"],stratum=group["stratum"],condition=cond,sender=sender)
                for arm,z in arms.items():
                    if arm=="diagnostics":
                        continue
                    scores.append(dict(**item,arm=arm,native_margin=margin(native),margin=margin(z),
                                       gain=margin(z)-margin(native),native_correct=int(native["top_candidate"]==g),
                                       correct=int(z["top_candidate"]==g)))
                margins.append(dict(**item,**diag,isolated=margin(arms["path"])-margin(native),
                                    noise=margin(arms["noise"])-margin(native),
                                    beyond_noise=margin(arms["path"])-margin(arms["noise"]),
                                    clamp_removed=margin(arms["total"])-margin(arms["clamp"])))
    write_csv(ROOT/"token-attention.csv",traces)
    write_csv(ROOT/"path-scores.csv",scores)
    write_csv(ROOT/"receiver-diagnostics.csv",margins)
    token_sums=defaultdict(lambda:defaultdict(float))
    for r in traces:
        parts=[(r["table"],r["field"])]
        if r["table"]!="outside":
            parts.append((r["table"],"total"))
        for table,field in parts:
            key=r["condition"],r["head"],table,field
            for k in ("attention","signed_ov"):
                token_sums[key][k]+=r[k]
    token_summary=[dict(condition=c,head=h,table=t,field=f,**{k:v/plan["test"] for k,v in scores.items()})
                   for (c,h,t,f),scores in sorted(token_sums.items())]
    write_csv(ROOT/"token-summary.csv",token_summary)
    results={}
    for cond in CONDITIONS:
        for sender in ("query","tables"):
            key=cond+"_"+sender
            data=[r for r in scores if r["condition"]==cond and r["sender"]==sender]
            diag=[r for r in margins if r["condition"]==cond and r["sender"]==sender]
            results[key]=dict(arms={},beyond_noise=stat(diag,"beyond_noise",alpha=.025),
                              clamp_removed=stat(diag,"clamp_removed",alpha=.025),
                              diagnostics={metric:mean(r[metric] for r in diag)
                                           for metric in ("named_mass","other_mass","receiver_write_norm","noise_write_norm")},
                              source_kv_max=max(r["max_source_kv_delta"] for r in diag))
            for arm in sorted({r["arm"] for r in data}):
                cells=[r for r in data if r["arm"]==arm]
                results[key]["arms"][arm]=dict(stat(cells,"gain"),native=sum(r["native_correct"] for r in cells),
                                               correct=sum(r["correct"] for r in cells))
    holm([results[k]["beyond_noise"] for k in ("last_query","last_tables")])
    freeze(ROOT/"report.json",dict(runtime=runtime,audit=audit,replay=replay,originals=plan["test"],
                                   results=results,token_summary=token_summary))
    files=("plan.json","prompts.json","raw/runtime.json","raw/scores.jsonl","raw/batch-audit.json",
           "token-attention.csv","token-summary.csv","path-scores.csv","receiver-diagnostics.csv","report.json")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/f)}  {f}\n" for f in files),encoding="utf8")
    verify_sums(ROOT)


def run():
    launch(ROOT,SESSION)
    wait(ROOT,SESSION,read(STATE))
    analyze()
    require("colab","stop","-s",SESSION)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","analyze","run"))
    {"prepare":prepare,"analyze":analyze,"run":run}[parser.parse_args().action]()
