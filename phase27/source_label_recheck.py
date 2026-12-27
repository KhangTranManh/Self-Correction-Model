"""Check two source-label endings on the identical source and lookup panel."""
import argparse
import csv
from pathlib import Path

from phase23.pilot import Tokenizer
from phase24.edges_report import archive, stat, write_csv
from phase24.extension_data import Panel
from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from phase25.prepare import freeze
from .batch_discovery import batch_source
from .run_arbitration import OUT
from .runtime_parity import compare
from .source_lookup import ROOT as BASE

ROOT=OUT/"27-source-label-recheck"
ENDINGS={"table_label":"The matching table is Table","colon":"Selected table:"}


def prepare():
    source=verify_sums(BASE)
    old=read(BASE/"plan.json")
    prompts=read(BASE/"prompts.json")
    check(digest(TOKENIZER)==old["tokenizer"],"same tokenizer")
    panel=Panel(Tokenizer.from_file(str(TOKENIZER)),"source-label-recheck")
    offset=old["parity_groups"]
    parity_groups=old["groups"][:offset]
    parity_rows=prompts[:max(i for g in parity_groups for i in g["rows"].values())+1]
    for i,g in enumerate(old["groups"][offset:]):
        panel.start("labels",i,"paired","response-format")
        panel.group.update(original=g["original"],cases=g["cases"])
        for case,m in g["cases"].items():
            ref=prompts[g["rows"][f"{case}:source"]]
            check(ref["prompt"].endswith("The matching table is"),"locked prompt ending")
            stem=ref["prompt"].removesuffix("The matching table is")
            for form,ending in ENDINGS.items():
                panel.add(f"{case}:{form}",stem+ending,ref["candidate_order"],m["selected"])
        panel.group["rows"]={arm:i+len(parity_rows) for arm,i in panel.group["rows"].items()}
    plan={k:old[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="27 source-label format recheck",mode="calibration",groups=parity_groups+panel.groups,
                parity_groups=offset,source=source,analysis_sha256=digest(Path(__file__)))
    package(ROOT,parity_rows+panel.rows,plan,batch_source("calibration"),"Phase 27 Source Label Recheck")


def analyze():
    plan,runtime,raw=archive(ROOT)
    check(verify_sums(BASE)==plan["source"] and digest(Path(__file__))==plan["analysis_sha256"]
          and len(raw)==runtime["groups"]==len(plan["groups"]),"locked parent and complete raw scores")
    offset=plan["parity_groups"]
    parity=compare(plan["groups"][:offset],raw[:offset],runtime["gpu"])
    prompts=read(ROOT/"prompts.json")
    with (BASE/"cases.csv").open(encoding="utf8") as stream:
        previous={(r["original"],r["family"],r["wording"],r["selected"]):r for r in csv.DictReader(stream)}
    rows=[]
    for i,(g,r) in enumerate(zip(plan["groups"][offset:],raw[offset:]),start=offset):
        check(r["index"]==i and set(r["native"])==set(g["rows"]),"score identity")
        for case,m in g["cases"].items():
            ref=previous[g["original"],m["family"],m["wording"],m["selected"]]
            item=dict(original=g["original"],stratum=g["stratum"],family=m["family"],wording=m["wording"],
                      favored=m["selected"],previous=int(ref["source"]))
            for form in ENDINGS:
                key=f"{case}:{form}"
                prompt=prompts[g["rows"][key]]
                score=r["native"][key]
                selected=prompt["candidate_order"][score["top_candidate"]]
                correct=selected==m["selected"]
                item.update({form:int(correct),f"{form}_label":selected,
                             f"{form}_outside":int(score["top"] not in prompt["candidate_ids"]),
                             f"{form}_valid_correct":int(correct and score["top"] in prompt["candidate_ids"]),
                             f"{form}_gain":int(correct)-item["previous"],
                             f"{form}_pipeline":int(ref["forced_gold_choice" if correct else "forced_other_choice"]
                                                    ==m["values"][m["selected"]])})
            rows.append(item)
    results={form:{metric:dict(stat(rows,key),total=sum(r[key] for r in rows))
                   for metric,key in (("accuracy",form),("outside",f"{form}_outside"),
                                      ("valid_correct",f"{form}_valid_correct"),("gain",f"{form}_gain"),
                                      ("pipeline",f"{form}_pipeline"))}
             for form in ENDINGS}
    write_csv(ROOT/"cases.csv",rows)
    freeze(ROOT/"report.json",dict(variants=results,parity=parity,cases=len(rows),originals=len(raw)-offset,
                                   runtime=runtime))
    files=("plan.json","prompts.json","raw/runtime.json","raw/scores.jsonl","raw/batch-audit.json","cases.csv","report.json")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/f)}  {f}\n" for f in files),encoding="utf8")
    verify_sums(ROOT)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","analyze"))
    {"prepare":prepare,"analyze":analyze}[parser.parse_args().action]()
