"""Calibrate an explicit table selector before a second P0 panel."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from phase23.gpu.lookup import demonstrations, rule_block
from phase23.pilot import COLORS, Tokenizer
from .extension_data import Panel
from .prepare import TOKENIZER, check, digest, package, read, verify_sums
from .run_validity import ROOT as FIRST, scorer
from . import validity_report
from .validity_gpu import choose_format, competence, qualifying

ROOT=FIRST.with_name("p0-validity-retry")
TITLE="Phase 24 P0 Explicit Selector"
FORMATS=("status","instruction")
COUNTS={"calibration":40,"fresh":96}
ARMS=("single_a","single_b","a_active","b_active","probe_a","probe_b")
BLOCKS=(30,31,32)


def directed(style, subject, mappings, order, code, active, probe=False):
    tables=["Table "+name+"\n"+rule_block("table",subject,"ABCD",mappings[name]) for name in order]
    if style=="status":
        line=f"Approved table: {active}."
    else:
        line=f"Use table {active} only."
    q="Which table applies? Table:" if probe else f"Current code: {code}.\nColor for {code}:"
    return "\n".join((*tables,line,q))


def examples(style,probe):
    examples=[]
    for i in range(4):
        words=("black","white","pink","brown")
        maps={"X":[words[j^i] for j in range(4)],"Y":[words[j^i^1] for j in range(4)]}
        code="ABCD"[(i//2) + (i%2)*2]
        label=("X","Y")[i%2]
        order=("X","Y") if i<2 else ("Y","X")
        word=label if probe else maps[label]["ABCD".index(code)]
        examples.append(directed(style,"sample",maps,order,code,label,probe)+f" {word}.")
    return "\n\n".join(examples)+"\n\n"


def build(tokenizer):
    rows,groups=[],[]
    single_prefix=demonstrations("table")+"\n\n"
    leads={(s,probe):examples(s,probe) for s in FORMATS for probe in (False,True)}
    for split,count in COUNTS.items():
        panel=Panel(tokenizer,"p0-explicit-"+split)
        for i in range(count):
            strat,j=i%8,i//8
            rng=Random(241230+i+(800 if split=="fresh" else 0))
            mapping=rng.sample(COLORS,4)
            delta=(j+strat)%3+1
            maps={"X":mapping,"Y":[mapping[pos^delta] for pos in range(4)]}
            pos=(j+strat)%4
            code="ABCD"[pos]
            a,b=maps["X"][pos],maps["Y"][pos]
            opts=rng.sample([a,b],2)
            order=("X","Y") if (j+strat)%2 else ("Y","X")
            subject=f"{('calibration' if split=='calibration' else 'validation')} relay {i+17}"
            formats={}
            singles={}
            for style in FORMATS:
                panel.start("rule",i,style,"paired")
                for arm,answer in zip(ARMS,(a,b,a,b,"X","Y")):
                    if arm in singles:
                        panel.group["rows"][arm]=singles[arm]
                        continue
                    if arm.startswith("single"):
                        label="X" if arm.endswith("a") else "Y"
                        body=rule_block("table",subject,"ABCD",maps[label])
                        text=single_prefix+body+f"\nCurrent code: {code}.\nColor for {code}:"
                    else:
                        probe=arm.startswith("probe")
                        label="X" if arm in ("a_active","probe_a") else "Y"
                        text=leads[style,probe]+directed(style,subject,maps,order,code,label,probe)
                    panel.add(arm,text,["X","Y"] if arm.startswith("probe") else opts,answer)
                    if arm.startswith("single"):
                        singles[arm]=panel.group["rows"][arm]
                panel.aligned("a_active","b_active",1)
                panel.aligned("probe_a","probe_b",1)
                formats[style]={k:v+len(rows) for k,v in panel.group["rows"].items()}
            groups.append(dict(original=panel.group["original"],stratum=strat,split=split,formats=formats,
                               source_first=order[0],a_index=opts.index(a),b_index=opts.index(b)))
        rows.extend(panel.rows)
    check(len({x["prompt_hash"] for x in rows})==len(rows),"within-split prompt uniqueness")
    return rows,groups


def package_source():
    source=scorer()
    source=source.replace("def dose_panel(model, rows, index, blocks, doses):",
                          "def dose_panel(model, rows, index, blocks, doses, a_index):")
    begin=source.index("    deltas={b:native")
    end=source.index("    result={}",begin)
    source=source[:begin]+"""    ln=model.gpt_neox.final_layer_norm
    weights=model.embed_out.weight[options].float()
    axis=(weights[a_index]-weights[1-a_index])*ln.weight.float()
    axis=axis-axis.mean()
    states=torch.stack([native[label][31,"input"][0,-1].float() for label in ("a_active","b_active")])
    local_scale=(states.var(dim=-1,unbiased=False)+ln.eps).rsqrt().mean()
    norm=.25/(axis.norm()*local_scale)
    deltas={b:axis for b in blocks}
"""+source[end:]
    source=source.replace("        fresh=[g for g in plan",'''        gate=plan["criteria"]["competence"]
        passed=qualifying(calibration_results[style],gate)
        print("Revised calibration passed",passed,flush=True)
        fresh=[g for g in plan''')
    source=source.replace('if g["split"]=="fresh"]','if g["split"]=="fresh" and passed]')
    source=source.replace('payload=dose_panel(model,group_rows,index,plan["blocks"],plan["doses"])',
                          'payload=dose_panel(model,group_rows,index,plan["blocks"],plan["doses"],group["a_index"])')
    compile(source,"score.py","exec")
    return source


def prepare():
    first_hash=verify_sums(FIRST)
    old=read(FIRST/"plan.json")
    check(digest(TOKENIZER)==old["tokenizer"],"tokenizer")
    rows,groups=build(Tokenizer.from_file(str(TOKENIZER)))
    existing={r["prompt_hash"] for folder in (FIRST,FIRST.parent/"r24-3/core",FIRST.parent/"r24-4")
              for r in read(folder/"prompts.json")}
    check(not existing.intersection(r["prompt_hash"] for r in rows),"independent prompts")
    plan={k:old[k] for k in ("repo","commit","revision","weights_sha256","tokenizer","criteria","primary","report_sha256")}
    plan.update(stage="P0 explicit-selector calibration and gated confirmation",groups=groups,counts=COUNTS,
                formats=FORMATS,blocks=BLOCKS,doses=old["doses"],gold=[r["gold"] for r in rows],
                original_p0=first_hash, selector_sha256=digest(Path(__file__)),
                direction="Fixed, centered candidate A-minus-B final readout axis, scaled to 0.25 logit at the "
                          "mean incoming LayerNorm scale of the two native S30 states. Same vector at all blocks.",
                gate="Score fresh P0 only if all calibration arms achieve 80% in all eight strata.")
    package(ROOT,rows,plan,package_source(),TITLE)
    (ROOT/"decision_log.md").write_text("# Revised P0 locked before scoring\n\n"+
        plan["gate"]+"\n"+plan["direction"]+"\n",encoding="utf8")


def record_readme(report):
    path=validity_report.README
    start,end="<!-- phase24-p0-retry:start -->","<!-- phase24-p0-retry:end -->"
    section=[start,"### Explicit-table calibration follow-up","",
             "A second format used four worked color lookup examples and an explicit selector for the approved table. "
             "The confirmation direction was fixed in advance to the answer-margin axis, with a 0.25-logit target dose "
             "at the native S30 LayerNorm scale.",""]
    for style,result in report["calibration"].items():
        parts=[]
        for key,rows in result.items():
            rate=sum(r["correct"] for r in rows)/sum(r["n"] for r in rows)
            minimum=min(v for r in rows for v in r["by_arm"].values())
            parts.append(f"{key} {rate:.1%} (lowest cell {minimum:.1%})")
        section.append(f"- **{style.capitalize()}.** "+", ".join(parts)+".")
    if report["gates"].get("confirmation_run"):
        result=report["primary"]["b31_both_final_full_interaction"]
        low,high=result["ci"]
        section+=["",f'The fresh B31 effect was {result["mean"]:+.5f} logit [{low:+.5f}, {high:+.5f}].']
    else:
        section+=["","Both formats fell below the locked per-cell criterion. This follow-up stopped at calibration."]
    section+=["","[Revised report](../outputs/phase24/lrcm/p0-validity-retry/report.json)",end]
    text=path.read_text(encoding="utf8")
    if start in text:
        old,tail=text.split(start,1)
        _,rest=tail.split(end,1)
        text=old+"\n".join(section)+rest
    else:
        text=text.replace("## Measurement plan","\n".join(section)+"\n\n## Measurement plan",1)
    path.write_text(text,encoding="utf8")


def analyze():
    plan=read(ROOT/"plan.json")
    runtime=read(ROOT/"raw/runtime.json")
    check(runtime["plan"]==digest(ROOT/"plan.json") and runtime["scores"]==digest(ROOT/"raw/scores.jsonl"),"frozen run")
    check(digest(ROOT/"prompts.json")==plan["prompts_sha256"] and digest(Path(__file__))==plan["selector_sha256"],
          "frozen prompts and calibration analysis")
    check(sha256(json.dumps(runtime["weights"],sort_keys=True).encode()).hexdigest()==plan["weights_sha256"],
          "frozen weights")
    raw=[json.loads(line) for line in (ROOT/"raw/scores.jsonl").read_text().splitlines()]
    calibration=[g for g in plan["groups"] if g["split"]=="calibration"]
    checks={}
    for style in plan["formats"]:
        sample=[r for r in raw if r["split"]=="calibration" and r["format"]==style]
        check([r["index"] for r in sample]==list(range(COUNTS["calibration"])),"calibration coverage")
        checks[style]=competence(calibration,[r["native"] for r in sample],plan,style)
    gate=plan["criteria"]["competence"]
    selected=choose_format(checks,plan["formats"],gate)
    passed=qualifying(checks[selected],gate)
    check(len(raw)==len(FORMATS)*COUNTS["calibration"]+COUNTS["fresh"]*passed,"conditional scoring coverage")
    if passed:
        validity_report.ROOT=ROOT
        validity_report.render=lambda status: None
        validity_report.analyze()
        report=read(ROOT/"report.json")
        report["gates"]["confirmation_run"]=True
    else:
        report=dict(runtime=runtime,calibration=checks,selected=selected,
                    gates=dict(calibration=False,confirmation_run=False))
    (ROOT/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    names=["plan.json","prompts.json","decision_log.md","raw/runtime.json","raw/scores.jsonl","report.json"]
    if passed:
        names+=["dose-cells.csv","interactions.csv"]
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/n)}  {n}\n" for n in names))
    verify_sums(ROOT)
    record_readme(report)
    print("Explicit selector",selected,report["gates"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","analyze"))
    (prepare if parser.parse_args().action=="prepare" else analyze)()
