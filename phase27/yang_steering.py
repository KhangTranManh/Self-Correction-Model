"""Transfer Yang et al. Eq. 6 to single-token Pythia source lookup."""
import argparse
from pathlib import Path

from phase23.pilot import Tokenizer
from phase24.edges_report import archive, stat, write_csv
from phase24.extension_data import PAIRS, Panel
from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from phase24.run_extension import source_for
from phase25.prepare import freeze
from .arbitration_design import relabel
from .calibration_repair import QUESTIONS, audit_entries
from .colab_workflow import download, launch, require, wait
from .continue_phase import STATE
from .design import ATTRIBUTES, FORMS
from .run_arbitration import OUT
from .runtime_parity import compare, panel as parity_panel

ROOT=OUT/"27-yang-steering"
BASE=OUT/"27-source-lookup"
CONDITIONS=("direct_first","direct_last","named_first","named_last","agreement_first","agreement_last","single")
ARMS=("native","yang","reverse","noise_1","noise_2")


def design(tokenizer):
    panel=Panel(tokenizer,"yang-transfer")
    for i in range(80):
        calibration=i<16
        s,cycle=i%8,i//8
        family=ATTRIBUTES[(s+cycle)%len(ATTRIBUTES)]
        form=FORMS[(cycle+s//4)%2]
        name=f"dispatch case {290100+i}"
        labels=("XY","JK")[(s//2+cycle)%2]
        preferred=(s+cycle//2)%2
        primary,other=labels[preferred],labels[1-preferred]
        values=dict(zip(labels,PAIRS[s][::1 if (cycle+s//2)%2==0 else -1]))
        answers=list(PAIRS[s][::1 if (cycle+s)%2==0 else -1])
        audit=relabel(audit_entries(family,"XY"[preferred],form,(cycle+s)%2),labels)
        meta_first=(s//2+cycle)%2==0
        panel.start(family,i,form,"fit" if calibration else "test")
        panel.group.update(original=name)

        def prompt(order, tail, agreement=False, metadata=True):
            tables=[f"Table {label}: Q means {values[primary if agreement else label]}." for label in order]
            body=([audit,*tables] if meta_first else [*tables,audit]) if metadata else tables
            lines=[f"Case: {name}.",*body]
            if metadata:
                lines.append(QUESTIONS[family])
            return "\n".join([*lines,tail])

        answer="Using the matching table, Q means"
        named=f"Using Table {primary}, Q means"
        for order,position in (((primary,other),"first"),((other,primary),"last")):
            panel.add(f"direct_{position}",prompt(order,answer),answers,values[primary])
            if not calibration:
                panel.add(f"named_{position}",prompt(order,named),answers,values[primary])
                panel.add(f"agreement_{position}",prompt(order,answer,agreement=True),answers,values[primary])
        if calibration:
            for j,label in enumerate(labels):
                panel.add(f"single_{j}",prompt((label,),answer),answers,values[label])
        else:
            panel.add("single",prompt((primary,),named,metadata=False),answers,values[primary])
    return panel


def scorer():
    source=source_for("calibration")
    extra=Path(__file__).with_name("yang_steering_gpu.py").read_text(encoding="utf8")
    source=source.replace("def main():",extra+"\n\ndef main():")
    left=source.index("    with torch.inference_mode()",source.index("def main():"))
    right=source.index("    audit=",left)
    return source[:left]+"""    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        score_yang(model, plan, rows, output)
"""+source[right:]


def prepare():
    frozen=read(BASE/"plan.json")
    base_hash=verify_sums(BASE)
    check(digest(TOKENIZER)==frozen["tokenizer"],"locked tokenizer")
    parity_hash,replays,groups=parity_panel()
    panel=design(Tokenizer.from_file(str(TOKENIZER)))
    check(len(panel.groups)==80 and len(panel.rows)==512,"complete 20/80 transfer design")
    for g in panel.groups:
        g["rows"]={arm:i+len(replays) for arm,i in g["rows"].items()}
    plan={key:frozen[key] for key in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="27 Yang transfer", groups=groups+panel.groups, fit=16, test=64,
                parity_groups=len(groups),alpha=1.,layers=list(range(1,33)),noise_seeds=[27407,27409],
                conditions=list(CONDITIONS),arms=list(ARMS), base_hash=base_hash,parity_hash=parity_hash,
                analysis_sha256=digest(Path(__file__)),
                primary="direct_last Yang vs native and vs mean of norm-matched orthogonal noise",
                preservation=["agreement_first","agreement_last","single"], preservation_floor=-.02,
                source="https://arxiv.org/html/2609.03148#S5")
    package(ROOT,replays+panel.rows,plan,scorer(),"Phase 27 Yang Transfer")


def analyze():
    plan,runtime,raw=archive(ROOT)
    check(plan["analysis_sha256"]==digest(Path(__file__)) and len(raw)==runtime["groups"]==len(plan["groups"]),
          "locked analysis and complete run")
    for i,r in enumerate(raw):
        check(i==r["index"],"record order")
    offset=plan["parity_groups"]
    replay=compare(plan["groups"][:offset],raw[:offset],runtime["gpu"])
    check(replay["passed"],"runtime replay drift")
    prompts=read(ROOT/"prompts.json")
    audit=read(ROOT/"raw/batch-audit.json")
    check(audit["shams"]==plan["test"] and audit["max_sham_delta"]==0.,"zero-dose sham parity")
    check(audit["directions_sha256"]==digest(ROOT/"raw/directions.pt"),"archived directions")
    rows=[]
    start=offset+plan["fit"]
    for g,r in zip(plan["groups"][start:],raw[start:]):
        check(set(r["scores"])==set(g["rows"])==set(CONDITIONS),"all matched controls")
        for condition in CONDITIONS:
            p=prompts[g["rows"][condition]]
            scores=r["scores"][condition]
            check(set(scores)==set(ARMS),"complete intervention arms")
            item=dict(original=g["original"],stratum=g["stratum"],family=g["family"],
                      wording=g["wording"],condition=condition,prompt_hash=p["prompt_hash"])
            for arm,v in scores.items():
                item[arm]=int(v["top_candidate"]==p["gold"])
                item[f"{arm}_margin"]=v["logits"][p["gold"]]-v["logits"][1-p["gold"]]
                item[f"{arm}_outside"]=int(v["top"] not in p["candidate_ids"])
            for suffix in ("","_margin"):
                item["gain"+suffix]=item["yang"+suffix]-item["native"+suffix]
                item["beyond_noise"+suffix]=item["yang"+suffix]-.5*(item["noise_1"+suffix]+item["noise_2"+suffix])
            rows.append(item)
    summary={}
    for condition in CONDITIONS:
        cells=[r for r in rows if r["condition"]==condition]
        summary[condition]=dict(accuracy={k:dict(stat(cells,k),correct=sum(r[k] for r in cells)) for k in ARMS},
                                gain=stat(cells,"gain",alpha=.05/len(CONDITIONS)),
                                beyond_noise=stat(cells,"beyond_noise",alpha=.05/len(CONDITIONS)),
                                margin_gain=stat(cells,"gain_margin",alpha=.05/len(CONDITIONS)),
                                margin_beyond_noise=stat(cells,"beyond_noise_margin",alpha=.05/len(CONDITIONS)),
                                outside={k:sum(r[k+"_outside"] for r in cells) for k in ARMS})
    target=summary["direct_last"]
    positive=target["gain"]["ci"][0]>0 and target["beyond_noise"]["ci"][0]>0
    preserves=all(summary[c]["gain"]["ci"][0]>=plan["preservation_floor"] for c in plan["preservation"])
    write_csv(ROOT/"cases.csv",rows)
    freeze(ROOT/"report.json",dict(runtime=runtime,replay=replay,audit=audit,fit=plan["fit"],test=plan["test"],
                                   summary=summary,target_passed=positive,preservation_screen=preserves))
    files=("plan.json","prompts.json","raw/runtime.json","raw/scores.jsonl","raw/batch-audit.json",
           "raw/directions.pt","cases.csv","report.json")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/f)}  {f}\n" for f in files),encoding="utf8")
    verify_sums(ROOT)


def run(session):
    check(session=="phase27-yang-t4","named Yang experiment runtime")
    launch(ROOT,session)
    wait(ROOT,session,read(STATE))
    code,out=download(ROOT,session,"raw/directions.pt",ROOT/"raw/directions.pt")
    check(code==0,out)
    analyze()
    require("colab","stop","-s",session)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","analyze","run"))
    parser.add_argument("--session")
    args=parser.parse_args()
    {"prepare":prepare,"analyze":analyze,"run":lambda:run(args.session)}[args.action]()
