"""Complete the locked reverse test for the B30 MLP to B31 attention route."""
import argparse
import json

from .edges_report import stat, write_csv
from .extension_report import audit
from .extension_status import render
from .prepare import check, digest, package, read, verify_sums
from .run_extension import OUT, source_for

CORE=OUT/"r24-3/core"
ROOT=OUT/"r24-3/reverse-route"
TITLE="Phase 24 Reverse Route"


def prepare():
    previous=verify_sums(CORE)
    plan=read(CORE/"plan.json")
    prompts=read(CORE/"prompts.json")
    raw=[json.loads(line) for line in (CORE/"raw/scores.jsonl").read_text().splitlines()]
    groups,rows=[],[]
    for group,record in zip(plan["groups"],raw):
        if (group["family"],group["wording"],group["role"])!=("feedback","table","wrong"):
            continue
        indexes={}
        for arm in ("pending","rejected"):
            indexes[arm]=len(rows)
            rows.append(prompts[group["rows"][arm]])
        reverse=record["directions"]["reverse"]
        groups.append(dict(group,rows=indexes,reference=[reverse[k]["logits"] for k in ("base","treated")]))
    check(len(groups)==plan["power"]["families"]["feedback"]["n"],"all locked originals")
    scorer=source_for("core")
    start=scorer.index('            mode=plan["mode"]')
    finish=scorer.index('            print(json.dumps',start)
    scorer=scorer[:start]+"""
            base=collect(model,tokens(group_rows["rejected"]),28)
            donor=collect(model,tokens(group_rows["pending"]),28)
            clean=downstream(model,base,base[28,"input"][0,-1])
            changed=downstream(model,base,donor[28,"input"][0,-1])
            options=group_rows["rejected"]["candidates"]
            assert torch.equal(base["native"],clean["native"])
            assert [x["native"][options].tolist() for x in (clean,changed)]==group["reference"],"core reverse replay"
            payload={"edge":edge_candidate(model,base,clean,changed,options,240352+index)}
            mode=plan["mode"]
"""+scorer[finish:]
    compile(scorer,"score.py","exec")
    locked={k:plan[k] for k in ("repo","commit","revision","weights_sha256","tokenizer","report_sha256")}
    locked.update(mode="reverse-route",stage="R24-3",groups=groups,core_sha256=previous,
                  direction="rejected recipient, pending donor S27",
                  route="B30 MLP to B31 attention, local S31 and native S32 with sham, restore and same-norm noise",
                  material_threshold=.02)
    package(ROOT,rows,locked,scorer,TITLE)
    (ROOT/"decision_log.md").write_text("# Locked reverse direction\n\n"
        "Complete the planned receiver clamp on the same fresh wrong-proposal originals. "
        "The core reverse pass measured whole-block clamps. The route needs its own reverse receiver clamp.\n",
        encoding="utf8")


def analyze():
    plan,prompts,runtime,records=audit(ROOT)
    check(verify_sums(CORE)==plan["core_sha256"],"upstream core archive")
    rows=[]
    for group,record in zip(plan["groups"],records):
        row=prompts[group["rows"]["rejected"]]
        edge=record["edge"]
        outcome={k:group[k] for k in ("original","stratum")}
        for endpoint in ("local","final"):
            def margin(arm):
                scores=edge[arm][endpoint]
                return scores[row["gold"]]-scores[row["alt"]]
            change=margin("clamped")-margin("sender")
            noise=margin("noise_clamped")-margin("noise")
            outcome.update({endpoint+"_k":change,endpoint+"_noise":noise,endpoint+"_beyond_noise":change-noise})
        rows.append(outcome)
    write_csv(ROOT/"effects.csv",rows)
    metrics={k:stat(rows,k) for k in rows[0] if k not in ("original","stratum")}
    summary=dict(originals=len(rows),runtime=runtime,metrics=metrics,
                 material=abs(metrics["final_k"]["mean"])>=plan["material_threshold"])
    (ROOT/"report.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    names=("plan.json","prompts.json","decision_log.md","raw/runtime.json","raw/scores.jsonl","report.json","effects.csv")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/name)}  {name}\n" for name in names))
    render()
    print(summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","analyze"))
    args=parser.parse_args()
    (prepare if args.action=="prepare" else analyze)()
