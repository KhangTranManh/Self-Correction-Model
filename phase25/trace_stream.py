"""Run the locked trace analysis one original at a time on limited RAM."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

from phase24.edges_report import write_csv,stat
from phase24.prepare import check,digest,read
from . import trace_report as locked


def append(stream,rows):
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    if stream.tell()==0:
        writer.writeheader()
    writer.writerows(rows)


def sequential(root,plan):
    trajectories=defaultdict(list)
    head_items=[]
    files=("source-state-items.csv","branch-items.csv")
    with (root/"raw/scores.jsonl").open(encoding="utf8") as raw, (
            root/files[0]).open("w",encoding="utf8",newline="") as states, (
            root/files[1]).open("w",encoding="utf8",newline="") as branches:
        for group in plan["groups"]:
            wanted=[k for d in group["cells"].values() for k in d.values()]
            records={}
            for idx in wanted:
                row=json.loads(next(raw))
                check(row["index"]==idx,"trace record ordering")
                records[idx]=row
            panel=dict(plan,groups=[group])
            rows,components,heads=locked.use_scores(panel,records)
            append(states,rows)
            append(branches,components)
            head_items.extend(heads)
            for row in rows:
                key=tuple(row[k] for k in ("readout","slot","state","metric"))
                trajectories[key].append(row["value"])
        check(not raw.readline(),"extra GPU records")
    return trajectories,head_items


def analyze():
    root=locked.ROOT
    plan=read(root/"plan.json")
    runtime=read(root/"raw/runtime.json")
    check(digest(root/"plan.json")==runtime["plan"] and digest(root/"raw/scores.jsonl")==runtime["scores"],
          "locked trace replay")
    check(digest(root/"prompts.json")==plan["prompts_sha256"] and
          digest(Path(locked.__file__))==plan["report_sha256"],"locked analysis and prompt archive")
    check(sha256(json.dumps(runtime["weights"],sort_keys=True).encode()).hexdigest()==plan["weights_sha256"],
          "locked weights")
    for key,value in runtime["traces"].items():
        check(digest(root/"raw"/(key+".bin"))==value,"activation shard")
    check(runtime["rows"]==768 and runtime["drift"]<=.02,"complete replay")
    curves,heads=sequential(root,plan)
    trajectory=[]
    for (readout,slot,state,metric),values in curves.items():
        if slot=="query":
            items=[dict(original=g["original"],stratum=g["stratum"],value=v)
                   for g,v in zip(plan["groups"],values,strict=True)]
            estimate=stat(items,"value")
        else:
            estimate={"mean":sum(values)/len(values),"ci":None}
        trajectory.append(dict(readout=readout,slot=slot,state=state,metric=metric,**estimate))
    ranks=locked.rank_heads(heads,plan["head_blocks"])
    probes=locked.decoders(plan,read(root/"prompts.json"))
    write_csv(root/"influence_by_state.csv",trajectory)
    write_csv(root/"binding_probes.csv",probes)
    write_csv(root/"all_heads.csv",ranks)
    found=locked.landmarks(trajectory)
    result=dict(runtime=runtime,landmarks=found,query=[r for r in trajectory if r["slot"]=="query"],
                probes=probes,heads=ranks[:20],head_count=len(ranks),
                streaming_analysis=digest(Path(__file__)),locked_analysis=plan["report_sha256"],
                caution="The locked calculations were streamed by original to cap memory use.")
    (root/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    locked.plot(trajectory)
    names=("plan.json","manifest.json","prompts.json","decision_log.md","raw/runtime.json","raw/scores.jsonl",
           "raw/query.bin","raw/projected.bin","raw/qkv.bin","report.json","source-state-items.csv","branch-items.csv",
           "influence_by_state.csv","binding_probes.csv","all_heads.csv","influence-atlas.png")
    (root/"SHA256SUMS").write_text("".join(f"{digest(root/n)}  {n}\n" for n in names))
    locked.render("verified")
    print(found)


if __name__=="__main__":
    analyze()
