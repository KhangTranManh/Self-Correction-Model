"""Audit the upstream replacements and report local Q and final-score changes."""
import json
from collections import defaultdict
from .followup_causal import OUT, PRIOR, check, digest
from .followup_report import verified
from .report import write_csv


def main():
    plan,runtime,rows,results=verified(OUT)
    source=PRIOR/"raw/scores.jsonl"
    check(digest(source)==plan["source_scores"] and len(rows)==96 and len(results)==48,"reference")
    reference={}
    for pair in map(json.loads,source.read_text().splitlines()):
        reference.update(zip(pair["hashes"],pair["native"]))
    effects=[]
    for i,result in enumerate(results):
        neutral,verdict=rows[2*i:2*i+2]
        check(result["hashes"]==[neutral["prompt_hash"],verdict["prompt_hash"]],"prompt pair")
        for h,z in zip(result["hashes"],result["native"]):
            check(z==reference[h],"native replay")
        gold_index=neutral["candidate_order"].index(neutral["gold"])
        proposal=neutral["candidate_order"].index(neutral["proposal"])
        def proposal_margin(logits):
            return logits[proposal]-sum(x for j,x in enumerate(logits) if j!=proposal)/3
        for idx,label in enumerate(("Q_into_N","N_into_Q")):
            effect=result[label]
            check(effect["sham"]==0,"exact MLP self-sham")
            base=result["native"][idx]
            for site in ("B14MLP","B13H12","B16H17","B17attention"):
                entry=effect[site]
                effects.append(dict(original=neutral["original_id"],status="right" if gold_index==proposal else "wrong",
                                    direction=label,site=site,query_margin=entry["query"][0],proposal_mass=entry["query"][1],
                                    final_margin=proposal_margin(entry["logits"])-proposal_margin(base),
                                    changed=int(base.index(max(base))!=entry["logits"].index(max(entry["logits"]))),
                                    full_query=effect["full_query"][0]))
    write_csv("effects.csv",effects,OUT)
    grouped=defaultdict(list)
    for r in effects:
        grouped[r["status"],r["direction"],r["site"]].append(r)
    summary=[]
    for (status,direction,site),group in grouped.items():
        stats={key:sum(r[key] for r in group)/len(group)
               for key in ("query_margin","proposal_mass","final_margin","full_query")}
        summary.append(dict(status=status,direction=direction,site=site,n=len(group),
                            changed=sum(r["changed"] for r in group),**stats))
    (OUT/"report.json").write_text(json.dumps(dict(gpu=runtime["gpu"],results=summary),indent=2)+"\n")
    for r in summary:
        print(r)


if __name__=="__main__":
    main()
