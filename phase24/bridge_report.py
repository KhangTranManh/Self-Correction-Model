"""Compare branch clamping and carried residual effects under S27 input swaps."""
from collections import defaultdict
from hashlib import sha256
import json

import numpy as np

from .run_bridge import OUT, SCAN, check, digest, read
from .scan_report import bootstrap


def main():
    plan=read(OUT/"plan.json")
    runtime=read(OUT/"raw/runtime.json")
    check(runtime["plan"]==digest(OUT/"plan.json") and runtime["scores"]==digest(OUT/"raw/scores.jsonl"),"audit")
    check(digest(OUT/"prompts.json")==plan["prompts_sha256"] and digest(SCAN/"plan.json")==plan["scan_plan"],"frozen inputs")
    check(sha256(json.dumps(runtime["weights"],sort_keys=True).encode()).hexdigest()==plan["weights_sha256"],"weights")
    check(runtime["drift"]<=.02,"native parity")
    records=list(map(json.loads,(OUT/"raw/scores.jsonl").read_text().splitlines()))
    check(len(records)==96,"96 matched recipient interventions")
    p22_replay=0.
    groups=defaultdict(list)
    rows=[]
    for row in records:
        g=plan["groups"][row["group"]]
        meta=plan["meta"][g["inputs"][row["side"]]]
        gold,alt=meta["gold"],meta["alt"]
        def margin(scores):
            return np.array(scores)[:,gold]-np.array(scores)[:,alt]
        clean=margin(row["clean"])
        treatment=margin(row["treatment"])-clean
        key=g["family"]+"/"+(row["side"] if g["family"]=="p22" else g["proposal_status"])
        if g["family"]=="p22":
            error=float(np.max(abs(np.subtract(row["treatment"][-1],meta["reference"]["upstream"]))))
            p22_replay=max(p22_replay,error)
            check(np.argmax(row["treatment"][-1])==np.argmax(meta["reference"]["upstream"]),"B18 induced choice")
        detail={}
        for b,arms in row["arms"].items():
            values={label:margin(arms[label])-clean for label in ("both","matched","noise")}
            detail[b]=dict(preserved=values["both"].tolist(),k=(values["both"]-treatment).tolist(),
                           matched_k=(values["matched"]-treatment).tolist(),
                           noise_k=(values["noise"]-treatment).tolist(),norm=arms["norm"],
                           actual_matched_norm=arms["actual_matched_norm"])
            if b in ("31","32"):
                attention=margin(arms["attention"])-clean
                mlp=margin(arms["mlp"])-clean
                transfer=margin(arms["transfer"])-clean
                detail[b].update(attention_k=(attention-treatment).tolist(),
                                 mlp_k=(mlp-treatment).tolist(),transfer=transfer.tolist(),
                                 interaction=(values["both"]-attention-mlp+treatment).tolist())
        row_report=dict(contrast=key,original=g["original"],stratum=g["stratum"],variant=g.get("variant",0),
                        treatment=treatment.tolist(),input_norm=row["input_norm"],common_norm=row["common_norm"],blocks=detail)
        groups[key].append(row_report)
        rows.append(row_report)
    check(p22_replay<=.02,"B18 effect replay via S27")
    summary={}
    for key,group in sorted(groups.items()):
        ids=[v["original"] for v in group]
        strata=[v["stratum"] for v in group]
        def stats(values):
            mu,ci=bootstrap(ids,np.array(values),strata,plan["seed"])
            return dict(mean=mu.tolist(),ci95=ci.T.tolist())
        observed=stats([v["treatment"] for v in group])
        row=dict(n=len(group),originals=len(set(ids)),treatment=observed,
                 input_norm=float(np.mean([v["input_norm"] for v in group])),
                 common_norm=float(np.mean([v["common_norm"] for v in group])),blocks={})
        for b in ("28","29","30","31","32"):
            block={metric:stats([r["blocks"][b][metric] for r in group])
                   for metric in group[0]["blocks"][b]}
            carried=block["preserved"]["mean"][-1]
            native=observed["mean"][-1]
            block["retention_s32"]=carried/native if abs(native)>=.1 else None
            row["blocks"][b]=block
        summary[key]=row
    (OUT/"effects.json").write_text(json.dumps(rows,separators=(",",":"))+"\n")
    result=dict(gpu=runtime["gpu"],native_drift=runtime["drift"],p22_full_s27_drift=p22_replay,contrasts=summary)
    (OUT/"report.json").write_text(json.dumps(result,indent=2)+"\n")
    names=("plan.json","prompts.json","raw/runtime.json","raw/scores.jsonl","effects.json","report.json")
    (OUT/"SHA256SUMS").write_text("".join(f"{digest(OUT/n)}  {n}\n" for n in names))
    for key,value in summary.items():
        print(key,value["treatment"]["mean"][-1],[(b,x["preserved"]["mean"][-1],x["matched_k"]["mean"][-1])
                                                  for b,x in value["blocks"].items()])


if __name__=="__main__":
    main()
