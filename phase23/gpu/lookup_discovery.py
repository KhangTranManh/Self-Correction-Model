"""Prepare R23-1 only after a separate calibration passes G23-1."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from .lookup import build, package, scores, check, read, digest, ROOT
from .verdict_wording import OUT as CAL, SUBJECTS as CAL_SUBJECTS, examples

OUT = ROOT.parent/"r23-1"
SUBJECTS = ("screw","clip","sleeve","plugger","saucer","socket","comb","wheel",
            "tablet","sled","magnet","chainring","latch","thimble","basket","tie",
            "pot","pad","drum","brick","bellows","cuff","coinpurse","spoon")


def prepare():
    calibration = read(CAL/"report.json")["selected"]
    check(calibration is not None and calibration["pass_screen"],"G23-1 has not passed on the independent calibration")
    check(not set(SUBJECTS)&set(CAL_SUBJECTS),"discovery subject overlap")
    word,verb,probe = (calibration[k] for k in ("word","verb","probe"))
    rows = build(SUBJECTS,("table",),examples(word,verb,probe),discovery=True,
                 rejection=word,reject_verb=verb,probe=probe,id_prefix="lookup-discovery")
    prior = {r["prompt_hash"] for r in read(CAL/"prompts.json")}
    check(not any(r["prompt_hash"] in prior for r in rows),"calibration overlap")
    check(sum(r["treatment"] in ("N","P","Q") for r in rows)==1152,"core coverage")
    plan = read(CAL/"plan.json")
    plan.update(stage="R23-1",originals=24, original_subjects=SUBJECTS,
                calibration_only=False, verdict_per_format=384, minimum_correct_per_stratum=10,
                minimum_verdict_correct=308, calibration_sha256=digest(CAL/"report.json"), selected=calibration,
                paired_bootstrap=10000, seed=2301, minimum_feedback_logit=.1,
                primary=["P-N and Q-N within each proposal correctness group",
                         "gold minus proposal for wrong proposals",
                         "gold minus the next color in canonical order for correct proposals"])
    package(OUT,rows,plan,Path(__file__).with_name("score.py").read_text(),"Phase 23 Lookup Discovery")


def report():
    from ..pilot import COLORS
    rows = scores(OUT)
    plan = read(OUT/"plan.json")
    by_variant = defaultdict(dict)
    for row in rows:
        if row["treatment"]!="check":
            by_variant[row["original_id"],row["variant_id"]][row["treatment"],row["proposal"]] = row
    check(len(by_variant)==96,"discovery coverage")
    blind = [r for r in rows if r["treatment"]=="blind"]
    strata=[sum(r["correct"] for r in blind if r["stratum"]==j) for j in range(8)]
    probes=[r for r in rows if r["treatment"]=="check"]
    verdict=sum(r["correct"] for r in probes)
    verdict_cells=defaultdict(int)
    for row in probes:
        verdict_cells[row["verdict"]+"/"+row["question"]]+=row["correct"]
    traces=defaultdict(lambda:defaultdict(list))
    natural=defaultdict(lambda:defaultdict(int))
    controlled=defaultdict(lambda:defaultdict(int))
    stratum={}
    for (original,_),group in by_variant.items():
        first=group["blind",None]
        stratum[original]=first["stratum"]
        for arm in ("R","N","P","Q","E"):
            second=group[arm,None if arm=="R" else first["choice"]]
            natural[arm]["correct"] += second["correct"]
            natural[arm]["corrected"] += second["correct"] and not first["correct"]
            natural[arm]["regressed"] += not second["correct"] and first["correct"]
        for proposal in COLORS:
            baseline=group["N",proposal]
            gold=baseline["gold"]
            status="right" if gold==proposal else "wrong"
            controlled[status]["N_correct"]+=baseline["correct"]
            controlled[status]["n"]+=1
            alternative=COLORS[(COLORS.index(gold)+1)%4] if status=="right" else proposal
            options=baseline["candidate_order"]
            gi,ai=options.index(gold),options.index(alternative)
            for arm in ("P","Q"):
                candidate=group[arm,proposal]
                check(candidate["candidate_order"]==options,"candidate alignment")
                controlled[status][arm+"_correct"]+=candidate["correct"]
                controlled[status][arm+"_changed"]+=candidate["choice"]!=baseline["choice"]
                controlled[status][arm+"_helpful"]+=candidate["correct"] and not baseline["correct"]
                controlled[status][arm+"_harmful"]+=not candidate["correct"] and baseline["correct"]
                value=(candidate["logits"][gi]-candidate["logits"][ai])-(baseline["logits"][gi]-baseline["logits"][ai])
                traces[arm+"-N/"+status][original].append(value)
    rng=np.random.default_rng(plan["seed"])
    ids=sorted(stratum)
    resample=np.concatenate([rng.choice([i for i,key in enumerate(ids) if stratum[key]==s],
                                        (plan["paired_bootstrap"],3),replace=True) for s in range(8)],axis=1)
    contrasts={}
    for key,by_original in traces.items():
        values=np.array([np.mean(by_original[item]) for item in ids])
        estimate=float(values.mean())
        boot=values[resample].mean(axis=1)
        p=(1+int(np.sum(abs(boot-estimate)>=abs(estimate))))/(len(boot)+1)
        contrasts[key]=dict(mean=estimate,ci=np.quantile(boot,[.025,.975]).tolist(),p=p)
    order=sorted(contrasts,key=lambda k:contrasts[k]["p"])
    adjusted=0.
    for i,key in enumerate(order):
        adjusted=max(adjusted,min(1.,contrasts[key]["p"]*(len(order)-i)))
        contrasts[key]["holm_p"]=adjusted
    pass1=min(strata)>=10 and verdict>=308
    pass2=any(r["holm_p"]<=.05 and r["ci"][0]*r["ci"][1]>0 and abs(r["mean"])>=.1 for r in contrasts.values())
    results=dict(blind=sum(strata),blind_strata=strata,verdict=verdict,verdict_cells=verdict_cells,
                 natural=natural,controlled=controlled,contrasts=contrasts,
                 g23_1=pass1,g23_2=pass1 and pass2)
    (OUT/"report.json").write_text(json.dumps(results,indent=2)+"\n")
    names=("plan.json","prompts.json","raw/scores.jsonl","raw/runtime.json","report.json")
    (OUT/"SHA256SUMS").write_text("".join(f"{digest(OUT/n)}  {n}\n" for n in names))
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    report() if sys.argv[1:]==["report"] else prepare()
