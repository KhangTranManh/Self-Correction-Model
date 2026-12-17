"""Verify and summarize local Q/K/V and cross-block replays."""
import itertools
import json
from collections import defaultdict
from hashlib import sha256

import numpy as np

from .paths import OUT, HEADS, read, check, digest
from .report import write_csv


def analyze():
    raw = OUT/"raw"
    plan = read(OUT/"plan.json")
    run = read(raw/"runtime.json")
    check(run["plan"]==digest(OUT/"plan.json") and run["scores"]==digest(raw/"scores.jsonl"),"runtime")
    check(sha256(json.dumps(run["weights"],sort_keys=True).encode()).hexdigest()==plan["weights_sha256"],"weights")
    check(digest(OUT/"prompts.json")==plan["prompts_sha256"],"prompt archive")
    check(digest(HEADS/"raw/scores.jsonl")==plan["reference"],"reference archive")
    rows = read(OUT/"prompts.json")
    scores = [json.loads(line) for line in (raw/"scores.jsonl").read_text().splitlines()]
    refs = {r["prompt_hash"]:r for r in map(json.loads,(HEADS/"raw/scores.jsonl").read_text().splitlines())}
    check(len(scores)==128 and len(rows)==256,"coverage")
    checks = dict(native=0.,context=0.,sham_margin=0.,sham_mass=0.,factorial_native=0.)
    pairs = []
    for p,q,result in zip(rows[::2],rows[1::2],scores):
        check(result["hashes"]==[p["prompt_hash"],q["prompt_hash"]],"pair hashes")
        logs = np.array(result["logits"])
        old = [refs[h]["logits"] for h in result["hashes"]]
        check(np.array_equal(logs.argmax(1),np.argmax(old,axis=1)),"choice drift")
        checks["native"] = max(checks["native"],np.abs(logs-old).max().item())
        checks["context"] = max(checks["context"],result["error"])
        common = dict(original=p["original_id"],variant=p["variant_id"],p=p["p"],
                      status="right" if p["p"]==p["gold"] else "wrong")
        effects = result["effects"]
        for head,index in (("20H11",11),("20H7",7)):
            for side,endpoint,row in (("P","000",p),("Q","111",q)):
                cell = {k:np.array(v) for k,v in effects[head+"_"+side].items()}
                vector = refs[row["prompt_hash"]]["blocks"][2]["head"][index]
                i = row["candidate_order"].index(row["p"])
                expected = vector[i]-np.mean([v for j,v in enumerate(vector) if j!=i])
                checks["factorial_native"] = max(checks["factorial_native"],abs(cell[endpoint][0]-expected))
                for i,name in enumerate("QKV"):
                    phi = np.zeros(3)
                    for order in itertools.permutations(range(3)):
                        bits = ["0"]*3
                        for part in order:
                            previous = "".join(bits)
                            bits[part] = "1"
                            if part==i:
                                phi += (cell["".join(bits)]-cell[previous])/6
                                break
                    pairs.append((common,"factorial",head,side,name,phi))
                pairs.append((common,"factorial",head,side,"total",cell["111"]-cell["000"]))
        for direction in ("Q_into_P","P_into_Q"):
            for path,values in effects[direction].items():
                if path.startswith("sham"):
                    checks["sham_margin"] = max(checks["sham_margin"],abs(values[0]))
                    checks["sham_mass"] = max(checks["sham_mass"],abs(values[1]),abs(values[2]))
                else:
                    pairs.append((common,"path",path,direction,"total",np.array(values)))
    check(all(checks[k]<=v for k,v in plan["thresholds"].items()),checks)
    check(checks["factorial_native"]<.001 and checks["sham_mass"]<.01,checks)
    names = ("margin","proposal_attention","verdict_attention")
    records = [dict(**c,kind=k,target=t,recipient=r,term=n,**dict(zip(names,x))) for c,k,t,r,n,x in pairs]
    write_csv("pairs.csv",records,OUT)
    groups = defaultdict(list)
    for record in records:
        for status in ("all",record["status"]):
            groups[record["kind"],record["target"],record["recipient"],record["term"],status].append(record)
    summary = []
    for (kind,target,recipient,term,status),group in groups.items():
        info = dict(kind=kind,target=target,recipient=recipient,term=term,status=status,n=len(group))
        originals = sorted({r["original"] for r in group})
        for name in names:
            values = np.array([r[name] for r in group])
            means = np.array([np.mean([r[name] for r in group if r["original"]==o]) for o in originals])
            info.update({name:values.mean().item(),name+"_abs":abs(values).mean().item(),
                         name+"_orig_negative":int(sum(means<0))})
        summary.append(info)
    write_csv("summary.csv",summary,OUT)
    report = dict(checks=checks,gpu=run["gpu"],paired_sets=len(scores),originals=8)
    first = OUT.parent/"r23-0f"
    if first != OUT and (first/"raw/scores.jsonl").is_file():
        prior = [json.loads(line) for line in (first/"raw/scores.jsonl").read_text().splitlines()]
        check(len(prior)==len(scores) and all(a["hashes"]==b["hashes"] for a,b in zip(prior,scores)),
              "first-run pairing")
        differences = defaultdict(list)
        for a,b in zip(prior,scores):
            for direction in ("Q_into_P","P_into_Q"):
                for key,values in b["effects"][direction].items():
                    if not key.startswith("sham"):
                        differences[direction,key].append(values[0]-a["effects"][direction][key][0])
        report["mean_margin_change_from_first_run"] = [
            dict(direction=direction,target=key,signed=float(np.mean(change)),mean_absolute=float(np.mean(np.abs(change))))
            for (direction,key),change in differences.items()]
    (OUT/"audit.json").write_text(json.dumps(report,indent=2))
    print(report)
    for r in summary:
        if r["status"]=="all":
            print(r["target"],r["recipient"],r["term"],*(round(r[k],6) for k in names),
                  round(r["margin_abs"],6),r["margin_orig_negative"])
    paths = ["plan.json","prompts.json","raw/runtime.json","raw/scores.jsonl","pairs.csv","summary.csv","audit.json"]
    (OUT/"SHA256SUMS").write_text("".join(f"{digest(OUT/p)}  {p}\n" for p in paths))


if __name__=="__main__":
    analyze()
