"""Audit both runs, exclude malformed demonstrations and describe paired readouts."""
import json
from hashlib import sha256
from collections import defaultdict
import numpy as np
from .trace import OUT, TRACE, PILOT
from .calibrate import build, digest, check, read, WORDS
from .report import write_csv


def scores(root):
    plan = read(root/"plan.json")
    raw = root/"raw"
    rt = read(raw/"runtime.json")
    check(rt["plan"] == digest(root/"plan.json") and rt["scores"] == digest(raw/"scores.jsonl"), "run hashes")
    check(sha256(json.dumps(rt["weights"], sort_keys=True).encode()).hexdigest()==plan["weights_sha256"], "weights")
    check(digest(root/"prompts.json")==plan["prompts_sha256"], "prompts")
    rows = read(root/"prompts.json")
    inputs = "".join(json.dumps(dict(hash=r["prompt_hash"],ids=r["input_ids"],candidates=r["candidate_ids"],
                                      check=r["treatment"]=="blind"))+"\n" for r in rows)
    check(sha256(inputs.encode()).hexdigest()==plan["inputs"], "input IDs")
    check(rt["checked"] == sum(r["treatment"]=="blind" for r in rows) and not rt["changed"]
          and not rt["sham"] and rt["drift"]<=.02,"drift")
    if root==TRACE:
        check(digest(raw/"activations.bin")==rt["activations"],"activation hashes")
        check((raw/"activations.bin").stat().st_size==384*97*4096*2,"tensor shape")
    data=[json.loads(s) for s in (raw/"scores.jsonl").read_text().splitlines()]
    check(len(rows)==len(data),"missing score")
    for r,s in zip(rows,data):
        check(s["prompt_hash"]==r["prompt_hash"]==sha256(r["prompt"].encode()).hexdigest(),"alignment")
        check(np.isfinite(s["logits"]).all(),"logits")
        choice=r["candidate_order"][np.argmax(s["logits"])]
        r.update(s,choice=choice,correct=int(choice==r["gold"]))
    return rows


def calibration(first,second):
    valid = {r["prompt_hash"]:r for r in first if r["treatment"]=="blind" or r["shots"]==4}
    check(len(valid)==320,"valid original rows")
    repair = {r["prompt_hash"]:r for r in second if r["treatment"]=="check"}
    check(len(repair)==192,"replacement rows")
    merged=valid|repair
    check(set(merged)=={r["prompt_hash"] for r in build()},"corrected coverage")
    rows=list(merged.values())
    table=[]
    cells=[]
    for shots in [4,8]:
        blind=[r for r in rows if r["shots"]==shots and r["treatment"]=="blind"]
        counts=[sum(r["correct"] for r in blind if r["stratum"]==j) for j in range(8)]
        entry=dict(shots=shots,blind=sum(counts),strata=counts,passed=sum(n>=7 for n in counts))
        for words in WORDS:
            key="/".join(words)
            subset=[r for r in rows if r["shots"]==shots and r["wording"]==key]
            by_cell=[sum(r["correct"] for r in subset if r["variant_id"]==v) for v in range(4)]
            entry[key]=sum(by_cell)
            cells.append(dict(shots=shots,wording=key,positive_positive=by_cell[0],positive_negative=by_cell[1],
                              negative_positive=by_cell[2],negative_negative=by_cell[3]))
        table.append(entry)
    write_csv("calibration.csv",[{k:r[k] for k in ("original_id","variant_id","stratum","treatment","shots",
              "wording","gold","choice","correct","tie","mass","logits","prompt_hash")} for r in rows],OUT)
    write_csv("verdict_cells.csv",cells,OUT)
    return table


def trace(second):
    check(digest(PILOT/"raw/scores.jsonl")==read(TRACE/"plan.json")["reference"],"pilot reference")
    refs={r["prompt_hash"]:r for r in map(json.loads,(PILOT/"raw/scores.jsonl").read_text().splitlines())}
    groups=defaultdict(dict)
    drift=0.
    error=0.
    for r in second:
        if r["treatment"]=="check":
            continue
        old=np.array(refs[r["prompt_hash"]]["logits"])
        drift=max(drift,float(np.abs(old-r["logits"]).max()))
        check(np.argmax(old)==np.argmax(r["logits"]),"choice changed")
        error=max(error,r["reconstruction"])
        groups[r["original_id"],r["variant_id"],r["p"]][r["treatment"]]=r
    check(len(groups)==128 and drift<=.02 and error<=.001,"replay checks")
    effects=[]
    final=[]
    for (oid,variant,p),data in groups.items():
        ref=data["N"]
        opts=ref["candidate_order"]
        gold=opts.index(ref["gold"])
        alt=opts.index(ref["alternative"])
        pi=opts.index(p)
        for a,b in (("P","N"),("Q","N"),("Q","P")):
            x,y=data[a],data[b]
            check(all(r["candidate_order"]==opts and r["gold"]==ref["gold"] and r["alternative"]==ref["alternative"]
                      for r in (x,y)),"paired order")
            common=dict(original_id=oid,variant=variant,p=p,status="right" if gold==pi else "wrong",contrast=a+"-"+b)
            def diff(key):
                return np.array(x[key])-np.array(y[key])
            def margin(delta):
                return delta[...,gold]-delta[...,alt]
            def relative(row,key,index):
                z=np.array(row[key])
                return z[...,index]-np.logaddexp.reduce(np.delete(z,index,axis=-1),axis=-1)
            def change(key,index):
                return relative(x,key,index)-relative(y,key,index)
            final.append(dict(**common,margin=margin(diff("logits")),old=change("logits",pi),all_gold=change("logits",gold),
                              changed=int(x["choice"]!=y["choice"])))
            f=margin(diff("lens"))
            prior=change("lens",pi)
            gold_all=change("lens",gold)
            terms={key:np.r_[0,margin(diff(key))] for key in ("attention","mlp","rescale","rounding")}
            check(np.allclose(np.diff(f),sum(terms.values())[1:],atol=.003),"decomposition")
            for k in range(33):
                effects.append(dict(**common,state=k,margin=f[k],old=prior[k],all_gold=gold_all[k],
                                    **{key:t[k] for key,t in terms.items()}))
    write_csv("paired.csv",effects,TRACE)
    write_csv("native.csv",final,TRACE)
    def aggregate(rows):
        out=[]
        pools=defaultdict(list)
        for item in rows:
            for status in (item["status"],"all"):
                pools[item["contrast"],status,item.get("state","native")].append(item)
        for (contrast,status,state),group in pools.items():
            line=dict(contrast=contrast,status=status,state=state,n=len(group))
            for key in ("margin","old","all_gold","attention","mlp","rescale","rounding","changed"):
                if key in group[0]:
                    values=np.array([t[key] for t in group])
                    line[key]=float(values.mean())
                    line["abs_"+key]=float(np.abs(values).mean())
            out.append(line)
        return out
    layers,native=aggregate(effects),aggregate(final)
    write_csv("layers.csv",layers,TRACE)
    write_csv("endpoints.csv",native,TRACE)
    return dict(max_drift=drift,max_reconstruction=error,layers=layers,native=native)


def main():
    first,second=scores(OUT),scores(TRACE)
    table=calibration(first,second)
    result=trace(second)
    for root,report in ((OUT,table),(TRACE,result)):
        (root/"report.json").write_text(json.dumps(report,indent=2))
    print(table)
    print(result["max_drift"],result["max_reconstruction"])
    for row in result["native"]:
        print(row["contrast"],row["status"],*(round(row[k],4) for k in ("margin","abs_margin","old","changed")))
    for r in result["layers"]:
        if r["status"]=="wrong" and r["contrast"]=="Q-P":
            print(r["state"],*(round(r[k],4) for k in ("margin","abs_margin","old","attention","mlp","rescale")))


if __name__=="__main__":
    main()
