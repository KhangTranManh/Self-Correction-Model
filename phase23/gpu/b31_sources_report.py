"""Summarize the B31 source contrasts and write all head and neuron rankings."""
from collections import defaultdict
import json

import numpy as np

from .b31_sources_run import OUT, ARCHIVE, DISCOVERY, check, digest, read
from .followup_report import verified
from .report import write_csv
from ..pilot import COLORS


def main():
    plan,runtime,rows,scored=verified(OUT)
    check(len(scored)==352,"coverage")
    check(digest(ARCHIVE)==plan["archive_sha256"],"phase22 manifest")
    check(digest(DISCOVERY/"raw/scores.jsonl")==plan["reference_sha256"],"discovery scores")
    tensor=OUT/"raw/neurons.bin"
    check(digest(tensor)==runtime["neurons"] and tensor.stat().st_size==352*16384*4,"neuron archive")
    neurons=np.memmap(tensor,mode="r",dtype="<f4",shape=(352,16384))
    refs={r["prompt_hash"]:r["logits"] for r in map(json.loads,(DISCOVERY/"raw/scores.jsonl").read_text().splitlines())}
    from phase22.closeout import verified as phase22_verified
    _, prior=phase22_verified("r22-4")
    archived={r["id"]:r for r in prior}
    for case in read(ARCHIVE)["cases"]:
        for mode,cell in case["cells"].items():
            z=archived[case["id"]]["sides"][mode]["arms"]["native"]["logits"][-1]
            if cell["gold_index"]:
                z=z[::-1]
            refs[cell["prompt_sha256"]]=z
    groups=defaultdict(list)
    output=[]
    drift=0.
    for i,item in enumerate(scored):
        group=plan["groups"][item["group"]]
        check([item["source"],item["recipient"],item["donor"]] in group["tests"],"source arm")
        a,b=[rows[group["slots"][item[k]]] for k in ("recipient","donor")]
        for row,logits in zip((a,b),item["native"]):
            if row["prompt_hash"] in refs:
                ref=refs[row["prompt_hash"]]
                check(np.argmax(ref)==np.argmax(logits),"reference choice")
                drift=max(drift,float(abs(np.subtract(ref,logits)).max()))
        gold=a["candidate_order"].index(a["gold"])
        alt=1-gold if len(a["candidate_ids"])==2 else a["candidate_order"].index(COLORS[(COLORS.index(a["gold"])+1)%4])
        def margin(z):
            return z[gold]-z[alt]
        arms=item["arms"]
        check(arms["self"]["final"]["logits"]==item["native"][0],"self sham")
        baseline=margin(item["native"][0])
        r=dict(cohort=group["cohort"],original=group["original"],source=item["source"],
               native=margin(item["native"][1])-baseline,
               recipient_margin=baseline,donor_margin=margin(item["native"][1]))
        for name in ("attention","mlp","joint","positive64","negative64","both64","parallel","orthogonal"):
            r[name]=margin(arms[name]["final"]["logits"])-baseline
            r[name+"_local"]=margin(arms[name]["local"]["logits"])-margin(arms["self"]["local"]["logits"])
        r["branch_interaction"]=r["joint"]-r["attention"]-r["mlp"]
        r["neuron_interaction"]=r["both64"]-r["positive64"]-r["negative64"]
        r["direction_interaction"]=r["mlp"]-r["parallel"]-r["orthogonal"]
        output.append(r)
        groups[group["cohort"],item["source"]].append(i)
    check(drift<=.02,drift)
    write_csv("effects.csv",output,OUT)
    summary={}
    head_rows=[]
    neuron_rows=[]
    for (cohort,source),indices in groups.items():
        records=[output[i] for i in indices]
        key=cohort+"/"+source
        result=dict(n=len(indices),originals=len({r["original"] for r in records}))
        for name in records[0]:
            if name not in ("cohort","source","original"):
                result[name]=float(np.mean([r[name] for r in records]))
        for block in ("31","32"):
            values=np.array([scored[i]["heads"][block] for i in indices])
            node=[dict(cohort=cohort,source=source,block=int(block),head=h,
                       mean=float(values[:,h].mean()),mean_absolute=float(abs(values[:,h]).mean())) for h in range(32)]
            head_rows.extend(node)
            result["top_heads_"+block]=sorted(node,key=lambda r:-abs(r["mean"]))[:4]
        values=neurons[indices]
        signed=values.mean(0)
        absolute=abs(values).mean(0)
        counted={k:np.bincount([n for i in indices for n in scored[i]["groups"][k]],minlength=16384) for k in ("positive","negative")}
        for j in range(16384):
            neuron_rows.append(dict(cohort=cohort,source=source,neuron=j,mean=float(signed[j]),mean_absolute=float(absolute[j]),
                                    positive64_count=int(counted["positive"][j]),negative64_count=int(counted["negative"][j])))
        result["top_positive_neurons"]=np.argsort(signed)[-5:][::-1].tolist()
        result["top_negative_neurons"]=np.argsort(signed)[:5].tolist()
        if source=="rule_vs_no_rule":
            result["by_observation_only_preference"]={}
            for label,select in (
                ("favors_active",lambda x:x>0),("favors_alternative",lambda x:x<0),("tie",lambda x:x==0)):
                matched=[r for r in records if select(r["recipient_margin"])]
                result["by_observation_only_preference"][label]=dict(
                    n=len(matched),**{name:float(np.mean([r[name] for r in matched])) if matched else None
                                      for name in ("recipient_margin","native","attention","mlp","joint")})
        summary[key]=result
    write_csv("heads.csv",head_rows,OUT)
    write_csv("neurons.csv",neuron_rows,OUT)
    (OUT/"report.json").write_text(json.dumps(dict(drift=drift,results=summary),indent=2)+"\n")


if __name__=="__main__":
    main()
