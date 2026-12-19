"""Verify R24-0 GPU output against its frozen plan and prior logits."""
import json
from hashlib import sha256

from .prepare import OUT, check, digest, read


def main():
    plan=read(OUT/"plan.json")
    rows=read(OUT/"prompts.json")
    runtime=read(OUT/"raw/runtime.json")
    check(runtime["plan"]==digest(OUT/"plan.json"),"plan")
    check(digest(OUT/"prompts.json")==plan["prompts_sha256"],"prompts")
    check(digest(OUT/"raw/scores.jsonl")==runtime["scores"],"scores")
    check(sha256(json.dumps(runtime["weights"],sort_keys=True).encode()).hexdigest()==plan["weights_sha256"],"checkpoint")
    inputs="".join(json.dumps(dict(hash=r["prompt_hash"],ids=r["input_ids"],candidates=r["candidate_ids"],
                                   check=r["treatment"]=="blind"))+"\n" for r in rows)
    check(sha256(inputs.encode()).hexdigest()==plan["inputs"],"input IDs")
    scores=list(map(json.loads,(OUT/"raw/scores.jsonl").read_text().splitlines()))
    check(len(scores)==plan["conditions"]==len(rows),"coverage")
    check(runtime["geometry"]==[32,32,16384,4096],"model geometry")
    tally={origin:dict(rows=0,reference=0,choice_drift=0,max_replay_error=0.)
           for origin in ("phase22","phase23","new_technical")}
    max_sham=max_residual=0.
    active=0
    sham_counts=0
    for prompt,score in zip(rows,scores):
        check(prompt["prompt_hash"]==score["prompt_hash"]==sha256(prompt["prompt"].encode()).hexdigest(),"row alignment")
        row=tally[prompt["origin"]]
        row["rows"]+=1
        z=score["logits"]
        expected=prompt["expected"]
        if expected is not None:
            check(len(z)==len(expected),"candidate shape")
            row["reference"]+=1
            row["choice_drift"]+=z.index(max(z))!=expected.index(max(expected))
            row["max_replay_error"]=max(row["max_replay_error"],max(abs(a-b) for a,b in zip(z,expected)))
        max_residual=max(max_residual,score["reconstruction"])
        active+=score["donor_active"]
        for branch in ("attention","mlp","residual"):
            check(set(score[branch+"_sham"])=={str(b) for b in plan["blocks"]},"sham coverage")
            max_sham=max(max_sham,*score[branch+"_sham"].values())
            sham_counts+=len(score[branch+"_sham"])
    check(sum(r["reference"] for r in tally.values())==plan["reference_rows"],"reference coverage")
    thresholds=plan["thresholds"]
    eligible=(max_sham<=thresholds["sham"] and max_residual<=thresholds["gpu_reconstruction"]
              and all(r["choice_drift"]==0 and r["max_replay_error"]<=thresholds["gpu_replay"] for r in tally.values()))
    report=dict(g24_0=eligible,scope=plan["scope"],gpu=runtime["gpu"],geometry=runtime["geometry"],
                cpu_fixture=plan["cpu_fixture"],origins=tally,max_sham_error=max_sham,max_residual_error=max_residual,
                sham_count=sham_counts,donor_replacements_with_logit_change=active,
                donor_replacements_total=sham_counts)
    (OUT/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    names=("plan.json","prompts.json","raw/scores.jsonl","raw/runtime.json","report.json")
    (OUT/"SHA256SUMS").write_text("".join(f"{digest(OUT/n)}  {n}\n" for n in names))
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
