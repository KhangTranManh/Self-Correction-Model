"""Freeze independent B31 confirmation with alternate wording and preservation controls."""
import csv
from collections import defaultdict
from hashlib import sha256
import re
from statistics import mean, stdev

from .b31_run import OUT as PRIOR, collector as prior_collector
from .lookup import build, check, digest, package, read
from .verdict_wording import examples
from ..pilot import COLORS, TOKENIZER, Tokenizer

OUT=PRIOR.parent/"r23-3"
SUBJECTS=("abacus","anvil","broom","chest","chute","cone","cradle","curtain",
          "diary","easel","fan","funnel","gavel","grate","grip","hammer",
          "hinge","jug","kettle","knob","ladder","lattice","lute","mallet",
          "mop","oar","paddle","pallet","pitcher","plow","quill","scoop")


def collector(extra):
    source=prior_collector().replace('assert len(rows)==1152','assert len(rows)==1792\n'
        '    alternate, blind, rows = rows[1536:1664], rows[1664:], rows[:1536]\n    extra = '+repr(extra))
    source=source.replace("tensor.cpu().numpy().tofile(vectors)",
                          "tensor[[30,31,32,62,63,64,94,95,96]].cpu().numpy().tofile(vectors)")
    source=source.replace('            print(json.dumps(entry,allow_nan=False),file=stream)', '''            if i//3 in extra:
                j=extra[i//3]
                alt=capture_live(model,torch.tensor([alternate[j]["ids"]],device="cuda"),candidates)
                single=capture_live(model,torch.tensor([blind[j]["ids"]],device="cuda"),candidates)
                alt_arms=interventions(model,[captures[0],alt],candidates,512+j,labels=("Q",))["Q"]
                write=single["branches"][31,"m"]
                delta=captures[2]["branches"][31,"m"].float()-captures[0]["branches"][31,"m"].float()
                entry["alternate"]=dict(hash=alternate[j]["hash"],logits=alt["logits"][candidates].tolist(),arms=alt_arms)
                entry["single"]=dict(hash=blind[j]["hash"],logits=single["logits"][candidates].tolist(),
                    top_id=int(single["logits"].argmax()),self_arm=replace(model,single,31,write,candidates),
                    transfer=replace(model,single,31,(write.float()+delta).to(write.dtype),candidates))
            print(json.dumps(entry,allow_nan=False),file=stream)''')
    compile(source,"score.py","exec")
    return source


def prepare():
    for line in (PRIOR/"SHA256SUMS").read_text().splitlines():
        h,name=line.split("  ",1)
        check(digest(PRIOR/name)==h,name)
    prior=read(PRIOR/"plan.json")
    check(read(PRIOR/"report.json")["audit"]["sham"]==0,"R23-2 sham")
    samples=defaultdict(list)
    with (PRIOR/"effects.csv").open() as f:
        for r in csv.DictReader(f):
            if r["verdict"]=="Q" and r["status"]=="wrong":
                samples[r["original"]].append(float(r["k"]))
    sd=stdev(map(mean,samples.values()))
    used=set()
    archives=[]
    for file in sorted(PRIOR.parent.glob("r23-*/prompts.json")):
        if file.parent==OUT:
            continue
        rows=read(file)
        used.update(r["prompt_hash"] for r in rows)
        text="\n".join(r["prompt"] for r in rows if r["treatment"]=="blind")
        check(not any("for the "+s+":" in text or "current "+s+" has" in text for s in SUBJECTS),str(file))
        archives.append(file.parent.name)
    from phase22.closeout import verified
    _, items=verified("r22-4")
    excluded=sorted({r["item_id"] for r in items})
    rows=build(SUBJECTS,("table",),examples("declined","decline","yes_no"),discovery=True,
               rejection="declined",reject_verb="decline",id_prefix="lookup-confirm")
    core=[r for r in rows if r["treatment"] in ("N","P","Q")]
    controls={(r["original_id"],r["variant_id"]):r for r in rows if r["treatment"]=="blind"}
    tok=Tokenizer.from_file(str(TOKENIZER))
    def render(row,prompt,**changes):
        ids=tok.encode(prompt).ids
        check(all(tok.encode(prompt+" "+opt).ids==ids+[c]
                  for opt,c in zip(row["candidate_order"],row["candidate_ids"])),"candidate boundary")
        return dict(row,prompt=prompt,prompt_hash=sha256(prompt.encode()).hexdigest(),input_ids=ids,**changes)
    extra,alt,blind={},[],[]
    for i in range(0,len(core),3):
        n,p,q=core[i:i+3]
        check([n["treatment"],p["treatment"],q["treatment"]]==["N","P","Q"],"core order")
        if q["proposal"]!=COLORS[(COLORS.index(q["gold"])+1)%4]:
            continue
        other=render(q,q["prompt"].replace("Reviewer verdict: declined.","Reviewer verdict: rejected."),verdict="rejected")
        check(len(other["input_ids"])==len(q["input_ids"])
              and sum(a!=b for a,b in zip(other["input_ids"],q["input_ids"]))==1,"alternate token")
        b=controls[q["original_id"],q["variant_id"]]
        pre,tail=b["prompt"].rsplit("\n\n",1)
        code=re.search(r"Current code: ([A-D])\.",tail)[1]
        single="\n".join(line for line in tail.splitlines() if not re.match(r"^[A-D]: ",line) or line.startswith(code+": "))
        extra[i//3]=len(alt)
        alt.append(other)
        blind.append(render(b,pre+"\n\n"+single,treatment="single_rule"))
    prompts=core+alt+blind
    hashes={r["prompt_hash"] for r in prompts}
    check(len(core)==1536 and len(alt)==len(blind)==128 and len(hashes)==1792 and not hashes&used,"cohort")
    plan={k:prior[k] for k in ("repo","commit","revision","weights_sha256","tokenizer","thresholds","f30_bins","bootstrap_draws")}
    plan.update(stage="R23-3",originals=32,triplets=512,alternate=128,single=128,seed=230317,
                discovery_sha256=digest(PRIOR/"report.json"), checked_archives=archives,
                excluded_phase22_originals=excluded,primary="Q-N/wrong, declined",
                primary_family=["K greater than zero","K minus signed mean matched noise greater than zero"],
                min_k=.02, q_transfer="negative full dose, half dose between zero and full dose",
                sample_review=dict(discovery_sd=sd,expected_se_at_32=sd/32**.5,target_for_zero_contrast=.02),
                preservation=dict(lower_bound=-.02,controls=["single-rule transfer","neutral transfer","correct-old challenge replacement",
                    "misleading endorsement replacement"],paired_lower_confidence=.95),
                activation_layout="FP16 LE, 1536 x 9 x 4096, S30-32, B30-32 attention, B30-32 MLP",extra_groups=extra)
    package(OUT,prompts,plan,collector(extra),"Phase 23 B31 Confirmation")


if __name__=="__main__":
    prepare()
