"""Exploratory matched trajectory controls. These reuse the first validation set."""
import numpy as np
from phase24.edges_report import archive,write_csv
from phase24.prepare import check,digest,read,verify_sums
from phase25.prepare import freeze
from .n9046_offset import ROOT,initial
from .n9046_report import name,margin,gap,stats,by_use,contrast
from .n9046_offset_gpu import offset_lock


def obs(state):
    arms=state["arms"]
    return dict(effect=gap(arms,"restored")-gap(arms,"logits"),precise=gap(arms,"clamp")-gap(arms,"free"),
                z=state["z"],dz=gap(arms,"z"),da=gap(arms,"a"),
                pos_margin=margin(arms[0]["logits"]),neg_margin=margin(arms[1]["logits"]),
                negative=int(gap(arms,"z")*gap(arms,"a")<0))


def analyze():
    parent=verify_sums(initial.ROOT)
    plan,rt,raw=archive(ROOT)
    _,_,old=archive(initial.ROOT)
    check(plan["selected"]==read(initial.ROOT/"raw/selection.json") and
          plan["parent"]==digest(initial.ROOT/"plan.json"),"same selection and panels")
    n=plan["parity_groups"]
    check(len(raw)==rt["groups"]==len(old)==n+32,"complete")
    check([r["index"] for r in raw]==list(range(n+32)) and old[:n]==raw[:n],"runtime parity")
    audit=read(ROOT/"raw/batch-audit.json")
    check(audit["scan"]==digest(ROOT/"raw/scan.npy") and audit["selection"]==digest(ROOT/"raw/selection.json"),
          "scan and lock")
    scans=np.load(ROOT/"raw/scan.npy",allow_pickle=False)
    tests=read(ROOT/"raw/selection.json")
    check(scans.shape==(64,2,990) and np.isfinite(scans).all() and
          offset_lock(scans,plan["selected"])==tests,"offset selection replay")
    data=scans.reshape(16,2,2,2,990).astype(float)
    screen=(data[:,:,0,0]-data[:,:,1,0]).mean(axis=(0,1))
    norms=data[:,:,:,1].mean(axis=(0,1,2))
    write_csv(ROOT/"native-screen.csv",[dict(source=name(i),native_reduction=screen[i],norm=norms[i])
                                        for i in np.argsort(-screen)])
    records=[]
    for j,r in enumerate(raw[n:]):
        for k in ("p0","s0","p1","s1"):
            ref=old[n+j]["cases"][k]
            case=r["cases"][k]
            if j<16:
                check(case["native"]==ref["native"] and case["z"]==ref["z"],"discovery replay")
                continue
            check(case["base"]=={f:v for f,v in ref.items() if f!="patches"},"complete trajectory replay")
            for key,value in [("original",case["base"]),*case["tests"].items()]:
                records.append(dict(scenario=j,use=k[0],pole=k[1],test=key,**obs(value)))
    write_csv(ROOT/"patched.csv",records)
    groups={k:[r for r in records if r["test"]==k] for k in sorted({r["test"] for r in records})}
    original=groups["original"]
    prompts=read(ROOT/"prompts.json")
    transitions=[]
    for label,rows in groups.items():
        for i,r in enumerate(rows):
            base,donor=original[i],original[i^1]
            if base["da"]*r["da"]>=0:
                continue
            keys=plan["groups"][n+r["scenario"]]["rows"]
            def prompt(case):
                return prompts[keys[case["use"]+case["pole"]]]["prompt"]
            transitions.append(dict(scenario=r["scenario"],test=label,recipient=prompt(base),donor=prompt(donor),
                intended=("hot","cold")[int(r["pole"])],before_z=base["z"],after_z=r["z"],
                before_da=base["da"],after_da=r["da"],donor_da=donor["da"],
                matches_donor=int(r["da"]*donor["da"]>0),
                before_clamp=base["precise"],after_clamp=r["precise"]))
    write_csv(ROOT/"transitions.csv",transitions)
    shams=len({(k.startswith("freeze_"),tuple(tests[k.removeprefix("freeze_")]))
               for k in groups if k!="original"})*128
    check(audit["shams"]==shams,"two self replays per unique test per prompt")
    out={}
    for key,rows in groups.items():
        check(len(rows)==64,"validation cells")
        row=dict(sources=[name(i) for i in tests.get(key.removeprefix("freeze_"),[])])
        for field in ("precise","effect","z","dz","da","negative"):
            row[field]=by_use(rows,field)
            row[field]["reduction"]=stats(contrast(original,field)-contrast(rows,field))
        if key+"_match" in groups:
            row["advantage"]=stats(contrast(groups[key+"_match"],"precise")-contrast(rows,"precise"))
        # Matched donor has the other use and the same intended word. An
        # opposite sign is only a transfer opportunity if the original signs differ.
        for field in ("da","precise"):
            x=np.asarray([r[field] for r in original]).reshape(-1,2)
            y=np.asarray([r[field] for r in rows]).reshape(-1,2)
            opposite=(x*x[:,::-1])<0
            moved=(x*y)<0
            row[field]["switches"]=dict(opportunities=int(opposite.sum()),
                to_donor=int((opposite & moved).sum()),
                reversed_both=int((opposite & moved).all(axis=1).sum()),
                other=int((moved & ~opposite).sum()),zero=int((y==0).sum()),
                physical=int(moved[:,0].sum()),social=int(moved[:,1].sum()))
        row["pre_sign_changes"]=sum(x["dz"]*y["dz"]<0 for x,y in zip(original,rows))
        # Full head changes can bypass 9046. These flips are distinct from
        # the primary test that transfers only the activation of 9046.
        row["full_head_flips"]=sum(x[k]*y[k]<0 for x,y in zip(original,rows)
                                   for k in ("pos_margin","neg_margin"))
        out[key]=row
        print(key,row["sources"],*[round(row["precise"][k]["mean"],6) for k in ("physical","social","reduction")],
              "z",round(row["z"]["reduction"]["mean"],4))
    freeze(ROOT/"report.json",dict(parent=parent,audit=audit,results=out))
    files=("plan.json","prompts.json","raw/batch-audit.json","raw/runtime.json","raw/scores.jsonl",
           "raw/scan.npy","raw/selection.json","native-screen.csv","patched.csv","transitions.csv","report.json")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/f)}  {f}\n" for f in files),encoding="ascii")
    verify_sums(ROOT)


if __name__=="__main__":
    analyze()
