"""Verify boundary replay and summarize direct, remainder and clamp effects."""
from collections import defaultdict
from pathlib import Path

from .edges_report import archive,stat,write_csv
from .run_boundary import OUT
from .prepare import check,digest,read


def main():
    plan,run,records=archive(OUT)
    check(len(records)==96,"boundary coverage")
    rows=[]
    factors=[]
    doses=[]
    interactions=[]
    splits=[]
    for r in records:
        g=plan["groups"][r["group"]]
        label=r["side"] if g["family"]=="p22" else g["proposal_status"]
        meta=plan["meta"][g["inputs"][r["side"]]]
        a,b=meta["gold"],meta["alt"]
        def m(values):
            return values[a]-values[b]
        common=dict(cohort=g["family"]+"/"+label,original=g["original"],stratum=g["stratum"])
        for boundary,arms in r["states"].items():
            native=arms["sham"]
            splits.append(dict(**common,boundary=int(boundary),interaction=
                               m(arms["full"]["final"])-m(arms["direct"]["final"])-m(arms["remainder"]["final"])+m(native["final"])))
            for name,arm in arms.items():
                row=dict(**common,boundary=int(boundary),arm=name,local=m(arm["local"])-m(native["local"]),
                         final=m(arm["final"])-m(native["final"]),norm=arm["norm"])
                rows.append(row)
                for clamp,z in arm.get("clamps",{}).items():
                    factors.append(dict(**row,clamp=clamp,clamp_change=m(z)-m(arm["final"])))
                if "clamps" in arm:
                    cells=arm["clamps"]
                    for left in ("30","31"):
                        excess=m(cells[left+"+32"])-m(cells[left])-m(cells["32"])+m(arm["final"])
                        interactions.append(dict(**common,boundary=int(boundary),arm=name,clamp=left+"+32",interaction=excess))
        for item in r["doses"]:
            dose={k:v for k,v in item.items() if k not in ("native","clamp")}
            for endpoint in ("local","final"):
                dose[endpoint+"_k"]=m(item["clamp"][endpoint])-m(item["native"][endpoint])
            doses.append(dict(**common,**dose))
    write_csv(OUT/"boundary_effects.csv",rows)
    write_csv(OUT/"boundary_factorial.csv",factors)
    write_csv(OUT/"dose.csv",doses)
    write_csv(OUT/"late_interactions.csv",interactions)

    def summarize(data,keys,measures):
        groups=defaultdict(list)
        for r in data:
            groups[tuple(r[k] for k in keys)].append(r)
        return [dict(zip(keys,k),n=len(group),**{field:stat(group,field) for field in measures})
                for k,group in sorted(groups.items())]

    result=dict(gpu=run["gpu"],native_parity="exact for all archived shams and P22 full perturbations",
                boundary=summarize(rows,("cohort","boundary","arm"),("local","final","norm")),
                factorial=summarize(factors,("cohort","boundary","arm","clamp"),("clamp_change",)),
                dose=summarize(doses,("cohort","sender","receiver","sender_branch","receiver_branch","dose"),("local_k","final_k","norm")),
                interactions=summarize(interactions,("cohort","boundary","arm","clamp"),("interaction",)),
                split_additivity=summarize(splits,("cohort","boundary"),("interaction",)))
    import json
    (OUT/"report.json").write_text(json.dumps(result,indent=2)+"\n")
    names=("plan.json","prompts.json","raw/runtime.json","raw/scores.jsonl","boundary_effects.csv",
           "boundary_factorial.csv","dose.csv","late_interactions.csv","report.json")
    (OUT/"SHA256SUMS").write_text("".join(f"{digest(OUT/n)}  {n}\n" for n in names))
    for line in result["boundary"]:
        if line["boundary"]==27:
            print(line["cohort"],line["arm"],round(line["local"]["mean"],6),round(line["final"]["mean"],6))


if __name__=="__main__":
    main()
