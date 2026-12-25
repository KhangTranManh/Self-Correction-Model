"""Analyze frozen all-depth source effects, probes and landmark selection."""
import json
from pathlib import Path

import numpy as np

from phase24.edges_report import archive,stat,write_csv
from phase24.prepare import check,digest,read,verify_sums
from .run_trace import CELLS,ROOT,SLOTS

DOC=Path(__file__).with_name("README.md")
START="<!-- phase25-trace:start -->"
END="<!-- phase25-trace:end -->"


def effects(data,group):
    """Use an identical old/new answer pair across the two roles of each source."""
    def source(label,active):
        old,new=group["remap"][label]
        z=data[active][...,new]-data[active][...,old]
        m=1 if label=="X" else 2
        other=3-m
        return (z[m]-z[0]+z[3]-z[other])/2,z[3]-z[m]-z[other]+z[0]
    a,ax=source("X","X")
    b,by=source("Y","Y")
    x,xi=source("X","Y")
    y,yi=source("Y","X")
    xx,yy=group["remap"]["X"][0],group["remap"]["Y"][0]
    cue=((data["X"][0,...,xx]-data["X"][0,...,yy])-(data["Y"][0,...,xx]-data["Y"][0,...,yy]))
    return dict(selected=(a+b)/2,ignored=(x+y)/2,D=(a+b-x-y)/2,C=cue,
                J_selected=(ax+by)/2,J_ignored=(xi+yi)/2,I_X=a-x,I_Y=b-y)


def use_scores(plan,records):
    rows=[]
    components=[]
    head_items=[]
    for g in plan["groups"]:
        ref=dict(original=g["original"],stratum=g["stratum"],mode=g["mode"])
        arms={a:[records[g["cells"][a][k]] for k in CELLS] for a in ("X","Y")}
        common=arms["X"][0]["scale"]
        raw={a:np.asarray([r["lens"] for r in values]) for a,values in arms.items()}
        fixed={a:np.asarray([(np.asarray(r["fixed"])-r["bias"])*(common/r["scale"])+r["bias"]
                             for r in values]) for a,values in arms.items()}
        out={a:np.asarray([r["native"] for r in values]) for a,values in arms.items()}
        for name,panel in (("lens",raw),("fixed",fixed)):
            computed=effects(panel,g)
            for k,values in computed.items():
                for state,slots in enumerate(values):
                    for slot,value in zip(SLOTS,slots):
                        rows.append(dict(**ref,readout=name,state=state,slot=slot,metric=k,value=float(value)))
        for k,value in effects(out,g).items():
            rows.append(dict(**ref,readout="native",state=32,slot="query",metric=k,value=float(value)))
        for b in range(1,33):
            tensor={a:np.asarray([np.asarray(r["writes"][str(b)]["candidate"])*(common/r["scale"])
                                  for r in values]) for a,values in arms.items()}
            vals=effects(tensor,g)
            for part,j in (("attention",0),("mlp",1)):
                components.append(dict(**ref,block=b,branch=part,**{k:float(v[j]) for k,v in vals.items()}))
        for b in plan["head_blocks"]:
            tensors={a:np.asarray([np.asarray(r["heads"][str(b)]["write"]).T*(common/r["scale"])
                                   for r in j]) for a,j in arms.items()}
            vals=effects(tensors,g)
            entry={"block":b,"D":vals["D"],"selected":vals["selected"],"ignored":vals["ignored"]}
            for role,active in (("selected_X","X"),("ignored_X","Y"),("selected_Y","Y"),("ignored_Y","X")):
                label=role[-1]
                field=arms[active][0]["heads"][str(b)]["sources"][label+"_table"]
                entry[role+"_mass"]=np.asarray(field["mass"])
            head_items.append(entry)
    return rows,components,head_items


def combine(rows):
    groups={}
    for r in rows:
        key=r["readout"],r["slot"],r["state"],r["metric"]
        groups.setdefault(key,[]).append(r)
    results=[]
    for (readout,slot,state,metric),items in groups.items():
        # Full bootstrap for final query trajectories; other token positions
        # retain all paired values and report descriptive means.
        if slot=="query":
            estimate=stat(items,"value")
        else:
            estimate={"mean":float(np.mean([r["value"] for r in items])),"ci":None}
        results.append(dict(readout=readout,slot=slot,state=state,metric=metric,**estimate))
    return results


def rank_heads(items,blocks):
    ranked=[]
    for b in blocks:
        matching=[r for r in items if r["block"]==b]
        average={k:np.mean([r[k] for r in matching],axis=0) for k in matching[0] if k!="block"}
        for h in range(len(average["D"])):
            ranked.append(dict(block=b,head=h,**{k:float(v[h]) for k,v in average.items()}))
    return sorted(ranked,key=lambda r:-abs(r["D"]))


def landmarks(trajectory):
    table={(r["state"],r["metric"]):r for r in trajectory if r["slot"]=="query" and
           (r["readout"]=="lens" and r["state"]<32 or r["readout"]=="native")}
    def substantial(z):
        return abs(z["mean"])>=.1 and z["ci"][0]*z["ci"][1]>0
    out={}
    for metric in ("ignored","D"):
        out["first_"+metric]=next((s for s in range(1,32) if substantial(table[s,metric]) and
                                   substantial(table[s+1,metric])),None)
    out["peak_D"]=max(range(1,33),key=lambda s:abs(table[s,"D"]["mean"]))
    out["late_loss"]=min(range(28,33),key=lambda s:table[s,"selected"]["mean"]-table[s-1,"selected"]["mean"])
    return out


def decoders(plan,prompts):
    shape=(len(prompts),33,len(SLOTS),plan["projection_dim"])
    path=ROOT/"raw/projected.bin"
    check(path.stat().st_size==int(np.prod(shape))*2,"projected shape")
    features=np.memmap(path,dtype="<f2",mode="r",shape=shape)
    partitions=[]
    truth=[]
    colors=("red","blue","green","yellow")
    for g in plan["groups"]:
        for a in ("X","Y"):
            for k in CELLS:
                index=g["cells"][a][k]
                check(index==len(partitions),"probe ordering")
                row=prompts[index]
                xy=[g["remap"][axis][int(k in (axis.lower()+"_remap","both"))] for axis in ("X","Y")]
                labels=[colors.index(row["candidate_order"][v]) for v in xy]
                partitions.append(g["fold"])
                truth.append((int(a=="Y"),*labels,labels[int(a=="Y")]))
    partitions=np.asarray(partitions)
    targets=np.asarray(truth)
    out=[]
    names=("cue_label","x_content","y_content","selected_value")
    for slot,j in (("query",0),("last_cue",2),("x_value",5),("y_value",6)):
        for s in range(33):
            f=features[:,s,j].astype(float)
            results=np.zeros_like(targets)
            shuffle=np.zeros_like(targets)
            for fold in range(4):
                train=partitions!=fold
                test=~train
                mu=f[train].mean(axis=0)
                sd=np.maximum(f[train].std(axis=0),1e-5)
                xt=(f[train]-mu)/sd
                x=(f[test]-mu)/sd
                xt=np.column_stack((xt,np.ones(len(xt))))
                x=np.column_stack((x,np.ones(len(x))))
                design=np.concatenate([np.eye(k)[targets[train,i]] for i,k in enumerate((2,4,4,4))],axis=1)
                null=design[np.random.default_rng(250900+fold).permutation(len(xt))]
                matrix=xt.T@xt+2*np.eye(xt.shape[1])
                fitted=x@np.linalg.solve(matrix,xt.T@np.column_stack((design,null)))
                start=0
                for i,n in enumerate((2,4,4,4)):
                    results[test,i]=fitted[:,start:start+n].argmax(axis=1)
                    shuffle[test,i]=fitted[:,14+start:14+start+n].argmax(axis=1)
                    start+=n
            routed=np.where(results[:,0]==0,results[:,1],results[:,2])
            for i,name in enumerate(names):
                out.append(dict(state=s,slot=slot,target=name,accuracy=float(np.mean(results[:,i]==targets[:,i])),
                                shuffled=float(np.mean(shuffle[:,i]==targets[:,i]))))
            out.append(dict(state=s,slot=slot,target="probe_routed_value",
                            accuracy=float(np.mean(routed==targets[:,3])),shuffled=None))
    return out


def plot(trajectory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(8.4,6.3),sharex=True,layout="constrained")
    for metric,ax,color in (("selected",axes[0],"#175676"),("ignored",axes[0],"#c0543c"),("D",axes[1],"#665191")):
        points=[r for r in trajectory if r["slot"]=="query" and r["metric"]==metric and r["readout"]=="lens"]
        x=[r["state"] for r in points if r["state"]<32]
        y=[r for r in points if r["state"]<32]
        ax.plot(x,[r["mean"] for r in y],label=metric,color=color)
        ax.fill_between(x,[r["ci"][0] for r in y],[r["ci"][1] for r in y],alpha=.16,color=color)
        native=next(r for r in trajectory if r["readout"]=="native" and r["metric"]==metric)
        ax.scatter([32],[native["mean"]],color=color,marker="D")
        ax.axhline(0,color="#b4bac0",lw=.8)
        ax.set_ylabel("Logit")
        ax.legend(frameon=False)
    axes[1].set_xlabel("Residual boundary (diamond = native S32)")
    fig.savefig(ROOT/"influence-atlas.png",dpi=155)
    plt.close(fig)


def analyze():
    plan,runtime,raw=archive(ROOT)
    check(digest(Path(__file__))==plan["report_sha256"],"frozen trace analysis")
    check([r["index"] for r in raw]==list(range(768)) and runtime["rows"]==768,"trace coverage")
    for name,expected in runtime["traces"].items():
        check(digest(ROOT/"raw"/(name+".bin"))==expected,"activation shard identity")
    check(runtime["drift"]<=.02,"native trace replay")
    rows,components,head_items=use_scores(plan,raw)
    write_csv(ROOT/"source-state-items.csv",rows)
    write_csv(ROOT/"branch-items.csv",components)
    trajectory=combine(rows)
    heads=rank_heads(head_items,plan["head_blocks"])
    probes=decoders(plan,read(ROOT/"prompts.json"))
    write_csv(ROOT/"influence_by_state.csv",trajectory)
    write_csv(ROOT/"binding_probes.csv",probes)
    write_csv(ROOT/"all_heads.csv",heads)
    found=landmarks(trajectory)
    prime=[r for r in trajectory if r["slot"]=="query" and r["readout"] in ("lens","native")]
    report=dict(runtime=runtime,landmarks=found,query=prime,probes=probes,
                heads=heads[:20],head_count=len(heads),
                caution="Causal selector×content intervention is required before treating any head as a gate.")
    (ROOT/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    plot(trajectory)
    files=("plan.json","manifest.json","prompts.json","decision_log.md","raw/runtime.json","raw/scores.jsonl",
           "raw/query.bin","raw/projected.bin","raw/qkv.bin","report.json","source-state-items.csv","branch-items.csv",
           "influence_by_state.csv","binding_probes.csv","all_heads.csv","influence-atlas.png")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/n)}  {n}\n" for n in files))
    render("verified")
    print(found)


def render(status):
    lines=[START,"## R25-2 | All-depth source influence","",
           "Trace the 96 passed discovery originals and all 768 repeated-cue factorial prompts without changing their content. "
           "Native S32 stays separate from raw and common-scale logit lenses. The run covers seven token positions and "
           "384 attention heads in B9–20. Probe folds hold out entire originals.","",
           f"**Run status.** {status}. [GPU run](https://www.kaggle.com/code/khangkxcp/phase-25-r25-2-source-trace)"]
    if status=="verified":
        verify_sums(ROOT)
        data=read(ROOT/"report.json")
        lines+=["","| Landmark | Boundary |","| --- | ---: |"]
        for key,val in data["landmarks"].items():
            lines.append(f"| {key.replace('_',' ')} | {('S'+str(val)) if val is not None else 'Below rule'} |")
        lines+=["","[Trajectory atlas](../outputs/phase25/scig/r25-2/influence-atlas.png) · "
                  "[Source effects](../outputs/phase25/scig/r25-2/influence_by_state.csv) · "
                  "[32-layer probes](../outputs/phase25/scig/r25-2/binding_probes.csv) · "
                  "[Head scan](../outputs/phase25/scig/r25-2/all_heads.csv)"]
    lines.append(END)
    old=DOC.read_text(encoding="utf8")
    body="\n".join(lines)
    if START in old:
        head,rest=old.split(START,1)
        _,tail=rest.split(END,1)
        text=head+body+tail
    else:
        text=old.replace("## Preparation",body+"\n\n## Preparation",1)
    DOC.write_text(text,encoding="utf8")


if __name__=="__main__":
    import sys
    if len(sys.argv)>1:
        render(sys.argv[1])
    else:
        analyze()
