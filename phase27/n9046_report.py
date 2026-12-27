"""Test replication and isolate the upstream contribution carried by unit 9046."""
import numpy as np
from phase24.edges_report import archive,holm,write_csv
from phase24.prepare import read,check,digest,verify_sums
from phase25.prepare import freeze
from .n9046 import ROOT,senses
from .runtime_parity import compare
from .n9046_gpu import select_9046

SIGNS=1-2*((np.arange(65536)[:,None]>>np.arange(16))&1)
BOOT={n:np.random.default_rng(9046).integers(0,n,(30000,n)) for n in (16,32)}


def name(ix):
    return f"B{ix//32+1}H{ix%32}" if ix<960 else f"B{ix-959} MLP"


def stats(x,alpha=.05):
    x=np.asarray(x,dtype=float)
    check(x.shape in ((16,),(32,)) and np.isfinite(x).all(),"per-scenario statistics")
    vals=x[BOOT[len(x)]].mean(axis=1)
    result=dict(mean=float(x.mean()),ci=np.quantile(vals,[alpha/2,1-alpha/2]).tolist(),
                positive=int((x>0).sum()),negative=int((x<0).sum()))
    if len(x)==16:
        result["p"]=float(np.mean(abs((SIGNS*x).mean(1))>=abs(x.mean())-1e-14))
    return result


def margin(logits):
    return logits[0]-logits[1]


def gap(arms,key):
    def value(a):
        x=a[key]
        return margin(x) if isinstance(x,list) else x
    return (value(arms[0])-value(arms[1]))*.5


def rows_for_case(j,g,k,x):
    pole=int(k[1])
    main=x["arms"]
    answer=margin(x["native"])*(1-2*pole)
    direct=gap(main,"restored")-gap(main,"logits")
    residual=gap(main,"clamp")-gap(main,"free")
    out=dict(scenario=j,panel=g["family"],split=g["role"],use=k[0],expected=("hot","cold")[pole],
             correct=int(answer>0),native_margin=answer,z=x["z"],a=x["a"],coef=x["coef"],
             dz=gap(main,"z"),da=gap(main,"a"),local=x["local"],effect=direct,precise=residual,
             choices_flipped=sum(margin(a["logits"])*margin(a["restored"])<0 for a in main),
             ties_changed=sum((margin(a["logits"])==0)!=(margin(a["restored"])==0) for a in main))
    check(abs(x["local"]+out["da"]*x["coef"])<1e-7,"activation sign")
    routes=[]
    for label,t in x.get("patches",{}).items():
        isolated=gap(t["arms"],"isolated")-gap(main,"free")
        raw=gap(t["arms"],"logits")-gap(main,"logits")
        routes.append(dict(scenario=j,panel=g["family"],use=k[0],expected=out["expected"],route=label,
                           local_removed=x["local"]-t["local"],local_after=t["local"],
                           isolated_removed=isolated,isolated_after=residual-isolated,
                           raw_removed=raw,raw_after=direct-raw,
                           dz=gap(t["arms"],"z"),da=gap(t["arms"],"a"),
                           strict_flips=sum(margin(a["logits"])*margin(b["logits"])<0
                                            for a,b in zip(main,t["arms"]))))
    return out,routes


def case_matrix(rows,k):
    # Loop order is scenario, expected word, use.
    return np.array([x[k] for x in rows]).reshape(-1,2,2)


def contrast(rows,key):
    x=case_matrix(rows,key).mean(axis=1)
    return x[:,0]-x[:,1]


def by_use(rows,key):
    x=case_matrix(rows,key).mean(axis=1)
    return dict(physical=stats(x[:,0],.025),social=stats(x[:,1],.025),gap=stats(x[:,0]-x[:,1]),
                strict_opposite=int(((x[:,0]>0)&(x[:,1]<0)).sum()))


def analyze():
    plan,rt,raw=archive(ROOT)
    n=plan["parity_groups"]
    check(plan["parent"]==verify_sums(senses.ROOT),"prior")
    check(len(raw)==rt["groups"]==n+32 and [x["index"] for x in raw]==list(range(n+32)),"complete")
    parity=compare(plan["groups"][:n],raw[:n],rt["gpu"])
    audit=read(ROOT/"raw/batch-audit.json")
    check(parity["passed"] and audit["shams"]==256 and audit["source_shams"]==128,"runtime checks")
    for k,suffix in [("selection","json"),("scan","npy")]:
        check(audit[k]==digest(ROOT/f"raw/{k}.{suffix}"),k)
    scan=np.load(ROOT/"raw/scan.npy",allow_pickle=False)
    chosen=read(ROOT/"raw/selection.json")
    check(scan.shape==(128,2,990) and np.isfinite(scan).all() and select_9046(scan[:64])==chosen,"locked selection")
    names={k:", ".join(name(ix) for ix in ids) for k,ids in chosen.items()}
    data=scan.reshape(32,2,2,2,990).astype(float)
    diff=(data[:,:,0,0]-data[:,:,1,0]).mean(1)
    screen=[]
    for i in np.argsort(-diff[:16].mean(0)):
        screen.append(dict(source=name(i),discovery=diff[:16,i].mean(),validation=diff[16:,i].mean(),
                           discovery_norm=data[:16,:,:,1,i].mean(),validation_norm=data[16:,:,:,1,i].mean()))
    write_csv(ROOT/"direct.csv",screen)
    cases,paths=[],[]
    for j,(g,r) in enumerate(zip(plan["groups"][n:],raw[n:])):
        for k in ("p0","s0","p1","s1"):
            case,routes=rows_for_case(j,g,k,r["cases"][k])
            check(len(routes)==(0 if j<16 else 8),"patches")
            cases.append(case)
            paths.extend(routes)
    write_csv(ROOT/"cases.csv",cases)
    write_csv(ROOT/"paths.csv",paths)
    replication={}
    for subset,rows in (("all",cases),("discovery",cases[:64]),("validation",cases[64:])):
        rep={k:by_use(rows,k) for k in ("effect","precise","local","dz","da","z","a")}
        rep["passes"]=rep["effect"]["physical"]["ci"][0]>0 and rep["effect"]["social"]["ci"][1]<0
        for s in ("p","s"):
            sub=[r for r in rows if r["use"]==s]
            rep[s]=dict(n=len(sub),correct=sum(r["correct"] for r in sub),
                        both=int(case_matrix(rows,"correct")[:,:,int(s=="s")].all(1).sum()),
                        flips=sum(r["choices_flipped"] for r in sub),ties=sum(r["ties_changed"] for r in sub),
                        negative_slope=sum(r["dz"]*r["da"]<0 for r in sub))
        replication[subset]=rep
    results={}
    control=[r for r in paths if r["route"]=="control"]
    selected_tests=[]
    for label in list(chosen)+["baseline","response"]:
        rows=[r for r in paths if r["route"]==label]
        check(len(rows)==64,"all transfer cases")
        iso=contrast(rows,"isolated_removed")
        a=stats(iso)
        b=stats(iso-contrast(control,"isolated_removed"))
        if label in ("first","second","third"):
            selected_tests.extend([a,b])
        results[label]=dict(source=names.get(label,names["first"]),isolated=a,over_control=b,
                  local=stats(contrast(rows,"local_removed")),raw=stats(contrast(rows,"raw_removed")),
                  raw_after=by_use(rows,"raw_after"),after=by_use(rows,"isolated_after"),
                  local_after=by_use(rows,"local_after"),flips=sum(r["strict_flips"] for r in rows))
    holm(selected_tests)
    for label in ("first","second","third"):
        t=results[label]
        t["modulates"]=all(t[k]["holm_p"]<.05 and t[k]["mean"]>0 for k in ("isolated","over_control"))
        t["driver"]=t["modulates"] and all(replication[k]["passes"] for k in ("all","validation")) and all(
            t[k]["physical"]["ci"][1]<0 and t[k]["social"]["ci"][0]>0 for k in ("raw_after","after"))
    report=dict(parity=parity,audit=audit,replication=replication,results=results)
    freeze(ROOT/"report.json",report)
    files=("plan.json","prompts.json","raw/runtime.json","raw/scores.jsonl","raw/batch-audit.json",
           "raw/selection.json","raw/scan.npy","direct.csv","cases.csv","paths.csv","report.json")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/f)}  {f}\n" for f in files),encoding="ascii")
    verify_sums(ROOT)
    print("replication",replication["all"]["effect"])
    for label,t in results.items():
        print(label,t["source"],t["isolated"],t.get("modulates"))


if __name__=="__main__":
    analyze()
