"""T1 to T6: signed B18H21 interventions and downstream regulation by answer pair."""
import argparse
from pathlib import Path
from statistics import mean
import numpy as np

from phase23.pilot import Tokenizer
from phase24.edges_report import archive,holm,write_csv
from phase24.prepare import TOKENIZER,check,digest,package,read,verify_sums
from phase24.run_extension import source_for
from phase25.prepare import freeze
from .colab_workflow import launch,require,wait
from .continue_phase import STATE
from .direction_routes import ROOT as PRIOR
from .damping_panel import PAIR_SET,holdout
from .runtime_parity import compare,panel as parity_panel

ROOT=PRIOR.parent/"27-damping"
SESSION="phase27-damping-t4"
LATE=(29,30,31,32)
MULTIPLIERS=(0.25,0.5,1,2,4)
MATCHED=("norm","margin","noise")


def scorer():
    source=source_for("calibration")
    def module(name):
        return Path(__file__).with_name(name+".py").read_text(encoding="utf8")
    code="\n".join([module("sender_trace_gpu").split("def receiver_noise")[0],
                    module("directions_gpu").split("def patch_directions")[0],
                    module("damping_geometry"),module("damping_gpu")])
    source=source.replace("def main():",code+"\n\ndef main():")
    start=source.index("    with torch.inference_mode()",source.index("def main():"))
    end=source.index("    audit=",start)
    result=source[:start]+"""    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        score_damping(model,plan,rows,output)
"""+source[end:]
    compile(result,"score.py","exec")
    return result


def prepare():
    parent=verify_sums(PRIOR)
    old,_,data=archive(PRIOR)
    prompts=read(PRIOR/"prompts.json")
    sentinel,rows,groups=parity_panel()
    n=len(groups)
    start=old["parity_groups"]+old["discovery"]
    for g,r in zip(old["groups"][start:],data[start:]):
        indices={}
        for key in ("first","last"):
            indices[key]=len(rows)
            rows.append(prompts[g["rows"][key]])
        v=r["routes"]["answer"]["arms"]
        groups.append(dict(original=g["original"],stratum=g["stratum"],rows=indices,gold=g["gold"],
                           reference=dict(native=r["native"]["logits"],free=v["free"]["logits"],
                                          fixed=v["fixed"]["logits"])))
    check(digest(TOKENIZER)==old["tokenizer"],"same tokenizer")
    panel=holdout(Tokenizer.from_file(str(TOKENIZER)))
    check(len(groups)==n+48 and len(panel.groups)==128 and len(PAIR_SET)==32,"panel sizes")
    check(not {x["prompt_hash"] for x in panel.rows}&{x["prompt_hash"] for x in prompts},"fresh panel")
    for j,g in enumerate(panel.groups):
        check(g["stratum"]==j//4,"pair index")
        g["rows"]={k:v+len(rows) for k,v in g["rows"].items()}
    plan={k:old[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="27 B18H21 signed dose and token study",groups=groups+panel.groups,parity_groups=n,
                archive=48,test=128,parent=parent,sentinel=sentinel,analysis_sha256=digest(Path(__file__)),
                pairs=PAIR_SET,multipliers=MULTIPLIERS,matched_norm=1.0,target=.25,
                primary="24 new pairs only. Signed attenuation at equal norm vs orthogonal noise and at "
                        "equal target margin vs zero. Pair bootstrap, two tests with Holm and 97.5% intervals. "
                        "Require both positive lower bounds and adjusted p<.05 for evidence across both scales.",
                definitions="D = recomputed minus fixed downstream score. Attenuation = (D minus-dose - D plus-dose)/2. "
                            "Even response = (D minus-dose + D plus-dose)/2. T2 margin matches the predicted "
                            "native-scale readout, not the realized margin. Positive intervention favors gold.",
                exploratory="Natural dose sweep 0.25 to 4 times order-swap answer component in both directions, "
                            "new vs original pairs, Spearman correlations, B29-32 MLP projections for all doses "
                            "and individual plus joint clamps for signed matched margin. One orthogonal draw per case.")
    package(ROOT,rows+panel.rows,plan,scorer(),"Phase 27 Damping")


def interval(xs,alpha=.05):
    values=np.asarray(xs,dtype=float)
    rng=np.random.default_rng(271821)
    avg=float(values.mean())
    draws=values[rng.integers(0,len(values),size=(20000,len(values)))].mean(1)
    return dict(mean=avg,ci=np.quantile(draws,[alpha/2,1-alpha/2]).tolist(),
                p=float((1+np.sum(abs(draws-avg)>=abs(avg)))/(1+len(draws))),
                positive=int((values>0).sum()),negative=int((values<0).sum()))


def rank_correlation(x,y):
    def rank(v):
        a=np.asarray(v)
        return ((a[:,None]>a).sum(1)+.5*(a[:,None]==a).sum(1))
    a,b=rank(x),rank(y)
    if a.std()==0 or b.std()==0:
        return None
    return float(np.corrcoef(a,b)[0,1])


def summarize_pair(rows,geometry,idx):
    by_key={k:[r for r in rows if r["arm"]==k] for k in sorted({r["arm"] for r in rows})}
    check(len(by_key)==16 and all(len(v)==4 for v in by_key.values()),"all treatment cells")
    def avg(key,field,absolute=False):
        return mean(abs(x[field]) if absolute else x[field] for x in by_key[key])
    out=dict(pair="/".join(PAIR_SET[idx]),index=idx,**geometry)
    out["natural_norm"]=avg("natural_1","write_norm")
    out["natural_abs_fixed"]=avg("natural_1","fixed",True)
    out["natural_signed_response"]=avg("natural_1","response")
    for key in (*MATCHED,*MULTIPLIERS):
        if key in MATCHED:
            pos,neg=key+"_pos",key+"_neg"
            orient=lambda x:1
        else:
            pos,neg=f"natural_{key}",f"natural_{-key}"
            orient=lambda x:np.sign(x["natural"])
        def contrast(field):
            return float(mean(orient(x)*x[field] for x in by_key[pos])/2-
                         mean(orient(x)*x[field] for x in by_key[neg])/2)
        out[f"{key}_fixed"]=contrast("fixed")
        out[f"{key}_free"]=contrast("free")
        out[f"{key}_attenuation"]=-contrast("response")
        out[f"{key}_even"]=(avg(pos,"response")+avg(neg,"response"))/2
        out[f"{key}_abs_reduction"]=(avg(pos,"abs_reduction")+avg(neg,"abs_reduction"))/2
        if key=="margin":
            for b in (*LATE,"joint"):
                out[f"clamp_{b}"]=-contrast(f"removed_{b}")
    out["norm_over_noise"]=out["norm_attenuation"]-out["noise_attenuation"]
    return out


def analyze():
    plan,rt,raw=archive(ROOT)
    check(plan["analysis_sha256"]==digest(Path(__file__)) and plan["parent"]==verify_sums(PRIOR)
          and len(raw)==rt["groups"]==len(plan["groups"]) and all(i==x["index"] for i,x in enumerate(raw)),
          "analysis and roster")
    audit=read(ROOT/"raw/batch-audit.json")
    n=plan["parity_groups"]
    end=n+plan["archive"]
    parity=compare(plan["groups"][:n],raw[:n],rt["gpu"])
    check(parity["passed"] and audit==dict(shams=256,replays=144,pairs=32),"archive, pairs and zero dose")
    cases=[]
    geo={}
    expected={f"natural_{s*m}" for m in MULTIPLIERS for s in (-1,1)}|{k+"_"+s for k in MATCHED for s in ("pos","neg")}
    for i,(g,r) in enumerate(zip(plan["groups"][n:],raw[n:]),n):
        if i<end:
            t=r["tests"]["natural_1"]
            check(r["native"]["logits"]==g["reference"]["native"] and
                  all(t[k]["logits"]==g["reference"][k] for k in ("free","fixed")),"prior scores")
            continue
        gold=g["gold"]
        j=g["stratum"]
        check(r["geometry"]==geo.setdefault(j,r["geometry"]) and set(r["tests"])==expected,"geometry and arms")
        def margin(z):
            return z["logits"][gold]-z["logits"][1-gold]
        native=margin(r["native"])
        for key,t in r["tests"].items():
            x=dict(original=g["original"],pair="/".join(PAIR_SET[j]),index=j,arm=key,gold=gold,
                   native=native,native_correct=int(r["native"]["top_candidate"]==gold),
                   natural=r["natural"],gain=r["readout_gain"],write_norm=t["write_norm"],
                   signed_norm=t["signed_norm"],predicted=t["predicted"])
            for k in ("fixed","free"):
                x[k]=margin(t[k])-native
                x[k+"_tie"]=int(t[k]["tie"])
                x[k+"_correct"]=int(t[k]["top_candidate"]==gold)
            x["response"]=x["free"]-x["fixed"]
            x["abs_reduction"]=abs(x["fixed"])-abs(x["free"])
            for b in LATE:
                node=t["mlps"][str(b)]
                x[f"norm_{b}"]=node["norm"]
                x[f"projection_{b}"]=node["projection"]
                if key.startswith("margin"):
                    x[f"removed_{b}"]=margin(t["free"])-margin(node["clamp"])
                    x[f"clamp_correct_{b}"]=int(node["clamp"]["top_candidate"]==gold)
            if key.startswith("margin"):
                x["removed_joint"]=margin(t["free"])-margin(t["joint"])
                x["clamp_correct_joint"]=int(t["joint"]["top_candidate"]==gold)
            cases.append(x)
    check(len(cases)==2048 and len(geo)==32,"full panel")
    pairs=[summarize_pair([x for x in cases if x["index"]==j],geo[j],j) for j in range(32)]
    write_csv(ROOT/"dose-cases.csv",sorted(cases,key=lambda x:-len(x)))
    write_csv(ROOT/"pair-summary.csv",pairs)
    summary={}
    for label,subset in (("old",pairs[:8]),("new",pairs[8:]),("all",pairs)):
        summary[label]={k:interval([row[k] for row in subset]) for k in subset[0]
                        if k not in ("pair","index") and k not in geo[0]}
    primary={k:interval([z[k] for z in pairs[8:]],alpha=.025) for k in ("norm_over_noise","margin_attenuation")}
    holm(list(primary.values()))
    correlations=[]
    for subset,label in ((pairs,"all"),(pairs[8:],"new")):
        for k in sorted(geo[0]):
            for response in ("natural_norm","natural_abs_fixed","margin_attenuation","norm_attenuation"):
                rho=rank_correlation([z[k] for z in subset],[z[response] for z in subset])
                correlations.append(dict(panel=label,feature=k,response=response,rho=rho))
    write_csv(ROOT/"geometry-correlations.csv",correlations)
    rows=[]
    for key in sorted(expected):
        data=[x for x in cases if x["arm"]==key]
        check(len(data)==128,"per arm")
        rows.append(dict(arm=key,**{k:mean(x[k] for x in data) for k in
                                   ("write_norm","predicted","free","fixed","response","abs_reduction")},
                         **{k:sum(x[k] for x in data) for k in ("native_correct","free_correct","fixed_correct","free_tie","fixed_tie")},
                         **{f"projection_{b}":mean(x[f"projection_{b}"] for x in data) for b in LATE}))
    write_csv(ROOT/"dose-summary.csv",rows)
    freeze(ROOT/"report.json",dict(runtime=rt,parity=parity,audit=audit,primary=primary,summary=summary,
                                   passed=all(v["ci"][0]>0 and v["holm_p"]<.05 for v in primary.values())))
    files=("plan.json","prompts.json","raw/runtime.json","raw/scores.jsonl","raw/batch-audit.json",
           "dose-cases.csv","dose-summary.csv","pair-summary.csv","geometry-correlations.csv","report.json")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/f)}  {f}\n" for f in files),encoding="utf8")
    verify_sums(ROOT)


def run():
    launch(ROOT,SESSION)
    wait(ROOT,SESSION,read(STATE))
    analyze()
    require("colab","stop","-s",SESSION)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","analyze","run"))
    {"prepare":prepare,"analyze":analyze,"run":run}[parser.parse_args().action]()
