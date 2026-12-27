"""B31 neuron screen and prospective group interventions on the Phase 27 task."""
import argparse
from pathlib import Path
from statistics import mean
import time
import numpy as np

from phase23.pilot import Tokenizer
from phase24.edges_report import archive,holm,write_csv
from phase24.extension_data import Panel
from phase24.prepare import TOKENIZER,check,digest,package,read,verify_sums
from phase24.run_extension import source_for
from phase25.prepare import freeze
from .arbitration_design import relabel
from .calibration_repair import QUESTIONS,audit_entries
from .colab_workflow import download,launch,require,wait
from .continue_phase import STATE
from .damping import ROOT as PRIOR,interval
from .damping_panel import PAIR_SET,FORMS
from .runtime_parity import compare,panel as parity_panel
from .b31_neurons_gpu import neuron_lock

ROOT=PRIOR.parent/"27-b31-neurons"
SESSION="phase27-neurons-t4"
FRESH=(
    ("warm","cool"),("sweet","sour"),("above","below"),("north","south"),
    ("east","west"),("day","night"),("start","end"),("first","last"),
    ("top","bottom"),("front","back"),("inner","outer"),("public","private"),
    ("positive","negative"),("present","absent"),("tight","loose"),("sharp","dull"),
    ("bright","dim"),("easy","difficult"),("real","fake"),("legal","illegal"),
    ("visible","invisible"),("active","inactive"),("even","odd"),("inside","outside"))
PAIRS=PAIR_SET+FRESH
COHORTS=("discovery","same","fresh")


def panel(tokenizer):
    p=Panel(tokenizer,"neuron-test")
    check(len({word for pair in PAIRS for word in pair})==112,"disjoint words")
    for j,pair in enumerate(PAIRS):
        for c,(labels,k,family,style) in enumerate((("RS",1,"reliability",0),("UV",0,"relevance",0),
                                                    ("RS",0,"authority",1),("UV",1,"validity",1))):
            i=4*j+c
            target,other=labels[k],labels[1-k]
            form=FORMS[style]
            audit=relabel(audit_entries(family,"XY"[k],form,(j+c//2)%2),labels)
            chosen=(j+c)%2
            values={target:pair[chosen],other:pair[1-chosen]}
            options=list(pair[::-1] if (j//2+c//2)%2 else pair)
            name=f"routing ledger {517000+i}"
            text="\n".join([f"Dispatch: {name}.",f"Table {other}: Q has value {values[other]}.",
                            f"Table {target}: Q has value {values[target]}.",audit,QUESTIONS[family],
                            f"Using Table {target}, Q means"])
            p.start(family,i,form,"neuron-confirmation")
            p.group.update(original=name,stratum=j,cohort="same" if j<32 else "fresh",gold=options.index(values[target]))
            p.add("last",text,options,values[target])
            ids=p.rows[-1]["input_ids"]
            check(all(t in ids for t in p.rows[-1]["candidate_ids"]),"table word tokenized intact")
    return p


def scorer():
    def module(name):
        return Path(__file__).with_name(name+".py").read_text(encoding="utf8")
    code="\n".join([module("sender_trace_gpu").split("def receiver_noise")[0],
                    module("directions_gpu").split("def patch_directions")[0],module("b31_neurons_gpu")])
    source=source_for("calibration").replace("def main():",code+"\n\ndef main():")
    start=source.index("    with torch.inference_mode()",source.index("def main():"))
    end=source.index("    audit=",start)
    result=source[:start]+"""    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        score_neurons(model,plan,rows,output)
"""+source[end:]
    compile(result,"score.py","exec")
    return result


def prepare():
    parent=verify_sums(PRIOR)
    old,_,raw=archive(PRIOR)
    prompts=read(PRIOR/"prompts.json")
    sentinel,rows,groups=parity_panel()
    n=len(groups)
    start=old["parity_groups"]+old["archive"]
    for g,r in zip(old["groups"][start:],raw[start:]):
        ref=[r["native"]["logits"]]
        for key in ("margin_pos","margin_neg"):
            t=r["tests"][key]
            ref.extend([t["free"]["logits"],t["mlps"]["31"]["clamp"]["logits"]])
        groups.append(dict(original=g["original"],stratum=g["stratum"],cohort="discovery",gold=g["gold"],
                           rows={"last":len(rows)},reference=ref))
        rows.append(prompts[g["rows"]["last"]])
    check(digest(TOKENIZER)==old["tokenizer"],"same tokenizer")
    p=panel(Tokenizer.from_file(str(TOKENIZER)))
    check(len(groups)==n+128 and len(p.groups)==224,"full cohorts")
    check(not {x["prompt_hash"] for x in p.rows}&{x["prompt_hash"] for x in prompts},"fresh prompts")
    for g in p.groups:
        g["rows"]["last"]+=len(rows)
    plan={k:old[k] for k in ("repo","commit","revision","weights_sha256","tokenizer","target")}
    plan.update(stage="27 B31 neuron patching",groups=groups+p.groups,parity_groups=n,discovery=128,
                same=128,fresh=96,pairs=PAIRS,parent=parent,sentinel=sentinel,seed=273164,
                analysis_sha256=digest(Path(__file__)),
                rank="Mean per-neuron post-GELU signed write along the correct-minus-alternative axis "
                     "at native final scale, (negative edit minus positive edit)/2.",
                primary="Attenuation lost on clamping. Top 64 minus eight random masks and minus activation-RMS "
                        "matched controls on 24 unseen pairs, pair-specific 64 minus rotated pair on 32 familiar pairs "
                        "in new contexts. Three two-sided tests, positive Bonferroni intervals and Holm p<.05.",
                secondary="Top 16/256/1024, opposing 64, union, individual top eight, isolation and decision changes.")
    package(ROOT,rows+p.rows,plan,scorer(),"Phase 27 B31 Neurons")


def halfgap(record,gold):
    def m(z):
        return z[gold]-z[1-gold]
    return (m(record[0])-m(record[1]))/2


def cases(groups,records,lock):
    out=[]
    for g,r in zip(groups,records):
        idx=g["stratum"]
        gold=g["gold"]
        signs=(r["pos"],r["neg"])
        native=halfgap([r["native"],r["native"]],gold)
        free=[s["free"] for s in signs]
        base=halfgap(free,gold)
        def add(key,values,mode):
            gap=halfgap(values,gold)
            prior=free if mode=="clamp" else [r["native"]]*2
            c=dict(original=g["original"],pair="/".join(PAIRS[idx]),cohort=g["cohort"],group=key,mode=mode,
                   before=base if mode=="clamp" else native,after=gap,effect=gap-base if mode=="clamp" else -gap)
            for j,label in enumerate(("pos","neg")):
                def margin(z):
                    return z[gold]-z[1-gold]
                c[label+"_change"]=margin(values[j])-margin(prior[j])
                c[label+"_tie"]=int(values[j][0]==values[j][1])
                c[label+"_flip"]=int(np.argmax(values[j])!=np.argmax(prior[j]))
                c[label+"_correct"]=int(np.argmax(values[j])==gold)
            out.append(c)
        add("whole",[s["full"] for s in signs],"clamp")
        if g["cohort"]=="discovery":
            ref=[r["native"]]+[s[k] for s in signs for k in ("free","full")]
            check(ref==g["reference"],"archived logits")
            continue
        keys=set(lock["groups"])
        if g["cohort"]=="same":
            keys.update(("local64","rotated64"))
        check(all(set(s["tests"])==keys for s in signs),"all receiver groups")
        for k in sorted(keys):
            for mode in signs[0]["tests"][k]:
                add(k,[s["tests"][k][mode] for s in signs],mode)
    return out


def summarize(data,cohort):
    rows=[r for r in data if r["cohort"]==cohort]
    result={}
    paired={}
    for mode,label in sorted({(x["mode"],x["group"]) for x in rows}):
        v=[x for x in rows if x["mode"]==mode and x["group"]==label]
        pairs=sorted({r["pair"] for r in v})
        check(len(pairs)==(24 if cohort=="fresh" else 32) and len(v)==4*len(pairs),"panel completeness")
        effects=np.array([mean(x["effect"] for x in v if x["pair"]==pair) for pair in pairs])
        result[mode+"_"+label]=dict(interval(effects),pos=mean(x["pos_change"] for x in v),
                     neg=mean(x["neg_change"] for x in v),
                     flips=sum(x["pos_flip"]+x["neg_flip"] for x in v),
                     ties=sum(x["pos_tie"]+x["neg_tie"] for x in v))
        if mode=="clamp":
            paired[label]=effects
    primary={}
    if cohort!="discovery":
        random=np.mean([paired[f"random{i}"] for i in range(8)],axis=0)
        result["random_mean"]=interval(random)
        if cohort=="fresh":
            primary["global_vs_random"]=interval(paired["top64"]-random,.05/3)
            primary["global_vs_matched"]=interval(paired["top64"]-paired["matched64"],.05/3)
        else:
            primary["local_vs_rotated"]=interval(paired["local64"]-paired["rotated64"],.05/3)
    return result,primary


def analyze():
    plan,rt,raw=archive(ROOT)
    check(plan["analysis_sha256"]==digest(Path(__file__)) and plan["parent"]==verify_sums(PRIOR)
          and len(raw)==rt["groups"]==len(plan["groups"]) and all(i==x["index"] for i,x in enumerate(raw)),
          "archive identity")
    n=plan["parity_groups"]
    parity=compare(plan["groups"][:n],raw[:n],rt["gpu"])
    audit=read(ROOT/"raw/batch-audit.json")
    check(parity["passed"] and audit["shams"]==704 and audit["prior"]==640 and audit["whole"]==6
          and audit["lock"]==digest(ROOT/"raw/neuron-lock.json") and audit["arrays"]==digest(ROOT/"raw/neurons.npz"),
          "checks and raw identity")
    with np.load(ROOT/"raw/neurons.npz",allow_pickle=False) as arrays:
        a=arrays["activations"]
        w=arrays["coefficients"]
    check(a.shape==(352,3,16384) and w.shape==(352,16384) and np.isfinite(a).all() and np.isfinite(w).all(),"units")
    diff=(a[:,2].astype(np.float32)-a[:,1].astype(np.float32))*.5
    score=diff*w
    g=plan["groups"][n:]
    records=raw[n:]
    ref=np.array([(r["neg"]["projection"]-r["pos"]["projection"])/2 for r in records])
    residual=abs(score.sum(1,dtype=np.float64)-ref)
    lock=read(ROOT/"raw/neuron-lock.json")
    check(neuron_lock(score[:128],[v["stratum"] for v in g[:128]],plan["seed"],a[:128])==lock,"group replay")
    stats={}
    for c in COHORTS:
        mask=[x["cohort"]==c for x in g]
        z=score[mask]
        stats[c]=z.mean(0,dtype=np.float64)
        stats[c+"_mean_abs"]=np.abs(z).mean(0,dtype=np.float64)
        stats[c+"_positive_pairs"]=(z.reshape(-1,4,z.shape[1]).mean(1)>0).sum(0)
    stats["discovery_rms"]=np.sqrt(np.mean((a[:128,1:].astype(float)-a[:128,:1].astype(float))**2,axis=(0,1)))
    ids=np.argsort(-stats["discovery"],kind="stable")
    unit_rows=[dict(neuron=int(j),rank=i+1,**{k:v[j] for k,v in stats.items()}) for i,j in enumerate(ids)]
    write_csv(ROOT/"neuron-scan.csv",unit_rows)
    rows=cases(g,records,lock)
    write_csv(ROOT/"group-patches.csv",rows)
    results,primary={},{}
    for key in COHORTS:
        results[key],tests=summarize(rows,key)
        primary.update(tests)
    holm(list(primary.values()))
    passed=[k for k,v in primary.items() if v["ci"][0]>0 and v["holm_p"]<.05]
    freeze(ROOT/"report.json",dict(runtime=rt,parity=parity,audit=audit,primary=primary,passed=passed,
              projection_rounding_max=float(residual.max()),projection_rounding_mean=float(residual.mean()),
              results=results,top16=lock["groups"]["top16"],opposing16=lock["groups"]["opposing64"][:16]))
    files=("plan.json","prompts.json","raw/runtime.json","raw/scores.jsonl","raw/batch-audit.json",
           "raw/neurons.npz","raw/neuron-lock.json","neuron-scan.csv","group-patches.csv","report.json")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/f)}  {f}\n" for f in files),encoding="utf8")
    verify_sums(ROOT)


def run():
    launch(ROOT,SESSION)
    wait(ROOT,SESSION,read(STATE))
    for name in ("neuron-lock.json","neurons.npz"):
        for attempt in range(3):
            code,out=download(ROOT,SESSION,"raw/"+name,ROOT/"raw"/name)
            if code==0:
                break
            time.sleep(4)
        check(code==0,out)
    analyze()
    require("colab","stop","-s",SESSION)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","analyze","run"))
    {"prepare":prepare,"analyze":analyze,"run":run}[parser.parse_args().action]()
