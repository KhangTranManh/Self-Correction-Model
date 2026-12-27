"""Secondary checks for realized dose, sign effects and initial candidate choice."""
from collections import defaultdict
import csv
from statistics import mean, median
from phase24.prepare import check,verify_sums
from phase25.prepare import freeze
from .damping import ROOT,interval,MATCHED,LATE


def paired_mean(rows,metric):
    groups=defaultdict(list)
    for row in rows:
        groups[row["pair"]].append(row[metric])
    return interval([mean(x) for x in groups.values()]) if groups else None


def summarize(data,kind):
    cells=[]
    for k in data.values():
        pos,neg=k[kind+"_pos"],k[kind+"_neg"]
        assert pos["pair"]==neg["pair"]
        f=float(pos["native"])
        status="correct" if f>0 else "wrong" if f<0 else "tie"
        row=dict(pair=pos["pair"],status=status)
        for name,z in (("pos",pos),("neg",neg)):
            for metric in ("response","fixed","free","signed_norm","write_norm","predicted","abs_reduction"):
                row[name+"_"+metric]=float(z[metric])
            x=row[name+"_fixed"]
            y=row[name+"_free"]
            row[name+"_smaller"]=int(abs(y)<abs(x))
            row[name+"_larger"]=int(abs(y)>abs(x))
            row[name+"_crossed_zero"]=int(x*y<0)
            row[name+"_absolute_response"]=abs(y-x)
            row[name+"_fixed_correct"]=int(z["fixed_correct"])
            row[name+"_free_correct"]=int(z["free_correct"])
            row[name+"_fixed_tie"]=int(z["fixed_tie"])
            row[name+"_free_tie"]=int(z["free_tie"])
        row["attenuation"]=(row["neg_response"]-row["pos_response"])/2
        row["even"]=(row["neg_response"]+row["pos_response"])/2
        row["abs_reduction"]=(row["neg_abs_reduction"]+row["pos_abs_reduction"])/2
        row["both_smaller"]=int(row["pos_smaller"] and row["neg_smaller"])
        cells.append(row)
    res={"count":len(cells),"both_smaller":sum(x["both_smaller"] for x in cells)}
    for sign in ("pos","neg"):
        p=sign+"_"
        out={k:mean(x[p+k] for x in cells) for k in ("fixed","free","response","absolute_response",
                                                   "signed_norm","write_norm","predicted","abs_reduction")}
        out.update({k:sum(x[p+k] for x in cells) for k in ("smaller","larger","crossed_zero","free_correct",
                                                         "fixed_correct","fixed_tie","free_tie")})
        out["response_interval"]=paired_mean(cells,p+"response")
        if kind=="margin":
            target=.25 if sign=="pos" else -.25
            errors=[abs(x[p+"fixed"]-target) for x in cells]
            out.update(realized_mae=mean(errors),realized_max=max(errors),
                       target_sign_failures=sum(x[p+"fixed"]*target<=0 for x in cells))
        if kind in ("norm","noise"):
            out["max_norm_error"]=max(abs(x[p+"write_norm"]-1) for x in cells)
            out["max_readout_leakage"]=max(abs(x[p+"predicted"]) for x in cells) if kind=="noise" else None
        res[sign]=out
    for metric in ("attenuation","even","abs_reduction"):
        res[metric]=paired_mean(cells,metric)
    for status in ("correct","wrong","tie"):
        subset=[x for x in cells if x["status"]==status]
        res[status]=dict(n=len(subset),pairs=len({x["pair"] for x in subset}),
                         **{k:paired_mean(subset,k) for k in ("attenuation","even")})
    by_pair=defaultdict(lambda:defaultdict(list))
    for x in cells:
        by_pair[x["pair"]][x["status"]].append(x)
    mixed=[groups for groups in by_pair.values() if groups["correct"] and groups["wrong"]]
    res["mixed_pairs"]=len(mixed)
    for metric in ("attenuation","even"):
        contrast=[mean(x[metric] for x in pair["wrong"])-mean(x[metric] for x in pair["correct"]) for pair in mixed]
        res["wrong_minus_correct_"+metric]=interval(contrast) if contrast else None
    return res


def main():
    parent=verify_sums(ROOT)
    with (ROOT/"dose-cases.csv").open(encoding="utf8",newline="") as stream:
        cases=list(csv.DictReader(stream))
    groups=defaultdict(dict)
    for row in cases:
        groups[row["original"]][row["arm"]]=row
    check(len(groups)==128 and all(len(x)==16 for x in groups.values()),"complete treatment grid")
    out=dict(parent=parent,exploratory=True)
    for label in ("new","old","all"):
        selected={k:v for k,v in groups.items() if label=="all" or (int(v["margin_pos"]["index"])>=8)==(label=="new")}
        out[label]={kind:summarize(selected,kind) for kind in MATCHED}
        out[label]["native_correct"]=sum(int(v["margin_pos"]["native_correct"]) for v in selected.values())
        out[label]["mlp"]={}
        for b in (*LATE,"joint"):
            key="clamp_correct_"+str(b)
            out[label]["mlp"][str(b)]={s:sum(int(x["margin_"+s][key]) for x in selected.values())
                                      for s in ("pos","neg")}
        out[label]["median_natural_norm"]=median(float(v["natural_1"]["write_norm"]) for v in selected.values())
    freeze(ROOT/"dose-checks.json",out)


if __name__=="__main__":
    main()
