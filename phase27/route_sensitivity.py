"""Post-hoc answer-pair sensitivity of the verified route tests."""
import csv
from statistics import mean,median

from phase24.edges_report import stat
from phase24.extension_data import PAIRS
from phase24.prepare import check,verify_sums
from phase25.prepare import freeze
from .direction_routes import ROOT,ROUTES


def load(name):
    with (ROOT/name).open(encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(rows,key):
    values=[dict(original=r["original"],stratum=int(r["stratum"]),value=float(r[key])) for r in rows]
    check(len(values)==48,"full panel per route")
    kept=[r for r in values if r["stratum"] not in (3,5)]
    check(len(kept)==36,"six retained answer pairs")
    return dict(by_pair={"/".join(pair):mean(r["value"] for r in values if r["stratum"]==i)
                         for i,pair in enumerate(PAIRS)},
                all=stat(values,"value"),median=median(r["value"] for r in values),
                excluding_on_off_light_dark=stat(kept,"value"))


def main():
    parent=verify_sums(ROOT)
    branches=load("branch-cases.csv")
    paths=load("path-cases.csv")
    errors=[abs(float(r["noise_norm"])/float(r["signal_norm"])-1) for r in paths]
    out=dict(parent=parent,exploratory=True,postcast_norm_error=dict(n=len(errors),median=median(errors),
             maximum=max(errors),above_one_percent=sum(e>.01 for e in errors)))
    for route in ROUTES:
        result={}
        for cohort in ("discovery","test"):
            data=[r for r in branches if r["route"]==route and r["cohort"]==cohort]
            result[cohort]={k:summarize(data,k) for k in ("downstream","attention","mlp","interaction")}
            result[cohort]["free_fixed_flips"]=sum(x["free_correct"]!=x["fixed_correct"] for x in data)
        sites=sorted({r["component"] for r in paths if r["route"]==route})
        result["net_by_site"]={s:summarize([r for r in paths if r["route"]==route and r["component"]==s],"net")
                               for s in sites}
        out[route]=result
    freeze(ROOT/"pair-sensitivity.json",out)


if __name__=="__main__":
    main()
