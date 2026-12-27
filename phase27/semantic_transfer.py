"""Predict archived table attenuation from one fixed geometric feature."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path("outputs/phase27/saa/27-semantics-geometry")
NEURONS = ROOT.parent/"27-b31-neurons"
PRIOR = ROOT.parent/"27-damping"


def candidate_ids():
    prompts = json.loads((NEURONS/"prompts.json").read_text())
    plan = json.loads((NEURONS/"plan.json").read_text())
    ids = {}
    for g in plan["groups"][plan["parity_groups"]:]:
        p = prompts[g["rows"]["last"]]
        for w, token in zip(p["candidate_order"], p["candidate_ids"]):
            assert ids.setdefault(w,token)==token
    out = [[ids[w] for w in pair] for pair in plan["pairs"]]
    assert len(set(ids.values()))==112 and len(out)==56
    return out


def prediction(x, y):
    # Only the first 32 pair means enter the regression. Assess on the other 24.
    slope, intercept = np.polyfit(x[:32], y[:32], 1)
    pred = intercept + slope*x[32:]
    obs = y[32:]
    residual = (pred-obs)**2
    baseline = (y[:32].mean()-obs)**2
    draws = np.random.default_rng(272614).integers(0,24,size=(20000,24))
    contrast = (baseline-residual)[draws].mean(1)
    return dict(slope=float(slope),intercept=float(intercept),
                rho=float(spearmanr(x[32:],obs).statistic),
                rmse=float(np.sqrt(residual.mean())), baseline_rmse=float(np.sqrt(baseline.mean())),
                reduction_vs_constant=float(1-residual.mean()/baseline.mean()),
                mse_advantage_ci95=np.quantile(contrast,[.025,.975]).tolist(),
                r2=float(1-residual.mean()/obs.var())), pred


def main():
    from phase24.prepare import verify_sums
    from phase24.edges_report import write_csv
    from phase25.prepare import freeze
    parent = verify_sums(NEURONS)
    verify_sums(PRIOR)
    assert candidate_ids()==json.loads((ROOT/"ids.json").read_text())
    x = np.array(json.loads((ROOT/"fractions.json").read_text()))
    pairs = ["/".join(p) for p in json.loads((NEURONS/"plan.json").read_text())["pairs"]]
    with (PRIOR/"pair-summary.csv").open() as f:
        reference = {r["pair"]:float(r["b18h21_readout_proj_norm_fraction"]) for r in csv.DictReader(f)}
    err = max(abs(x[i]-reference[p]) for i,p in enumerate(pairs[:32]))
    assert err<1e-7 and x.shape==(56,) and np.isfinite(x).all()
    with (NEURONS/"group-patches.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["group"]=="whole" and r["cohort"] in ("same","fresh")]
    data = []
    for i,pair in enumerate(pairs):
        s = [r for r in rows if r["pair"]==pair]
        assert len(s)==4 and all(r["cohort"]==("same" if i<32 else "fresh") for r in s)
        data.append(dict(pair=pair,cohort=s[0]["cohort"],fraction=x[i],
                         loss=.25-np.mean([float(r["before"]) for r in s]),
                         recovery=np.mean([float(r["effect"]) for r in s])))
    out = dict(parent=parent, max_error=float(err))
    for field in ("loss","recovery"):
        out[field],pred = prediction(x, np.array([r[field] for r in data]))
        for i,r in enumerate(data):
            r["predicted_"+field] = "" if i<32 else pred[i-32]
    write_csv(ROOT/"transfer.csv",data)
    freeze(ROOT/"transfer.json",out)
    print(out)


if __name__=="__main__":
    main()
