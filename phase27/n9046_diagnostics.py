"""Descriptive decomposition of unit 9046's signed local response."""
import csv
import math
import numpy as np
from phase24.prepare import verify_sums,read,digest
from phase25.prepare import freeze
from phase24.edges_report import write_csv
from .n9046_report import ROOT,stats


def slope(z, dz, da):
    if dz:
        return da/dz
    # Either slope gives zero contribution if both changes are zero.
    assert da==0
    return .5*(1+math.erf(z/math.sqrt(2)))+z*math.exp(-z*z/2)/math.sqrt(2*math.pi)


def decompose(records):
    # Local effect = input sensitivity times GELU secant.
    z=np.array([float(r["z"]) for r in records])
    dz=np.array([float(r["dz"]) for r in records])
    da=np.array([float(r["da"]) for r in records])
    sensitivity=-np.array([float(r["coef"]) for r in records])*dz
    slopes=np.array([slope(*values) for values in zip(z,dz,da)])
    measured=np.array([float(r["local"]) for r in records])
    assert np.allclose(sensitivity*slopes,measured,atol=1e-7)
    u=sensitivity.reshape(-1,2)
    v=slopes.reshape(-1,2)
    input_part=(u[:,0]-u[:,1])*v.mean(1)
    gelu_part=(v[:,0]-v[:,1])*u.mean(1)
    assert np.allclose(input_part+gelu_part,(measured[::2]-measured[1::2]),atol=1e-7)
    return dict(input_and_scale=stats(input_part.reshape(-1,2).mean(1)),
                gelu_slope=stats(gelu_part.reshape(-1,2).mean(1)),
                negative_slope=[int((v[:,i]<0).sum()) for i in range(2)],
                zero_dz=int((dz==0).sum()),
                opposite_input=int((u[:,0]*u[:,1]<0).sum()),
                opposite_slope=int((v[:,0]*v[:,1]<0).sum()),
                opposite_output=int((measured[::2]*measured[1::2]<0).sum()),
                total=len(u))


def analyze():
    manifest=verify_sums(ROOT)
    with (ROOT/"cases.csv").open() as f:
        cases=list(csv.DictReader(f))
    with (ROOT/"paths.csv").open() as f:
        paths=list(csv.DictReader(f))
    out=dict(parent=manifest,all=decompose(cases),validation=decompose(cases[64:]))
    for k in ("stage","public"):
        out[k]=decompose([r for r in cases if r["panel"]==k])
    # Match the hot and cold cues within each scenario. Preserve native failures.
    details=[]
    for i in range(32):
        group=cases[i*4:i*4+4]
        details.append(dict(scenario=i,panel=group[0]["panel"],split=group[0]["split"],
                            physical=np.mean([float(x["effect"]) for x in group[::2]]),
                            social=np.mean([float(x["effect"]) for x in group[1::2]]),
                            correct=sum(int(x["correct"]) for x in group)))
    write_csv(ROOT/"scenario-effects.csv",details)
    out["subsets"]={}
    for k in ("stage","public","all_correct"):
        chosen={x["scenario"] for x in details if (x["correct"]==4 if k=="all_correct" else x["panel"]==k)}
        def paired(r,field):
            x=np.array([float(a[field]) for a in r if int(a["scenario"]) in chosen]).reshape(-1,2,2)
            return x.mean((0,1)).tolist() if len(x) else None
        out["subsets"][k]=dict(n=len(chosen),clamp=paired(cases,"effect"),
            validation_path={label:paired([r for r in paths if r["route"]==label],"isolated_removed")
                             for label in ("first","second","third","control")})
    freeze(ROOT/"diagnostics.json",out)
    (ROOT/"supplement.sha256").write_text("".join(f"{digest(ROOT/f)}  {f}\n"
        for f in ("SHA256SUMS","diagnostics.json","scenario-effects.csv")),encoding="ascii")
    print(out["all"])


if __name__=="__main__":
    analyze()
