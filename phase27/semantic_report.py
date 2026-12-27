"""Paired estimates for the semantic cue x readout alignment experiment."""
from pathlib import Path

import numpy as np

from phase24.edges_report import archive, write_csv
from phase24.prepare import check, digest, read, verify_sums
from phase25.prepare import freeze
from . import semantic_axis as design
from .runtime_parity import compare

ROOT = design.ROOT


def halfgap(test, arm, j):
    plus, minus = test["arms"]
    return (plus[arm]["scores"][j] - minus[arm]["scores"][j]) / 2


def measurements(plan, groups, raw):
    cases = []
    for g, r in zip(groups, raw, strict=True):
        check(set(r["axes"]) == set(g["rows"]) == set(r["native"]), "coverage")
        for key, tests in r["axes"].items():
            i = int(key)
            pole = g["pole"]
            aligned = i == g["context"]
            logits = r["native"][key]
            check(len(tests) == 3 and [t["fraction"] for t in tests[1:]] == plan["levels"], "arms")
            for j, t in enumerate(tests):
                check(len(t["arms"]) == 2, "signed edit")
                record = dict(block=g["block"], context=g["context"], pole=pole,
                              axis=i, pair="/".join(plan["pairs"][i]), match=int(aligned),
                              native_cue_margin=logits[pole]-logits[1-pole],
                              probe=j, fraction=t["fraction"], size=t["size"],
                              gain=t["gain"], quantization=max(
                                  abs(a["predicted"][j]-sign*plan["target"])
                                  for a,sign in zip(t["arms"],(1,-1))))
                for arm in ("fixed", "free", "b31"):
                    record[arm] = halfgap(t, arm, j)
                    margins = [a[arm]["logits"][0]-a[arm]["logits"][1] for a in t["arms"]]
                    record["actual_"+arm] = (margins[0]-margins[1])/2
                    # Same forward trajectories for all three probes. Compare at a
                    # common linear scale. No dose change for this sensitivity check.
                    record["same_"+arm] = halfgap(tests[0], arm, j)*tests[0]["gain"]/t["gain"]
                for prefix in ("", "same_", "actual_"):
                    for label, arm in (("loss", "fixed"), ("recovery", "b31")):
                        record[prefix+label] = record[prefix+arm]-record[prefix+"free"]
                cases.append(record)
    return cases


def estimate(x, indices):
    x = np.asarray(x, dtype=float)
    return dict(mean=float(x.mean()), ci95=np.quantile(x[indices].mean(axis=1), [.025,.975]).tolist(),
                positive=int((x>0).sum()), negative=int((x<0).sum()))


def contrasts(rows, field, indices):
    # Each block has two axes, two contexts per axis, two cue polarities,
    # and native plus two virtual geometries for each prompt.
    cells = np.full((16, 2, 2, 2, 3), np.nan)
    by_block = [sorted({r["axis"] for r in rows if r["block"] == b}) for b in range(16)]
    check(all(len(a) == 2 for a in by_block), "two axes per block")
    for row in rows:
        axes = by_block[row["block"]]
        idx = (row["block"], axes.index(row["axis"]), row["match"], row["pole"], row["probe"])
        check(np.isnan(cells[idx]), "duplicate cell")
        cells[idx] = row[field]
    check(np.isfinite(cells).all(), "balanced factorial panel")
    y = cells.mean(axis=3)
    native = y[:,:,:,0]
    low, high = y[:,:,:,1], y[:,:,:,2]
    geometry = (high-low).mean(axis=(1,2))
    relevance = ((high+low)[:,:,1]-(high+low)[:,:,0]).mean(axis=1)/2
    interaction = ((high-low)[:,:,1]-(high-low)[:,:,0]).mean(axis=1)
    # Bootstrap entire blocks so neither crossed contexts nor words leak.
    def magnitude(a, b):
        d = abs(a[indices].mean(axis=1))-abs(b[indices].mean(axis=1))
        return dict(mean=float(abs(a.mean())-abs(b.mean())), ci95=np.quantile(d,[.025,.975]).tolist())
    e = lambda v: estimate(v, indices)
    gabs = abs(high-low).mean(axis=(1,2))
    sabs = abs(y[:,:,1,1:]-y[:,:,0,1:]).mean(axis=(1,2))
    return dict(cell_means=y.mean(axis=(0,1)).tolist(), geometry=e(geometry), context=e(relevance),
                interaction=e(interaction), native_context=e((native[:,:,1]-native[:,:,0]).mean(axis=1)),
                abs_mean_difference=magnitude(geometry, relevance),
                abs_block_difference=e(abs(geometry)-abs(relevance)),
                mean_abs_geometry=e(gabs), mean_abs_context=e(sabs), mean_abs_difference=e(gabs-sabs))


def single_cue_check(plan, groups, rows):
    """Hold the sentence and token positions fixed apart from one cue token."""
    prompts = read(ROOT/"prompts.json")
    items = []
    for axis in range(len(plan["pairs"])):
        related = sorted((g for g in groups if g["context"] == axis), key=lambda g:g["pole"])
        ids = [prompts[g["rows"][str(axis)]]["input_ids"] for g in related]
        if len(ids[0]) != len(ids[1]) or sum(a!=b for a,b in zip(*ids)) != 1:
            continue
        s = [r for r in rows if r["match"] and r["axis"] == axis]
        field = lambda k, j: [r[k] for r in s if r["probe"] == j]
        items.append(dict(pair="/".join(plan["pairs"][axis]),
                          native_move=sum(field("native_cue_margin",0)),
                          both_correct=int(min(field("native_cue_margin",0))>0),
                          abs_cue=abs(np.diff(field("loss",0)).item()),
                          abs_rotation=float(np.mean(abs(np.subtract(field("loss",2),field("loss",1))))),
                          abs_cue_b31=abs(np.diff(field("recovery",0)).item()),
                          abs_rotation_b31=float(np.mean(abs(np.subtract(field("recovery",2),field("recovery",1)))))))
        # Compare row and column contrasts on exactly the same four cells.
        for name in ("loss", "recovery", "same_loss", "same_recovery"):
            matrix = np.array([field(name,j) for j in (1,2)])
            check(matrix.shape == (2,2), "one-token crossover")
            items[-1]["cue_"+name] = float(abs(matrix[:,1]-matrix[:,0]).mean())
            items[-1]["rotation_"+name] = float(abs(matrix[1]-matrix[0]).mean())
    write_csv(ROOT/"one-token.csv",items)
    results = {key:float(np.mean([r[key] for r in items])) for key in items[0] if key!="pair"}
    indices = np.random.default_rng(126).integers(0,len(items),(30000,len(items)))
    for name in ("loss","recovery","same_loss","same_recovery"):
        results["difference_"+name] = estimate([r["rotation_"+name]-r["cue_"+name] for r in items], indices)
    return dict(count=len(items), **results)


def analyze():
    plan, rt, raw = archive(ROOT)
    n = plan["parity_groups"]
    check(plan["design_sha"] == digest(Path(design.__file__)), "frozen design")
    check(plan["parent"] == verify_sums(design.damping.ROOT), "parent identity")
    check(len(raw) == rt["groups"] == len(plan["groups"]) == n+64, "complete panel")
    check([r["index"] for r in raw] == list(range(n+64)), "ordered cases")
    audit = read(ROOT/"raw/batch-audit.json")
    parity = compare(plan["groups"][:n], raw[:n], rt["gpu"])
    check(parity["passed"] and audit == dict(contexts=64, shams=128), "controls")
    rows = measurements(plan, plan["groups"][n:], raw[n:])
    check(len(rows) == 384, "paired trajectories")
    checks = dict(max_prediction_error=max(r["quantization"] for r in rows),
                  max_fixed_error=max(abs(r["fixed"]-plan["target"]) for r in rows))
    check(checks["max_prediction_error"] < .005, "head edit size")
    cluster = np.random.default_rng(272612).integers(0, 16, (30000,16))
    metrics = {k:contrasts(rows,k,cluster) for k in ("loss","recovery","same_loss","same_recovery","fixed","size")}
    base = [r for r in rows if r["probe"] == 0]
    checks["max_native_halfgap_rounding"] = max(abs(r[a]-r["actual_"+a]) for r in base
                                                 for a in ("fixed","free","b31"))
    check(checks["max_native_halfgap_rounding"] < .02, "normalized residual vs actual logits")
    for field in ("loss","recovery"):
        values = np.zeros(16)
        for r in base:
            values[r["block"]] += (2*r["match"]-1)*r["actual_"+field]/4
        checks["actual_context_"+field] = estimate(values,cluster)
    cue = np.zeros((16,2))
    for r in base:
        cue[r["block"],r["match"]] += r["native_cue_margin"]/4
    valid = [r for r in base if r["match"]]
    both = [i for i in range(32) if all(r["native_cue_margin"]>0 for r in valid if r["axis"]==i)]
    behavior = dict(correct=sum(r["native_cue_margin"]>0 for r in valid), total=len(valid),
                    ties=sum(r["native_cue_margin"]==0 for r in valid), both=both,
                    matched=estimate(cue[:,1],cluster), unrelated=estimate(cue[:,0],cluster),
                    specificity=estimate(cue[:,1]-cue[:,0],cluster))
    single = single_cue_check(plan, plan["groups"][n:], rows)
    summary = dict(parity=parity,audit=audit,checks=checks,behavior=behavior,metrics=metrics,single=single)
    # Keep the first locked report intact when adding the one-token crossover.
    extra = {k:single.pop(k) for k in list(single) if k.startswith(("cue_", "rotation_", "difference_"))}
    freeze(ROOT/"one-token-crossed.json",extra)
    freeze(ROOT/"report.json",summary)
    write_csv(ROOT/"axis-cases.csv",rows)
    files = ("plan.json","prompts.json","raw/runtime.json","raw/scores.jsonl","raw/batch-audit.json",
             "axis-cases.csv","one-token.csv","one-token-crossed.json","report.json","ids.json","fractions.json",
             "transfer.csv","transfer.json")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/f)}  {f}\n" for f in files),encoding="ascii")
    verify_sums(ROOT)
    print(behavior,checks)
    for key,stats in metrics.items():
        print(key, stats["cell_means"], stats["geometry"], stats["context"], stats["abs_mean_difference"])


if __name__ == "__main__":
    analyze()

