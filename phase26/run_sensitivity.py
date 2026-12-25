"""Run the 26B descriptive sensitivity pilot on archived technical originals."""
import argparse
import json
from pathlib import Path
from statistics import mean

from phase24.edges_report import archive, write_csv
from phase24.prepare import check, digest, package, read, verify_sums
from phase25.prepare import freeze
from .integrity import ROOT as INTEGRITY, scorer as integrity_scorer

ROOT = INTEGRITY.parent / "r26-1"
TITLE = "Phase 26 R26-1 Sensitivity"
REF = "khangkxcp/phase-26-r26-1-sensitivity"
DOSES = (-.25, .25, 1.)
ROUTES = ("cue", "query_S18", *(f"query_S{i}" for i in range(26, 33)), "S19_full", "S19_direct",
          "S19_remainder", "B18H21_head", "B18H21_Q")


def scorer():
    old = integrity_scorer()
    helpers = Path(__file__).with_name("vjp_gpu.py").read_text(encoding="utf8")
    old = old.replace("def main():", helpers + "\n\ndef main():")
    start = old.index("    max_drift=0.", old.index("def main():"))
    end = old.index("    audit=", start)
    script = old[:start] + """
    with sdpa_kernel(SDPBackend.MATH),(output/"scores.jsonl").open("w") as stream:
        for index,group in enumerate(plan["groups"]):
            with torch.no_grad():
                captures={side:capture_boundaries(model,rows[arm["row"]],[9])
                          for side,arm in group["arms"].items()}
            results={}
            for side,other in (("X","Y"),("Y","X")):
                arm=group["arms"][side]
                ref,native=captures[side]
                results[side]=sensitivity_trial(model,ref,captures[other][0],native,arm,
                                                rows[arm["row"]]["candidates"],plan["doses"])
            print(json.dumps(dict(index=index,original=group["original"],arms=results),allow_nan=False),file=stream)
            stream.flush()
            print(f"Verified {index+1}/{len(plan['groups'])} Phase 26 sensitivity originals",flush=True)
""" + old[end:].replace(", drift=max_drift)", ")")
    compile(script, "score.py", "exec")
    return script


def prepare():
    source = verify_sums(INTEGRITY)
    check(read(INTEGRITY / "report.json")["passed"], "26A prerequisite")
    old = read(INTEGRITY / "plan.json")
    previous = read(INTEGRITY / "prompts.json")
    groups, rows = [], []
    # One archived original per stratum, four per condition and wording.
    for group in old["groups"]:
        if (group["mode"] == "conflict") != (group["stratum"] < 4):
            continue
        arms = {}
        for side, arm in group["arms"].items():
            arms[side] = dict(arm, row=len(rows))
            rows.append(previous[arm["row"]])
        groups.append(dict(group, arms=arms))
    check(len(groups) == 8 and sum(g["alternate"] for g in groups) == 4, "locked pilot balance")
    plan = {k: old[k] for k in ("repo", "commit", "revision", "weights_sha256", "tokenizer")}
    plan.update(stage="26B archived sensitivity pilot", source_archive=source, groups=groups,
                doses=DOSES, routes=ROUTES, analysis_sha256=digest(Path(__file__)))
    package(ROOT, rows, plan, scorer(), TITLE)
    freeze(ROOT / "manifest.json", dict(source_archive=source, groups=groups,
                                      prompt_hashes=[p["prompt_hash"] for p in rows]))


def analyze():
    plan, runtime, rows = archive(ROOT)
    check(plan["analysis_sha256"] == digest(Path(__file__)), "frozen analysis")
    check(len(rows) == runtime["groups"] == len(plan["groups"]) == 8, "complete roster")
    cases = []
    step = plan["doses"][1]
    for i, (record, group) in enumerate(zip(rows, plan["groups"])):
        check(record["index"] == i and record["original"] == group["original"]
              and set(record["arms"]) == {"X", "Y"}, "score identity")
        for side, routes in record["arms"].items():
            check(set(routes) == set(plan["routes"]), "all frozen routes")
            for name, route in routes.items():
                low, high, full = (route["doses"][str(a)] for a in plan["doses"])
                finite = (high["exact"] - low["exact"]) / (2 * step)
                predicted = (high["realized"] - low["realized"]) / (2 * step)
                cases.append(dict(original=group["original"], mode=group["mode"], alternate=group["alternate"],
                                  side=side, route=name, boundary=route["boundary"], margin=route["margin"],
                                  norm=route["norm"], gradient_norm=route["sensitivity"], cosine=route["cosine"],
                                  vjp=route["derivative"], finite_slope=finite, vjp_realized_slope=predicted,
                                  full_effect=full["exact"], full_prediction=full["realized"],
                                  local_lens_slope=route.get("local_lens_slope")))
    write_csv(ROOT / "directional-effects.csv", cases)
    summary = {}
    for name in plan["routes"]:
        cohort = [r for r in cases if r["route"] == name]
        signs = [(r["full_effect"] > 0) == (r["full_prediction"] > 0)
                 for r in cohort if r["full_effect"] and r["full_prediction"]]
        lens = [abs(r["local_lens_slope"]) for r in cohort if r["local_lens_slope"] is not None]
        summary[name] = dict(
            directions=len(cohort), mean_vjp=mean(r["vjp"] for r in cohort),
            mean_full_effect=mean(r["full_effect"] for r in cohort),
            local_slope_mae=mean(abs(r["finite_slope"]-r["vjp_realized_slope"]) for r in cohort),
            full_dose_mae=mean(abs(r["full_effect"]-r["full_prediction"]) for r in cohort),
            full_sign_agreement=mean(signs) if signs else None, sign_denominator=len(signs),
            mean_norm=mean(r["norm"] for r in cohort),
            mean_abs_local_lens_slope=mean(lens) if lens else None,
        )
    freeze(ROOT / "report.json", dict(originals=8, prompt_directions=16, cases=len(cases),
                                     stage=plan["stage"], runtime=runtime, summary=summary))
    files = ("plan.json", "prompts.json", "manifest.json", "raw/runtime.json", "raw/scores.jsonl",
             "directional-effects.csv", "report.json")
    (ROOT / "SHA256SUMS").write_text("".join(f"{digest(ROOT / name)}  {name}\n" for name in files),
                                    encoding="utf8")
    verify_sums(ROOT)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "analyze"))
    {"prepare": prepare, "analyze": analyze}[parser.parse_args().action]()
