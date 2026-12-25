"""Package and report the Phase 26C S19 propagation replay."""
import argparse
import json
from pathlib import Path
from statistics import mean

from phase24.edges_report import archive, write_csv
from phase24.prepare import check, digest, package, read, verify_sums
from phase25.prepare import freeze
from .run_sensitivity import ROOT as SENSITIVITY, scorer as sensitivity_scorer

ROOT = SENSITIVITY.parent / "r26-2"
TITLE = "Phase 26 R26-2 Propagation"
REF = "khangkxcp/phase-26-r26-2-propagation"
ROUTES = ("full", "direct", "remainder")
DOSES = (.25, 1.)
DOC = Path(__file__).with_name("README.md")
START = "<!-- phase26-propagation:start -->"
END = "<!-- phase26-propagation:end -->"


def scorer():
    old = sensitivity_scorer()
    helpers = Path(__file__).with_name("propagation_gpu.py").read_text(encoding="utf8")
    old = old.replace("def main():", helpers + "\n\ndef main():")
    start = old.index("    with sdpa_kernel", old.index("def main():"))
    end = old.index("    audit=", start)
    return old[:start] + """
    with sdpa_kernel(SDPBackend.MATH),torch.no_grad():
        cached=[{side:capture_boundaries(model,rows[arm["row"]],[9])
                 for side,arm in group["arms"].items()} for group in plan["groups"]]
    for layer in model.gpt_neox.layers[:9]:
        layer.to("cpu")
    torch.cuda.empty_cache()
    free,_=torch.cuda.mem_get_info()
    print(f"Captured S9 and offloaded B1-B9; {free/(1024**3):.2f} GiB GPU memory available",flush=True)
    with sdpa_kernel(SDPBackend.MATH),(output/"scores.jsonl").open("w") as stream:
        for index,(group,captures) in enumerate(zip(plan["groups"],cached)):
            results={}
            for side,other in (("X","Y"),("Y","X")):
                arm=group["arms"][side]
                ref,native=captures[side]
                results[side]=propagation_trial(model,ref,captures[other][0],native,arm,
                                                rows[arm["row"]]["candidates"],plan["doses"])
            print(json.dumps(dict(index=index,original=group["original"],arms=results),allow_nan=False),file=stream)
            stream.flush()
            print(f"Verified {index+1}/{len(plan['groups'])} Phase 26 propagation originals",flush=True)
""" + old[end:]


def prepare():
    source = verify_sums(SENSITIVITY)
    old, _, raw = archive(SENSITIVITY)
    rows = read(SENSITIVITY / "prompts.json")
    groups = old["groups"]
    check(len(groups) == len(raw) == 8 and len(rows) == 16, "26B cohort")
    for group, record in zip(groups, raw):
        check(group["original"] == record["original"], "source roster alignment")
        for side, arm in group["arms"].items():
            arm["s19"] = {r: record["arms"][side]["S19_"+r] for r in ROUTES}
    plan = {k: old[k] for k in ("repo", "commit", "revision", "weights_sha256", "tokenizer")}
    plan.update(stage="26C archived S19 propagation", source_archive=source, groups=groups,
                doses=DOSES, routes=ROUTES, derivative_dtype="float32", analysis_sha256=digest(Path(__file__)))
    code = scorer()
    compile(code, "score.py", "exec")
    package(ROOT, rows, plan, code, TITLE)
    freeze(ROOT / "manifest.json", dict(source_archive=source, groups=groups,
                                      prompt_hashes=[p["prompt_hash"] for p in rows]))


def analyze():
    plan, runtime, raw = archive(ROOT)
    check(plan["analysis_sha256"] == digest(Path(__file__)), "frozen analysis")
    check(len(raw) == runtime["groups"] == len(plan["groups"]) == 8, "complete cohort")
    rows = []
    for i, (group, record) in enumerate(zip(plan["groups"], raw)):
        check(record["index"] == i and record["original"] == group["original"]
              and set(record["arms"]) == {"X", "Y"}, "score identity")
        for side, paths in record["arms"].items():
            check(set(paths) == set(ROUTES), "route coverage")
            for route, path in paths.items():
                check(set(path["doses"]) == set(map(str, DOSES)), "dose coverage")
                for dose, items in path["doses"].items():
                    check([r["state"] for r in items] == list(range(19, 33)), "boundary coverage")
                    check(items[-1]["exact"] == group["arms"][side]["s19"][route]["doses"][dose]["exact"],
                          "26B endpoint parity")
                    for item in items:
                        rows.append(dict(original=group["original"], side=side, mode=group["mode"],
                                         alternate=group["alternate"], route=route, dose=float(dose),
                                         archived_vjp=path["archived_vjp"], **item))
    check(len(rows) == 1344, "complete state trajectories")
    write_csv(ROOT / "state-trajectories.csv", rows)
    summary = {}
    for route in ROUTES:
        summary[route] = {}
        for dose in DOSES:
            states = []
            for state in range(19, 33):
                cohort = [r for r in rows if (r["route"], r["dose"], r["state"]) == (route, dose, state)]
                metrics = ("exact", "jvp", "dynamic", "fixed", "fixed_jvp", "residual_norm", "query_norm",
                           "query_jvp_norm", "query_error", "shadow_query_drift", "attention", "mlp", "rounding", "scaling",
                           "attention_jvp", "mlp_jvp")
                means = {k: mean(r[k] for r in cohort) if cohort[0][k] is not None else None for k in metrics}
                states.append(dict(state=state, **means, margin_mae=mean(abs(r["exact"]-r["jvp"]) for r in cohort),
                                   jvp_vjp_mae=mean(abs(r["jvp"]-dose*r["archived_vjp"]) for r in cohort)
                                   if state == 32 else None))
            summary[route][str(dose)] = states
    result = dict(originals=8, prompt_directions=16, rows=len(rows), runtime=runtime, summary=summary)
    freeze(ROOT / "report.json", result)
    files = ("plan.json", "prompts.json", "manifest.json", "raw/runtime.json", "raw/scores.jsonl",
             "state-trajectories.csv", "report.json")
    (ROOT / "SHA256SUMS").write_text("".join(f"{digest(ROOT / name)}  {name}\n" for name in files),
                                    encoding="utf8")
    verify_sums(ROOT)
    render(result)


def render(result):
    summary = result["summary"]
    traces = [summary[r]["1.0"] for r in ROUTES]
    lines = [
        START, "**Status.** Complete on Pythia 6.9B step 143,000. The replay reproduced all 96 archived S32 "
        "effects at doses +0.25 and +1 exactly. The table gives mean raw local readout shifts at +1. "
        "S32 is the native output. Three full-token perturbations were traced separately.", "",
        "| Boundary | Full exact | Direct exact | Remainder exact | Remainder JVP |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for f, d, r in zip(*traces):
        lines.append(f"| S{r['state']} | {f['exact']:+.4f} | {d['exact']:+.4f} | {r['exact']:+.4f} | {r['jvp']:+.4f} |")
    lines.extend(["", "| S19 direction | S32 MAE at +0.25 | S32 MAE at +1 |",
                  "| --- | ---: | ---: |"])
    for route in ROUTES:
        lines.append(f"| {route.title()} | {summary[route]['0.25'][-1]['margin_mae']:.4f} | "
                     f"{summary[route]['1.0'][-1]['margin_mae']:.4f} |")
    lines.extend(["", "[GPU run](https://www.kaggle.com/code/khangkxcp/phase-26-r26-2-propagation) · "
                  "[Verified report](../outputs/phase26/iir/r26-2/report.json) · "
                  "[Per-block writes and trajectories](../outputs/phase26/iir/r26-2/state-trajectories.csv)", END])
    original = DOC.read_text(encoding="utf8")
    head, tail = original.split(START, 1)
    DOC.write_text(head + "\n".join(lines) + tail.split(END, 1)[1], encoding="utf8")
    print("Archived", result["rows"], "state rows and updated", DOC)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "analyze"))
    {"prepare": prepare, "analyze": analyze}[parser.parse_args().action]()
