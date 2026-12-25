"""Analyze the paired dose-by-validity contrast and refresh the README."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .edges_report import holm, stat, write_csv
from .extension_report import audit as audit_standard
from .prepare import check, digest, read, verify_sums
from .run_validity import ROOT
from .validity_gpu import choose_format, competence, qualifying

README=Path(__file__).with_name("README.md")
START="<!-- phase24-p0:start -->"
END="<!-- phase24-p0:end -->"


def measured(rows, field, alpha=.05):
    return stat(rows,field,alpha)


def score_rows(items,raw):
    details=[]
    differences=[]
    for g,record in zip(items,raw):
        item={k:g[k] for k in ("original","stratum","source_first")}
        contrast=dict(item)
        def margin(z):
            return z[g["a_index"]]-z[g["b_index"]]
        for block,validities in record["blocks"].items():
            slopes={}
            for active,doses in validities.items():
                slopes[active]={}
                for key,cell in doses.items():
                    baseline=doses["0"]
                    row=dict(**item,block=int(block),active=active,dose=key,
                             norm=cell["actual_norm"],reference_norm=record["reference_norm"],
                             input_delta=margin(cell["input"])-margin(baseline["input"]))
                    for endpoint in ("local","final"):
                        native=cell["native"][endpoint]
                        zero=baseline["native"][endpoint]
                        row[f"native_{endpoint}_a"]=native[g["a_index"]]
                        row[f"native_{endpoint}_b"]=native[g["b_index"]]
                        row[f"native_{endpoint}_delta"]=margin(native)-margin(zero)
                        for arm in ("both","attention","mlp"):
                            if arm in cell:
                                row[f"{arm}_{endpoint}_k"]=margin(cell[arm][endpoint])-margin(native)
                    details.append(row)
                    slopes[active][key]=row
            for endpoint in ("local","final"):
                for branch in ("both","attention","mlp"):
                    field=f"{branch}_{endpoint}_k"
                    if not all(field in slopes[active]["1"] for active in slopes):
                        continue
                    a,b=(slopes[label] for label in ("a_active","b_active"))
                    for size,positive,negative in (("full","1","-1"),("half","0.5","-0.5")):
                        xa=(a[positive][field]-a[negative][field])/2
                        xb=(b[positive][field]-b[negative][field])/2
                        prefix=f"b{block}_{branch}_{endpoint}_{size}"
                        contrast[prefix+"_a"]=xa
                        contrast[prefix+"_b"]=xb
                        contrast[prefix+"_interaction"]=xa-xb
                    if block=="31" and branch=="both":
                        noise_a=(a["noise+1"][field]-a["noise-1"][field])/2
                        noise_b=(b["noise+1"][field]-b["noise-1"][field])/2
                        contrast[f"b31_noise_{endpoint}_interaction"]=noise_a-noise_b
                if block=="31":
                    scale=.5
                    for label,data in (("a",slopes["a_active"]),("b",slopes["b_active"])):
                        contrast[f"b31_native_{endpoint}_slope_{label}"]=scale*(
                            data["1"][f"native_{endpoint}_delta"]-data["-1"][f"native_{endpoint}_delta"])
                        contrast[f"b31_input_slope_{label}"]=scale*(data["1"]["input_delta"]-
                                                                    data["-1"]["input_delta"])
        primary=contrast["b31_both_final_full_interaction"]
        for control,field in (("noise","b31_noise_final_interaction"),("b30","b30_both_final_full_interaction"),
                              ("b32","b32_both_final_full_interaction")):
            contrast[f"b31_minus_{control}"]=primary-contrast[field]
        differences.append(contrast)
    return details,differences


def write(path,rows):
    cols=list(dict.fromkeys(k for r in rows for k in r))
    write_csv(path,[{k:r.get(k,"") for k in cols} for r in rows])


def analyze():
    plan=read(ROOT/"plan.json")
    prompts=read(ROOT/"prompts.json")
    runtime=read(ROOT/"raw/runtime.json")
    # The standard audit assumes one record per group. P0 scores both formats
    # on calibration and one on each fresh original.
    from hashlib import sha256
    check(runtime["plan"]==digest(ROOT/"plan.json") and runtime["scores"]==digest(ROOT/"raw/scores.jsonl"),
          "GPU output identity")
    check(digest(ROOT/"prompts.json")==plan["prompts_sha256"] and [r["gold"] for r in prompts]==plan["gold"],
          "frozen prompts")
    check(digest(Path(__file__))==plan["report_sha256"],"frozen report")
    check(sha256(json.dumps(runtime["weights"],sort_keys=True).encode()).hexdigest()==plan["weights_sha256"],
          "frozen weights")
    raw=defaultdict(list)
    for line in (ROOT/"raw/scores.jsonl").read_text().splitlines():
        obj=json.loads(line)
        raw[obj["split"],obj["format"]].append(obj)
    counts=plan["counts"]
    check(runtime["groups"]==sum(counts.values()),"original coverage")
    def group(split):
        return [g for g in plan["groups"] if g["split"]==split]
    def load(split,style):
        values=raw[split,style]
        check([x["index"] for x in values]==list(range(counts[split])),"complete index coverage")
        return values
    cal={style:competence(group("calibration"),[r["native"] for r in load("calibration",style)],plan,style)
         for style in plan["formats"]}
    gate=plan["criteria"]["competence"]
    chosen=choose_format(cal,plan["formats"],gate)
    final=load("fresh",chosen)
    check(sum(len(x) for x in raw.values())==len(plan["formats"])*counts["calibration"]+counts["fresh"],
          "comparator coverage")
    fresh=competence(group("fresh"),[r["native"] for r in final],plan,chosen)
    details,differences=score_rows(group("fresh"),final)
    write(ROOT/"dose-cells.csv",details)
    write(ROOT/"interactions.csv",differences)
    fields=("b31_both_final_full_interaction","b31_minus_noise","b31_minus_b30","b31_minus_b32")
    primary={k:measured(differences,k,.05/len(fields)) for k in fields}
    holm(list(primary.values()))
    desc={k:measured(differences,k) for k in differences[0] if k not in ("original","stratum","source_first")}
    input_ok=all(desc[f"b31_input_slope_{a}"]["mean"]>=plan["criteria"]["min_signal"]
                 and desc[f"b31_input_slope_{a}"]["ci"][0]>0 for a in ("a","b"))
    target=primary[fields[0]]
    significant=all(v["holm_p"]<.05 and (v["ci"][0]>0 or v["ci"][1]<0) for v in primary.values())
    calibration_ok=qualifying(cal[chosen],gate)
    competence_ok=qualifying(fresh,gate)
    material=abs(target["mean"])>=plan["criteria"]["material"]
    same_sign=all(v["mean"]*target["mean"]>0 for v in primary.values())
    report=dict(runtime=runtime,selected=chosen,calibration=cal,fresh=fresh,counts=counts,
                gates=dict(calibration=calibration_ok,competence=competence_ok,signal=input_ok,
                           interaction_material=material,control_comparisons=significant and same_sign,
                           validity_specific=all((calibration_ok,competence_ok,input_ok,material,significant,same_sign))),
                primary=primary,descriptive=desc,details=len(details),
                reference_norm=dict(mean=float(np.mean([r["reference_norm"] for r in final])),
                                    median=float(np.median([r["reference_norm"] for r in final]))))
    (ROOT/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    names=("plan.json","prompts.json","decision_log.md","raw/runtime.json","raw/scores.jsonl",
           "dose-cells.csv","interactions.csv","report.json")
    (ROOT/"SHA256SUMS").write_text("".join(f"{digest(ROOT/n)}  {n}\n" for n in names))
    render("verified")
    print(report["gates"],report["primary"])


def render(status):
    section=[START,"## P0 follow-up | Signal strength × rule validity","",
             "Both prompts show the same two conflicting rules. We swap only the active and expired labels. "
             "The contrast from separately prompted single rules defines a dose direction at the final query. "
             "Both validity conditions receive the same vector at each block, with doses −1, −0.5, 0, +0.5 and +1. "
             "B30 and B32 use their own direction at the same input norm. The B31 noise control uses a perpendicular direction at that norm.","",
             "The primary endpoint is the difference between validity conditions in the B31 clamp's native S32 response "
             "to paired +1 and −1 doses. The control family also compares that interaction with B30, B32 and B31 noise. "
             "The doses hold the B31 input perturbation fixed when attention and MLP writes are clamped to their own zero-dose values.","",
             f"**Run status.** {status.capitalize()}. [GPU run](https://www.kaggle.com/code/khangkxcp/phase-24-p0-strength-validity) · "
             "[Frozen plan](../outputs/phase24/lrcm/p0-strength-validity/plan.json)"]
    if status=="verified":
        verify_sums(ROOT)
        data=read(ROOT/"report.json")
        section+=["","The format selection uses 40 calibration originals, followed by 96 independent originals. "
                  f'The selected format was {data["selected"]}. The competence floor was 80% in every answer arm and stratum.',"",
                  "| Accuracy check | Calibration | Fresh | Fresh minimum cell |","| --- | ---: | ---: | ---: |"]
        for key,label in (("single","Single-rule application"),("validity","Validity label"),
                          ("application","Dual-rule output")):
            cal=data["calibration"][data["selected"]][key]
            fresh=data["fresh"][key]
            def accuracy(rows):
                return sum(r["correct"] for r in rows)/sum(r["n"] for r in rows)
            minimum=min(v for r in fresh for v in r["by_arm"].values())
            section.append(f"| {label} | {accuracy(cal):.1%} | {accuracy(fresh):.1%} | {minimum:.1%} |")
        section+=["","| S32 contrast | Effect, logit | Simultaneous interval | Holm p |",
                  "| --- | ---: | ---: | ---: |"]
        for k,label in (("b31_both_final_full_interaction","B31 validity × dose"),("b31_minus_noise","B31 minus noise"),
                        ("b31_minus_b30","B31 minus B30"),("b31_minus_b32","B31 minus B32")):
            metrics=data["primary"][k]
            low,high=metrics["ci"]
            section.append(f'| {label} | {metrics["mean"]:+.5f} | [{low:+.5f}, {high:+.5f}] | {metrics["holm_p"]:.4f} |')
        section+=["", "Gate outcomes are "+", ".join(f'{k.replace("_"," ")} {"passed" if v else "below criterion"}'
                                                       for k,v in data["gates"].items())+".",
                  "", "[Full report](../outputs/phase24/lrcm/p0-strength-validity/report.json) · "
                  "[Dose cells](../outputs/phase24/lrcm/p0-strength-validity/dose-cells.csv) · "
                  "[Paired interactions](../outputs/phase24/lrcm/p0-strength-validity/interactions.csv)"]
    section.append(END)
    doc=README.read_text(encoding="utf8")
    body="\n".join(section)
    if START in doc:
        head,trail=doc.split(START,1)
        _,tail=trail.split(END,1)
        doc=head+body+tail
    else:
        doc=doc.replace("## Measurement plan",body+"\n\n## Measurement plan",1)
    README.write_text(doc,encoding="utf8")


if __name__=="__main__":
    import sys
    if len(sys.argv)>1:
        render(sys.argv[1])
    else:
        analyze()
