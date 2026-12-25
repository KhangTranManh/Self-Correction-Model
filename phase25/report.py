"""Verify a completed Phase 25 integrity, calibration or discovery run."""
import argparse
import json
from pathlib import Path

from phase24.edges_report import archive, holm, sampling, stat, write_csv
from phase24.extension_report import correct
from phase24.prepare import check, digest, read
from .prepare import OUT


def hashes(root,names):
    (root/"SHA256SUMS").write_text("".join(f"{digest(root/n)}  {n}\n" for n in names))


def technical(root):
    plan,runtime,records=archive(root)
    check(digest(Path(__file__))==plan["audit_report_sha256"],"frozen audit analysis")
    check([r["index"] for r in records]==list(range(len(plan["replay"]))) and len(records)==runtime["rows"],
          "replay roster")
    prompts=read(root/"prompts.json")
    check([p["prompt_hash"] for p in prompts]==[r["prompt_hash"] for r in records],"record alignment")
    drift=0.
    choice=0
    for old,new in zip(plan["replay"],records):
        drift=max(drift,max(abs(a-b) for a,b in zip(old["logits"],new["logits"])))
        choice+=max(range(len(new["logits"])),key=new["logits"].__getitem__)!=old["candidate_choice"]
    shams=[y for r in runtime["sentinels"] for k in ("attention_sham","mlp_sham","residual_sham") for y in r[k].values()]
    check(len(shams)==192 and max(shams)==0 and all(r["reconstruction"]==0 for r in runtime["sentinels"]),
          "exact all-depth shams")
    check(drift<=.02 and drift==runtime["max_drift"] and choice==0,"G25-0 replay parity")
    return dict(gate=dict(passed=True,max_drift=drift,choice_changes=choice,exact_shams=len(shams)),
                runtime=runtime,cpu=plan["cpu"])


def margin(z,pair):
    old,new=pair
    return z[new]-z[old]


def behavior(root):
    plan,runtime,records=archive(root)
    check(digest(Path(__file__))==plan["analysis_sha256"] and digest(root/"manifest.json")==plan["manifest"],
          "frozen analysis and manifest")
    check([r["index"] for r in records]==list(range(plan["n"])) and len(records)==plan["n"],"coverage")
    prompts=read(root/"prompts.json")
    contrasts=[]
    for group,record in zip(plan["groups"],records):
        raw=record["native"]
        def choice(arm):
            return correct(raw[arm],prompts[group["rows"][arm]])
        for label,other in (("X","Y"),("Y","X")):
            row={k:group[k] for k in ("original","stratum","mode","cue_first")}
            row["active"]=label
            for arm in ("base","filler","missing_key","isolated","select","named","tagged","repeat","relabel"):
                row[arm]=choice(label+"_"+arm)
            row["same_format_gap"]=row["filler"]-row["base"]
            for source,role in ((label,"selected"),(other,"ignored")):
                update,comp=(f"{k.lower()}_remap" for k in (source,other if source==label else label))
                def m(cell,cue=label):
                    return margin(raw[cue+"_"+cell]["logits"],group["remap"][source])
                row[role]=((m(update)-m("base"))+(m("both")-m(comp)))/2
                row[role+"_J"]=(m("both")-m(comp))-(m(update)-m("base"))
                other_status=((m(update,other)-m("base",other))+
                              (m("both",other)-m(comp,other)))/2
                row["I_"+source]=(row[role]-other_status)*(1 if role=="selected" else -1)
            row["D"]=row["selected"]-row["ignored"]
            if group["mode"]=="conflict":
                pair=[group["remap"][other][0],group["remap"][label][0]]
                row["C"]=margin(raw[label+"_base"]["logits"],pair)-margin(raw[other+"_base"]["logits"],pair)
            else:
                row["C"]=0.
            ignored=label+"_"+other.lower()+"_remap"
            changed=choice(ignored)
            row["ignored_flip"]=int(raw[label+"_base"]["top_candidate"]!=raw[ignored]["top_candidate"])
            row["ignored_harmful"]=int(row["base"] and not changed)
            row["ignored_helpful"]=int(changed and not row["base"])
            row["base_invalid"]=int(raw[label+"_base"]["top"] not in prompts[group["rows"][label+"_base"]]["candidate_ids"])
            row["base_tie"]=int(raw[label+"_base"]["tie"])
            contrasts.append(row)
    write_csv(root/"behavior.csv",contrasts)
    bounds=plan["thresholds"]
    competence={}
    for k in ("select","isolated","filler"):
        cells=[]
        for strata in range(8):
            for label in ("X","Y"):
                values=[r[k] for r in contrasts if r["stratum"]==strata and r["active"]==label]
                cells.append(dict(stratum=strata,label=label,correct=sum(values),n=len(values)))
        competence[k]=dict(cells=cells,minimum=min(r["correct"]/r["n"] for r in cells))
    qualified=all(competence[k]["minimum"]>=bounds["competence"] for k in ("select","isolated"))
    conflict=[r for r in contrasts if r["mode"]=="conflict"]
    fields=("selected","ignored","D","same_format_gap","C","selected_J","ignored_J","I_X","I_Y")
    statistics={k:stat(conflict,k,.05/len(fields)) for k in fields}
    holm(list(statistics.values()))
    active=statistics["selected"]["mean"]
    ratio=statistics["ignored"]["mean"]/active if abs(active)>=bounds["min_anchor"] else None
    gap=statistics["same_format_gap"]["mean"]
    phenomenon=all((qualified,gap>=bounds["same_format_gap"],ratio is not None and ratio>=bounds["ignored_ratio"],
                    statistics["ignored"]["ci"][0]>0,statistics["ignored"]["holm_p"]<.05))
    gate=dict(passed=qualified if plan["split"]=="calibration" else phenomenon,
              competence=qualified,same_format_gap=gap,ignored_ratio=ratio,phenomenon=phenomenon)
    return dict(gate=gate,runtime=runtime,competence=competence,conflict=statistics,
                all_originals={k:stat(contrasts,k) for k in contrasts[0]
                               if k not in ("original","mode","stratum","cue_first","active")})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("integrity","calibration","discovery"))
    mode=parser.parse_args().mode
    root=OUT/"r25-0" if mode=="integrity" else OUT/"r25-1"/mode
    result=technical(root) if mode=="integrity" else behavior(root)
    (root/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    label="Passed" if result["gate"]["passed"] else "Below criterion"
    (root/"report.md").write_text(f"# Phase 25 {mode}\n\n**Gate outcome.** {label}.\n\n"
        +json.dumps(result["gate"],indent=2)+"\n",encoding="utf8")
    names=["manifest.json","plan.json","prompts.json","decision_log.md","raw/runtime.json",
           "raw/scores.jsonl","report.json","report.md"]
    names.append("audit.json" if mode=="integrity" else "behavior.csv")
    hashes(root,names)
    print(result["gate"])


if __name__=="__main__":
    main()
