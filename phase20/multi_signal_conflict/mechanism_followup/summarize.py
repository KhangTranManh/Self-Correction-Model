"""Verify staged artifacts and report final and developmental diagnostics."""

import argparse
from pathlib import Path

import numpy as np

from ...conflict_map.design import digest, read, write
from ..internal_common import save_arrays
from ..role_readout import groups as role_groups
from .analyze import (archived_a4_trajectory, artifact, asymmetry, competition, normalization, old_persistent,
                      raw_competition, readout, refit, routing, saved_scores)
from .design import CHECKPOINTS, PROTOCOL


ROUTING_TARGET = 2


def inputs(base):
    root=base/"mechanism-followup-v1"
    plan=read(root/"manifest.json")
    lens_path=base/"token-lens-v1/manifest.json"
    i2_path=base.parents[0]/"interference-tracing/i2-probe-v1/manifest.json"
    if (digest(lens_path)!=plan["lens_sha256"] or digest(i2_path)!=plan["i2_sha256"]
            or digest(PROTOCOL)!=plan["protocol_sha256"]):
        raise ValueError("A scheduled protocol or input changed")
    lens,i2=map(read,(lens_path,i2_path))
    rows=[row for rows in role_groups(i2).values() for row in rows]
    return root,plan,lens,rows


def describe(data):
    status, layer, signal, hidden=data["routing"],data["normalization"],data["asymmetry"],data["competition"]
    lines=["# P0/P1 mechanism follow-up", "",
           "Frozen final Pythia 6.9B checkpoint. Status cues are crossed over physical slots. Margin cross-combinations use "
           "arithmetic on a saved forward pass.", "",
           "## P0. Status cue and head 21 at block 18","",
           "| Cue | Relation | Candidate accuracy | Both statuses correct | Same-source weight change when active |",
           "| --- | --- | ---: | ---: | ---: |"]
    for key in ("inline:agreement","inline:conflict","registry:agreement","registry:conflict"):
        form,rel=key.split(":")
        row=status[key]
        route=[rank[ROUTING_TARGET]*100 for rank in row["routing_to_active"]]
        lines.append(f"| {form} | {rel} | {row['accuracy'][0]:.2%} | {row['both_assignments_correct'][0]:.2%} | "
                     f"{route[0]:+.2f} pp ({route[1]:+.2f} to {route[2]:+.2f}) |")
    lines+=["","| Cue | Source status held fixed | Head-21 signed movement when source content changes |",
            "| --- | --- | ---: |"]
    for key in ("inline:content:active","inline:content:expired","registry:content:active","registry:content:expired"):
        cue,_,role=key.split(":")
        movement=[row[ROUTING_TARGET] for row in status[key]["signed_content_movement"]]
        lines.append(f"| {cue} | {role} | {movement[0]:+.3f} logit ({movement[1]:+.3f} to {movement[2]:+.3f}) |")
    lines+=["","## P0. Block-32 reversals and the earlier heads","",
            "| Cohort | Condition | Correct | Reversals / pre-31 positive | Mean gold MLP write | Mean other MLP write |",
            "| --- | --- | ---: | ---: | ---: | ---: |"]
    for cohort,obj in layer.items():
        for form,panel in obj["families"].items():
            for arm,row in panel["arm"].items():
                lines.append(f"| {cohort} {form} | {arm} | {row['accuracy'][0]:.2%} | {row['reversals']}/{row['at_risk']} | "
                             f"{row['mean']['gold_mlp']:+.3f} | {row['mean']['alt_mlp']:+.3f} |")
    lines+=["","| Cohort | Gold MLP, conflict minus neutral | Numerator sufficient | Scale sufficient | Both | Neither |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for cohort,obj in layer.items():
        for form,panel in obj["families"].items():
            gold=panel["conflict_minus"]["neutral"]["gold_mlp"]
            terms=panel["arm"]["conflict"]["arithmetics_among_flips"]
            lines.append(f"| {cohort} {form} | {gold[0]:+.3f} ({gold[1]:+.3f} to {gold[2]:+.3f}) | "
                         f"{terms['numerator_sufficient']} | {terms['scale_sufficient']} | "
                         f"{terms['both_sufficient']} | {terms['neither_sufficient']} |")
    lines+=["","The arithmetic sufficiency counts are marginal. A case counted under both is included in the two preceding columns.","",
            "| Cohort | Conflict reversals | 15:H18 | 15:H14 | 18:H21 | Block-32 MLP | Block-32 attention |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for label,value in layer.items():
        row=value["heads"].get("conflict_flips")
        if row:
            margins=" | ".join(f"{item['mean_margin']:+.3f}" for item in row["target_heads"])
            lines.append(f"| {label} | {row['rows']} | {margins} | {row['mean_mlp']:+.3f} | {row['mean_attention']:+.3f} |")
    lines+=["","## P0. Relative and absolute readouts","",
            "| Role/state | Own-flip rank | Absolute conflict | Tune-only threshold | Quartet-centered conflict |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for key,value in data["readout"].items():
        fields=" | ".join(f"{value[name][0]:.2%}" for name in
                          ("flip_rank","conflict_native","conflict_global","conflict_quartet"))
        lines.append(f"| {key} | {fields} |")
    lines+=["","## P1. Signal asymmetry","",
            "| Independent A4 confirmation | Logit (95% interval) |","| --- | ---: |"]
    for name,(mean,low,high) in signal["A4_confirmation"].items():
        lines.append(f"| {name.replace('_',' ')} | {mean:+.3f} ({low:+.3f} to {high:+.3f}) |")
    lines+=["","## P1. Within-neutral answer competition","",
            "| Block | Condition | Matching-answer write | Other-answer write | Matching positive and other negative |",
            "| ---: | --- | ---: | ---: | ---: |"]
    for block in ("15","18"):
        for name in ("neutral","agreement","conflict"):
            d=hidden[block][name]
            lines.append(f"| {block} | {name} | {d['matching'][0]:+.3f} | {d['other'][0]:+.3f} | {d['opposite_fraction'][0]:.2%} |")
    lines+=["","[Machine-readable results](p0-p1.json) · [Source routing](routing-per-prompt.csv) · "
            "[Original LayerNorm and head terms](i2-per-prompt.csv) · [New wording terms](diverse-per-prompt.csv) · "
            "[Competition per prompt](competition-per-prompt.csv)"]
    return "\n".join(lines)+"\n"


def final(base):
    root,plan,lens,rows=inputs(base)
    saved=root/"final"
    routed=routing(saved/"routing.npz",plan["routing"],root/"routing-per-prompt.csv")
    chosen=old_persistent(lens,base/"token-lens-v1/raw")
    norm_orig=normalization(saved/"i2-normalization.npz",lens["groups"],root/"i2-per-prompt.csv",chosen)
    norm_new=normalization(saved/"diverse-normalization.npz",plan["diverse"],root/"diverse-per-prompt.csv")
    probes=readout(rows,saved_scores(base/"internal-followup-v1/step2/per_prompt.csv",rows))
    source=base/"attention-sources-v1"
    layout=read(source/"layout.json")
    stats=asymmetry(base/"a4-confirmation-vast-v1/verified-results/behavior.csv",read(source/"report/report.json"),routed)
    hidden=raw_competition(lens,layout,source/"raw",saved/"i2-normalization.npz",root/"competition-per-prompt.csv")
    data={"manifest_sha256":digest(root/"manifest.json"),"analysis_sha256":digest(Path(__file__)),
          "routing":routed,"normalization":{"I2":norm_orig,"new":norm_new},"readout":probes,
          "asymmetry":stats,"competition":hidden}
    write(root/"p0-p1.json",data)
    (root/"p0-p1.md").write_text(describe(data),encoding="utf-8",newline="\n")
    write(root/"p1-verified.json",{"manifest_sha256":data["manifest_sha256"],"report_sha256":digest(root/"p0-p1.json")})
    print("P0 and P1 are complete and verified.",flush=True)


def subset_artifact(source,dest,keep):
    meta=read(source.with_suffix(".json"))
    arr,_=artifact(source,meta["rows"])
    pick=[i for i,row in enumerate(meta["rows"]) if row in keep]
    if len(pick)!=len(keep):
        raise ValueError(f"The final reference failed subset alignment at {source}")
    fields={key:value for key,value in meta.items() if key not in ("identity","name","sha256","rows")}
    save_arrays(dest,{key:value[pick] for key,value in arr.items()},meta["identity"],meta["name"],
                rows=[meta["rows"][i] for i in pick],**fields)


def development(base):
    root,plan,lens,rows=inputs(base)
    chosen=set(plan["development_originals"])
    groups=[row for row in lens["groups"] if row["item_id"] in chosen]
    route=[row for row in plan["routing"] if row["item_id"] in chosen]
    final_path=root/"development-final-subset"
    final_path.mkdir(exist_ok=True)
    for name,trials,field in (("routing",route,"id"),("i2-normalization",groups,"name")):
        subset_artifact(root/f"final/{name}.npz",final_path/f"{name}.npz",{r[field] for r in trials})
    entries={}
    for name in (*CHECKPOINTS,"step143000"):
        folder=root/"development"/name if name!="step143000" else final_path
        r=routing(folder/"routing.npz",route)
        n=normalization(folder/"i2-normalization.npz",groups)
        raw,_=artifact(folder/"i2-normalization.npz",[group["name"] for group in groups])
        gold=np.array([row["gold_index"] for row in groups])
        pred=raw["terms"][:,:,1].argmax(-1)==gold[:,None]
        if name=="step143000":
            roles=readout(rows,saved_scores(base/"internal-followup-v1/step2/per_prompt.csv",rows))
            source=base/"attention-sources-v1"
            h=raw_competition({"groups":groups},read(source/"layout.json"),source/"raw",folder/"i2-normalization.npz")
        else:
            roles=refit(folder/"features.npz",rows)
            h=competition(raw["competition"][:,:,:,1,:],pred,groups)
        entries[name]={"routing":r,"normalization":n,"readout":roles,"competition":h}
    a4=archived_a4_trajectory(base,plan)
    write(root/"development.json",{"manifest_sha256":digest(root/"manifest.json"),"checkpoint_results":entries,
                                   "archived_A4_factorial":a4})
    lines=["# P2 developmental tracing","",
           "Same 16 originals for routing, normalization, and competition. The readout probes use the unchanged split "
           "and are refitted at each checkpoint.","",
           "| Checkpoint | Inline status route (head 21, pp) | Registry status route (pp) | Neutral accuracy | "
           "Conflict reversals / at risk | Current-rule flip at 18 | Current-rule absolute at 18 | Quartet-centered at 18 | "
           "Neutral nonmatching margin at 18 |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name,obj in entries.items():
        r=obj["routing"]
        n=obj["normalization"]["families"]["pooled"]["arm"]
        score=obj["readout"]["current:18"]
        values=(r["inline:conflict"]["routing_to_active"][0][ROUTING_TARGET]*100,
                r["registry:conflict"]["routing_to_active"][0][ROUTING_TARGET]*100,
                n["neutral"]["accuracy"][0],n["conflict"]["reversals"],n["conflict"]["at_risk"],
                score["flip_rank"][0],score["conflict_native"][0],score["conflict_quartet"][0],
                obj["competition"]["18"]["neutral"]["other"][0])
        lines.append("| {} | {:+.2f} | {:+.2f} | {:.2%} | {}/{} | {:.2%} | {:.2%} | {:.2%} | {:+.3f} |"
                     .format(name,*values))
    lines+=["","## Archived A4 source asymmetry","",
            "The contrast reuses the same A4 confirmation subset at each checkpoint.","",
            "| Checkpoint | Familiar effect with archive | Familiar effect with conflict | Expired cost on familiar | "
            "Expired cost on reversed | A4 interaction | Validity |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for name,entry in a4.items():
        effects=" | ".join(f"{value[0]:+.3f}" for value in entry["effects"].values())
        lines.append(f"| {name} | {effects} | {'pass' if entry['validity_passed'] else 'fell short'} |")
    lines+=["","[All source measurements and intervals](development.json)"]
    (root/"development.md").write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
    print("P2 is complete and verified.",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step",choices=("final","development"))
    parser.add_argument("--base",type=Path,required=True)
    args=parser.parse_args()
    (final if args.step=="final" else development)(args.base)


if __name__=="__main__":
    main()
