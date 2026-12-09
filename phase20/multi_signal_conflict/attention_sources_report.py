"""Summarize source-token attention and candidate projections."""

import argparse
import csv
from pathlib import Path

import numpy as np

from ..conflict_map.design import digest, read, write
from .attention_sources import BLOCKS, PROTOCOL, QUERIES, ROLES
from .internal_common import verified_result
from .token_lens import ARMS
from .token_lens_report import cluster_interval


OLD = np.array([name.startswith("old_") for name in ROLES])
CURRENT = np.array([name.startswith("current_") for name in ROLES])
RUNTIME_CHECKS = ("context_max","write_max","archive_max","query_max")


def measure_all(manifest, layout, root):
    manifest_hash, token_layout = digest(manifest), read(layout)
    if token_layout["manifest_sha256"] != manifest_hash or token_layout["protocol_sha256"] != digest(PROTOCOL):
        raise ValueError("Unexpected input lock for the attention report")
    groups = read(manifest)["groups"]
    mass, margin, bias, per_token, checks, examples = [], [], [], [], [], {}
    identity = None
    for group in groups:
        name = group["name"]
        artifact = root/f"{name}.npz"
        index = read(artifact.with_suffix(".json"))
        if identity is None:
            identity = index["identity"]
        if (not verified_result(artifact,identity,name) or identity["manifest_sha256"] != manifest_hash
                or identity["layout_sha256"] != digest(layout)):
            raise ValueError(f"Unverified source-token record {name}")
        checks.append(index)
        mapping = np.asarray(token_layout["groups"][name])
        selectors = np.eye(len(ROLES),dtype=np.float32)[mapping]
        counts = selectors.sum(axis=0)
        with np.load(artifact) as raw:
            weights, writes = raw["weights"],raw["writes"]
            gold = group["gold_index"]
            role_bias = raw["bias"][...,gold]-raw["bias"][...,1-gold]
        shape = (len(ARMS),len(BLOCKS),len(QUERIES),weights.shape[-2],len(mapping))
        if (weights.shape != shape or writes.shape != (*shape,2) or not np.isfinite(writes).all()
                or not np.allclose(weights.sum(axis=-1),1,atol=1e-6)):
            raise ValueError(f"Malformed head weights or values in {name}")
        signed = writes[...,gold]-writes[...,1-gold]
        role_attention = weights @ selectors
        mass.append(role_attention)
        margin.append(signed @ selectors)
        per_token.append(role_attention / np.maximum(counts,1))
        bias.append(role_bias)
        if group["example"]:
            examples[name] = {"mass":weights.mean(axis=-2),"margin":signed.sum(axis=-2),
                              "writes":writes.sum(axis=-3),"roles":mapping,"group":group}
    return groups, np.stack(mass),np.stack(margin),np.stack(bias),np.stack(per_token),checks,examples


def estimates(groups,mass,margin,bias,per_token):
    items = np.array([group["item_id"] for group in groups])
    pairs = np.array([group["pair"] for group in groups])
    order = np.array([group["current_first"] for group in groups])
    masks = {"pooled":np.ones_like(order,dtype=bool), "old_first":~order, "current_first":order}
    result = {}
    for name,take in masks.items():
        weight = mass[take].mean(axis=-2)
        contribution = margin[take].sum(axis=-2)
        chosen = {"triplets":int(take.sum()),"originals":len(set(items[take])),
                  "by_role_weight":weight.mean(axis=0).tolist(),
                  "by_role_weight_per_token":per_token[take].mean(axis=(0,4)).tolist(),
                  "by_role_margin":contribution.mean(axis=0).tolist(),
                  "head_role_weight":mass[take].mean(axis=0).tolist(),
                  "head_role_margin":margin[take].mean(axis=0).tolist(),
                  "bias_margin":bias[take].mean(axis=0).tolist()}
        bins = {"old_slot":OLD,"current_rule":CURRENT,"all_tokens":np.ones(len(ROLES),dtype=bool)}
        chosen["by_region"] = {
            key:{"weight":weight[...,region].sum(axis=-1).mean(axis=0).tolist(),
                 "margin":contribution[...,region].sum(axis=-1).mean(axis=0).tolist()}
            for key,region in bins.items()
        }
        for index,arm in enumerate(ARMS[1:],1):
            difference = contribution[:,index]-contribution[:,0]
            chosen[f"{arm}_minus_neutral"] = {
                "role":cluster_interval(difference,items[take],pairs[take]).tolist(),
                "regions":{name:cluster_interval(difference[...,region].sum(axis=-1),items[take],pairs[take]).tolist()
                           for name,region in bins.items()},
                "weight":cluster_interval(weight[:,index]-weight[:,0],items[take],pairs[take]).tolist(),
            }
        result[name] = chosen
    return result


def export_csv(data,examples,output):
    with (output/"role_metrics.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("order","condition","block","query","source_role","weight","weight_per_token","margin_logit"))
        for label,value in data.items():
            for i,arm in enumerate(ARMS):
                for j,block in enumerate(BLOCKS):
                    for k,query in enumerate(QUERIES):
                        for g,role in enumerate(ROLES):
                            writer.writerow((label,arm,block,query,role,
                                value["by_role_weight"][i][j][k][g],value["by_role_weight_per_token"][i][j][k][g],
                                value["by_role_margin"][i][j][k][g]))
    with (output/"head_metrics.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("order","condition","block","query","head_zero_based","source_role","head_weight","margin_logit"))
        for label,value in data.items():
            weight,margin=map(np.asarray,(value["head_role_weight"],value["head_role_margin"]))
            for i,arm in enumerate(ARMS):
                for j,block in enumerate(BLOCKS):
                    for k,query in enumerate(QUERIES):
                        for h in range(weight.shape[-2]):
                            for g,role in enumerate(ROLES):
                                writer.writerow((label,arm,block,query,h,role,weight[i,j,k,h,g],margin[i,j,k,h,g]))
    with (output/"example_tokens.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("triplet","condition","block","query","position_zero_based","token_id","text","source_role",
                         "weight","current_answer_logit","other_answer_logit","margin_logit"))
        for name,value in examples.items():
            group=value["group"]
            gold=group["gold_index"]
            for i,arm in enumerate(ARMS):
                row=group["rows"][arm]
                for b,block in enumerate(BLOCKS):
                    for q,query in enumerate(QUERIES):
                        for j,(token,word,role) in enumerate(zip(row["tokens"],row["text_tokens"],value["roles"],strict=True)):
                            candidate=value["writes"][i,b,q,j]
                            writer.writerow((name,arm,block,query,j,token,word,ROLES[role],value["mass"][i,b,q,j],
                                             candidate[gold],candidate[1-gold],value["margin"][i,b,q,j]))


def plot(summary,output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = summary["pooled"]
    attention,margin = map(np.asarray,(data["by_role_weight"],data["by_role_margin"]))
    labels = ("Rule label","Matching answer","Other answer","Matching signal","Other signal","Remaining clause text")
    members = (["old_tag"],["old_matched_answer"],["old_other_answer"],["old_matched_signal"],["old_other_signal"],
               ["old_matched_rest","old_other_rest"])
    indexes = [[ROLES.index(name) for name in group] for group in members]
    fig,axes=plt.subplots(2,2,figsize=(12.6,7.4),sharex=True,layout="constrained")
    x=np.arange(len(labels))
    colors=("#315d88","#27806f","#ac453e")
    for b,block in enumerate(BLOCKS):
        for i,arm in enumerate(ARMS):
            weight=[attention[i,b,1,keys].sum()*100 for keys in indexes]
            write=[margin[i,b,1,keys].sum() for keys in indexes]
            axes[b,0].bar(x+(i-1)*.25,weight,width=.23,color=colors[i],label=arm.capitalize())
            axes[b,1].bar(x+(i-1)*.25,write,width=.23,color=colors[i])
        axes[b,0].set_ylabel(f"Block {block}\nAttention (%)")
        axes[b,1].set_ylabel(f"Block {block}\nAnswer margin (logit)")
        axes[b,1].axhline(0,color="#6a7884",linewidth=.75)
        for axis in axes[b]:
            axis.grid(axis="y",alpha=.2)
    axes[0,0].set_title("Weight on the earlier slot")
    axes[0,1].set_title("Projected contribution from the earlier slot")
    for axis in axes[-1]:
        axis.set_xticks(x,labels,rotation=25,ha="right")
    handles,legend=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,legend,loc="outside upper center",ncols=3,frameon=False)
    fig.savefig(output/"attention-by-source.png",dpi=170)
    plt.close(fig)


def group_description(group):
    source, markers=group["group"],group["roles"]
    positions=np.flatnonzero(OLD[markers])
    lines=[]
    for b,block in enumerate(BLOCKS):
        for i,arm in enumerate(ARMS):
            row=source["rows"][arm]
            def display(position):
                return repr(row["text_tokens"][position]).replace("|","\\|")
            attention,margin=group["mass"][i,b,1],group["margin"][i,b,1]
            high=positions[np.argmax(attention[positions])]
            neg=positions[np.argmin(margin[positions])]
            lines.append(f"| {block} | {arm} | {display(high)} ({high}, {attention[high]:.2%}) | "
                         f"{display(neg)} ({neg}, {margin[neg]:+.3f}) |")
    return lines


def markdown(data,checks,examples):
    pooled=data["pooled"]
    old=pooled["by_region"]["old_slot"]
    current=pooled["by_region"]["current_rule"]
    lines=["# Attention sources at Pythia blocks 15 and 18","",
           "The run covers 768 prompts in 256 matched triplets, with 32 held-out originals and both display orders. "
           "Neutral positions in the earlier slot are aligned to the rule roles by index.","",
           "## From the final query token","",
           "| Block | Condition | Weight on earlier slot | Weight on current rule | Earlier-slot margin | Total token margin |",
           "| ---: | --- | ---: | ---: | ---: | ---: |"]
    for b,block in enumerate(BLOCKS):
        for i,arm in enumerate(ARMS):
            total=pooled["by_region"]["all_tokens"]["margin"][i][b][1]
            lines.append(f"| {block} | {arm} | {old['weight'][i][b][1]:.2%} | {current['weight'][i][b][1]:.2%} | "
                         f"{old['margin'][i][b][1]:+.3f} | {total:+.3f} |")
    lines.extend(["","## Matched conflict minus neutral by order","",
                  "| Display order | Block | Earlier-slot difference (95% CI) | All source tokens difference (95% CI) |",
                  "| --- | ---: | ---: | ---: |"])
    for label in ("pooled","old_first","current_first"):
        item=data[label]["conflict_minus_neutral"]["regions"]
        for b,block in enumerate(BLOCKS):
            intervals=[]
            for key in ("old_slot","all_tokens"):
                mean,low,high=[row[b][1] for row in item[key]]
                intervals.append(f"{mean:+.3f} ({low:+.3f} to {high:+.3f})")
            lines.append(f"| {label.replace('_',' ')} | {block} | {' | '.join(intervals)} |")
    lines.extend(["","## Earlier-slot source roles in conflict","",
                  "| Block | Highest-weight role | Largest negative margin contribution |",
                  "| ---: | --- | --- |"])
    for b,block in enumerate(BLOCKS):
        attention=np.asarray(pooled["by_role_weight"][2][b][1])
        margin=np.asarray(pooled["by_role_margin"][2][b][1])
        slots=np.flatnonzero(OLD)
        high=slots[np.argmax(attention[slots])]
        negative=slots[np.argmin(margin[slots])]
        lines.append(f"| {block} | {ROLES[high]} ({attention[high]:.2%}) | {ROLES[negative]} ({margin[negative]:+.3f}) |")
    for name,example in examples.items():
        if not name.startswith("i2-2-1-"):
            continue
        label="current rule first" if example["group"]["current_first"] else "old slot first"
        lines.extend(["",f"## Loading bay, {label} ({name})","",
                      "| Block | Condition | Highest-weight old-slot token (position, weight) | Most negative token (position, logit) |",
                      "| ---: | --- | --- | --- |",*group_description(example)])
    lines.extend(["","Heads and token projections are descriptive. The source value can include context from positions earlier than its token.",
                  f"The largest candidate-projection reconstruction error was {checks['write_max']:.6f} logit, "
                  f"and the archived branch comparison differed by at most {checks['archive_max']:.6f} logit.", "",
                  "[Source chart](attention-by-source.png) · [Roles](role_metrics.csv) · [Heads](head_metrics.csv) · "
                  "[Literal example tokens](example_tokens.csv) · [Paired intervals](report.json)"])
    return "\n".join(lines)+"\n"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","layout","raw","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    groups,mass,margin,bias,per_token,records,examples=measure_all(args.manifest,args.layout,args.raw)
    if len(groups)!=256 or len(examples)!=8:
        raise ValueError("The attention report must include 256 triplets and eight displayed examples")
    data=estimates(groups,mass,margin,bias,per_token)
    checks={name:max(item[name] for item in records) for name in RUNTIME_CHECKS}
    write(args.output/"report.json", {"manifest_sha256":digest(args.manifest),"layout_sha256":digest(args.layout),
          "roles":ROLES,"blocks":BLOCKS,"queries":QUERIES,"arms":ARMS,"checks":checks,
          "head_numbering":"zero-based","summary":data,"raw_sha256":{item["name"]:item["sha256"] for item in records}})
    export_csv(data,examples,args.output)
    plot(data,args.output)
    (args.output/"report.md").write_text(markdown(data,checks,examples),encoding="utf-8",newline="\n")
    print(f"Verified and reported {len(groups)} attention triplets")


if __name__=="__main__":
    main()
