"""Summarize the sequential mechanism measurements at the original level."""

from collections import defaultdict
import csv
from itertools import product

import numpy as np

from ...conflict_map.design import digest, read
from ..internal_common import verified_result
from ..role_readout import accuracy, flip_indices, ridge
from ..token_lens import ARMS
from ..token_lens_report import cluster_interval
from .collect import HEAD_BLOCKS, LN_TERMS, ROUTING_HEADS
from .design import FORMS, STATES


def artifact(path,expected,key="rows"):
    metadata=read(path.with_suffix(".json"))
    if metadata[key]!=expected or not verified_result(path,metadata["identity"],metadata["name"]):
        raise ValueError(f"Unverified input or row order: {path}")
    with np.load(path) as archive:
        return {name:archive[name] for name in archive.files},metadata


def origins(rows):
    return np.array([r["item_id"] for r in rows]),np.array([r["pair"] for r in rows])


def interval(values,items,pairs):
    return cluster_interval(np.asarray(values),np.asarray(items),np.asarray(pairs)).tolist() if len(values) else None


def routing(path, rows, output=None):
    data,meta=artifact(path,[row["id"] for row in rows])
    if meta["heads"]!=[list(x) for x in ROUTING_HEADS]:
        raise ValueError("The observed heads differ")
    items,pairs=origins(rows)
    winner=data["logits"].argmax(-1)
    gold=np.array([r["gold"] for r in rows])
    labels=np.array([r["current"] for r in rows])
    content=np.array([r["answers"] for r in rows])
    concord=content[:,0]==content[:,1]
    weights,writes=data["weights"],data["writes"][...,0]-data["writes"][...,1]
    prior=content==0
    toward=writes*np.where(prior[:,None,:],1.,-1.)
    exact=np.asarray([r["form"] for r in rows])
    result={}
    for form, kind in product(FORMS,("conflict","agreement")):
        mask=(exact==form)&(concord==(kind=="agreement"))
        indices=np.flatnonzero(mask).reshape(-1,2)
        first,second=indices.T
        if not np.all(labels[first]==0) or not np.all(labels[second]==1):
            raise ValueError("Status swaps must form ordered pairs")
        changed=((weights[first,:,0]-weights[second,:,0])+(weights[second,:,1]-weights[first,:,1]))/2
        correct=winner==gold
        result[f"{form}:{kind}"]={"pairs":len(first),"originals":len(set(items[first])),
              "accuracy":interval(correct[mask],items[mask],pairs[mask]),
              "both_assignments_correct":interval(correct[first]&correct[second],items[first],pairs[first]),
              "routing_to_active":interval(changed,items[first],pairs[first]),
              "attention_active":np.stack([weights[first,:,0],weights[second,:,1]]).mean(axis=(0,1)).tolist(),
              "attention_expired":np.stack([weights[first,:,1],weights[second,:,0]]).mean(axis=(0,1)).tolist(),
              "toward_printed_active":np.stack([toward[first,:,0],toward[second,:,1]]).mean(axis=(0,1)).tolist(),
              "toward_printed_expired":np.stack([toward[first,:,1],toward[second,:,0]]).mean(axis=(0,1)).tolist()}
    # Change just one mapping, and ask how the candidate-0 projection changes as its printed token is replaced.
    counterfactual=defaultdict(dict)
    for i,row in enumerate(rows):
        for slot in (0,1):
            key=(row["item_id"],row["pair"],row["form"],row["observation"],row["current"],slot,row["mappings"][1-slot])
            counterfactual[key][row["answers"][slot]]=i
    for form, status in product(FORMS,("active","expired")):
        proof,orig,ps=[],[],[]
        for (item,pair,kind,_,cur,slot,_),mapping in counterfactual.items():
            if kind==form and (slot==cur)==(status=="active"):
                proof.append((writes[mapping[0],:,slot]-writes[mapping[1],:,slot])/2)
                orig.append(item)
                ps.append(pair)
        result[f"{form}:content:{status}"]={"pairs":len(orig),"signed_content_movement":interval(proof,orig,ps)}
    if output is not None:
        with output.open("w",encoding="utf-8",newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow(("row_id","item","cue","active_slot","head_block","head_zero_based","slot","printed_answer_is_gold",
                             "attention_weight","printed_answer_margin_write","native_correct"))
            for i,row in enumerate(rows):
                for j,(block,head) in enumerate(ROUTING_HEADS):
                    for slot in (0,1):
                        writer.writerow((row["id"],items[i],exact[i],labels[i],block,head,slot,int(content[i,slot]==gold[i]),
                                         weights[i,j,slot],toward[i,j,slot],int(winner[i]==gold[i])))
    return result


def normalization(path,groups,output=None,persistent=None):
    data,meta=artifact(path,[row["name"] for row in groups])
    if meta["terms"]!=list(LN_TERMS) or meta["head_blocks"]!=list(HEAD_BLOCKS):
        raise ValueError("Unexpected LayerNorm or head inventory")
    gold=np.array([row["gold_index"] for row in groups])
    sign=np.where(gold==0,1.,-1.)
    items,pairs=origins(groups)
    t=data["terms"]
    margin=(t[...,0]-t[...,1])*sign[:,None,None]
    pre,post,_,_,bias,npre,npost,_,_,attention,mlp,_=np.moveaxis(margin,-1,0)
    scale_pre,scale_post=t[:,:,7,0],t[:,:,8,0]
    exact_pre,exact_post=npre/scale_pre+bias,npost/scale_post+bias
    if max(np.abs(exact_pre-pre).max(),np.abs(exact_post-post).max())>.1:
        raise ValueError("The scalar LayerNorm readout did not reconstruct")
    n_only=npost/scale_pre+bias
    s_only=npre/scale_post+bias
    n_shapley=(npost-npre)*(1/scale_pre+1/scale_post)/2
    s_shapley=(npost+npre)*(1/scale_post-1/scale_pre)/2
    if not np.allclose(n_shapley+s_shapley,exact_post-exact_pre,atol=1e-6):
        raise ValueError("The two arithmetic terms do not add to the change")
    head=(data["head_writes"][...,0]-data["head_writes"][...,1])*sign[:,None,None,None]
    native=t[:,:,1].argmax(-1)==gold[:,None]
    eligible=pre>.1
    flip=eligible & (post<0)
    accurate=post>0
    g=gold[:,None,None,None]
    ordered=np.take_along_axis(t,np.broadcast_to(np.stack((g,1-g),axis=-1).reshape(-1,1,1,2),t.shape),axis=-1)
    # Indexing the candidate dimension above puts the correct token first.
    outcomes={"margin_change":post-pre,"gold_logit_change":ordered[:,:,1,0]-ordered[:,:,0,0],
              "alt_logit_change":ordered[:,:,1,1]-ordered[:,:,0,1],
              "gold_probability_change":ordered[:,:,3,0]-ordered[:,:,2,0],
              "alt_probability_change":ordered[:,:,3,1]-ordered[:,:,2,1],
              "gold_mlp":ordered[:,:,10,0], "alt_mlp":ordered[:,:,10,1],"margin_mlp":mlp,
              "margin_attention":attention,"numerator_term":n_shapley,"scale_term":s_shapley}
    cases={"pooled":np.ones(len(groups),dtype=bool)}
    for family in sorted({row["family"] for row in groups if "family" in row}):
        cases[family]=np.array([row["family"]==family for row in groups])
    result={}
    for family,mask in cases.items():
        comparison={}
        for baseline in (0,1):
            comparison[ARMS[baseline]]={k:interval(col[mask,2]-col[mask,baseline],items[mask],pairs[mask])
                                       for k,col in outcomes.items()}
        details={}
        for i,arm in enumerate(ARMS):
            selected=mask&flip[:,i]
            initially=mask&eligible[:,i]
            details[arm]={"accuracy":interval(native[mask,i],items[mask],pairs[mask]),
                          "at_risk":int(initially.sum()),"reversals":int(selected.sum()),
                          "reversal_rate":interval(flip[initially,i],items[initially],pairs[initially]),
                          "mean":{k:float(v[mask,i].mean()) for k,v in outcomes.items()},
                          "negative_gold_mlp_rate":float((outcomes["gold_mlp"][mask,i]<0).mean()),
                          "arithmetics_among_flips":{
                              "numerator_sufficient":int((selected & (n_only[:,i]<0)).sum()),
                              "scale_sufficient":int((selected & (s_only[:,i]<0)).sum()),
                              "both_sufficient":int((selected & (n_only[:,i]<0)&(s_only[:,i]<0)).sum()),
                              "neither_sufficient":int((selected & (n_only[:,i]>=0)&(s_only[:,i]>=0)).sum())}}
        result[family]={"triplets":int(mask.sum()),"originals":len(set(items[mask])),"arm":details,"conflict_minus":comparison}

    consistent=np.ones(len(groups),dtype=bool)
    if persistent is not None:
        consistent=np.array([row["name"] in persistent for row in groups])
    groups_for_heads={"all_conflict":(np.ones(len(groups),dtype=bool),2),
                      "conflict_flips":(flip[:,2],2),"conflict_retained":(eligible[:,2]&accurate[:,2],2),
                      "neutral_flips":(flip[:,0],0),"agree_flips":(flip[:,1],1),
                      "old_persistent":(consistent,2)}
    results_heads={}
    for name,(pick,i) in groups_for_heads.items():
        if not pick.any() or (name=="old_persistent" and persistent is None):
            continue
        matrix=head[pick,i].mean(axis=0)
        candidates=[{"block":block,"head":int(h),"mean_margin":float(matrix[j,h])}
                    for j,block in enumerate(HEAD_BLOCKS) for h in np.argsort(matrix[j])[:3]]
        fixed_scale=(post[pick,i,None]-head[pick,i,-1])>0
        results_heads[name]={"rows":int(pick.sum()),"originals":len(set(items[pick])),"mean_mlp":float(mlp[pick,i].mean()),
                             "mean_attention":float(attention[pick,i].mean()),"strongest_negative":candidates,
                             "target_heads":[{"block":b,"head":h,"mean_margin":float(matrix[HEAD_BLOCKS.index(b),h])}
                                             for b,h in ROUTING_HEADS],
                             "target_head_delta_to_neutral":[{"block":b,"head":h,"mean_difference":float(
                                 (head[pick,i,HEAD_BLOCKS.index(b),h]-head[pick,0,HEAD_BLOCKS.index(b),h]).mean())}
                                 for b,h in ROUTING_HEADS],
                             "fixed_scale_sign_changes":((post[pick,i,None]<0)&fixed_scale).sum(axis=0).tolist(),
                             "by_head":matrix.tolist()}
    # Check earlier writes against the outcome on the same arm at similar positive state-31 margins.
    bins=np.digitize(pre[:,2],[.1,.5,1.,2.])
    upstream={}
    for b,h in ROUTING_HEADS:
        earlier=head[:,2,HEAD_BLOCKS.index(b),h]
        # Match the initial-positive margin bands within each original, then pool the shared cells.
        deltas,orig,ps=[],[],[]
        for item in sorted(set(items)):
            for k in (1,2,3,4):
                pool=(items==item)&(bins==k)&eligible[:,2]
                yes,no=pool&flip[:,2],pool&accurate[:,2]
                if yes.any() and no.any():
                    deltas.append(earlier[yes].mean()-earlier[no].mean())
                    orig.append(item)
                    ps.append(pairs[yes][0])
        upstream[f"{b}:{h}"]={"shared_item_bands":len(deltas),"originals":len(set(orig)),
                              "flip_minus_retained":interval(deltas,orig,ps)}
    if output is not None:
        with output.open("w",encoding="utf-8",newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow(("triplet","original","condition","family","native_correct","pre31_margin","post32_margin",
                              "numerator_only_margin","scale_only_margin","positive_pre_reversal",*outcomes,
                              *(f"block{b}_head{h}" for b in HEAD_BLOCKS for h in range(head.shape[-1]))))
            for j,group in enumerate(groups):
                for i,arm in enumerate(ARMS):
                    writer.writerow((group["name"],items[j],arm,group.get("family","original"),int(native[j,i]),pre[j,i],
                                     post[j,i],n_only[j,i],s_only[j,i],int(flip[j,i]),
                                     *(col[j,i] for col in outcomes.values()),*head[j,i].ravel()))
    return {"families":result,"heads":results_heads,"upstream_matched":upstream,"head_reconstruction":meta["head_error"]}


def tags(rows,role):
    return np.array([1 if (r[f"{role}_rule_answer"] or r["gold"])==r["candidates"][0] else -1
                     for r in rows],dtype=np.float32) if role=="old" else np.array(
        [1 if r["gold"]==r["candidates"][0] else -1 for r in rows],dtype=np.float32)


def readout(rows,scores):
    items,pairs=origins(rows)
    splits=np.array([row["split"] for row in rows])
    two=np.array([row["arm"]=="rules" for row in rows])
    held=splits=="held_out"
    test=held&two
    tune=(splits=="tune")&two
    agreement=np.array([row["old_mapping"]==row["current_mapping"] for row in rows])
    conflict=test&~agreement
    neutral=held&~two
    quartet=defaultdict(dict)
    for i,row in enumerate(rows):
        if test[i]:
            quartet[(row["item_id"],row["current_first"],row["observation"])][row["old_mapping"],row["current_mapping"]]=i
    q=np.array([[cell[mapping] for mapping in product((0,1),repeat=2)] for cell in quartet.values()])
    if q.shape!=(128,4):
        raise ValueError("The role data must contain 128 matched mapping quartets")
    report={}
    for role,state in product(("old","current"),STATES):
        value=scores[role,state]
        target=tags(rows,role)
        grid=np.unique(value[tune])
        thresholds=np.r_[0.,grid[0]-1,(grid[:-1]+grid[1:])/2,grid[-1]+1]
        fitting=accuracy(value[tune,None]-thresholds,target[tune,None]).mean(axis=0)
        chosen=min(thresholds[fitting==fitting.max()],key=abs)
        midpoint=value[q].mean(axis=1)
        relative=value.copy()
        relative[q]=value[q]-midpoint[:,None]
        own,_=flip_indices(rows,role)
        directional=accuracy(value[own[:,0]]-value[own[:,1]],target[own[:,0]])
        def measure(sc,mask):
            return interval(accuracy(sc[mask],target[mask]),items[mask],pairs[mask])
        def both(sc):
            return interval(accuracy(sc[own],target[own]).prod(axis=1),items[own[:,0]],pairs[own[:,0]])
        center_by_row=np.zeros(len(rows))
        center_by_row[q]=midpoint[:,None]
        span=np.abs(value[own[:,0]]-value[own[:,1]])/2
        scale=interval(np.abs(center_by_row[own[:,0]])>span,items[own[:,0]],pairs[own[:,0]])
        def same_relation_rank(left,right):
            first,second=q[:,left],q[:,right]
            return interval(accuracy(value[first]-value[second],target[first]),items[first],pairs[first])
        report[f"{role}:{state}"]={"flip_rank":interval(directional,items[own[:,0]],pairs[own[:,0]]),
            "both_correct_native":both(value),"both_correct_global":both(value-chosen),"both_correct_quartet":both(relative),
            "conflict_native":measure(value,conflict),"conflict_global":measure(value-chosen,conflict),
            "conflict_quartet":measure(relative,conflict),"neutral_native":measure(value,neutral),
            "neutral_global":measure(value-chosen,neutral),"tune_threshold":float(chosen),"midpoint_gt_half_own_flip":scale,
            "exploratory_both_mappings_flip_within_conflict":same_relation_rank(1,2),
            "exploratory_both_mappings_flip_within_agreement":same_relation_rank(0,3)}
    return report


def saved_scores(path,rows):
    with path.open(encoding="utf-8",newline="") as stream:
        raw={row["row_id"]:row for row in csv.DictReader(stream)}
    return {(role,state):np.array([float(raw[row["row_id"]][f"{role}:answer:{state}"]) for row in rows])
            for role,state in product(("old","current"),STATES)}


def refit(path,rows):
    array,_=artifact(path,[row["row_id"] for row in rows])
    train=np.array([r["split"]=="train" and r["arm"]=="rules" for r in rows])
    tune=np.array([r["split"]=="tune" and r["arm"]=="rules" for r in rows])
    scores={(role,state):ridge(np.ascontiguousarray(array["features"][:,i],dtype=np.float32),
                              tags(rows,role),train,tune)[0]
            for role,(i,state) in product(("old","current"),enumerate(STATES))}
    return readout(rows,scores)


def old_persistent(lens,path):
    names=set()
    for group in lens["groups"]:
        name=group["name"]
        raw=path/f"{name}.npz"
        meta=read(raw.with_suffix(".json"))
        if digest(raw)!=meta["sha256"]:
            raise ValueError(f"The saved trajectory changed at {name}")
        with np.load(raw) as data:
            logits=data["logits"][2,:,-1]
        g=group["gold_index"]
        if (logits[24:32,g]-logits[24:32,1-g]>.1).all() and logits[-1].argmax()!=g:
            names.add(name)
    if len(names)!=25:
        raise ValueError("The original persistent late-flip cohort differs")
    return names


def factorial(records):
    data=defaultdict(lambda:defaultdict(list))
    pair={}
    for row in records:
        if row["arm"] in ("archive","conflict"):
            data[row["item_id"]][(row["arm"],int(row["p"]))].append(float(row["gold_margin"]))
            pair[row["item_id"]]=int(row["pair"])
    if len(data)!=40 or any(len(cells)!=4 for cells in data.values()):
        raise ValueError("Expected all four A4 cells across 40 confirmation originals")
    items=sorted(data)
    cells=np.array([[np.mean(data[item][key]) for key in (("archive",0),("archive",1),("conflict",0),("conflict",1))]
                    for item in items])
    fresh_f,fresh_r,old_f,old_r=cells.T
    terms={
        "familiar_effect_archive":fresh_f-fresh_r,
        "familiar_effect_conflict":old_f-old_r,
        "expired_cost_familiar":fresh_f-old_f,
        "expired_cost_reversed":fresh_r-old_r,
        "interaction":(old_r-old_f)-(fresh_r-fresh_f),
    }
    return {key:interval(value,items,[pair[i] for i in items]) for key,value in terms.items()}


def asymmetry(csv_path, source_attention, routing_result):
    with csv_path.open(encoding="utf-8",newline="") as stream:
        a4=factorial(csv.DictReader(stream))
    sources=source_attention["summary"]["pooled"]["conflict_minus_neutral"]
    roles=source_attention["roles"]
    effect={f"block{block}":{
        **{role:[by_role[j][1][roles.index(role)] for by_role in sources["role"]]
           for role in ("old_matched_answer","old_other_answer","current_matched_answer","current_other_answer")},
        **{key:[by_region[j][1] for by_region in sources["regions"][key]]
           for key in ("old_slot","current_rule","all_tokens")}}
        for j,block in enumerate(source_attention["blocks"])}
    return {"A4_confirmation":a4,"I2_token_sources":effect,
            "active_vs_expired_head_writes":{k:{"active":v["toward_printed_active"],"expired":v["toward_printed_expired"]}
                                           for k,v in routing_result.items() if "toward_printed_active" in v}}


def archived_a4_trajectory(base,plan):
    from .design import CHECKPOINTS

    root=base/"development-vast-v1"
    manifest=root/"manifest.json"
    if digest(manifest)!=plan["development_sha256"]:
        raise ValueError("The A4 developmental reference changed")
    selected={row["row_id"]:row for row in read(manifest)["trials"] if row["arm"] in ("archive","conflict")}
    archive={}
    with (base/"a4-confirmation-vast-v1/verified-results/behavior.csv").open(encoding="utf-8",newline="") as stream:
        final=[row for row in csv.DictReader(stream) if row["row_id"] in selected]
    for name in (*CHECKPOINTS,"step143000"):
        path=root/"verified-results"/name
        source=read(path/"report.json")
        rows=final
        if name!="step143000":
            rows=[]
            for filename,expected in source["score_sha256"].items():
                file=path/filename
                if digest(file)!=expected:
                    raise ValueError(f"An archived A4 score group changed at {file}")
                for row in read(file)["rows"]:
                    if row["row_id"] in selected:
                        definition=selected[row["row_id"]]
                        g=definition["candidates"].index(definition["gold"])
                        rows.append({**definition,"gold_margin":row["logits"][g]-row["logits"][1-g]})
        if sorted(row["row_id"] for row in rows)!=sorted(selected):
            raise ValueError(f"Archived A4 trajectory lost prompts at {name}")
        estimates=factorial(rows)
        if not np.isclose(estimates["interaction"][0],source["estimates"]["A4_interaction"]["estimate"],atol=1e-6):
            raise ValueError(f"Could not reproduce archived A4 interaction at {name}")
        archive[name]={"validity_passed":source["G-M0"],"fixed_prompt_rows":len(rows),"effects":estimates}
    return archive


def raw_competition(lens,layout,raw_dir,norm_path,destination=None):
    groups=lens["groups"]
    terms,_=artifact(norm_path,[r["name"] for r in groups])
    gold=np.array([row["gold_index"] for row in groups])
    native=terms["terms"][:,:,1].argmax(-1)==gold[:,None]
    per_item=[]
    for group in groups:
        name=group["name"]
        observed=raw_dir/f"{name}.npz"
        meta=read(observed.with_suffix(".json"))
        if not verified_result(observed,meta["identity"],name):
            raise ValueError(f"Saved attention sources differ at {name}")
        roles=[layout["roles"][i] for i in layout["groups"][name]]
        pick=[roles.index(label) for label in ("current_matched_answer","current_other_answer","old_other_answer")]
        g=group["gold_index"]
        with np.load(observed) as raw:
            writes=raw["writes"][:,:,1]
            signed=writes[...,g]-writes[...,1-g]
        w=signed[...,pick]
        per_item.append(np.stack((w.sum(axis=-2),np.minimum(w,0).sum(-2),np.maximum(w,0).sum(-2)),axis=2))
    values=np.stack(per_item)
    result=competition(values[:,:, :,0,:2],native,groups)
    result["aligned_earlier_other_answer"]=[interval(values[:,0,j,0,2],*origins(groups)) for j in range(2)]
    if destination is not None:
        with destination.open("w",encoding="utf-8",newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow(("triplet","original","condition","block","correct_native","matching_margin","other_margin",
                             "matching_negative_heads","other_negative_heads","matching_positive_heads","other_positive_heads",
                             "matched_earlier_other_position"))
            for i,row in enumerate(groups):
                for a,arm in enumerate(ARMS):
                    for j,block in enumerate((15,18)):
                        match,other,filler=values[i,a,j,0]
                        writer.writerow((row["name"],row["item_id"],arm,block,int(native[i,a]),match,other,
                                         *values[i,a,j,1,:2],*values[i,a,j,2,:2],filler))
    return result


def competition(values,native,groups):
    items,pairs=origins(groups)
    result={}
    for j,b in enumerate((15,18)):
        result[str(b)]={}
        slices={(arm,i):np.ones(len(groups),dtype=bool) for i,arm in enumerate(ARMS)}
        slices["neutral_correct",0]=native[:,0]
        slices["neutral_wrong",0]=~native[:,0]
        for (arm,i),mask in slices.items():
            match,other=values[mask,i,j].T
            result[str(b)][arm]={"matching":interval(match,items[mask],pairs[mask]),
                                 "other":interval(other,items[mask],pairs[mask]),
                                 "opposite_fraction":interval((match>0)&(other<0),items[mask],pairs[mask]),
                                 "other_more_negative_than_point1":interval(other<-.1,items[mask],pairs[mask]),
                                 "rows":int(mask.sum())}
    return result
