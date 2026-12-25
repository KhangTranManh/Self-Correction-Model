"""Independent selector calibration and gated reuse of the unscored discovery roster."""
from hashlib import sha256
import re

from .design import CELLS, build, spans

MODES=("baseline","question","repeat","question_repeat","yesno","yesno_repeat")
REPEATED=("repeat","question_repeat","yesno_repeat")


def repeat_cue(text):
    cue=re.search(r"Use only table ([XY])\.",text)
    assert cue
    prefix,query=text.rsplit("\n",1)
    return prefix+"\n"+cue[0]+"\n"+query


def direct(prompt,mode):
    chunks=prompt.split("\n\n")
    parts=[]
    for text in chunks:
        if mode in ("question","question_repeat"):
            text=text.replace("Selected table:","Which table applies? Answer X or Y. Table:")
        if mode in REPEATED:
            text=repeat_cue(text)
        parts.append(text)
    return "\n\n".join(parts)


def binary(prompt,asked,repeat):
    chunks=prompt.split("\n\n")
    parts=[]
    for i,text in enumerate(chunks):
        cue=re.search(r"Use only table ([XY])\.",text)
        assert cue
        # Two yes and two no demonstrations for either query label.
        target=asked if i==len(chunks)-1 else ("X","Y")[i//2]
        question=f"Is table {target} the table to use? Answer Yes or No:"
        if i<len(chunks)-1:
            question+=(" Yes." if cue[1]==target else " No.")
        text=text[:text.rindex("Selected table:")]+question
        parts.append(repeat_cue(text) if repeat else text)
    return "\n\n".join(parts)


def make_row(tokenizer,prompt,options,gold,treatment,code,labels=("X","Y")):
    enc=tokenizer.encode(prompt)
    ids=[]
    for word in options:
        token=tokenizer.encode(" "+word).ids
        assert len(token)==1 and tokenizer.encode(prompt+" "+word).ids==enc.ids+token
        ids+=token
    return dict(prompt=prompt,prompt_hash=sha256(prompt.encode()).hexdigest(),input_ids=enc.ids,
                candidate_order=options,candidate_ids=ids,gold=gold,treatment=treatment,
                spans=spans(tokenizer,prompt,prompt.rfind("\n\n")+2,code,labels))


def build_selector_panel(tokenizer,discovery):
    calibration,cal_groups=build(tokenizer,"recalibration",48)
    rows=[]
    groups=[]
    for split,prompts,originals in (("calibration",calibration,cal_groups),
                                    ("discovery",discovery["rows"],discovery["groups"])):
        for g in originals:
            stage={k:g[k] for k in ("original","mode","stratum","order","cue_first","remap")}
            stage["split"]=split
            stage["arms"]={}
            for label in ("X","Y"):
                base=prompts[g["rows"][label+"_select"]]
                code=g["queried_code"]
                arm=dict(selectors={},aliases={},combined={"plain":{},"repeat":{}})
                def retain(row):
                    rows.append(row)
                    return len(rows)-1
                for method in MODES:
                    if method.startswith("yesno"):
                        arm["selectors"][method]={asked:retain(make_row(tokenizer,
                            binary(base["prompt"],asked,method in REPEATED),["Yes","No"],int(asked!=label),
                            method+"_"+asked,code)) for asked in ("X","Y")}
                    elif method=="baseline":
                        arm["selectors"][method]=retain(base)
                    else:
                        arm["selectors"][method]=retain(make_row(tokenizer,direct(base["prompt"],method),
                            ["X","Y"],"XY".index(label),method,code))
                    def alias(index):
                        row=rows[index]
                        text=re.sub(r"\b[XY]\b",lambda m:{"X":"J","Y":"K"}[m[0]],row["prompt"])
                        opts=[{"X":"J","Y":"K"}.get(x,x) for x in row["candidate_order"]]
                        return retain(make_row(tokenizer,text,opts,row["gold"],"alias_"+row["treatment"],code,
                                               labels=("J","K")))
                    source=arm["selectors"][method]
                    arm["aliases"][method]=({k:alias(index) for k,index in source.items()}
                                            if isinstance(source,dict) else alias(source))
                for k in ("isolated","named"):
                    arm[k]=retain(prompts[g["rows"][label+"_"+k]])
                for kind in ("plain","repeat"):
                    for cell in (("base","filler","missing_key") if split=="calibration"
                                 else (*CELLS,"filler","missing_key")):
                        row=prompts[g["rows"][label+"_"+cell]]
                        if kind=="repeat":
                            start=row["prompt"].rfind("\n\n")+2
                            text=row["prompt"][:start]+repeat_cue(row["prompt"][start:])
                            row=make_row(tokenizer,text,row["candidate_order"],row["gold"],"repeat_"+cell,code)
                        arm["combined"][kind][cell]=retain(row)
                stage["arms"][label]=arm
            groups.append(stage)
    ids=[r["prompt_hash"] for r in rows]
    assert len(ids)==len(set(ids))
    return rows,groups
