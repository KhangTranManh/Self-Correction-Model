"""Prepare independent, token-aligned source gating cohorts."""
from collections import Counter
from random import Random
import re

from phase23.gpu.lookup import demonstrations, rule_block
from phase23.pilot import COLORS
from phase24.extension_data import Panel

COUNTS={"calibration":48,"discovery":96,"confirmation":192}
CELLS=("base","x_remap","y_remap","both")


def table(label,mapping,keys,tag=False):
    prefix=f"Table {label}\n"
    rows=[f"{key}: {value}" for key,value in zip(keys,mapping)]
    if tag:
        rows=[f"{label} {row}" for row in rows]
    return prefix+"\n".join(rows)


def format_question(tables,order,selector,code,cue_first,variant="plain"):
    cue=f"Use only table {selector}." if selector else "Both tables are shown."
    lines=[tables[label] for label in order]+[cue]
    if cue_first:
        lines=[lines[-1],*lines[:-1]]
    if variant=="repeat":
        lines.append(cue)
    lines.append(f"Current code: {code}.")
    tail=f"Color for {code} in table {selector}:" if variant=="named" else f"Color for {code}:"
    if variant=="select":
        tail="Selected table:"
    return "\n".join((*lines,tail))


def examples(select=False):
    groups=[]
    for i in range(4):
        words=("black","white","pink","brown")
        maps={"X":[words[k^i] for k in range(4)],"Y":[words[k^i^1] for k in range(4)]}
        j=i//2+2*(i%2)
        active=("X","Y")[i%2]
        system={label:table(label,v,"ABCD") for label,v in maps.items()}
        order=("X","Y") if i<2 else ("Y","X")
        variant="select" if select else "plain"
        text=format_question(system,order,active,"ABCD"[j],i%2==0,variant)
        word=active if select else maps[active][j]
        groups.append(text+f" {word}.")
    return "\n\n".join(groups)+"\n\n"


def spans(tokenizer,prompt,start,code,labels):
    body=prompt[start:]
    offsets=tokenizer.encode(prompt).offsets
    def indices(a,b):
        positions=[i for i,(lo,hi) in enumerate(offsets) if hi>a+start and lo<b+start]
        assert positions
        return [positions[0],positions[-1]+1]
    sources={}
    for name in labels:
        heading=re.search(fr"(?m)^Table {name}$",body)
        if not heading:
            continue
        rows=list(re.finditer(fr"(?m)^(?:{name} )?([A-E]): (\w+)$",body[heading.end():]))
        rows=rows[:4]
        assert len(rows)==4
        lo=heading.end()
        queried=next((row for row in rows if row[1]==code),None)
        sources[name]=dict(table=indices(heading.start(),lo+rows[-1].end()),
                           label=indices(heading.end()-len(name),heading.end()),
                           queried_key=indices(lo+queried.start(1),lo+queried.end(1)) if queried else None,
                           queried_value=indices(lo+queried.start(2),lo+queried.end(2)) if queried else None)
    cues=[indices(match.start(1),match.end(1)) for match in re.finditer(r"Use only table ([A-Z])\.",body)]
    return dict(sources=sources,cues=cues,query=indices(body.rindex("\n")+1,len(body)))


def changed(values,key):
    copy=values[:]
    copy[key],copy[key^1]=copy[key^1],copy[key]
    return copy


def build(tokenizer,split,count=None,*,replacement_seeds=None):
    panel=Panel(tokenizer,"scig-"+split)
    prefix=examples()
    selection=examples(True)
    single_prefix=demonstrations("table")+"\n\n"
    seed={"calibration":25102,"discovery":25214,"confirmation":25380,"recalibration":25492}[split]
    size=COUNTS[split] if count is None else count
    # Each original has a distinct registered subject across cohorts, while
    # the factorial replaces only selectors or the marked mapping values.
    groups=[]
    for i in range(size):
        strand,j=i%8,i//8
        item_seed=(replacement_seeds or {}).get(seed+i,seed+i)
        rng=Random(item_seed)
        key=(j+strand)%4
        code="ABCD"[key]
        colors=rng.sample(COLORS,4)
        agreement=(j+strand)%2==0
        maps={"X":colors,"Y":colors[:] if agreement else [colors[k^2] for k in range(4)]}
        order=("X","Y") if (j//2+strand)%2 else ("Y","X")
        first=(j//3+strand)%2==0
        choice=rng.sample(COLORS,4)
        subject=f"registry parcel {item_seed}"
        banner=f"Registry item: {subject}.\n"
        panel.start("rule",i,"table","paired")
        def add(arm,body,lead,answer,options=choice,labels=("X","Y"),candidate_gold=True):
            panel.add(arm,lead+banner+body,options,answer)
            r=panel.rows[-1]
            if not candidate_gold:
                r["gold"]=None
            r["spans"]=spans(tokenizer,r["prompt"],len(lead)+len(banner),code,labels)
        group=dict(original=panel.group["original"],stratum=strand,
                   mode="agreement" if agreement else "conflict",order=list(order),cue_first=first,
                   queried_code=code,subject=subject)
        for active,ignored in (("X","Y"),("Y","X")):
            gold=maps[active][key]
            indexed={}
            for cell in CELLS:
                edited={"X":changed(maps["X"],key) if cell in ("x_remap","both") else maps["X"],
                        "Y":changed(maps["Y"],key) if cell in ("y_remap","both") else maps["Y"]}
                pair={label:table(label,edited[label],"ABCD") for label in order}
                name=f"{active}_{cell}"
                add(name,format_question(pair,order,active,code,first),prefix,edited[active][key])
                indexed[cell]=panel.group["rows"][name]
            for cell in ("x_remap","y_remap"):
                panel.aligned(f"{active}_base",f"{active}_{cell}",2)
            panel.aligned(f"{active}_base",f"{active}_both",4)
            pair={label:table(label,maps[label],"ABCD") for label in order}
            for variant in ("named","repeat"):
                add(f"{active}_{variant}",format_question(pair,order,active,code,first,variant),prefix,gold)
            tagged={label:table(label,maps[label],"ABCD",tag=True) for label in order}
            add(f"{active}_tagged",format_question(tagged,order,active,code,first),prefix,gold)
            alias={label:("J" if label=="X" else "K") for label in order}
            arbitrary={alias[label]:table(alias[label],maps[label],"ABCD") for label in order}
            add(f"{active}_relabel",
                format_question(arbitrary,[alias[label] for label in order],alias[active],code,first),
                prefix,gold,labels=("J","K"))
            add(f"{active}_select",format_question(pair,order,active,code,first,"select"),
                selection,active,options=["X","Y"])
            isolation=(rule_block("table",f"{subject} from table {active}","ABCD",maps[active])+
                       f"\nCurrent code: {code}.\nColor for {code}:")
            add(f"{active}_isolated",isolation,single_prefix,gold)
            keys=list("ABCD")
            keys[key]="E"
            for variant,fill in (("missing_key",maps[ignored]),("filler",["black","white","pink","brown"])):
                altered=dict(pair)
                altered[ignored]=table(ignored,fill,keys)
                add(f"{active}_{variant}",format_question(altered,order,active,code,first),prefix,gold)
                panel.aligned(f"{active}_base",f"{active}_{variant}",1 if variant=="missing_key" else 5)
            group[active]=indexed
        panel.aligned("X_base","Y_base",1)
        pair={label:table(label,maps[label],"ABCD") for label in order}
        add("no_selector",format_question(pair,order,None,code,first),prefix,colors[key],candidate_gold=False)
        add("no_rule",f"Current code: {code}.\nColor for {code}:",prefix,colors[key],candidate_gold=False)
        group.update(rows=dict(panel.group["rows"]),
                     remap={label:[choice.index(v) for v in (maps[label][key],maps[label][key^1])]
                            for label in order},
                     oracle_router={"X":panel.group["rows"]["X_isolated"],"Y":panel.group["rows"]["Y_isolated"]})
        groups.append(group)
    hashes={r["prompt_hash"] for r in panel.rows}
    assert len(hashes)==len(panel.rows)
    assert Counter(g["stratum"] for g in groups)=={s:size//8 for s in range(8)}
    return panel.rows,groups
