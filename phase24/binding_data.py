"""Freeze independent remaps of the selected and rejected tables."""
from random import Random

from phase23.gpu.lookup import demonstrations, rule_block
from phase23.pilot import COLORS
from .extension_data import Panel
from .split_rule_data import render_tables

N=96
CELLS=("base","selected","ignored","both")
BLOCKS=(30,31,32)


def question(subject,maps,order,code,active,probe=False):
    tail="Selected table:" if probe else f"Color for {code}:"
    return (render_tables(subject,maps,order)+f"\nUse only table {active}.\n"
            f"Current code: {code}.\n"+tail)


def examples(probe):
    results=[]
    for i in range(4):
        colors=("black","white","pink","brown")
        maps={"X":[colors[j^i] for j in range(4)],"Y":[colors[j^i^1] for j in range(4)]}
        code=(i//2)+2*(i%2)
        table=("X","Y")[i%2]
        order=("X","Y") if i<2 else ("Y","X")
        output=table if probe else maps[table][code]
        results.append(question("sample",maps,order,"ABCD"[code],table,probe)+f" {output}.")
    return "\n\n".join(results)+"\n\n"


def swap(values,j):
    copy=values[:]
    copy[j],copy[j^1]=copy[j^1],copy[j]
    return copy


def build(tokenizer):
    panel=Panel(tokenizer,"source-binding")
    joined_prefix=examples(False)
    select_prefix=examples(True)
    single_prefix=demonstrations("table")+"\n\n"
    groups=[]
    for i in range(N):
        s,j=i%8,i//8
        rng=Random(246093+i)
        x=rng.sample(COLORS,4)
        maps={"X":x,"Y":[x[k^2] for k in range(4)]}
        key=(s+j)%4
        code="ABCD"[key]
        order=("X","Y") if (s+j)%2 else ("Y","X")
        subject=f"dispatch tag {i+509}"
        choices=rng.sample(COLORS,4)
        panel.start("rule",i,"table","paired")
        group=dict(original=panel.group["original"],stratum=s,fold=j%4,order=list(order),arms={})
        for active,other in (("X","Y"),("Y","X")):
            lookup={}
            active_pair=[choices.index(maps[active][key]),choices.index(maps[active][key^1])]
            inactive_pair=[choices.index(maps[other][key]),choices.index(maps[other][key^1])]
            assert len(set(active_pair+inactive_pair))==4
            for cell in CELLS:
                used={t:maps[t] for t in order}
                if cell in ("selected","both"):
                    used[active]=swap(used[active],key)
                if cell in ("ignored","both"):
                    used[other]=swap(used[other],key)
                p=joined_prefix+question(subject,used,order,code,active)
                name=active+"_"+cell
                panel.add(name,p,choices,used[active][key],used[other][key])
                lookup[cell]=panel.group["rows"][name]
                if cell=="base":
                    # Record the exact token that supplies the table-selection cue.
                    offset=p.rindex(f"Use only table {active}.")+len("Use only table ")
                    tokenized=tokenizer.encode(p)
                    positions=[k for k,(a,b) in enumerate(tokenized.offsets) if a<=offset<b]
                    assert len(positions)==1
                    lookup["cue"]=positions[0]
                elif cell!="both":
                    panel.aligned(active+"_base",name,2)
            panel.add(active+"_select",select_prefix+question(subject,maps,order,code,active,True),
                      ["X","Y"],active)
            body=rule_block("table",subject,"ABCD",maps[active])
            panel.add(active+"_single",single_prefix+body+f"\nCurrent code: {code}.\nColor for {code}:",
                      choices,maps[active][key])
            lookup.update(select=panel.group["rows"][active+"_select"],
                          single=panel.group["rows"][active+"_single"],
                          selected_pair=active_pair,ignored_pair=inactive_pair)
            group["arms"][active]=lookup
        panel.aligned("X_base","Y_base",1)
        groups.append(group)
    assert len(panel.rows)==len({r["prompt_hash"] for r in panel.rows})==12*N
    return panel.rows,groups
