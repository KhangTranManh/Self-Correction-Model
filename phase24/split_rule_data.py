"""Build matched selection, lookup and joined color-table questions."""
from random import Random

from phase23.gpu.lookup import demonstrations, rule_block
from phase23.pilot import COLORS
from .extension_data import Panel
from .validity_retry import directed, examples

N=96
STAGES=("select","isolated","retained")


def render_tables(subject, maps, order):
    return "\n".join(f"Table {s}\n"+rule_block("table",subject,"ABCD",maps[s]) for s in order)


def supplied(subject,maps,order,code,chosen):
    return (render_tables(subject,maps,order)+f"\nSelected table: {chosen}.\nCurrent code: {code}.\n"
            f"Color for {code} in table {chosen}:")


def supplied_examples():
    demo=[]
    for i in range(4):
        words=("black","white","pink","brown")
        maps={"X":[words[k^i] for k in range(4)],"Y":[words[k^i^1] for k in range(4)]}
        j=(i//2)+(i%2)*2
        label=("X","Y")[i%2]
        order=("X","Y") if i<2 else ("Y","X")
        demo.append(supplied("sample",maps,order,"ABCD"[j],label)+f" {maps[label][j]}.")
    return "\n\n".join(demo)+"\n\n"


def build(tokenizer):
    panel=Panel(tokenizer,"split-late-block")
    select=examples("instruction",True)
    joined=examples("instruction",False)
    retained=supplied_examples()
    isolated=demonstrations("table")+"\n\n"
    groups=[]
    for i in range(N):
        rng=Random(243150+i)
        stratum,cycle=i%8,i//8
        mapping=rng.sample(COLORS,4)
        shift=(cycle+stratum)%3+1
        maps={"X":mapping,"Y":[mapping[j^shift] for j in range(4)]}
        j=(cycle+stratum)%4
        code="ABCD"[j]
        order=("X","Y") if (cycle+stratum)%2 else ("Y","X")
        asset=f"waypoint marker {300+i}"
        colors=rng.sample([maps[s][j] for s in ("X","Y")],2)
        panel.start("rule",i,"table","paired")
        for label in ("X","Y"):
            target=maps[label][j]
            body=rule_block("table",asset,"ABCD",maps[label])
            select_prompt=directed("instruction",asset,maps,order,code,label,True)
            select_prompt=select_prompt.replace("\nWhich table applies?",f"\nCurrent code: {code}.\nWhich table applies?")
            panel.add("select_"+label,select+select_prompt,["X","Y"],label)
            panel.add("isolated_"+label,isolated+body+f"\nCurrent code: {code}.\nColor for {code}:",colors,target)
            panel.add("retained_"+label,retained+supplied(asset,maps,order,code,label),colors,target)
            panel.add("joined_"+label,joined+directed("instruction",asset,maps,order,code,label),colors,target)
        panel.aligned("select_X","select_Y",1)
        panel.aligned("retained_X","retained_Y",2)
        panel.aligned("joined_X","joined_Y",1)
        groups.append(dict(original=panel.group["original"],stratum=stratum,order=list(order),
                           rows=dict(panel.group["rows"]),x_index=colors.index(maps["X"][j])))
    assert len(panel.rows)==len({r["prompt_hash"] for r in panel.rows})==8*N
    return panel.rows,groups
