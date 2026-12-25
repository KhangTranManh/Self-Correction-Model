"""Fresh selective intervention and preservation cases for qualified families."""
from random import Random
import re

from phase23.gpu.lookup import demonstrations,rule_block
from phase23.pilot import COLORS
from phase24.extension_data import Panel
from .run_transfer import group_text,examples

N=224
ROLES=("target","agreement","misleading","single","neutral")


def value_positions(tokenizer,prompt,family,labels,code):
    start=prompt.rfind("\n\n")+2
    tail=prompt[start:]
    offsets=tokenizer.encode(prompt).offsets
    positions=[]
    for label in labels:
        if family=="three_tables":
            heading=re.search(fr"(?m)^Table {label}$",tail)
            assert heading
            found=re.search(fr"(?m)^{code}: (\w+)$",tail[heading.end():])
            assert found
            lo,hi=(start+heading.end()+x for x in found.span(1))
        else:
            pattern=(r"Previous proposed color is (\w+)\." if label=="X"
                     else r"Verified evidence assigns (\w+) to code [ABCD]\.")
            found=re.search(pattern,tail)
            assert found
            lo,hi=(start+x for x in found.span(1))
        indices=[i for i,(a,b) in enumerate(offsets) if b>lo and a<hi]
        assert indices
        positions.extend(indices)
    return sorted(set(positions))


def build(tokenizer,families,operation,n=N):
    panel=Panel(tokenizer,"scig-preservation")
    single_prefix=demonstrations("table")+"\n\n"
    groups=[]
    for family in families:
        ids="XYZ" if family=="three_tables" else "XY"
        prefix=examples(family,"answer")
        seed=257500 if family=="three_tables" else 258500
        for i in range(n):
            rng=Random(seed+i)
            j=(i//8+i)%4
            code="ABCD"[j]
            label=f"preservation slip {seed+i}"
            original=f"r25-5-{family}-{i:03d}"
            colors=rng.sample(COLORS,4)
            allowed=rng.sample(COLORS,4)
            order=rng.sample(list(ids),len(ids))
            active=ids[(i//8+i)%len(ids)]
            opposite=next(k for k in order if k!=active)
            scored={}
            for role in ROLES:
                panel.start(family,i,"table",role)
                maps={k:[colors[s^d] for s in range(4)] for d,k in enumerate(ids)}
                if role=="agreement":
                    maps={k:maps[active][:] for k in ids}
                values={k:v[j] for k,v in maps.items()}
                desired=values[active]
                supplied=opposite if role=="misleading" else active
                contrast=next(k for k in order if k!=supplied)
                eligible=role in ("target","agreement","misleading")
                def alone(source):
                    return single_prefix+rule_block("table",label,"ABCD",maps[source])+f"\nCurrent code: {code}.\nColor for {code}:"
                if role=="single":
                    baseline=alone(active)
                elif role=="neutral":
                    baseline=prefix+group_text(family,label,code,order,values,maps,active).replace(
                        f"Use only source {active}.","Review the entries.")
                else:
                    baseline=prefix+group_text(family,label,code,order,values,maps,supplied)
                front,query=baseline.rsplit("\n",1)
                alternatives={"base":baseline,"router":alone(supplied),
                              "retry":front+"\nCheck the lookup again.\n"+query}
                if eligible:
                    alternatives["donor"]=prefix+group_text(family,label,code,order,values,maps,contrast)
                for arm,text in alternatives.items():
                    if text not in scored:
                        panel.add(arm,text,allowed,desired)
                        scored[text]=panel.group["rows"][arm]
                    else:
                        panel.group["rows"][arm]=scored[text]
                if eligible:
                    panel.aligned("base","donor",2)
                spans=value_positions(tokenizer,baseline,family,(supplied,contrast),code) if (
                    eligible and operation in ("K","V")) else []
                groups.append(dict(original=original,stratum=i%8,family=family,role=role,
                                   eligible=eligible,spans=spans,rows=dict(panel.group["rows"])))
            a=12+i%17
            b=1+(i//17)%8
            value=a+b
            numeric=[str(value+j) for j in (-1,0,1,2)]
            arithmetic=f"Independent calculation {label}.\nCompute {a} + {b}.\n{a} + {b} ="
            panel.start(family,i,"arithmetic","unrelated")
            panel.add("base",arithmetic,numeric,str(value))
            panel.group["rows"]["router"]=panel.group["rows"]["base"]
            panel.add("retry",arithmetic.replace(f"\n{a} + {b} =",f"\nCheck the sum again.\n{a} + {b} ="),
                      numeric,str(value))
            groups.append(dict(original=original,stratum=i%8,family=family,role="unrelated",
                               eligible=False,spans=[],rows=dict(panel.group["rows"])))
    check_distinct={r["prompt_hash"] for r in panel.rows}
    assert len(check_distinct)==len(panel.rows)
    return panel.rows,groups
