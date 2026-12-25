"""Fresh paired prompts for the P0 dose by rule validity experiment."""
from hashlib import sha256

from .extension_data import PAIRS, Panel

FORMATS=("table","prose")
COUNTS={"calibration":40,"fresh":96}
NOUNS=("valve","latch","chamber","hearth","bin","dome","robot","horn",
       "panel","clamp","drum","furnace","crate","cabin","monitor","bell")
KEYS=(("up","down"),("left","right"),("north","south"),("east","west"))
ARMS=("single_a","single_b","a_active","b_active","probe_a","probe_b")


def prompt(style,asset,keys,pair,order,key,arm,probe=False):
    maps={"A":pair,"B":pair[::-1]}
    if style=="table":
        def rule(source):
            x,y=maps[source]
            return f"Rule {source}\n{keys[0]}: {x}\n{keys[1]}: {y}"
    else:
        def rule(source):
            x,y=maps[source]
            return f"Rule {source} says {keys[0]} gives {x} and {keys[1]} gives {y}."
    if arm.startswith("single"):
        source=arm[-1].upper()
        return f"Device: {asset}\n{rule(source)}\nInput: {key}\nOutput:"
    active="A" if arm in ("a_active","probe_a") else "B"
    status={s:"active" if s==active else "expired" for s in order}
    lines=[f"Status of {s}: {status[s]}." for s in order[::-1]]
    question="Active rule:" if probe else f"Input: {key}\nOutput:"
    return "\n".join((f"Device: {asset}",*(rule(s) for s in order),*lines,question))


def prefix(style,probe):
    instructions=("Read the active rule and use it to look up the output. Ignore the expired rule."
                  if not probe else "Use the status labels to identify the active rule. Answer A or B.")
    examples=[]
    for i in range(4):
        asset=("sample lock","sample jar","sample bulb","sample pump")[i]
        start=("up","down")[i//2]
        pair=("red","blue") if i%2==0 else ("green","yellow")
        label=("a_active","b_active")[i%2]
        order=("A","B") if i//2==0 else ("B","A")
        answer=("A","B")[i%2] if probe else pair[i//2 ^ i%2]
        examples.append(prompt(style,asset,("up","down"),pair,order,start,label,probe)+f" {answer}.")
    return instructions+"\n\n"+"\n\n".join(examples)+"\n\n"


def build(tokenizer):
    rows,items=[],[]
    for split,count in COUNTS.items():
        panel=Panel(tokenizer,"p0-"+split)
        for i in range(count):
            s,j=i%8,i//8
            opts=PAIRS[s]
            keys=KEYS[(j+s)%4]
            pair=opts[::-1] if (j//2+s)%2 else opts
            key_index=(j+s)%2
            key=keys[key_index]
            a,b=pair[key_index],pair[1-key_index]
            order=("A","B") if (j//3+s)%2 else ("B","A")
            asset=f"{NOUNS[(j+3*s)%16]} {('K' if split=='calibration' else 'T')}{i+101}"
            formats={}
            for style in FORMATS:
                panel.start("rule",i,style,"paired")
                for arm,answer in zip(ARMS,(a,b,a,b,"A","B")):
                    probe=arm.startswith("probe")
                    lead=prefix(style,probe) if not arm.startswith("single") else "Use the displayed rule to look up the output.\n\n"
                    options=["A","B"] if probe else list(opts)
                    text=lead+prompt(style,asset,keys,pair,order,key,arm,probe)
                    panel.add(arm,text,options,answer)
                panel.aligned("a_active","b_active",2)
                panel.aligned("probe_a","probe_b",2)
                formats[style]={k:v+len(rows) for k,v in panel.group["rows"].items()}
            items.append(dict(original=panel.group["original"],stratum=s,split=split,formats=formats,
                              a_index=opts.index(a),b_index=opts.index(b),source_first=order[0]))
        rows.extend(panel.rows)
    assert len({x["prompt_hash"] for x in rows})==len(rows)
    return rows,items
