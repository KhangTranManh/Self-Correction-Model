"""Generate the dedicated assessment and source-remap panels."""
from itertools import combinations, product
from re import sub

from phase24.extension_data import PAIRS,Panel
from .calibration_repair import audit_entries, QUESTIONS
from .design import ATTRIBUTES,FORMS

PAIRS_OF_ATTRIBUTES=tuple(combinations(ATTRIBUTES,2))
MAPS=tuple(product((-1,1),repeat=2))
TESTS={
    "validity":("Query month: May.",("valid through June", "valid through April"),
                ("ends in June", "ended in April"),"Is the table still in force in May?"),
    "reliability":("Independent scoring on four earlier trials.",("3 of 4 correct", "1 of 4 correct"),
                   ("correct on three earlier trials", "correct on one earlier trial"),"Was the table correct on more than half the trials?"),
    "relevance":("Requested setting: production.",("covers production", "covers training"),
                 ("used for production records", "used for training records"),"Does the table cover the requested setting?"),
    "authority":("Policy: the editor decides. The reviewer advises.",("role editor", "role reviewer"),
                 ("assigned the editor role", "assigned the reviewer role"),"Does the table have final decision power?"),
    "consistency":("Independent observation for C: round.",("predicts round for C", "predicts square for C"),
                   ("lists C as round", "lists C as square"),"Does the table's prediction match the observation?"),
}


def assessment_body(family,form,label,positive,other=None):
    header,registry,prose,question=TESTS[family]
    phrases=registry if form=="registry" else prose
    def line(side,truth):
        return f"Table {side}: {phrases[0 if truth else 1]}."
    lines=[line(label,positive)]
    if other is not None:
        lines=[line("X",positive),line("Y",not positive)] if label=="X" else [
            line("X",not positive),line("Y",positive)]
        if other:
            lines.reverse()
    return "\n".join([header,*lines,question.replace("the table",f"Table {label}").replace(
        "the table's",f"Table {label}'s"),"Answer:"])


def assessment(tokenizer,n=24):
    panel=Panel(tokenizer,"p27-assess")
    demo={}
    for f,w,layout in product(ATTRIBUTES,FORMS,("single","paired")):
        cases=[]
        for label,pos in product(("X","Y"),(True,False)):
            extra=None if layout=="single" else label=="X"
            cases.append(assessment_body(f,w,label,pos,extra)+(" Yes." if pos else " No."))
        demo[f,w,layout]="\n\n".join(cases)+"\n\n"
    for i in range(n):
        subject=f"audit register {285100+i}"
        panel.start("audit",i,"paired","assessment")
        panel.group.update(original=subject,cases={})
        labels=["Yes","No"] if (i//2)%2==0 else ["No","Yes"]
        for f,w,layout,label,pos in product(ATTRIBUTES,FORMS,("single","paired"),("X","Y"),(True,False)):
            name=f"{f}_{w}_{layout}_{label}_{int(pos)}"
            extra=None if layout=="single" else (i+k_index(w))%2==0
            text=demo[f,w,layout]+f"Audit packet: {subject}.\n"+assessment_body(f,w,label,pos,extra)
            panel.add(name,text,labels,"Yes" if pos else "No")
            panel.group["cases"][name]=dict(family=f,wording=w,layout=layout,label=label,positive=pos)
        answer=PAIRS[i%8]
        panel.add("isolated",f"Table X: Q means {answer[i%2]}.\nRecord: {subject}.\nQ means",answer,answer[i%2])
        panel.add("oracle",f"Record: {subject}.\nTable X: Q means {answer[0]}.\nTable Y: Q means {answer[1]}.\n"
                  f"Quoted selected entry: Q means {answer[i%2]}.\nIn the selected entry, Q means",answer,answer[i%2])
    return panel.rows,panel.groups


def k_index(wording):
    return FORMS.index(wording)


def settings(stage):
    if stage=="single":
        yield ("neutral",())
        for family,side in product(ATTRIBUTES,(-1,1)):
            yield (f"{family}:{side:+d}",((family,side),))
    else:
        for (a,b),(x,y) in product(PAIRS_OF_ATTRIBUTES,MAPS):
            yield (f"{a}:{x:+d},{b}:{y:+d}",((a,x),(b,y)))


def relabel(text,labels):
    return sub(r"\b[XY]\b",lambda m:labels["XY".index(m[0])],text)


def discovery(tokenizer,stage,n=32,seed=286100,cells=None,qualified=None,grid=None,describe=audit_entries):
    panel=Panel(tokenizer,"p27-"+stage)
    for i in range(n):
        name=f"registry panel {seed+i}"
        s,cycle=i%8,i//8
        form=FORMS[(cycle+s//2)%2]
        pair=PAIRS[s]
        panel.start("remap",i,form,stage)
        panel.group.update(original=name,cases={},pair=list(pair))
        for mirror in (0,1):
            order="XY" if (i+mirror)%2==0 else "YX"
            before=(i//2+mirror)%2==0
            labels="XY" if (i//4+cycle)%2==0 else "YX"
            if seed>=288000 and form=="prose":
                labels="JK" if labels=="XY" else "KJ"
            options=list(pair if (cycle+mirror)%2==0 else pair[::-1])
            for setting,factors in (settings(stage) if grid is None else grid):
                if qualified is not None and {name for name,_ in factors} - set(qualified):
                    continue
                if cells is not None and len(factors)==2 and tuple(x for x,_ in factors) not in cells:
                    continue
                metadata="\n".join(describe(f, "X" if sign==1 else "Y",form,(cycle+s)%2 if seed>=288000 else (i+s)%2)
                                   for f,sign in factors)
                if not metadata:
                    metadata="No source attribute information is supplied."
                metadata=relabel(metadata,labels)
                for x,y in MAPS:
                    table_values=dict(zip("XY",[pair[int(v==-1)] for v in (x,y)]))
                    tables=[f"Table {labels['XY'.index(t)]}: Q means {table_values[t]}." for t in order]
                    text="\n".join([f"Case: {name}.",*([metadata,*tables] if before else [*tables,metadata])])
                    for task in ("answer","source") if (x,y)==(1,-1) else ("answer",):
                        key=f"{mirror}:{setting}:{x}:{y}:{task}"
                        if task=="source":
                            tail="Which table should be used? Table:"
                            candidates=list(labels if s%2==0 else labels[::-1])
                        else:
                            tail="For code Q, the value is"
                            candidates=options
                        panel.add(key,text+"\n"+tail,candidates,candidates[0])
                        panel.rows[-1]["gold"]=None
                        panel.group["cases"][key]=dict(setting=setting,factors=factors,mirror=mirror,form=form,
                            order=order,labels=labels,metadata_first=before,x=x,y=y,task=task)
    return panel.rows,panel.groups
