"""Score selector variants and apply the pre-locked selection gate."""


def selected(scores):
    if "logits" in scores:
        return None if scores["tie"] else "XY"[scores["top_candidate"]]
    bits={}
    for label,z in scores.items():
        if z["tie"]:
            return None
        bits[label]=z["top_candidate"]==0
    if sum(bits.values())!=1:
        return None
    return next(label for label,value in bits.items() if value)


def hit(score,gold):
    return int(not score["tie"] and score["top_candidate"]==gold)


def evaluate_selector(model,rows,group,methods,kinds,full=False):
    result={}
    cache={}
    def score(j):
        if j not in cache:
            row=rows[j]
            cache[j]=observe_logits(forward(model,row),row["candidates"])
        return cache[j]
    def assess(index):
        return {label:score(j) for label,j in index.items()} if isinstance(index,dict) else score(index)
    for label,arm in group["arms"].items():
        out={"selectors":{name:assess(arm["selectors"][name]) for name in methods},
             "isolated":score(arm["isolated"]),"named":score(arm["named"])}
        out["combined"]={}
        for kind in kinds:
            chosen=arm["combined"][kind]
            out["combined"][kind]={k:score(j) for k,j in chosen.items()
                                   if full or k in ("base","filler","missing_key")}
        result[label]=out
    return result


def evaluate_alias(model,rows,group,methods):
    def run(j):
        row=rows[j]
        return observe_logits(forward(model,row),row["candidates"])
    def score(values):
        return {label:run(j) for label,j in values.items()} if isinstance(values,dict) else run(values)
    return {label:{k:score(arm["aliases"][k]) for k in methods} for label,arm in group["arms"].items()}


def rates(groups,values,methods,gold):
    outcome={}
    for method in (*methods,"isolated"):
        cells=[]
        for s in range(8):
            for label in ("X","Y"):
                same=[]
                for group,record in zip(groups,values):
                    if group["stratum"]!=s:
                        continue
                    trial=record[label]
                    if method=="isolated":
                        same.append(hit(trial["isolated"],gold[group["arms"][label]["isolated"]]))
                    else:
                        same.append(int(selected(trial["selectors"][method])==label))
                cells.append(dict(stratum=s,label=label,correct=sum(same),count=len(same)))
        outcome[method]=dict(cells=cells,accuracy=sum(c["correct"] for c in cells)/sum(c["count"] for c in cells),
                             minimum=min(c["correct"]/c["count"] for c in cells))
    return outcome


def choose(outcome,methods,gate):
    best=max(methods,key=lambda name:(outcome[name]["minimum"]>=gate,outcome[name]["minimum"],
                                      outcome[name]["accuracy"],-methods.index(name)))
    passed=outcome[best]["minimum"]>=gate and outcome["isolated"]["minimum"]>=gate
    return best,passed
