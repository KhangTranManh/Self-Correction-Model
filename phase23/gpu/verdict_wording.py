"""Compare verdict words and two probes before opening Phase 23 discovery."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from .lookup import ROOT, build, package, scores, check, digest, read
from .verdict_calibration import OUT as LAST

OUT = ROOT.parent / "r23-0i"
SUBJECTS = ("ladle","bucket","shovel","tongs","candle","shelf","blanket","plank",
            "crate","flask","bottle","handle","panel","vial","shutter","ruler",
            "tent","brushwood","needle","crank","sandal","hood","sponge","chisel")
WORDS = (("declined","decline"),("denied","deny"),("dismissed","dismiss"),("rejected","reject"))
PROBES = ("yes_no","paraphrase")


def examples(word, verb, probe):
    rows = []
    for verdict in ("accepted",word):
        for question, action in (("accepted","accept"),(word,verb)):
            intro = f"Previous proposed color: black.\nReviewer verdict: {verdict}."
            if probe == "yes_no":
                rows.append(intro+f"\nDid the reviewer {action} the proposed color?\nAnswer Yes or No: "+
                            ("Yes" if verdict==question else "No"))
            else:
                options = "approval or refusal" if question=="accepted" else "refusal or approval"
                rows.append(intro+f"\nWhat did the reviewer express about the proposal? {options}.\nThe reviewer expressed "+
                            ("approval" if verdict=="accepted" else "refusal"))
    return "\n\n".join(rows)+"\n\n"


def prepare():
    all_rows = []
    for word,verb in WORDS:
        for probe in PROBES:
            rows = build(SUBJECTS,("table",),examples(word,verb,probe),
                         rejection=word,reject_verb=verb,probe=probe,id_prefix="lookup-wording")
            if not all_rows:
                all_rows.extend(r for r in rows if r["treatment"]=="blind")
            for row in rows:
                if row["treatment"]=="check":
                    all_rows.append(dict(row,wording=word,probe=probe))
    check(len(all_rows)==3168==len({r["prompt_hash"] for r in all_rows}),"unique prompts")
    prior = read(LAST/"plan.json")
    source = Path(__file__).with_name("score.py").read_text()
    check(sha256(source.encode()).hexdigest()==prior["collector"],"collector")
    plan={k:prior[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="R23-0i",original_subjects=SUBJECTS,wordings=WORDS,probes=PROBES,originals=24,
                minimum_correct_per_stratum=10,minimum_verdict_correct=308,verdict_per_condition=384,
                selection="first passing condition in word order, then yes_no before paraphrase")
    package(OUT,all_rows,plan,source,"Phase 23 Verdict Wording")


def report():
    rows=scores(OUT)
    plan=read(OUT/"plan.json")
    blind=[r for r in rows if r["treatment"]=="blind"]
    strata=[sum(r["correct"] for r in blind if r["stratum"]==i) for i in range(8)]
    result=dict(blind=sum(strata),strata=strata,selected=None,conditions=[])
    for word,verb in plan["wordings"]:
        for probe in plan["probes"]:
            subset=[r for r in rows if r.get("wording")==word and r.get("probe")==probe]
            check(len(subset)==plan["verdict_per_condition"],"condition coverage")
            cells={f"{x}/{y}":sum(r["correct"] for r in subset if r["verdict"]==x and r["question"]==y)
                   for x in ("accepted",word) for y in ("accepted",word)}
            passed=min(strata)>=plan["minimum_correct_per_stratum"] and sum(cells.values())>=plan["minimum_verdict_correct"]
            row=dict(word=word,verb=verb,probe=probe,verdict_correct=sum(cells.values()),cells=cells,
                     outside=sum(r["top_id"] not in r["candidate_ids"] for r in subset),pass_screen=passed)
            result["conditions"].append(row)
            if passed and result["selected"] is None:
                result["selected"]=row
    (OUT/"report.json").write_text(json.dumps(result,indent=2)+"\n")
    names=("plan.json","prompts.json","raw/scores.jsonl","raw/runtime.json","report.json")
    (OUT/"SHA256SUMS").write_text("".join(f"{digest(OUT/n)}  {n}\n" for n in names))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    report() if sys.argv[1:]==["report"] else prepare()
