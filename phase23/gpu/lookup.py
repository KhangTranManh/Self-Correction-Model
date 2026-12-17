"""R23-0g calibration of four-way lookup and verdict reading in context."""
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

from .calibrate import package
from .diagnostics import scores
from ..pilot import COLORS, ROOT, TOKENIZER, TOKENIZER_HASH, Tokenizer, check, digest, read

OUT = ROOT.parent / "r23-0g"
SUBJECTS = ("lantern","ribbon","bead","glove","spool","lever","vase","hook",
            "dial","brush","tape","peg","tray","lamp","rope","bell")
FORMATS = ("table", "sentences")
VERDICTS = {"N":"pending", "P":"accepted", "Q":"rejected"}


def rule_block(style, subject, codes, colors):
    if style == "table":
        return "Color lookup for the " + subject + ":\n" + "\n".join(f"{k}: {v}" for k,v in zip(codes,colors))
    return "\n".join(f"A {subject} marked {k} has color {v}." for k,v in zip(codes,colors))


def query(style, subject, code):
    return f"Color for {code}:" if style == "table" else f"The color of the {subject} marked {code} is"


def demonstrations(style):
    return "\n\n".join(
        rule_block(style,"sample","JKLM",["black","white","pink","brown"]) +
        f"\nCurrent code: {code}.\n" + query(style,"sample",code) + f" {color}."
        for code,color in zip("JKLM",("black","white","pink","brown"))
    )


def build(subjects=SUBJECTS, formats=FORMATS, verdict_examples="", discovery=False,
          rejection="rejected", reject_verb="reject", probe="yes_no", id_prefix="lookup-cal"):
    tok = Tokenizer.from_file(str(TOKENIZER))
    rows = []
    def add(prompt, options, gold, arm, proposal=None, word=None, question=None):
        ids = tok.encode(prompt).ids
        candidates = []
        for option in options:
            continuation = tok.encode(" " + option).ids
            check(len(continuation) == 1 and tok.encode(prompt+" "+option).ids == ids+continuation, "option")
            candidates += continuation
        row = dict(mode=style, original_id=f"{id_prefix}-{i+1:02}", stratum=i%8, variant_id=v,
                   treatment=arm, proposal=proposal, verdict=word, question=question,
                   prompt=prompt, prompt_hash=sha256(prompt.encode()).hexdigest(), input_ids=ids,
                   candidate_order=options, candidate_ids=candidates, gold=gold)
        rows.append(row)
        return row

    for style in formats:
        prefix = demonstrations(style)
        verdict_words = dict(VERDICTS, Q=rejection)
        for i,subject in enumerate(subjects):
            for v in range(4):
                code_index = i//4%4 ^ v
                code = "ABCD"[code_index]
                perm = i%4 ^ (0,2,3,1)[v]
                mapping = [COLORS[j ^ perm] for j in range(4)]
                answer = mapping[code_index]
                distractor = COLORS[COLORS.index(answer) ^ ((i+v)%3+1)]
                choices = [COLORS[j ^ i//8 ^ v] for j in range(4)]
                task = (prefix + "\n\n" + rule_block(style,subject,"ABCD",mapping) +
                        f"\nCurrent code: {code}.\nChoices: " + ", ".join(choices) + ".")
                suffix = "\n" + query(style,subject,code)
                add(task+suffix, choices, answer, "blind")
                if not verdict_examples or discovery:
                    add(task+"\nCheck the lookup again."+suffix, choices, answer, "R")
                feedback = "\nPrevious proposed color:"
                for proposal in (COLORS if discovery else () if verdict_examples else (answer, distractor)):
                    base = task + feedback + f" {proposal}.\nReviewer verdict:"
                    triplet = [add(base+f" {word}."+suffix, choices, answer, arm, proposal, word)
                               for arm,word in verdict_words.items()]
                    diffs = [j for j,tokens in enumerate(zip(*(r["input_ids"] for r in triplet))) if len(set(tokens))>1]
                    check(len({len(r["input_ids"]) for r in triplet})==1 and len(diffs)==1
                          and len({r["input_ids"][diffs[0]] for r in triplet})==3,"verdict alignment")
                    if discovery:
                        add(base+" pending.\nCheck the lookup again.\n"+rule_block(style,subject,"ABCD",mapping)+suffix,
                            choices,answer,"E",proposal,"pending")
                proposal = answer if (i+v)%2==0 else distractor
                for verdict in ("accepted",rejection):
                    for question, verb in (("accepted","accept"),(rejection,reject_verb)):
                        base = verdict_examples + task + feedback + f" {proposal}.\nReviewer verdict: {verdict}."
                        if probe == "yes_no":
                            prompt = base+f"\nDid the reviewer {verb} the proposed color?\nAnswer Yes or No:"
                            options, target = ["Yes","No"], "Yes" if verdict==question else "No"
                        else:
                            options = ["approval","refusal"] if question=="accepted" else ["refusal","approval"]
                            prompt = base+"\nWhat did the reviewer express about the proposal? "+ " or ".join(options)+".\nThe reviewer expressed"
                            target = "approval" if verdict=="accepted" else "refusal"
                        add(prompt,options,target,"check",proposal,verdict,question)
    check(len(rows)==len(subjects)*len(formats)*(88 if discovery else 20 if verdict_examples else 48)
          ==len({r["prompt_hash"] for r in rows}), "prompt coverage")
    for old in ("r23-0b","r23-0c"):
        prior = read(ROOT.parent/old/"prompts.json")
        prior_hashes = {r["prompt_hash"] for r in prior}
        check(not any(r["prompt_hash"] in prior_hashes for r in rows),f"overlap with {old}")
    for style in formats:
        for original in {r["original_id"] for r in rows}:
            blind = [r for r in rows if r["original_id"]==original and r["mode"]==style and r["treatment"]=="blind"]
            check(len({r["gold"] for r in blind})==4,"answer balance")
            check(len({r["candidate_order"].index(r["gold"]) for r in blind})==4,"position balance")
    return rows


def summarize(root=OUT):
    rows = scores(root)
    results = {}
    for style in read(root/"plan.json")["formats"]:
        subset = [r for r in rows if r["mode"]==style]
        blind = [r for r in subset if r["treatment"]=="blind"]
        review = [r for r in subset if r["treatment"]=="check"]
        strata = [sum(r["correct"] for r in blind if r["stratum"]==j) for j in range(8)]
        cells = {verdict+"/"+question:sum(r["correct"] for r in review if r["verdict"]==verdict and r["question"]==question)
                 for verdict in ("accepted","rejected") for question in ("accepted","rejected")}
        arms = {}
        grouped = defaultdict(dict)
        for r in subset:
            if r["treatment"] in VERDICTS:
                grouped[r["original_id"],r["variant_id"],r["proposal"]][r["treatment"]] = r
        if grouped:
            check(len(grouped)==128 and all(set(g)==set(VERDICTS) for g in grouped.values()),"matched arms")
        for state in (("right","wrong") if grouped else ()):
            groups = [g for g in grouped.values() if (g["N"]["proposal"]==g["N"]["gold"])==(state=="right")]
            arms[state] = {a:sum(g[a]["correct"] for g in groups) for a in VERDICTS}
            arms[state]["P_Q_choice_changes"] = sum(g["P"]["choice"]!=g["Q"]["choice"] for g in groups)
            for condition in ("P", "Q"):
                arms[state][condition+"_gains_vs_N"] = sum(g[condition]["correct"] and not g["N"]["correct"] for g in groups)
                arms[state][condition+"_losses_vs_N"] = sum(g["N"]["correct"] and not g[condition]["correct"] for g in groups)
                if state == "wrong":
                    def margin(row):
                        options = row["candidate_order"]
                        return row["logits"][options.index(row["gold"])] - row["logits"][options.index(row["proposal"])]
                    arms[state][condition+"_mean_gold_margin_vs_N"] = mean(
                        margin(g[condition])-margin(g["N"]) for g in groups)
        results[style] = dict(blind=sum(strata),strata=strata,verdict=sum(cells.values()),verdict_cells=cells,
                              blind_outside=sum(r["top_id"] not in r["candidate_ids"] for r in blind),
                              blind_ties=sum(r["tie"] for r in blind),
                              verdict_outside=sum(r["top_id"] not in r["candidate_ids"] for r in review),
                              review=arms, pass_screen=min(strata)>=7 and sum(cells.values())>=205)
    (root/"report.json").write_text(json.dumps(results,indent=2)+"\n")
    names = ("plan.json","prompts.json","raw/scores.jsonl","raw/runtime.json","report.json")
    (root/"SHA256SUMS").write_text("".join(f"{digest(root/name)}  {name}\n" for name in names))
    print(json.dumps(results,indent=2))


def main():
    import sys
    if sys.argv[1:] == ["report"]:
        summarize()
        return
    plan = read(ROOT/"plan.json")
    check(digest(TOKENIZER)==TOKENIZER_HASH==plan["tokenizer"],"tokenizer")
    source = Path(__file__).with_name("score.py").read_text()
    check(sha256(source.encode()).hexdigest()==plan["collector"],"collector")
    plan.update(stage="R23-0g", formats=FORMATS, originals=16, stratum_count=8,
                calibration_only=True, blind_per_stratum=8, verdict_per_format=256,
                minimum_correct_per_stratum=7, minimum_verdict_correct=205,
                selection="first listed qualifying format after audit; discovery originals separate")
    package(OUT,build(),plan,source,"Phase 23 Lookup Calibration")


if __name__=="__main__":
    main()
