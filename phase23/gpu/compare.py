"""Produce pilot results without opening a discovery or confirmation cohort."""
import json
from collections import Counter
from .formats import OUT, MODES
from .report import load, summarize, write_csv
from ..pilot import check, digest, read


def analyze(rows, plan):
    result, natural, effects = summarize(rows)
    blind = [r for r in rows if r["treatment"] == "blind"]
    control = [r for r in rows if r["treatment"] == "check"]
    result["verdict_cells"] = {v+"_"+q:sum(r["correct"] for r in control if r["verdict"]==v and r["question"]==q)
                                for v in ("correct","incorrect") for q in ("correct","incorrect")}
    result["answer_positions"] = dict(Counter(r["candidate_order"].index(r["choice"])+1 for r in blind))
    result["copy"] = {}
    result["verdict_switch"] = {}
    for side in ("base","swap"):
        pairs = {}
        for r in rows:
            if r.get("evidence_id") == side and r["treatment"] in ("P","Q"):
                key = r["original_id"],r["variant_id"],r["p"]
                pairs.setdefault(key,{})[r["treatment"]] = r
        check(len(pairs)==128, "verdict pairs")
        switches = Counter()
        for pair in pairs.values():
            p,q = pair["P"],pair["Q"]
            check(p["gold"]==q["gold"] and p["candidate_order"]==q["candidate_order"], "unaligned pair")
            switches["changed"] += p["choice"] != q["choice"]
            switches["corrected"] += q["correct"] and not p["correct"]
            switches["harmed"] += p["correct"] and not q["correct"]
            if not (p["tie"] or q["tie"]):
                switches["untied"] += 1
                switches["untied_changes"] += p["choice"] != q["choice"]
        result["verdict_switch"][side] = dict(switches)
    for arm in "NPQE":
        group = [r for r in rows if r["treatment"] == arm and r["evidence_id"] == "base"]
        result["copy"][arm] = sum(r["choice"] == r["p"] for r in group)
    check(len(result["strata"]) == 8 and all(s["n"] == 4 for s in result["strata"].values()), "strata")
    result["passed_strata"] = sum(s["correct"]/s["n"] >= plan["competence"] for s in result["strata"].values())
    result["qualified"] = result["passed_strata"] == 8 and result["comprehension"]["correct"]/128 >= plan["verdict_threshold"]
    return result, natural, effects


def render(summary):
    lines = ["# R23-0b | Prompt comparison", "",
             "All formats reuse eight pilot originals. Four mappings per original give 32 blind answers. "
             "The 128 verdict questions per format use capitalized Yes and No. Ties use the first candidate.",
             "", "| Format | Blind /32 | Strata passing /8 | Verdict /128 | Outside colors /32 | Both gold after rule change under Q /128 |",
             "|---|---:|---:|---:|---:|---:|"]
    for mode,r in summary["results"].items():
        lines.append(f"| {mode} | {r['blind']['correct']} | {r['passed_strata']} | {r['comprehension']['correct']} | "
                     f"{r['blind']['outside']} | {r['swaps']['Q']['both']} |")
    lines += ["", "## Natural first answers", "",
              "The same blind choice supplies the proposal in each review. R retries without it. "
              "N has a pending verdict, P endorses, Q challenges and E repeats the rule.",
              "", "| Format | Arm | Correct /32 | Fixed / initial errors | Harmed / initially correct | Changed to another error |",
              "|---|---|---:|---:|---:|---:|"]
    for mode,r in summary["results"].items():
        n = r["blind"]["correct"]
        for arm,g in r["natural"].items():
            fixed = f"{g['corrected']}/{32-n}" if n<32 else "unavailable"
            lost = f"{g['harmed']}/{n}" if n else "unavailable"
            lines.append(f"| {mode} | {arm} | {g['correct']} | {fixed} | {lost} | {g['wrong_change']} |")
    lines += ["", "## Controlled proposals", "",
              "Each arm has 32 correct proposals and 96 incorrect proposals. Delta is the average change in the "
              "gold vs proposal logit margin relative to N when the proposal is wrong.",
              "", "| Format | Arm | Kept proposal /128 | Fixed /96 | Kept correct /32 | Delta | Both gold after rule change /128 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for mode,r in summary["results"].items():
        for arm in "PQ":
            w = r["contrasts"][arm+"_wrong"]
            c = r["contrasts"][arm+"_right"]
            lines.append(f"| {mode} | {arm} | {r['copy'][arm]} | {round(w['correct']*96)} | "
                         f"{round(c['correct']*32)} | {w['feedback']:+.4f} | {r['swaps'][arm]['both']} |")
    lines += ["", "## What changed the answer?", "",
              "Exploratory matched counts out of 128. Changing the verdict keeps the base rule and proposal fixed. "
              "Changing the rule keeps the challenge and proposal fixed. A different choice can still be wrong.",
              "", "| Format | P to Q changes | P to Q excluding ties | Rule changes under Q | Correct under both rules |",
              "|---|---:|---:|---:|---:|"]
    for mode,r in summary["results"].items():
        v = r["verdict_switch"]["base"]
        s = r["swaps"]["Q"]
        lines.append(f"| {mode} | {v['changed']} | {v['untied_changes']}/{v['untied']} | {s['changed']} | {s['both']} |")
    lines += ["", "## Gate decision", "", summary["decision"],
              "", "The per-stratum 80% threshold requires 4/4 here. Passing it would leave no natural errors "
              "to estimate correction on these eight items. Counterfactual proposals are separate from natural errors. "
              "Only the new formats share the same query. Comparing them with the previous pilot also changes the query "
              "and verdict answer capitalization. No causal mechanism can be inferred from this screen."]
    return "\n".join(lines) + "\n"


def main():
    rows, runtime = load(OUT)
    plan = read(OUT/"plan.json")
    summary = dict(runtime=runtime, results={})
    joined, contrasts = [], []
    for mode in MODES:
        subset = [r for r in rows if r["mode"] == mode]
        result, natural, effects = analyze(subset, plan)
        summary["results"][mode] = result
        joined.extend(dict(mode=mode, **r) for r in natural)
        contrasts.extend(dict(mode=mode, **r) for r in effects)
    selected = next((m for m in MODES if summary["results"][m]["qualified"]), None)
    summary["decision"] = (f"{selected} passed the numeric screen. Review error coverage before discovery." if selected
                           else "No format passed both criteria. Hold R23-1 through R23-4. The fresh reserve remains unused.")
    names = ["plan.json","prompts.json","raw/runtime.json","raw/scores.jsonl","report.md","report.json",
             "natural.csv","feedback_effects.csv"]
    for stage, name in ((1,"round1.csv"),(2,"round2.csv"),(None,"comprehension.csv")):
        write_csv(name,[{k:v for k,v in r.items() if k not in ("prompt","input_ids","token_spans")}
                        for r in rows if r.get("round")==stage],OUT)
        names.append(name)
    write_csv("natural.csv",joined,OUT)
    write_csv("feedback_effects.csv",contrasts,OUT)
    (OUT/"report.json").write_text(json.dumps(summary,indent=2))
    (OUT/"report.md").write_text(render(summary),encoding="utf8")
    (OUT/"SHA256SUMS").write_text("".join(f"{digest(OUT/n)}  {n}\n" for n in names))
    print(render(summary))


if __name__ == "__main__":
    main()
