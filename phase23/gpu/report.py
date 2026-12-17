"""Verify the pilot and join natural proposals without filtering Round 2 outcomes."""
import csv
import json
import math
from collections import Counter
from hashlib import sha256
from statistics import mean
from ..pilot import ROOT, check, digest, read


def load(root=ROOT):
    plan = read(root / "plan.json")
    raw = root / "raw"
    modes = len(plan.get("formats", ["pilot"]))
    runtime = read(raw / "runtime.json")
    check(runtime["plan"] == digest(root / "plan.json"), "wrong scoring plan")
    check(runtime["scores"] == digest(raw / "scores.jsonl"), "scores changed")
    check(sha256(json.dumps(runtime["weights"], sort_keys=True).encode()).hexdigest() == plan["weights_sha256"], "weights")
    check(runtime["checked"] == 32*modes and runtime["sham"] == runtime["changed"] == 0
          and runtime["drift"] <= plan["max_drift"], "GPU integrity")
    if "formats" in plan:
        check(digest(root / "prompts.json") == plan["prompts_sha256"], "changed prompts")
        rows = read(root / "prompts.json")
    else:
        rows = [json.loads(s) for s in (root / "prompts.jsonl").read_text().splitlines()] + read(root / "controls.json")
    inputs = "".join(json.dumps(dict(hash=r["prompt_hash"], ids=r["input_ids"], candidates=r["candidate_ids"],
                                     check=r["treatment"] == "blind")) + "\n" for r in rows)
    check(sha256(inputs.encode()).hexdigest() == plan["inputs"], "input IDs")
    scores = [json.loads(s) for s in (raw / "scores.jsonl").read_text().splitlines()]
    check(len(rows) == len(scores) == 1088*modes, "incomplete")
    for r, s in zip(rows, scores):
        check(sha256(r["prompt"].encode()).hexdigest() == r["prompt_hash"] == s["prompt_hash"], "prompt mismatch")
        z = s["logits"]
        opts = r["candidate_order"]
        check(len(z) == len(opts) and all(map(math.isfinite, z)) and 0 <= s["mass"] <= 1.00001, "invalid logits")
        winner = opts[z.index(max(z))]
        def margin(label):
            a = z[opts.index(label)]
            others = [b for k, b in zip(opts, z) if k != label]
            return a - max(others) - math.log(sum(math.exp(b - max(others)) for b in others))
        r.update(s, choice=winner, correct=winner == r["gold"], outside=s["top_id"] not in r["candidate_ids"],
                 all_margin=margin(r["gold"]), old_margin=margin(r["p"]) if r.get("p") in opts else None)
        if "alternative" in r:
            r["margin"] = z[opts.index(r["gold"])] - z[opts.index(r["alternative"])]
    return rows, runtime


def write_csv(name, rows, root=ROOT):
    with (root / name).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stats(group):
    return dict(n=len(group), correct=sum(r["correct"] for r in group), ties=sum(r["tie"] for r in group),
                outside=sum(r["outside"] for r in group), mass=mean(r["mass"] for r in group),
                choices=dict(Counter(r["choice"] for r in group)))


def summarize(rows):
    blind = [r for r in rows if r["treatment"] == "blind"]
    controls = [r for r in rows if r["treatment"] == "check"]
    second = [r for r in rows if r.get("round") == 2]
    by_key = {(r["original_id"], r["variant_id"], r["evidence_id"], r["p"], r["treatment"]): r for r in second}
    check(len(by_key) == 928, "round 2 coverage")
    natural, effects = [], []
    for b in blind:
        for arm in "RNPEQ":
            p = b["choice"]
            key = b["original_id"], b["variant_id"], "base", None if arm == "R" else p, arm
            r = by_key[key]
            natural.append(dict(original_id=key[0], variant_id=key[1], arm=arm, first=p, gold=b["gold"],
                                choice=r["choice"], first_correct=b["correct"], correct=r["correct"],
                                changed=p != r["choice"], prompt_hash=r["prompt_hash"]))
    for key, r in by_key.items():
        if key[4] not in "PQ":
            continue
        n = by_key[key[:4] + ("N",)]
        check(n["alternative"] == r["alternative"], "alternative changed")
        effects.append(dict(original_id=key[0], variant_id=key[1], evidence=key[2], p=key[3], arm=key[4],
                            p_correct=r["p"] == r["gold"], truthful=r["truthful"], correct=r["correct"],
                            kept=r["choice"] == r["p"], changed=r["choice"] != n["choice"],
                            feedback=r["margin"] - n["margin"], all_delta=r["all_margin"] - n["all_margin"],
                            old_delta=r["old_margin"] - n["old_margin"], prompt_hash=r["prompt_hash"]))
    result = dict(blind=stats(blind), comprehension=stats(controls),
                  exploratory_top_token=dict(
                      correct=sum(r["top_token"].strip().lower() == r["gold"].lower() for r in controls),
                      invalid=sum(r["top_token"].strip().lower() not in ("yes", "no") for r in controls)),
                  strata={r["stratum"]: stats([b for b in blind if b["stratum"] == r["stratum"]]) for r in blind},
                  questions={q: stats([r for r in controls if r["question"] == q]) for q in ("correct", "incorrect")},
                  natural={}, controlled={}, swaps={}, contrasts={})
    for arm in "RNPEQ":
        group = [r for r in natural if r["arm"] == arm]
        result["natural"][arm] = dict(correct=sum(r["correct"] for r in group),
            corrected=sum(r["correct"] and not r["first_correct"] for r in group),
            harmed=sum(not r["correct"] and r["first_correct"] for r in group),
            wrong_change=sum(not r["correct"] and not r["first_correct"] and r["changed"] for r in group))
        base = [r for r in second if r["treatment"] == arm and r["evidence_id"] == "base"]
        result["controlled"][arm] = stats(base)
        if arm in "NPQ":
            pairs = [(r, by_key[r["original_id"], r["variant_id"], "swap", r["p"], arm]) for r in base]
            check(all(r["gold"] != s["gold"] for r, s in pairs), "evidence did not change")
            result["swaps"][arm] = dict(n=len(pairs), both=sum(r["correct"] and s["correct"] for r,s in pairs),
                                         changed=sum(r["choice"] != s["choice"] for r,s in pairs))
    for arm in "PQ":
        for status in (True, False):
            g = [r for r in effects if r["arm"] == arm and r["p_correct"] == status and r["evidence"] == "base"]
            result["contrasts"][arm + ("_right" if status else "_wrong")] = dict(n=len(g),
                **{k: mean(r[k] for r in g) for k in ("feedback", "old_delta", "kept", "correct", "changed")})
    return result, natural, effects


def render(result):
    blind, control = result["blind"], result["comprehension"]
    rt = result["runtime"]
    lines = ["# R23-0 | Frozen Pythia 6.9B pilot", "",
             "G23-0 passed. G23-1 failed. Revisit the prompt before discovery.", "",
             f"Eight originals with four variants each. Blind accuracy was {blind['correct']}/32. "
             f"Reviewer verdict questions scored {control['correct']}/128.",
             f"GPU checks on {rt['gpu']} covered {rt['checked']} blind prompts. "
             f"Maximum candidate drift was {rt['drift']} logit. Self-sham mismatches and choice changes were zero.",
             "", "## Natural proposals", "",
             f"Correction has {32-blind['correct']} opportunities and regression has {blind['correct']}. "
             "An empty denominator means the rate cannot be estimated.",
             "", "| Arm | Correct / 32 | Corrected | Harmed | Wrong to other wrong |",
             "|---|---:|---:|---:|---:|"]
    for arm, g in result["natural"].items():
        lines.append(f"| {arm} | {g['correct']} | {g['corrected']} | {g['harmed']} | {g['wrong_change']} |")
    lines.extend(["", "## Controlled proposals", "",
                  "The base rule stays fixed while the verdict changes. Delta measures the change from pending "
                  "in the gold answer's lead over its fixed competitor. Positive values favor gold.", "",
                  "| Verdict and proposal | Rows | Correct | Kept proposal | Changed vs pending | Delta |",
                  "|---|---:|---:|---:|---:|---:|"])
    for key, g in result["contrasts"].items():
        lines.append(f"| {key} | {g['n']} | {g['correct']:.1%} | {g['kept']:.1%} | {g['changed']:.1%} | {g['feedback']:+.4f} |")
    lines.extend(["", "## Matched evidence changes", "",
                  "| Arm | Changed answer | Correct under both rules |", "|---|---:|---:|"])
    for arm, g in result["swaps"].items():
        lines.append(f"| {arm} | {g['changed']}/128 | {g['both']}/128 |")
    lines.extend(["", "All choices use the highest logit among the allowed tokens. "
                  "The JSON report also records ties, candidate mass and how often the vocabulary winner fell outside the options. "
                  "Only eight originals contribute. These exploratory results cannot establish a B31 mechanism."])
    return "\n".join(lines) + "\n"


def main():
    rows, runtime = load()
    result, natural, effects = summarize(rows)
    result["runtime"] = runtime
    for stage in (1, 2):
        write_csv(f"round{stage}.csv", [{k:v for k,v in r.items() if k not in ("input_ids","token_spans","prompt")}
                                        for r in rows if r.get("round") == stage])
    write_csv("natural.csv", natural)
    write_csv("feedback_effects.csv", effects)
    (ROOT / "report.json").write_text(json.dumps(result, indent=2))
    (ROOT / "report.md").write_text(render(result), encoding="utf8")
    names = ["plan.json", "controls.json", "raw/scores.jsonl", "raw/runtime.json", "round1.csv", "round2.csv",
             "natural.csv", "feedback_effects.csv", "report.json", "report.md"]
    (ROOT / "GPU_SHA256SUMS").write_text("".join(f"{digest(ROOT / n)}  {n}\n" for n in names))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
