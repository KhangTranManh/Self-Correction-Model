"""Replicate lookup competence and test explicit verdict examples."""
from hashlib import sha256
from pathlib import Path
import sys

from .lookup import OUT as FIRST, build, package, summarize, check, read, digest

OUT = FIRST.parent / "r23-0h"
SUBJECTS = ("chalk","cork","clasp","cord","mat","shield","plug","visor",
            "strap","chain","wrench","lid","mug","bolt","jar","fork")


def examples_prefix():
    examples = []
    for verdict in ("accepted","rejected"):
        for question, verb in (("accepted","accept"),("rejected","reject")):
            answer = "Yes" if verdict == question else "No"
            examples.append(f"Reviewer verdict: {verdict}.\nDid the reviewer {verb} the proposed color?\nAnswer Yes or No: {answer}")
    return "\n\n".join(examples)+"\n\n"


def main():
    if sys.argv[1:] == ["report"]:
        summarize(OUT)
        return
    rows = build(SUBJECTS, ("table",), examples_prefix())
    seen = {r["prompt_hash"] for r in read(FIRST/"prompts.json")}
    check(all(r["prompt_hash"] not in seen for r in rows),"prior prompt overlap")
    plan = read(FIRST/"plan.json")
    source = Path(__file__).with_name("score.py").read_text()
    check(sha256(source.encode()).hexdigest()==plan["collector"],"collector")
    plan.update(stage="R23-0h",formats=["table"], prior_calibration=digest(FIRST/"report.json"),
                selection="fixed table format; four balanced verdict examples on comprehension questions",
                original_subjects=SUBJECTS)
    package(OUT,rows,plan,source,"Phase 23 Verdict Calibration")


if __name__=="__main__":
    main()
