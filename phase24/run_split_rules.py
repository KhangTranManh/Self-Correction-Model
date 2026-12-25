"""Freeze the split-rule B31 study for Kaggle."""
import json
from pathlib import Path

from phase23.pilot import Tokenizer
from .prepare import TOKENIZER, check, digest, package, read, verify_sums
from .run_extension import OUT, SCAN
from .run_validity import ROOT as FIRST, scorer
from .split_rule_data import N, STAGES, build
from .validity_retry import ROOT as PRIOR

ROOT=OUT/"p0-split-rules"
TITLE="Phase 24 P0 Split Rules"
REF="khangkxcp/phase-24-p0-split-rules"


def source():
    gpu=Path(__file__).with_name("split_rule_gpu.py").read_text()
    code=scorer().replace("def main():",gpu+"\n\ndef main():")
    begin=code.index('        calibration=[g for g in plan')
    end=code.index("    audit=",begin)
    code=code[:begin]+"""
        for index, group in enumerate(plan["groups"]):
            choices={k:rows[j] for k,j in group["rows"].items()}
            data={}
            for a,stage in enumerate(plan["stages"]):
                arms={label:choices[stage+"_"+label] for label in ("X","Y")}
                orientation=0 if stage=="select" else group["x_index"]
                data[stage]=stage_panel(model,arms,orientation,245113+index*7+a)
            joined={label:observe_logits(forward(model,choices["joined_"+label]),choices["joined_"+label]["candidates"])
                    for label in ("X","Y")}
            print(json.dumps(dict(index=index,stages=data,joined=joined),allow_nan=False),file=stream)
            stream.flush()
            if (index+1)%8==0 or index+1==len(plan["groups"]):
                print(f"Verified {index+1}/{len(plan['groups'])} split-rule originals",flush=True)
"""+code[end:]
    compile(code,"score.py","exec")
    return code


def main():
    lineage={p.name:verify_sums(p) for p in (FIRST,PRIOR)}
    frozen=read(SCAN/"plan.json")
    check(digest(TOKENIZER)==frozen["tokenizer"],"frozen tokenizer")
    rows,groups=build(Tokenizer.from_file(str(TOKENIZER)))
    used={r["prompt_hash"] for p in (FIRST,PRIOR,OUT/"r24-3/core",OUT/"r24-4")
          for r in read(p/"prompts.json")}
    check(not used.intersection(r["prompt_hash"] for r in rows),"fresh prompts")
    locked={k:frozen[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    locked.update(stage="P0 split rule selection and lookup",groups=groups,stages=STAGES,lineage=lineage,
                  n=N,report_sha256=digest(Path(__file__).with_name("split_rule_report.py")),
                  gates=dict(competence=.8,min_input_logit=.1,material_logit=.02,bootstrap=10000),
                  primary="At B31, clamp both writes to their zero-dose values under paired +/- fixed answer-axis doses. "
                          "Match input strength across selection and lookup at a target of 0.25 logit. "
                          "Compare S32 slopes for selection versus isolated lookup. "
                          "Holm across the between-stage comparison and the two within-stage contrasts versus perpendicular noise.",
                  contrasts="Estimate attention and MLP separately, and repeat with an opposite-context S30 donor. "
                            "Keep retained-table lookup as a diagnostic, with the supplied table named explicitly and both tables visible.",
                  pipeline="Choose X/Y from selector candidate logits and route deterministically. Score lookup with that "
                           "choice and with the oracle choice. Keep both recipient queries, all misses and ties.")
    package(ROOT,rows,locked,source(),TITLE)
    (ROOT/"decision_log.md").write_text("# Frozen before scoring\n\n"+json.dumps(
        {k:locked[k] for k in ("gates","primary","contrasts","pipeline")},indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
