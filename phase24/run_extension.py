"""Freeze and package fresh Phase 24 confirmation and preservation runs."""
import argparse
from hashlib import sha256
import json
from math import ceil, log, sqrt
from pathlib import Path
from statistics import NormalDist, mean, stdev

from .extension_data import CORE, NEW, Panel
from .prepare import TOKENIZER, check, digest, package, read, verify_sums
from .run_bridge import OUT as BRIDGE
from .run_scan import OUT as SCAN, collector
from phase23.pilot import Tokenizer

OUT = SCAN.parent
MODES = {"calibration":("r24-3/calibration","Phase 24 Fresh Calibration"),
         "core":("r24-3/core","Phase 24 Fresh Core"),
         "generalization":("r24-3/generalization","Phase 24 Fresh Generalization"),
         "preservation":("r24-4","Phase 24 Preservation")}


def power_review():
    audit = verify_sums(BRIDGE)
    contrasts = read(BRIDGE/"effects.json")
    normal = NormalDist()
    multiplier = normal.inv_cdf(1-.05/16)+normal.inv_cdf(.80)
    review = {}
    for family, labels in (("rule",("p22/conflict","p22/agreement")), ("feedback",("p23/wrong",))):
        estimates = []
        for label in labels:
            items = [r for r in contrasts if r["contrast"]==label]
            for control in ("28","29","30","32"):
                sign = -1 if label=="p22/agreement" else 1
                effects = [sign*(r["blocks"]["31"]["matched_k"][-1]-r["blocks"][control]["matched_k"][-1])
                           for r in items]
                sd = stdev(effects)
                estimates.append(dict(contrast=label,control=control,old_mean=mean(effects),sd=sd,
                                      required_for_002=ceil((multiplier*sd/.02)**2)))
        n = max(64, 8*ceil(max(x["required_for_002"] for x in estimates)/8))
        review[family] = dict(n=n,comparison="0.02 logit, 80% per contrast at two-sided .05/8",
                              estimates=estimates)
    return dict(bridge_hash=audit,families=review,assumption="Historical SD under same clamp, averaged by original. "
                "Power for effects smaller than .02 or under new wording may be lower.",
                preservation_n=8*ceil(log(.05/4)/log(.98)/8),
                preservation_assumption="At least 220 original-level units per core family. Zero harmful originals "
                "gives a one-sided exact upper risk at most .02 at alpha .05/4. Target gains may be rare.")


def source_for(mode):
    source = collector()
    source = source.replace("def main():", (Path(__file__).with_name("bridge.py").read_text()+
                            "\n"+Path(__file__).with_name("extension_gpu.py").read_text()+"\n\ndef main():"))
    source = source[:source.index("    from contextlib import ExitStack")] + """
    cfg=model.config
    assert (cfg.num_hidden_layers,cfg.num_attention_heads,cfg.intermediate_size,cfg.hidden_size)==(32,32,16384,4096)
    assert cfg.use_parallel_residual
    output=Path(sys.argv[1])
    rows=list(map(json.loads,(root/"inputs.jsonl").read_text().splitlines()))
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH),(output/"scores.jsonl").open("w") as stream:
        for index, group in enumerate(plan["groups"]):
            group_rows={k:rows[j] for k,j in group["rows"].items()}
            mode=plan["mode"]
            if mode=="calibration":
                payload={"native":{k:observe_logits(forward(model,r),r["candidates"]) for k,r in group_rows.items()}}
            elif mode=="preservation":
                payload=preserve(model,group_rows,group,plan["policy"])
            else:
                payload=confirm(model,group_rows,group,plan["neuron_groups"],240300+index)
            print(json.dumps(dict(index=index,**payload),allow_nan=False),file=stream)
            stream.flush()
            if (index+1)%8==0 or index+1==len(plan["groups"]):
                print(f"Verified {index+1}/{len(plan['groups'])} {mode} groups",flush=True)
    audit=dict(plan=digest(root/"plan.json"),scores=digest(output/"scores.jsonl"),weights=hashes,
               gpu=torch.cuda.get_device_name(),dtype="float16", groups=len(plan["groups"]))
    (output/"runtime.json").write_text(json.dumps(audit,indent=2))

if __name__=="__main__":
    main()
"""
    compile(source, "score.py", "exec")
    return source


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=MODES)
    mode = parser.parse_args().mode
    frozen = read(SCAN/"plan.json")
    check(digest(TOKENIZER)==frozen["tokenizer"],"tokenizer")
    tok = Tokenizer.from_file(str(TOKENIZER))
    power = power_review()
    policy = dict(max_gap=.1875, dose=.5, block=31, branch="mlp", correction="interpolate native write toward "
                  "donor write in the same instance with the historical rule or reviewer verdict removed or neutralized",
                  trigger="validity metadata for two rules or rejected feedback, with native top-two candidate gap "
                  "at most .1875", candidate_count="unchanged", targets=["conflict","rejected_wrong"],
                  confidence="conditional candidate softmax and full vocabulary coverage")
    split = {"calibration":"calibration","core":"validation","generalization":"validation",
             "preservation":"preservation"}[mode]
    panel = Panel(tok,split)
    families = []
    if mode=="core":
        families = list(CORE)
        for i in range(power["families"]["rule"]["n"]):
            panel.rule(i,("original","alternate"))
        for i in range(power["families"]["feedback"]["n"]):
            panel.feedback(i,("table","sentences"))
    elif mode=="preservation":
        families = list(CORE+NEW)
        for i in range(power["preservation_n"]):
            # Rotate style within each stratum, retaining independent originals.
            parity=(i//8)%2
            panel.rule(i,(("original","alternate")[parity],),True)
            panel.feedback(i,(("table","sentences")[parity],),True)
            for family in NEW:
                panel.novel(family,i,preservation=True)
    else:
        families = list(NEW)
        if mode=="generalization":
            calibration=read(OUT/"r24-3/calibration/report.json")
            verify_sums(OUT/"r24-3/calibration")
            families = [f for f in NEW if calibration["calibration"][f]["pass"]]
            if not families:
                print("Both new task families failed the frozen calibration gate.")
                return
        for family in families:
            for i in range(40 if mode=="calibration" else 64):
                panel.novel(family,i,calibration=mode=="calibration")
    previous = {r["prompt_hash"] for folder in (SCAN, OUT/"r24-0") for r in read(folder/"prompts.json")}
    for folder in (OUT/"r24-3").glob("*/prompts.json"):
        if folder.parent != OUT/MODES[mode][0]:
            previous.update(r["prompt_hash"] for r in read(folder))
    check(not previous.intersection(r["prompt_hash"] for r in panel.rows),"historical overlap")
    ranks = read(SCAN/"ranked_candidates.json")
    groups = {family:{k:ranks[source]["31"][k] for k in ("positive_neurons","negative_neurons")}
              for family,source in (("rule","p22/conflict/upstream"),("feedback","p23/wrong/Q"))}
    # Freeze both directions, all 3 fixed group sizes, and the one exploratory edge.
    plan={k:frozen[k] for k in ("repo","commit","revision","weights_sha256","tokenizer","blocks")}
    plan.update(stage="R24-4" if mode=="preservation" else "R24-3",mode=mode,groups=panel.groups,
                families=families,power=power,policy=policy,neuron_groups=groups,
                ranking_sha256=digest(SCAN/"ranked_candidates.json"),
                report_sha256=digest(Path(__file__).with_name("extension_report.py")),
                criteria=dict(bootstrap=10000,competence=.8,verdict=.8,anchor=.1,material=.02,non_target=-.02),
                primary={"rule":"both directions, original wording, matched-norm B31 minus B28/29/30/32, Holm across 8",
                         "feedback":"wrong proposal, table wording, matched-norm B31 minus B28/29/30/32, Holm across 4",
                         "group":"B31 MLP positive and negative fixed top 64 versus sham and matched group; Holm",
                         "route":"B30 MLP to B31 attention, only wrong proposal; exploratory equivalence ±.02 logit",
                         "preservation":"intervention minus native in each core-family target/non-target, Bonferroni across four one-sided tests. "
                                        "Report exact zero-harm guard and gated vs unconditional metrics."})
    out,title=MODES[mode]
    package(OUT/out,panel.rows,plan,source_for(mode),title)
    (OUT/out/"decision_log.md").write_text("# Locked before scoring\n\n"+json.dumps(plan["primary"],indent=2)
                                         +"\n",encoding="utf8")


if __name__=="__main__":
    main()
