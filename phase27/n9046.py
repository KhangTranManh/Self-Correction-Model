"""Replication and upstream query-head interventions for B31 unit 9046."""
import argparse
import time
import re
from pathlib import Path
from phase23.pilot import Tokenizer
from phase24.prepare import TOKENIZER,check,digest,package,read,verify_sums
from phase24.extension_data import Panel
from . import senses
from .colab_workflow import launch,wait,download
from .runtime_parity import panel as parity_panel

ROOT=senses.ROOT.parent/"27-9046-trace"
SESSION="phase27-9046-t4"


def scorer():
    code=senses.prior.scorer()
    source=Path(__file__).with_name("n9046_gpu.py").read_text(encoding="utf8")
    code=code.replace("def main():",source+"\n\ndef main():")
    code=code.replace("        score_neurons(model,plan,rows,output)","        score_9046(model,plan,rows,output)")
    check("        score_9046(model,plan,rows,output)" in code,"scorer entry")
    compile(code,"score.py","exec")
    return code


def prepare():
    from .n9046_stage import ITEMS as stage
    from .n9046_public import ITEMS as public
    check(len(stage)==len(public)==16,"panel sizes")
    parent=verify_sums(senses.ROOT)
    old=read(senses.ROOT/"plan.json")
    check(old["tokenizer"]==digest(TOKENIZER),"tokenizer")
    sentinel,rows,groups=parity_panel()
    n=len(groups)
    panel=Panel(Tokenizer.from_file(str(TOKENIZER)),"trace9046")
    for i in range(16):
        for name,stimuli in (("stage",stage),("public",public)):
            panel.start(name,i,"paired","discovery" if i<8 else "validation")
            pair=stimuli[i]
            check(len(pair)==6,"six fields")
            for s,key in enumerate("ps"):
                template,hot,cold=pair[3*s:3*s+3]
                check(template.count("{}")==1 and hot!=cold,template)
                for pole,cue in enumerate([hot,cold]):
                    text=template.format(cue)
                    opts=["hot","cold"]
                    check(not re.search(r"\b(hot|cold)\b",text,re.I) and text.strip()==text,text)
                    panel.add(key+str(pole),text,opts,opts[pole])
                    row=panel.rows[-1]
                    check(not set(row["input_ids"])&set(row["candidate_ids"]),text)
            panel.group["rows"]={k:j+len(rows) for k,j in panel.group["rows"].items()}
    check(len({r["prompt_hash"] for r in panel.rows})==128,"unique prompts")
    prior={r["prompt_hash"] for r in read(senses.ROOT/"prompts.json")}
    check(not prior.intersection(r["prompt_hash"] for r in panel.rows),"no old prompts")
    plan={k:old[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(parent=parent,sentinel=sentinel,parity_groups=n,groups=groups+panel.groups,
                stage="27 B31 9046 upstream",unit=9046,dose=.25,
                replication="32 new scenarios. Require mean causal unit clamp effects to have opposite signs "
                "(physical positive and social negative) with both 97.5% scenario bootstrap intervals excluding zero. "
                "Use real candidate logits. Check the unrounded projection after final normalization separately.",
                screen="First 16 scenarios, both cue polarities. Rank 960 query heads B1 through B30 by direct "
                "reduction in physical minus social local attenuation under two-way opposite-use transfer. "
                "Lock top three, same-block similar write-norm low-score control and strongest MLP.",
                validation="Last 16 scenarios only. Transfer candidate outputs at the last token and recompute all later "
                "operations, keeping B18H21 dose additive. Isolate by transferring only the resulting 9046 activation "
                "into original runs. Compare physical minus social reduction of attenuation at this isolated output "
                "against zero and against control. Require both positive with Holm-adjusted two-sided exact sign-flip "
                "p<.05 across six tests. Distinguish modulation from sign reversal. Require original reversal and "
                "both reversed signs on validation after transfer with directional intervals to claim a driver of reversal.",
                limits="Selected MLP, joint patch, baseline vs response and per-source signs are descriptive. "
                "Fixed word pair. Changing wording and physical vs social topic may also change plausibility.")
    package(ROOT,rows+panel.rows,plan,scorer(),"Phase 27 Neuron 9046")


def collect(root=ROOT):
    wait(root,SESSION,read(senses.prior.STATE))
    for name in ("selection.json","scan.npy"):
        for attempt in range(3):
            code,msg=download(root,SESSION,"raw/"+name,root/"raw"/name)
            if code==0:
                break
            time.sleep(4)
        check(code==0,msg)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","launch","collect"])
    action=parser.parse_args().action
    if action=="prepare":
        prepare()
    else:
        if action=="launch":
            launch(ROOT,SESSION)
        collect()

