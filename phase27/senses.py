"""Use the same native vocabulary pair in two senses, then validate on unseen wording."""
from pathlib import Path
import argparse
import time
from phase23.pilot import Tokenizer
from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from phase24.extension_data import Panel
from . import b31_neurons as prior
from .colab_workflow import launch, wait, download
from .runtime_parity import panel as parity_panel

ROOT = prior.ROOT.parent/"27-senses"
SESSION = "phase27-sense-t4"


def scorer():
    source = prior.scorer()
    extra = Path(__file__).with_name("senses_gpu.py").read_text(encoding="utf8")
    source = source.replace("def main():",extra+"\n\ndef main():")
    source = source.replace("        score_neurons(model,plan,rows,output)",
                            "        score_senses(model,plan,rows,output)")
    check("        score_senses(model,plan,rows,output)" in source,"sense entry")
    compile(source,"score.py","exec")
    return source


def prepare():
    from .sense_panel_a import ITEMS as a
    from .sense_panel_b import ITEMS as b
    items = {**a,**b}
    check(len(items)==16 and len(a)==len(b)==8,"disjoint pairs")
    parent = verify_sums(prior.ROOT)
    old = read(prior.ROOT/"plan.json")
    check(old["tokenizer"]==digest(TOKENIZER),"frozen tokenization")
    sentinel,rows,groups = parity_panel()
    n = len(groups)
    panel = Panel(Tokenizer.from_file(str(TOKENIZER)),"sense")
    for split in [1,2]:
        for j,(pair,uses) in enumerate(items.items()):
            words = pair.split("/")
            check(len(uses)==len(words)==2,"binary uses")
            for sense,patterns in enumerate(uses):
                template,*cues = patterns[split]
                check(len(cues)==2 and template.count("{}")==1 and cues[0]!=cues[1],patterns)
                for pole,cue in enumerate(cues):
                    text = template.format(cue)
                    check(text==text.strip(),text)
                    panel.start("senses",len(panel.rows),patterns[0],"discovery" if split==1 else "test")
                    panel.group.update(pair=j,sense=sense,pole=pole,dose="margin")
                    panel.add("query",text,words,words[pole])
                    row = panel.rows[-1]
                    check(not set(row["candidate_ids"]) & set(row["input_ids"]), (words,text))
                    panel.group["rows"]["query"]+=len(rows)
    check(len(panel.rows)==len({r["prompt_hash"] for r in panel.rows})==128,"unique stimuli")
    check(len({t for r in panel.rows for t in r["candidate_ids"]})==32,"unique token ids")
    plan = {k:old[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    groups.extend(panel.groups)
    groups.extend([{**g,"dose":"unit"} for g in panel.groups[64:]])
    plan.update(groups=groups,parity_groups=n,sentinel=sentinel,parent=parent,seed=271629,
                pairs=list(items),stage="27 same tokens in different senses",
                primary="Rank per-pair neurons on A minus B mean signed local dampening over both cues. "
                "Lock 32 at each extreme before new wording. On 16 held-out pairs average the advantage "
                "of restoring own versus opposite masks across both senses and poles. Exact two-sided "
                "paired sign-flip test and 95% bootstrap over pairs. Require p<.05 and positive lower bound.",
                secondary="Fixed unit-norm edits on the same validation sentences, random masks, shared score, "
                "single IDs, projection sign and behavioral cue checks. Secondary estimates are descriptive. "
                "No exclusion after checking behavior. Changes in topic, syntax and sense may co-vary.")
    package(ROOT,rows+panel.rows,plan,scorer(),"Phase 27 Senses")


def collect():
    wait(ROOT,SESSION,read(prior.STATE))
    for name in ("masks.json","units.npz"):
        for attempt in range(3):
            status,msg = download(ROOT,SESSION,"raw/"+name,ROOT/"raw"/name)
            if status==0:
                break
            time.sleep(5)
        check(status==0,msg)
    audit = read(ROOT/"raw/batch-audit.json")
    for name in ("masks.json","units.npz"):
        check(audit[name.split(".")[0]]==digest(ROOT/"raw"/name),name)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","launch","collect"])
    action = parser.parse_args().action
    if action=="prepare":
        prepare()
    elif action=="launch":
        launch(ROOT,SESSION)
        collect()
    else:
        collect()
