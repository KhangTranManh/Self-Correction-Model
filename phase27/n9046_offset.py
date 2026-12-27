"""Matched-baseline checks after the initial isolated-path experiment."""
from pathlib import Path
from phase24.prepare import read,check,digest,package
from . import n9046 as initial

ROOT=initial.ROOT.parent/"27-9046-controls"


def scorer():
    src=initial.scorer()
    extra=Path(__file__).with_name("n9046_offset_gpu.py").read_text(encoding="utf8")
    src=src.replace("def main():",extra+"\n\ndef main():")
    src=src.replace("        score_9046(model,plan,rows,output)","        score_offset(model,plan,rows,output)")
    compile(src,"score.py","exec")
    return src


def prepare():
    parent=read(initial.ROOT/"plan.json")
    prompts=read(initial.ROOT/"prompts.json")
    selected=read(initial.ROOT/"raw/selection.json")
    plan={k:parent[k] for k in ("repo","commit","revision","weights_sha256","tokenizer","groups","parity_groups")}
    plan.update(stage="27 matched native state for B31 9046",selected=selected,parent=digest(initial.ROOT/"plan.json"),
                scope="Exploratory follow-up on the same validation set after initial discovery. Swap the unedited "
                "baseline of each candidate while preserving the original head response to each signed dose. "
                "Recompute both the signed run and its own matching unedited reference before restoring 9046. "
                "For downstream candidates also remove the signed response without transferring donor content. "
                "Rank native preactivation shifts on discovery to test offset mechanisms separately.")
    package(ROOT,prompts,plan,scorer(),"Phase 27 Neuron 9046 Controls")


if __name__=="__main__":
    prepare()
    initial.launch(ROOT,initial.SESSION)
    initial.collect(ROOT)
