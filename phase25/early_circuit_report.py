"""Report the early cue screen with the same circuit analysis and gates."""
from . import circuit_report
from .run_circuit import EARLY

URL="https://www.kaggle.com/code/khangkxcp/phase-25-r25-3-early-circuit"


def render(status):
    original_write=circuit_report.DOC
    from tempfile import TemporaryDirectory
    from pathlib import Path
    with TemporaryDirectory() as folder:
        scratch=Path(folder)/"README.md"
        scratch.write_text("## Preparation\n",encoding="utf8")
        circuit_report.DOC=scratch
        try:
            circuit_report.render(status)
            section=scratch.read_text(encoding="utf8").split("## Preparation",1)[0].strip()
        finally:
            circuit_report.DOC=original_write
    section=section.replace(circuit_report.START,"<!-- phase25-early-circuit:start -->")
    section=section.replace(circuit_report.END,"<!-- phase25-early-circuit:end -->")
    section=section.replace("### Receiver circuit screen","### Early cue-to-receiver screen")
    section=section.replace("https://www.kaggle.com/code/khangkxcp/phase-25-r25-3-circuit",URL)
    section=section.replace("/r25-3/circuit/","/r25-3/early-circuit/",)
    text=original_write.read_text(encoding="utf8")
    start,end="<!-- phase25-early-circuit:start -->","<!-- phase25-early-circuit:end -->"
    if start in text:
        head,tail=text.split(start,1)
        _,ending=tail.split(end,1)
        value=head+section+ending
    else:
        value=text.replace("## Preparation",section+"\n\n## Preparation",1)
    original_write.write_text(value,encoding="utf8")


def analyze():
    original=circuit_report.render
    circuit_report.ROOT=EARLY
    circuit_report.render=lambda _:None
    try:
        circuit_report.analyze()
    finally:
        circuit_report.render=original
    render("verified")


if __name__=="__main__":
    import sys
    circuit_report.ROOT=EARLY
    if len(sys.argv)>1:
        render(sys.argv[1])
    else:
        analyze()
