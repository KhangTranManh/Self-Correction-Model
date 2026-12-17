"""Package the three-block descriptive head replay using archived inputs."""
from pathlib import Path
from .trace import TRACE, read, check, digest, package

OUT=TRACE.parent/"r23-0e"


def collector():
    source=Path(__file__).with_name("score.py").read_text()
    helper=Path(__file__).with_name("head_capture.py").read_text()
    source=source.replace("def main():",helper+"\n\ndef main():")
    source=source[:source.index('            if row["check"]:')]+'''            z, blocks, tokens = measure(model, forward, candidates)
            with (output/"tokens.bin").open("ab") as stream:
                tokens.cpu().numpy().tofile(stream)
'''+source[source.index("            c = z[candidates]"):]
    source=source.replace("record = dict(prompt_hash","record = dict(blocks=blocks, prompt_hash")
    source=source.replace("audit = dict(plan=", 'audit = dict(tokens=digest(output/"tokens.bin"),plan=')
    compile(source,"score.py","exec")
    return source


def main():
    prev=read(TRACE/"plan.json")
    check(digest(TRACE/"prompts.json")==prev["prompts_sha256"],"prompts")
    rows=[r for r in read(TRACE/"prompts.json") if r["treatment"]!="check"]
    check(len(rows)==384 and len({r["prompt_hash"] for r in rows})==384,"coverage")
    plan={k:prev[k] for k in ("repo","commit","revision","weights_sha256","tokenizer","max_drift")}
    plan.update(stage="R23-0e",blocks=[18,19,20],heads=list(range(32)),units=8,
                reference=digest(TRACE/"raw/scores.jsonl"),scope="exploratory, no perturbations",
                layout="per prompt, FP32 [3,32,prompt length,5] probability and four value projections",
                readout="query, incoming final-LN scale, old minus mean other candidates and gold vs fixed alternative",
                ranking="absolute mean signed Q minus P proposal effect over 128 matched sets, also P-N and Q-N",
                checks="native replay <=0.02, no choice changes, head sum plus bias and token reconstruction <=0.02")
    package(OUT,rows,plan,collector(),"Phase 23 Heads 18 20")


if __name__=="__main__":
    main()
