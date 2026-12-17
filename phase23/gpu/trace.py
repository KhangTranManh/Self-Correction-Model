"""Run the corrected isolated verdict checks and a descriptive replay in sequence."""
from pathlib import Path
from .calibrate import OUT, build, package, check, digest, read

TRACE = OUT.parent/"r23-0d"
PILOT = OUT.parent/"r23-0b"


def collector():
    source = Path(__file__).with_name("score.py").read_text()
    lens = Path(__file__).with_name("lens.py").read_text()
    source = source.replace("def main():",lens+"\n\ndef main():")
    source = source.replace('            if row["check"]:', '''            trace_data = {}
            if len(candidates)==4:
                z, trace_data, matrix = trace_query(model, forward, candidates)
                import numpy as np
                with (output/"activations.bin").open("ab") as stream:
                    matrix.cpu().numpy().tofile(stream)
            elif row["check"]:''')
    source = source.replace('            print(json.dumps(record','            record.update(trace_data)\n            print(json.dumps(record')
    source = source.replace('    audit = dict(plan=', '    audit = dict(activations=digest(output/"activations.bin"), plan=')
    compile(source,"score.py","exec")
    return source


def main():
    prior = read(OUT/"prompts.json")
    corrected = build()
    changed = [r for r,s in zip(corrected,prior) if r!=s]
    check(len(changed)==192 and all(r["shots"]==8 and r["treatment"]=="check" for r in changed),"repair scope")
    check(digest(PILOT/"prompts.json")==read(PILOT/"plan.json")["prompts_sha256"],"pilot")
    replay = [r for r in read(PILOT/"prompts.json") if r["mode"]=="task" and r.get("evidence_id")=="base"
              and r["treatment"] in ("N","P","Q")]
    check(len(replay)==384,"replay")
    plan = read(OUT/"plan.json")
    plan.update(stage="R23-0d",repair_count=192,trace_count=384,
                scope="descriptive 4-shot base N/P/Q on all 8 pilot originals, independent of calibration outcome",
                activation_layout="384 x 97 x 4096 FP16, query S0-32, attention B1-32, MLP B1-32",
                reference=digest(PILOT/"raw/scores.jsonl"),max_reconstruction=.001,
                endpoint="native S32 replay vs R23-0b. Intermediate lens uses FP32 final LN.")
    package(TRACE,changed+replay,plan,collector(),"Phase 23 Feedback Trace")


if __name__=="__main__":
    main()
