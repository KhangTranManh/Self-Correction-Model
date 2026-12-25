"""Freeze the Phase 24 source-binding factorial and probe experiment."""
import json
from pathlib import Path

from phase23.pilot import Tokenizer
from .binding_data import BLOCKS, N, build
from .prepare import TOKENIZER, check, digest, package, read, verify_sums
from .run_extension import OUT, SCAN
from .run_split_rules import ROOT as PRIOR, source as prior_source

ROOT=OUT/"p0-source-binding"
TITLE="Phase 24 P0 Source Binding"
REF="khangkxcp/phase-24-p0-source-binding"


def source():
    gpu=Path(__file__).with_name("binding_gpu.py").read_text()
    code=prior_source().replace("def main():",gpu+"\n\ndef main():")
    begin=code.index("    with torch.inference_mode()",code.index("def main():"))
    end=code.index("    audit=",begin)
    code=code[:begin]+"""
    generator=torch.Generator(device="cuda").manual_seed(plan["projection_seed"])
    projection=torch.randn(cfg.hidden_size,plan["probe_dim"],device="cuda",generator=generator)
    projection=projection/(plan["probe_dim"]**.5)
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH),(output/"scores.jsonl").open("w") as stream, (
        output/"probes.bin").open("wb") as probes:
        for index,group in enumerate(plan["groups"]):
            scores={}
            for active in ("X","Y"):
                arms=group["arms"][active]
                opts=rows[arms["base"]]["candidates"]
                saved={arm:collect(model,tokens(rows[arms[arm]]),28) for arm in ("base","selected","ignored","both")}
                z,features=probe_features(model,rows[arms["base"]],arms["cue"],projection)
                assert torch.equal(z,saved["base"]["native"]),"probe capture parity"
                features.cpu().numpy().tofile(probes)
                native={arm:source_native(model,record,opts) for arm,record in saved.items()}
                for arm in ("single","select"):
                    row=rows[arms[arm]]
                    native[arm]=dict(native=observe_logits(forward(model,row),row["candidates"]))
                donors={k:saved[k] for k in ("selected","ignored")}
                scores[active]=dict(native=native,regulation=regulatory_panel(model,saved["base"],donors,opts,plan["blocks"]))
            print(json.dumps(dict(index=index,scores=scores),allow_nan=False),file=stream)
            stream.flush()
            if (index+1)%8==0 or index+1==len(plan["groups"]):
                print(f"Verified {index+1}/{len(plan['groups'])} source-binding originals",flush=True)
"""+code[end:]
    code=code.replace('dtype="float16", groups=len(plan["groups"]))',
                      'dtype="float16", probes=digest(output/"probes.bin"), groups=len(plan["groups"]))')
    compile(code,"score.py","exec")
    return code


def main():
    old=verify_sums(PRIOR)
    model=read(SCAN/"plan.json")
    check(digest(TOKENIZER)==model["tokenizer"],"tokenizer")
    rows,groups=build(Tokenizer.from_file(str(TOKENIZER)))
    archived={r["prompt_hash"] for r in read(PRIOR/"prompts.json")}
    check(not archived.intersection(r["prompt_hash"] for r in rows),"fresh examples")
    plan={k:model[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="P0 source binding, leakage, persistence and regulatory mismatch",
                groups=groups,n=N,blocks=BLOCKS,projection_seed=246800,probe_dim=256,
                report_sha256=digest(Path(__file__).with_name("binding_report.py")), prior=old,
                lock=dict(
                    binding="Native selected-source factorial remap effect on its own new-minus-old score. "
                            "Average over the other source's base/remap settings.",
                    leakage="Same factorial remap for the ignored source. Also track the change in selected-answer accuracy.",
                    persistence="Four held-out original folds; detect X versus Y cue in the paired query state "
                                "at every block. Fit ridge on the train-only paired differences. Cue token is a control.",
                    regulation="At B30/B31/B32, transfer only the final-query residual change caused by a source remap. "
                               "Match the input norm across sources and blocks by using the smallest natural norm per recipient. "
                               "Clamp recipient writes to their base values and measure the change at S32.",
                    competence="80% per stratum and active-source arm in isolated lookup and the selector. "
                               "Report dual-table failure and raw effects even when a control fails.",
                    multiplicity="Holm on the locked native effects and B31 differences, stratified by original."
                ))
    package(ROOT,rows,plan,source(),TITLE)
    (ROOT/"decision_log.md").write_text("# Source binding protocol\n\n"+json.dumps(plan["lock"],indent=2)+"\n",
                                        encoding="utf8")


if __name__=="__main__":
    main()
