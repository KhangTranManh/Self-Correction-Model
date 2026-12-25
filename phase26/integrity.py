"""Freeze and collect a technical replay for Phase 26."""
import argparse
import json
from pathlib import Path

import torch

from phase24.edges_report import archive
from phase24.prepare import check, digest, package, read, verify_sums
from phase25.prepare import freeze
from phase25.run_circuit import scorer as circuit_source
from phase25.run_confirm import ROOT as CONFIRM
from .sensitivity import fixture

ROOT = Path("outputs/phase26/iir/r26-0")
TITLE = "Phase 26 R26-0 Integrity"
REF = "khangkxcp/phase-26-r26-0-integrity"
STATES = (9, 18, 19, 26, 31)
SPEC = "918663d1f4bfb3839c5e8b67bbbacfea42c82188b28f8b0f05ef9d62458f9a6"


def scorer():
    inherited = circuit_source()
    start = inherited.index('    b=plan["boundary"]', inherited.index("def main():"))
    end = inherited.index("    audit=", start)
    loop = """
    max_drift=0.
    states=plan["states"]
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH),(output/"scores.jsonl").open("w") as stream:
        for index, group in enumerate(plan["groups"]):
            captures={side:capture_boundaries(model,rows[arm["row"]],states)
                      for side,arm in group["arms"].items()}
            results={}
            for side,other in (("X","Y"),("Y","X")):
                arm=group["arms"][side]
                ref,native=captures[side]
                donor,donor_native=captures[other]
                options=rows[arm["row"]]["candidates"]
                def match(logits, archived):
                    candidate_scores=logits[options]
                    expected=torch.tensor(archived,device=logits.device)
                    drift=(candidate_scores-expected).abs().max().item()
                    assert drift<=.02 and int(candidate_scores.argmax())==int(expected.argmax())
                    return drift
                checks={}
                for b in states:
                    base=ref[b][0]
                    assert base.shape==donor[b][0].shape
                    assert torch.equal(replay_suffix(model,ref,b,base.clone()),native)
                    assert torch.equal(replay_suffix(model,ref,b,donor[b][0]),donor_native)
                    checks[str(b)]=dict(self_sham=True,full_donor=True)
                max_drift=max(max_drift,match(native,arm["reference"]["m00"]))
                b=states[0]
                base=ref[b][0]
                cue=arm["cue"]
                assert torch.equal(base[0,:cue[0]],donor[b][0][0,:cue[0]])
                changed=base.clone()
                changed[0,cue]=donor[b][0][0,cue]
                cue_norm=(changed.float()-base.float()).norm().item()
                assert cue_norm>0
                receiver=plan["receiver"]
                clean_input=incoming_to(model,ref,b,base,receiver-1)
                edited_input=incoming_to(model,ref,b,changed,receiver-1)
                baseline,clean=receiver_run(model,ref,receiver-1,clean_input,receiver)
                transferred,edited=receiver_run(model,ref,receiver-1,edited_input,receiver)
                assert torch.equal(baseline,native)
                max_drift=max(max_drift,match(transferred,arm["reference"]["m10"]))
                width=model.config.hidden_size//model.config.num_attention_heads
                operations={}
                for op in ("head","Q"):
                    head=plan["head"]
                    before=component(clean,op,[-1],head,width)
                    after=component(edited,op,[-1],head,width)
                    clamped,_=receiver_run(model,ref,receiver-1,edited_input,receiver,(op,before,[-1],head))
                    restored,_=receiver_run(model,ref,receiver-1,edited_input,receiver,(op,after,[-1],head))
                    assert torch.equal(restored,transferred)
                    max_drift=max(max_drift,match(clamped,arm["reference"]["arms"][op]["m11"]))
                    operations[op]=clamped[options].tolist()
                changed[0,cue]=base[0,cue]
                assert torch.equal(changed,base) and torch.equal(replay_suffix(model,ref,b,changed),native)
                results[side]=dict(states=checks,cue_norm=cue_norm,restored=True,
                                   native=native[options].tolist(),cue_transfer=transferred[options].tolist(),
                                   clamps=operations)
            print(json.dumps(dict(index=index,original=group["original"],arms=results),allow_nan=False),file=stream)
            stream.flush()
            print(f"Verified {index+1}/{len(plan['groups'])} Phase 26 replay originals",flush=True)
"""
    source = inherited[:start] + loop + inherited[end:]
    compile(source, "score.py", "exec")
    return source


def prepare():
    source_hash = verify_sums(CONFIRM)
    old, _, measurements = archive(CONFIRM)
    prompts = read(CONFIRM / "prompts.json")
    check(old["boundary"] == 9 and old["route"] == "cue" and read(CONFIRM / "report.json")["gate"]["passed"],
          "confirmed S9 cue replay source")
    receiver = next(c for c in old["candidates"] if c["block"] == 18 and c["head"] == 21)
    check(set(receiver["operations"]) == {"head", "Q"}, "confirmed B18H21 operations")
    rows, groups = [], []
    for stratum in range(8):
        for mode in ("conflict", "agreement"):
            alternate = (stratum % 2 == 0) == (mode == "conflict")
            i = next(j for j,g in enumerate(old["groups"])
                     if (g["stratum"],g["mode"],g["alternate"]) == (stratum,mode,alternate))
            original = old["groups"][i]
            check(measurements[i]["index"] == i, "source score order")
            arms = {}
            for side,other in (("X","Y"),("Y","X")):
                arm = original["cells"][side]["base"]
                counterpart = original["cells"][other]["base"]
                prompt = prompts[arm]
                cue = sorted({p for span in old["meta"][arm]["spans"]["cues"] for p in range(*span)})
                other_prompt = prompts[counterpart]
                check(len(prompt["input_ids"]) == len(other_prompt["input_ids"])
                      and cue == [j for j,(a,b) in enumerate(zip(prompt["input_ids"],other_prompt["input_ids"])) if a != b]
                      and prompt["candidate_ids"] == other_prompt["candidate_ids"],"locked token alignment")
                challenger = other_prompt["gold"] if mode == "conflict" else original["remap"][other][1]
                check(prompt["gold"] != challenger,"fixed distinct margin pair")
                arms[side] = dict(row=len(rows), cue=cue, margin=[prompt["gold"],challenger],
                                  reference=measurements[i]["results"][side]["base"]["18"])
                rows.append(prompt)
            groups.append(dict(original=original["original"],stratum=stratum,mode=mode,
                               alternate=alternate,arms=arms))
    torch.set_num_threads(2)
    freeze(ROOT / "fixture.json", fixture())
    plan = {k:old[k] for k in ("repo","commit","revision","weights_sha256","tokenizer")}
    plan.update(stage="26A technical replay", spec=SPEC, source_archive=source_hash, groups=groups,
                states=STATES, receiver=18, head=21, report_sha256=digest(Path(__file__)))
    package(ROOT, rows, plan, scorer(), TITLE)
    freeze(ROOT / "manifest.json", dict(source_archive=source_hash,groups=groups,
                                       prompt_hashes=[p["prompt_hash"] for p in rows]))


def analyze():
    plan, runtime, records = archive(ROOT)
    check(digest(Path(__file__)) == plan["report_sha256"], "frozen integrity analysis")
    check(len(records) == runtime["groups"] == len(plan["groups"]) == 16 and runtime["drift"] <= .02,
          "complete integrity replay")
    for i,(record,group) in enumerate(zip(records,plan["groups"])):
        check(record["index"] == i and record["original"] == group["original"]
              and set(record["arms"]) == {"X","Y"}, "original replay identity")
        for side,arm in record["arms"].items():
            check(arm["restored"] and arm["cue_norm"] > 0 and set(arm["clamps"]) == {"head","Q"}
                  and set(arm["states"]) == set(map(str,STATES))
                  and all(all(x.values()) for x in arm["states"].values()), "exact controls")
            reference = group["arms"][side]["reference"]
            for got, expected in [(arm["native"],reference["m00"]),(arm["cue_transfer"],reference["m10"])] + [
                (arm["clamps"][op],reference["arms"][op]["m11"]) for op in ("head","Q")
            ]:
                check(max(abs(a-b) for a,b in zip(got,expected)) <= .02
                      and got.index(max(got)) == expected.index(max(expected)), "archive parity")
    report = dict(passed=True,originals=16,prompt_directions=32,exact_boundary_shams=160,
                  exact_full_donor_replays=160,exact_cue_restorations=32,exact_receiver_restorations=64,
                  archived_choice_parity=128,max_drift=runtime["drift"],runtime=runtime,
                  cpu_fixture=read(ROOT / "fixture.json"))
    freeze(ROOT / "report.json",report)
    files = ("plan.json","prompts.json","manifest.json","fixture.json","raw/runtime.json","raw/scores.jsonl","report.json")
    (ROOT / "SHA256SUMS").write_text("".join(f"{digest(ROOT / n)}  {n}\n" for n in files))
    verify_sums(ROOT)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","analyze"))
    {"prepare":prepare,"analyze":analyze}[parser.parse_args().action]()
