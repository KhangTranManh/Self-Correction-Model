"""Recover the complete v1 score file after the preservation audit footer failed."""
import base64
from hashlib import sha256
import json
import math
import re
import zlib

from phase24.prepare import check, digest, read, verify_sums
from .prepare import freeze
from .preservation_report import analyze
from .run_preservation import CONFIRM, REF, ROOT


def validate_rows(rows, plan, prompts):
    check(len(rows)==len(plan["groups"])==2688,"full v1 preservation roster")
    for i,(row,group) in enumerate(zip(rows,plan["groups"])):
        check(row["index"]==i,f"case {i} index")
        for arm in ("native","patch","router","retry"):
            score=row[arm]
            prompt=prompts[group["rows"]["base" if arm in ("native","patch") else arm]]
            logits=score["logits"]
            check(len(logits)==len(prompt["candidate_ids"]) and all(map(math.isfinite,logits)),
                  f"case {i} {arm} logits")
            ranked=sorted(logits,reverse=True)
            check(score["top_candidate"]==logits.index(ranked[0])
                  and score["tie"]==(ranked[0]==ranked[1]) and score["gap"]==ranked[0]-ranked[1]
                  and 0<=score["mass"]<=1.000001 and math.isfinite(score["entropy"]),
                  f"case {i} {arm} score")
        native=row["native"]
        expected=group["eligible"] and not native["tie"] and native["gap"]<=plan["policy"]["max_gap"]
        check(row["fired"] is expected and math.isfinite(row["norm"]) and row["norm"]>=0,
              f"case {i} trigger")
        if not expected:
            check(row["patch"]==native and row["norm"]==0,f"case {i} inactive parity")


def main():
    recovery=ROOT/"recovery-v1"
    scores=recovery/"scores.jsonl"
    log=recovery/f"{REF.split('/')[1]}.log"
    events=read(log)
    final=next(i for i,e in enumerate(events) if e["data"].strip()=="Verified 2688/2688 preservation cases")
    check(any("NameError: name 'max_drift' is not defined" in e["data"] for e in events[final+1:]),
          "known post-scoring failure")
    attempts=[json.loads(line) for line in (ROOT/"attempts.jsonl").read_text(encoding="utf8").splitlines()]
    submitted=[row for row in attempts if row["state"]=="push" and "successfully pushed" in row["message"]]
    check(len(submitted)==1 and "version 1 successfully pushed" in submitted[0]["message"]
          and REF in submitted[0]["message"],"single v1 submission")
    package=ROOT/"kaggle/pilot_gpu.py"
    blob=re.search(r"b64decode\('([^']+)'\)",package.read_text(encoding="utf8"))[1]
    bundle=json.loads(zlib.decompress(base64.b64decode(blob)))
    plan=read(ROOT/"plan.json")
    script=bundle["score.py"]
    check(bundle["plan.json"].encode()==(ROOT/"plan.json").read_bytes()
          and sha256(bundle["inputs.jsonl"].encode()).hexdigest()==plan["inputs"]
          and sha256(script.encode()).hexdigest()==plan["collector"],"frozen v1 package")
    check('assert sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() == plan["weights_sha256"]' in script
          and script.index('assert digest(snapshot / "tokenizer.json")')<script.index('preservation cases'),
          "v1 model and tokenizer guards precede scoring")
    validate_rows([json.loads(line) for line in scores.read_text(encoding="utf8").splitlines()],
                  plan,read(ROOT/"prompts.json"))
    verify_sums(CONFIRM)
    weights=read(CONFIRM/"raw/runtime.json")["weights"]
    check(sha256(json.dumps(weights,sort_keys=True).encode()).hexdigest()==plan["weights_sha256"],
          "previously verified shard hashes match the v1 commitment")
    raw=ROOT/"raw"
    raw.mkdir(exist_ok=True)
    for src,dst in ((scores,raw/"scores.jsonl"),(log,ROOT/"run.log")):
        data=src.read_bytes()
        check(not dst.exists() or dst.read_bytes()==data,f"preserved {dst.name}")
        dst.write_bytes(data)
    freeze(raw/"runtime.json",dict(
        plan=digest(ROOT/"plan.json"),scores=digest(scores),weights=weights,dtype="float16",
        expected_machine=read(ROOT/"kaggle/kernel-metadata.json")["machine_shape"],groups=len(plan["groups"]),
        recovery=dict(kernel=REF,version=1,log_sha256=digest(log),package_sha256=digest(package),
                      exit_reason="undefined max_drift in audit footer after all 2688 rows were flushed",
                      weight_manifest_source="R25-4 verified shard list matched the R25-5 preflight commitment",
                      runtime_gpu_name_observed=False),
    ))
    analyze()


if __name__=="__main__":
    main()
