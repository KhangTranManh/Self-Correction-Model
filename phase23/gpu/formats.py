"""R23-0b. Freeze three matched formats on the eight spent pilot problems."""
import base64
import json
import re
import zlib
from hashlib import sha256
from pathlib import Path
from ..pilot import ROOT, TOKENIZER, Tokenizer, check, read, digest

OUT = ROOT.parent / "r23-0b"
MODES = ("direct", "format", "task")


def prefix(mode, control):
    if mode == "direct":
        return ""
    examples = []
    colors = ["black", "white", "pink", "brown"]
    for j, code in enumerate("WXYZ"):
        color = colors[j]
        if control:
            word = ("correct", "incorrect")[j // 2]
            question = ("correct", "incorrect")[j % 2]
            answer = "Yes" if word == question else "No"
            if mode == "format":
                prompt = f"The printed response is {answer}.\nCopy the response (Yes or No):"
            else:
                prompt = (f"Previous proposed answer: {color}\nReviewer verdict: {word}\n"
                          f"Does the reviewer say the proposed answer is {question}?\nAnswer (Yes or No):")
            examples.append(prompt + " " + answer)
        else:
            if mode == "format":
                prompt = f"The printed color is {color}."
            else:
                order = [0, 2, 3, 1]
                prompt = "Rule: " + ", ".join(f"{k} means {colors[i ^ order[j]]}" for i,k in enumerate("WXYZ")) + "."
                code = "WXYZ"[j ^ order[j]]
                prompt += f"\nThe current label has code {code}."
            examples.append(prompt + f"\nThe color for code {code} is {color}.")
    return "\n\n".join(examples) + "\n\n"


def build():
    tok = Tokenizer.from_file(str(TOKENIZER))
    rows = [json.loads(line) for line in (ROOT / "prompts.jsonl").read_text().splitlines()] + read(ROOT / "controls.json")
    result = []
    for mode in MODES:
        groups = {}
        for row in rows:
            r = row.copy()
            control = r["treatment"] == "check"
            intro = prefix(mode, control)
            code = re.search(r"has code ([A-D])\.", r["prompt"])[1]
            prompt = intro + r["prompt"].removesuffix("\nAnswer:")
            if control:
                prompt += "\nAnswer (Yes or No):"
                r["candidate_order"] = ["Yes", "No"]
                r["gold"] = r["gold"].capitalize()
            else:
                prompt += f"\nThe color for code {code} is"
            enc = tok.encode(prompt)
            ids = enc.ids
            candidates = []
            for opt in r["candidate_order"]:
                item = tok.encode(" " + opt).ids
                check(len(item) == 1 and tok.encode(prompt + " " + opt).ids == ids + item, "boundary")
                candidates.extend(item)
            spans = {}
            if not control:
                start = next(i for i,(a,b) in enumerate(enc.offsets) if a == len(intro))
                check(ids[start:start+row["token_spans"]["query"][0]] == row["input_ids"][:row["token_spans"]["query"][0]], "span")
                spans = {name: [a+start,b+start] for name,(a,b) in row["token_spans"].items()}
                spans["query"][1] = len(ids)
                if r["treatment"] in ("N","P","Q"):
                    a,b = spans["feedback"]
                    check(b == a+1, "verdict")
                    key = (r["original_id"],r["variant_id"],r["evidence_id"],r["p"])
                    groups.setdefault(key, []).append((ids[:a]+ids[b:],ids[a]))
            r.update(mode=mode, prompt=prompt, input_ids=ids, token_spans=spans, candidate_ids=candidates,
                     prompt_hash=sha256(prompt.encode()).hexdigest())
            result.append(r)
        check(len(groups) == 256 and all(len(g)==3 and len({tuple(x) for x,_ in g})==1
              and len({v for _,v in g})==3 for g in groups.values()), "triplet alignment")
    check(len({r["prompt_hash"] for r in result}) == len(result) == 3264, "coverage")
    return result


def main():
    for name in ("SHA256SUMS","GPU_SHA256SUMS"):
        for line in (ROOT/name).read_text().splitlines():
            h, file = line.split("  ")
            check(h == digest(ROOT/file), file)
    rows = build()
    inputs = "".join(json.dumps(dict(hash=r["prompt_hash"], ids=r["input_ids"], candidates=r["candidate_ids"],
                                      check=r["treatment"] == "blind")) + "\n" for r in rows)
    source = Path(__file__).with_name("score.py").read_text()
    plan = read(ROOT/"plan.json")
    plan.update(inputs=sha256(inputs.encode()).hexdigest(), formats=MODES, comprehension="Yes vs No, balanced",
                units=8, selection="first qualifying mode in listed order", threshold="80% each blind stratum and 80% verdict",
                coverage="report absence of errors as unestimable correction; do not infer preservation",
                prompts_sha256=sha256(json.dumps(rows).encode()).hexdigest())
    check(plan["collector"]==sha256(source.encode()).hexdigest(), "collector")
    package = {"inputs.jsonl":inputs, "score.py":source, "plan.json":json.dumps(plan,indent=2)}
    blob = base64.b64encode(zlib.compress(json.dumps(package).encode())).decode()
    script = (ROOT/"kaggle/pilot_gpu.py").read_text()
    script,n = re.subn(r"b64decode\('[^']+'\)", f"b64decode('{blob}')", script)
    check(n==1,"package")
    meta = read(ROOT/"kaggle/kernel-metadata.json")
    meta.update(id="khangkxcp/phase-23-format-comparison",title="Phase 23 Format Comparison")
    (OUT/"kaggle").mkdir(parents=True,exist_ok=True)
    for name, data in {"prompts.json":json.dumps(rows),"plan.json":package["plan.json"],
                       "kaggle/pilot_gpu.py":script,"kaggle/kernel-metadata.json":json.dumps(meta)}.items():
        path = OUT/name
        check(not path.exists() or path.read_bytes()==data.encode(),name)
        path.write_bytes(data.encode())
    print(len(rows), len(blob), max(len(r["input_ids"]) for r in rows))


if __name__ == "__main__":
    main()
