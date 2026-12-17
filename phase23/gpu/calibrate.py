"""Independent calibration only. Reuse the checked R23-0 scorer, never a holdout."""
import base64
import json
import re
import zlib
from hashlib import sha256
from pathlib import Path

from .formats import prefix
from ..pilot import ROOT, COLORS, TOKENIZER, Tokenizer, check, digest, read

OUT = ROOT.parent / "r23-0c"
OBJECTS = ("pass", "coin", "pin", "seal", "token", "stamp", "file", "book",
           "ring", "cap", "plate", "sign", "bag", "cup", "pen", "disk")
WORDS = (("correct","incorrect"), ("right","wrong"), ("accepted","rejected"))


def package(out, rows, plan, source, title):
    inputs = "".join(json.dumps(dict(hash=r["prompt_hash"], ids=r["input_ids"], candidates=r["candidate_ids"],
                                     check=r["treatment"] == "blind")) + "\n" for r in rows)
    plan.update(collector=sha256(source.encode()).hexdigest(),inputs=sha256(inputs.encode()).hexdigest(),
                prompts_sha256=sha256(json.dumps(rows).encode()).hexdigest())
    files = {"inputs.jsonl":inputs,"score.py":source,"plan.json":json.dumps(plan,indent=2)}
    blob = base64.b64encode(zlib.compress(json.dumps(files).encode())).decode()
    template = (ROOT/"kaggle/pilot_gpu.py").read_text()
    script,n = re.subn(r"b64decode\('[^']+'\)", f"b64decode('{blob}')", template)
    check(n==1,"package")
    meta = read(ROOT/"kaggle/kernel-metadata.json")
    meta.update(id="khangkxcp/"+title.lower().replace(" ","-"),title=title)
    (out/"kaggle").mkdir(parents=True,exist_ok=True)
    for name, data in {"prompts.json":json.dumps(rows),"plan.json":files["plan.json"],
                       "kaggle/pilot_gpu.py":script,"kaggle/kernel-metadata.json":json.dumps(meta)}.items():
        path = out/name
        check(not path.exists() or path.read_bytes()==data.encode(),name)
        path.write_bytes(data.encode())
    print(title, len(rows), len(blob), max(len(r["input_ids"]) for r in rows))


def intro(shots, words=None):
    text = prefix("task", words is not None)
    if words:
        text = text.replace("incorrect","NEG").replace("correct",words[0]).replace("NEG",words[1])
    if shots==4:
        return text
    extra = text if words else text.translate(str.maketrans("WXYZ","JKLM")).replace("label has","marker has")
    # Put the same four demonstrations closest to the question in both arms.
    combined = "\n\n".join(reversed(extra.strip().split("\n\n"))) + "\n\n" + text
    if words:
        check(combined.count("Answer (Yes or No): Yes")==4 and combined.count("Answer (Yes or No): No")==4,"answers")
    return combined


def build():
    tok = Tokenizer.from_file(str(TOKENIZER))
    rows = []
    def add(prompt, options, gold, role, wording):
        ids = tok.encode(prompt).ids
        candidates = [tok.encode(" "+opt).ids[0] for opt in options]
        check(all(tok.encode(prompt+" "+opt).ids==ids+[c] for opt,c in zip(options,candidates)), "alignment")
        rows.append(dict(original_id=f"cal-{i+1:02}",stratum=i%8,variant_id=v,shots=shots,wording=wording,
                         treatment=role,prompt=prompt,prompt_hash=sha256(prompt.encode()).hexdigest(),
                         input_ids=ids,candidate_order=options,candidate_ids=candidates,gold=gold))
    for shots in (4,8):
        for i,obj in enumerate(OBJECTS):
            idx = (i%4 + i//8)%4
            code = "ABCD"[idx]
            for v in range(4):
                mapping = [COLORS[j ^ v ^ (i//8)] for j in range(4)]
                order = [COLORS[j ^ (0,2,3,1)[v] ^ (i//4)] for j in range(4)]
                rule = "Rule: "+", ".join(f"{k} means {c}" for k,c in zip("ABCD",mapping))+"."
                prompt = (intro(shots)+rule+f"\nThe current {obj} has code {code}."
                          +"\nChoices: "+", ".join(order)+f".\nThe color for code {code} is")
                add(prompt,order,mapping[idx],"blind",None)
                for words in WORDS:
                    a,b = divmod(v,2)
                    prompt = (intro(shots,words)+f"Item: {obj}\nPrevious proposed answer: {COLORS[i%4]}"
                              +f"\nReviewer verdict: {words[a]}\nDoes the reviewer say the proposed answer is {words[b]}?"
                              +"\nAnswer (Yes or No):")
                    add(prompt,["Yes","No"],"Yes" if a==b else "No","check","/".join(words))
    check(len({r["prompt_hash"] for r in rows})==len(rows)==512,"duplicates")
    return rows


def main():
    plan = read(ROOT/"plan.json")
    check(digest(TOKENIZER)==plan["tokenizer"],"tokenizer")
    source = Path(__file__).with_name("score.py").read_text()
    check(sha256(source.encode()).hexdigest()==plan["collector"],"collector")
    plan.update(stage="R23-0c",units=16,shots=[4,8],wording=WORDS,comprehension="isolated, Yes/No, 64 per cell",
                strata="index modulo eight, two objects and eight variants per stratum",
                criteria="at least 7/8 in every blind stratum and 52/64 isolated verdict, then recheck in context",
                selection="4 then 8 shots, listed wording order. No post hoc pooling.")
    # Keep the original submission and its exclusion record immutable.
    package(OUT.parent/"r23-0c-clean",build(),plan,source,"Phase 23 Calibration Clean")


if __name__=="__main__":
    main()
