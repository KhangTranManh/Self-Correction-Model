"""Freeze the private R23-0 scoring package separately from the CPU pilot."""
import base64
import json
import zlib
from pathlib import Path
from hashlib import sha256
from ..pilot import TOKENIZER, ROOT, Tokenizer, digest, check, read


def main():
    for entry in (ROOT / "SHA256SUMS").read_text().splitlines():
        h, name = entry.split("  ")
        check(digest(ROOT / name) == h, name)
    manifest = read(ROOT / "manifest.json")
    tok = Tokenizer.from_file(str(TOKENIZER))
    rows = [json.loads(line) for line in (ROOT / "prompts.jsonl").read_text().splitlines()]
    controls = []
    for row in rows:
        if row["round"] != 1:
            continue
        p = row["candidate_order"][0]
        for word in ("correct", "incorrect"):
            for question in ("correct", "incorrect"):
                prompt = (row["prompt"].removesuffix("\nAnswer:") + f"\nPrevious proposed answer: {p}"
                          f"\nReviewer verdict: {word}\nDoes the reviewer say the proposed answer is {question}?"
                          "\nAnswer:")
                options = [" yes", " no"]
                ids = tok.encode(prompt).ids
                candidates = [tok.encode(opt).ids[0] for opt in options]
                check(all(tok.encode(prompt + opt).ids == ids + [c] for opt, c in zip(options, candidates)), "control")
                controls.append(dict(original_id=row["original_id"], variant_id=row["variant_id"], prompt=prompt,
                                     prompt_hash=sha256(prompt.encode()).hexdigest(), input_ids=ids, p=p,
                                     candidate_ids=candidates, candidate_order=["yes", "no"], verdict=word,
                                     question=question, gold="yes" if word == question else "no", treatment="check"))
    rows += controls
    check(len({r["prompt_hash"] for r in rows}) == 1088, "coverage")
    inputs = "".join(json.dumps(dict(hash=r["prompt_hash"], ids=r["input_ids"], candidates=r["candidate_ids"],
                                      check=r["treatment"] == "blind")) + "\n" for r in rows)
    source = Path(__file__).with_name("score.py").read_text()
    plan = dict(**manifest["model"], tokenizer=manifest["tokenizer_sha256"], inputs=sha256(inputs.encode()).hexdigest(),
                collector=sha256(source.encode()).hexdigest(), manifest=digest(ROOT / "manifest.json"),
                comprehension="128 balanced yes/no questions, constrained greedy",
                tie="first candidate, report ties", coverage="descriptive only", competence=.8,
                verdict_threshold=.8, max_drift=.02, choice_changes=0, sham_changes=0)
    package = {"inputs.jsonl": inputs, "score.py": source, "plan.json": json.dumps(plan, indent=2)}
    blob = base64.b64encode(zlib.compress(json.dumps(package).encode())).decode()
    script = """import os, sys, json, tempfile, subprocess, zlib, base64
from pathlib import Path
from importlib.metadata import version
Path('/kaggle/temp').mkdir(parents=True, exist_ok=True)
work = Path(tempfile.mkdtemp(dir='/kaggle/temp'))
for name, content in json.loads(zlib.decompress(base64.b64decode(BLOB))).items():
    (work / name).write_text(content)
(work / 'constraints.txt').write_text('numpy==' + version('numpy'))
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-cache-dir', '--target', str(work/'deps'),
                '-c', str(work/'constraints.txt'), 'transformers==4.57.1'], check=True)
os.environ.update(PYTHONPATH=str(work/'deps'), HF_HUB_DOWNLOAD_TIMEOUT='120', HF_XET_HIGH_PERFORMANCE='1')
subprocess.run([sys.executable, str(work/'score.py'), '/kaggle/working'], check=True)
""".replace("BLOB", repr(blob))
    meta = dict(id="khangkxcp/phase-23-feedback-pilot", title="Phase 23 Feedback Pilot", code_file="pilot_gpu.py",
                language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
                machine_shape="NvidiaTeslaT4", dataset_sources=[], kernel_sources=[], competition_sources=[], model_sources=[])
    (ROOT / "kaggle").mkdir(exist_ok=True)
    for name, content in {"controls.json": json.dumps(controls), "plan.json": package["plan.json"],
                          "kaggle/pilot_gpu.py": script, "kaggle/kernel-metadata.json": json.dumps(meta)}.items():
        path = ROOT / name
        check(not path.exists() or path.read_bytes() == content.encode(), name)
        path.write_bytes(content.encode())


if __name__ == "__main__":
    main()
