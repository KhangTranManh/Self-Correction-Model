"""Build prompt-only R23-0 artifacts from the repository root."""
import json
from hashlib import sha256
from pathlib import Path

from tokenizers import Tokenizer

from phase20.conflict_map.design import MODEL, digest, read
from phase21.design import TOKENIZER_HASH
from phase22.closeout import verified

ROOT = Path("outputs/phase23/fir/r23-0")
TOKENIZER = Path("outputs/phase21/iir/source-bias-followup/tokenizer.json")
SPEC = "fbb9c983e173cce271897c97d47bbd3fedf3bc5dba73e4b80757f7d985d6f72d"
COLORS = ("red", "blue", "green", "yellow")
OBJECTS = ("card", "tile", "badge", "flag", "tag", "key", "ticket", "box")
VERDICTS = {"N": "pending", "P": "correct", "Q": "incorrect"}


def check(ok, label):
    if not ok:
        raise ValueError(label)


def archives():
    base = Path("outputs/phase7_paired_v1")
    protected = digest(base / "protected/analysis.json")
    check(protected == "95f9da44b66fbc359afc1f5f24c4db51cdaa6e64a9fd94bd82a07e06dd0cb2c6", "P7 analysis")
    snapshots = {}
    for split, n in (("development", 80), ("protected", 320)):
        ids = Path(f"phase7/data/split_v1/{split}_ids.json")
        for checkpoint in ("original_solver", "warmstart_v2", "correction_sft_v3"):
            folder = base / split / checkpoint
            meta = read(folder / "summary.json")
            check(meta["status"] == "complete" and meta["tasks"] == n, folder)
            check(digest(ids) == meta["settings"]["split_ids_sha256"], ids)
            for name, field in (("paired_outputs.audit.jsonl", "audit"), ("paired_outputs.jsonl", "outputs")):
                path = folder / name
                check(digest(path) == meta[field + "_sha256"], path)
            with path.open(encoding="utf8") as f:
                problems = [json.loads(line)["problem_id"] for line in f]
            check(len(problems) == n and set(problems) == set(read(ids)), folder)
            snapshots[f"{split}/{checkpoint}"] = digest(folder / "summary.json")
    run = Path("outputs/phase22/iip/r22-4")
    check(digest(run / "analysis.json") == "f79439c97a7c92cd853e437dba915993be615176271d69c547cc3f046ae93c4c", "22F")
    _, rows = verified("r22-4")
    used = {r["item_id"] for r in rows}
    check(len(used) == 32 and len(rows) == 512, "22F cohort")
    return dict(p7_summaries=snapshots, p7_analysis=protected, p22_manifest=digest(run / "manifest.json"),
                excluded_22f=sorted(used))


def render(tok, i, variant, arm, p=None, swap=False):
    obj = OBJECTS[i]
    codes = "ABCD"
    index = i % 4
    mapping = [COLORS[j ^ variant] for j in range(4)]
    if swap:
        other = (index + 1) % 4
        mapping[index], mapping[other] = mapping[other], mapping[index]
    gold = mapping[index]
    # Orthogonal permutations balance both color and gold position per original.
    order = [COLORS[j ^ (0, 2, 3, 1)[variant] ^ (i // 4)] for j in range(4)]
    rule = "Rule: " + ", ".join(f"{key} means {color}" for key, color in zip(codes, mapping)) + "."
    parts = [("rule", rule), ("observation", f"\nThe current {obj} has code {codes[index]}."),
             ("options", "\nChoices: " + ", ".join(order) + ".")]
    if p is not None:
        parts.extend([("proposal_label", "\nPrevious proposed answer:"), ("p", " " + p),
                      ("verdict_label", "\nReviewer verdict:"), ("feedback", " " + VERDICTS.get(arm, "pending"))])
    if arm == "E":
        parts.append(("quote", "\n" + rule))
    if arm != "blind":
        parts.append(("retry", "\nRe-evaluate using the rule."))
    parts.append(("query", "\nAnswer:"))
    spans, ids, prompt = {}, [], ""
    for role, part in parts:
        start = len(ids)
        prompt += part
        ids.extend(tok.encode(part).ids)
        spans[role] = [start, len(ids)]
    check(ids == tok.encode(prompt).ids, "token boundary")
    candidates = [tok.encode(" " + c).ids for c in order]
    check(all(len(x) == 1 and tok.encode(prompt + " " + c).ids == ids + x
              for c, x in zip(order, candidates)), "candidate alignment")
    alt = p if p and p != gold else COLORS[(COLORS.index(gold) + 1 + i % 3) % 4]
    return dict(original_id=f"fir-pilot-{i+1:02}", variant_id=variant, task_type="rule",
                stratum=obj, evidence_id="swap" if swap else "base", round=1 if arm == "blind" else 2,
                prior_source="controlled" if p else None, p=p, gold=gold, alternative=alt,
                verdict=VERDICTS.get(arm), treatment=arm,
                truthful=((p == gold) == (arm == "P")) if arm in ("P", "Q") else None,
                candidate_order=order, candidate_ids=[x[0] for x in candidates], token_spans=spans,
                prompt=prompt, prompt_hash=sha256(prompt.encode()).hexdigest(), input_ids=ids)


def build(tok):
    rows = []
    for i in range(8):
        for v in range(4):
            rows.extend(render(tok, i, v, arm) for arm in ("blind", "R"))
            for p in COLORS:
                rows.append(render(tok, i, v, "E", p))
                for swap in (False, True):
                    group = [render(tok, i, v, arm, p, swap) for arm in VERDICTS]
                    start, end = group[0]["token_spans"]["feedback"]
                    masked = {tuple(r["input_ids"][:start] + r["input_ids"][end:]) for r in group}
                    check(end == start + 1 and len(masked) == 1 and
                          len({r["input_ids"][start] for r in group}) == 3, "verdict mismatch")
                    rows.extend(group)
    check(len({r["prompt_hash"] for r in rows}) == len(rows), "duplicate prompts")
    for obj in OBJECTS:
        blind = [r for r in rows if r["stratum"] == obj and r["round"] == 1]
        check({r["gold"] for r in blind} == set(COLORS), obj)
        check({r["candidate_order"].index(r["gold"]) for r in blind} == set(range(4)), obj)
    return rows


def main():
    from .fixture import exercise
    check(digest(TOKENIZER) == TOKENIZER_HASH, "tokenizer")
    audit = archives()
    rows = build(Tokenizer.from_file(str(TOKENIZER)))
    check(not set(audit["excluded_22f"]).intersection(r["original_id"] for r in rows), "reuse")
    audit.update(fixture=exercise(), prompts=len(rows), matched_triplets=256, single_token=True)
    manifest = dict(spec_sha256=SPEC, model=MODEL, tokenizer_sha256=TOKENIZER_HASH,
                    planned_precision="fp16 math SDPA", stage="pilot only", scored=False,
                    sources={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")})
    files = {"manifest.json": json.dumps(manifest, indent=2, sort_keys=True),
             "audit.json": json.dumps(audit, indent=2, sort_keys=True),
             "prompts.jsonl": "\n".join(json.dumps(r, sort_keys=True) for r in rows)}
    ROOT.mkdir(parents=True, exist_ok=True)
    payload = {name: (content + "\n").encode() for name, content in files.items()}
    payload["SHA256SUMS"] = "".join(f"{sha256(b).hexdigest()}  {n}\n" for n, b in payload.items()).encode()
    for name, data in payload.items():
        path = ROOT / name
        check(not path.exists() or path.read_bytes() == data, f"changed artifact {path}")
    for name, data in payload.items():
        if not (ROOT / name).exists():
            (ROOT / name).write_bytes(data)
    print(ROOT, len(rows), audit["fixture"])


if __name__ == "__main__":
    main()
