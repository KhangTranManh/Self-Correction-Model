"""Audit the Phase 21 reserve, review discovery power and freeze 22F before scoring."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import NormalDist

import numpy as np
from tokenizers import Tokenizer

from phase20.conflict_map.design import digest, read, write
from phase21.design import TOKENIZER_HASH
from .audit import BASE, audit_set
from .pathway import STATES


ROOT = Path("outputs/phase22/iip")


def power_review():
    source = ROOT / "r22-3-gh"
    rows = []
    for path in sorted((source / "scores").glob("*.npz")):
        if digest(path) != read(path.with_suffix(".json"))["sha256"]:
            raise ValueError("Discovery scores changed")
        with np.load(path) as archive:
            rows.append(archive["clamps"][:, 0, 1, :, :2].astype(float))
    logits = np.concatenate(rows)
    margins = logits[..., 0] - logits[..., 1]
    change = (margins[:, 3] - margins[:, 1]).reshape(24, 4).mean(1)
    # Two planned primary contrasts, two-sided alpha .025 per comparison.
    normal = NormalDist()
    critical = normal.inv_cdf(1 - .025 / 2)
    effect = float(change.mean())
    sd = float(change.std(ddof=1))
    shift = effect * np.sqrt(32) / sd
    power = normal.cdf(shift - critical) + normal.cdf(-shift - critical)
    return dict(discovery_mean=effect, discovery_sd=sd, n=32, approximate_power=power,
                minimum_detectable_80pct=(critical + normal.inv_cdf(.8)) * sd / np.sqrt(32),
                caveat="Normal approximation for B31 versus sham only. Noise contrast and joint power unknown.",
                preservation_zero_harm_upper_onesided=1 - .05 ** (1 / 32))


def single_rule(cell, tokenizer):
    lines = cell["prompt"].splitlines()
    selected = lines[cell["settings"][1]]
    prompt = "\n".join((selected, lines[3], lines[-1]))
    tokens = tokenizer.encode(prompt, add_special_tokens=False).ids
    matched = [i for i, t in enumerate(tokens) if t in cell["candidate_ids"]]
    if len(matched) != 2:
        raise ValueError("Unexpected single-rule candidate mentions")
    index = matched[cell["settings"][2]]
    if tokens[index] != cell["candidate_ids"][cell["gold_index"]]:
        raise ValueError("Single-rule gold differs")
    for word, token in zip(cell["candidates"], cell["candidate_ids"], strict=True):
        if tokenizer.encode(prompt + " " + word, add_special_tokens=False).ids != tokens + [token]:
            raise ValueError("Candidate boundary changed")
    fields = ("item_id", "pair", "settings", "candidate_ids", "candidates", "gold_index")
    return dict({k: cell[k] for k in fields}, row_id=cell["row_id"] + "-single",
                prompt=prompt, tokens=tokens, prompt_sha256=sha256(prompt.encode()).hexdigest(),
                anchors=dict(query_end=len(tokens) - 1, selected_match=[index]))


def prepare():
    root = ROOT / "r22-4"
    source = BASE / "causal-preflight/confirmation-reserve.json"
    audit = read(ROOT / "r22-0/audit.json")["reserve"]
    previous = read(ROOT / "r22-3-i/manifest.json")
    power = power_review()
    if power["approximate_power"] < .8:
        raise ValueError("Review confirmation sample size")
    reserve = read(source)
    if digest(source) != audit["manifest_sha256"] or reserve["status"] != "unscored_confirmation_reserve":
        raise ValueError("Reserve identity mismatch")
    items = {item["item_id"]: item for item in reserve["originals"]}
    prior = set()
    for path in ROOT.glob("r22-*/manifest.json"):
        if path.parent != root:
            prior.update(c["item_id"] for c in read(path).get("cases", []))
    if prior.intersection(items) or len(items) != 32:
        raise ValueError("Reserve overlaps earlier originals")
    path = BASE / "source-bias-followup/tokenizer.json"
    if digest(path) != TOKENIZER_HASH:
        raise ValueError("Tokenizer mismatch")
    tokenizer = Tokenizer.from_file(str(path))
    cases = []
    for cells in reserve["matched_sets"]:
        audit_set(cells, tokenizer)
        ref = cells["conflict"]
        cells["single"] = single_rule(ref, tokenizer)
        cases.append(dict(id=ref["row_id"], item_id=ref["item_id"], pair=ref["pair"],
                          mapping=items[ref["item_id"]]["x_mapping"], cells=cells))
    if (len({c["id"] for c in cases}) != 512 or len(cases) != 512 or
            Counter(c["item_id"] for c in cases) != dict.fromkeys(items, 16) or
            Counter(c["pair"] for c in cases) != dict.fromkeys(range(8), 64)):
        raise ValueError("Incomplete reserve")
    plan = {k: previous[k] for k in ("model", "weights", "tokenizer_sha256")}
    plan.update(confirmation=True, collector_sha256=digest(Path(__file__).with_name("pathway.py")),
                analysis_sha256=digest(Path(__file__).with_name("pathway_report.py")),
                source_sha256=digest(source), sites=[31], states=list(STATES), cases=cases)
    target = root / "manifest.json"
    if target.exists() and read(target) != plan:
        raise ValueError("Confirmation is locked")
    write(target, plan)
    write(root / "audit.json", dict(prior=audit, power=power, manifest_sha256=digest(target),
                                    originals=32, variants=512, prompts=2560))
    print(power, digest(target))


if __name__ == "__main__":
    prepare()
