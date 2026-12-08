"""Part 1 of the leak-free control addendum: define donors for every held-out target and audit them.

A donor is admissible for a target only when no word of the donor prompt equals a target candidate.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


DESIGN = "phase20-round1-leakfree-controls-v1"


def words(text):
    return set(re.findall(r"[a-z]+", text.lower()))


def match_key(pair):
    """Variant identity used to pick a comparable donor."""
    if pair["contrast"] == "S":
        return (pair["family"], pair["pair_id"].rsplit("|", 1)[1])
    return (pair["pair_id"].rsplit("|", 1)[1],)


def build(manifest, selected):
    heldout = [pair for pair in manifest["pairs"] if pair["split"] == "heldout"]
    by_contrast = {contrast: [p for p in heldout if p["contrast"] == contrast] for contrast in ("S", "P")}
    vocab = {p["pair_id"]: words(p["corrupted"]["prompt"]) for p in heldout}
    targets, audit = [], {"S": {"cross_skipped": 0, "mean_excluded": 0}, "P": {"cross_skipped": 0, "mean_excluded": 0}}
    for contrast, pairs in by_contrast.items():
        for target in pairs:
            candidates = set(target["candidates"])
            admissible = [d for d in pairs if d["answer_pair"] != target["answer_pair"] and not candidates & vocab[d["pair_id"]]]
            audit[contrast]["mean_excluded"] += sum(1 for d in pairs if d["answer_pair"] != target["answer_pair"]) - len(admissible)
            cross = None
            for shift in range(1, 8):
                wanted = (target["answer_pair"] + shift) % 8
                options = [d for d in admissible if d["answer_pair"] == wanted and match_key(d) == match_key(target)]
                skipped = [d for d in pairs if d["answer_pair"] == wanted and match_key(d) == match_key(target)
                           and candidates & vocab[d["pair_id"]]]
                audit[contrast]["cross_skipped"] += len(skipped) if not options else 0
                if options:
                    cross = options[0]
                    break
            if cross is None or not admissible:
                raise ValueError(f"No admissible donor for {target['pair_id']}")
            for donor in [cross, *admissible]:
                if candidates & vocab[donor["pair_id"]]:
                    raise AssertionError("Leak audit failed")
            targets.append({"pair_id": target["pair_id"], "contrast": contrast, "cluster": target["cluster"],
                            "candidates": target["candidates"], "clean": target["clean"], "corrupted": target["corrupted"],
                            "cross_donor": cross["pair_id"], "mean_donors": [d["pair_id"] for d in admissible]})
    return {"design": DESIGN, "selected": {c: [{"state": x["state"], "name": x["name"]} for x in cells]
                                           for c, cells in selected.items()},
            "targets": targets, "audit": audit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--discovery", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    discovery = json.loads(args.discovery.read_text(encoding="utf-8"))
    result = build(manifest, discovery["selected"])
    digest = lambda path: sha256(Path(path).read_bytes()).hexdigest()
    result["sources"] = {"round1_manifest": digest(args.manifest), "discovery": digest(args.discovery),
                         "addendum_protocol": digest(Path(__file__).with_name("round1_sham_protocol.md"))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result), encoding="utf-8")
    print(f"Wrote {args.output} sha256={digest(args.output)}")
    print(f"targets={len(result['targets'])} audit={result['audit']} selected={result['selected']}")


if __name__ == "__main__":
    main()
