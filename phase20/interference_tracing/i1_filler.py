"""Freeze, score, and summarize a second length-matched I1 neutral control."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from pathlib import Path

from ..conflict_map.design import MODEL, digest, read, write
from ..conflict_map.report import correct, margin, summarize
from ..conflict_map.run import check_weights, checked_logits, model_dir, validate_scores
from .i1_design import GPU, checked_tokens, load_manifest
from .i1_report import paired_interval
from .i1_run import check_runtime, score_groups


NAME = "phase20-interference-i1-neutral-context-v2"
LOCK = Path(__file__).with_name("i1_filler_protocol.md")
CONTRASTS = (("F2", "F"), ("F2", "A"), ("F2", "G"))
EXHIBITS = ("portrait", "sketch", "mosaic", "statue", "tapestry", "vase", "frame", "display", "model", "mural",
            "drawing", "print", "pedestal", "canvas", "gallery", "hall", "stand", "case")
ENDINGS = ("The visitors admired a sculpture.", "The guide described an exhibition.")


def neutral_lines(tokenizer, ending):
    prefixes = ["", "Museum note. ", "A guide arrived. "]
    locations = ("", " together", " near the stairs", " near the museum stairs",
                 " near the main museum stairs", " beside the main stairs of the museum")
    for length in range(1, len(EXHIBITS) + 1):
        exhibits = [f"the {name}" for name in EXHIBITS[:length]]
        description = ", ".join(exhibits[:-1]) + ", and " + exhibits[-1] if length > 2 else " and ".join(exhibits)
        for opening in ("A guide passed", "The curator slowly passed", "A museum visitor slowly passed",
                        "One of the museum visitors slowly passed"):
            prefixes.extend(f"{opening} {description}{location}. " for location in locations)
    lines = {}
    for prefix in prefixes:
        line = f"Earlier text: {prefix}{ending}"
        lines.setdefault(len(tokenizer.encode(line, add_special_tokens=False).ids), line)
    return lines


def prepare(args):
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    source = load_manifest(args.source_manifest)
    path = args.tokenizer or Path(hf_hub_download(MODEL["repo"], "tokenizer.json", revision=MODEL["commit"]))
    if digest(path) != source["tokenizer_sha256"]:
        raise ValueError("Use the original tokenizer")
    tokenizer = Tokenizer.from_file(str(path))
    options = [neutral_lines(tokenizer, ending) for ending in ENDINGS]
    fresh = {row["variant_id"]: row for row in source["trials"] if row["arm"] == "G"}
    rows, matching = [], []
    for old in source["trials"]:
        if old["arm"] != "F":
            continue
        identifier = old["variant_id"]
        original_lines = old["prompt"].split("\n", 2)[:2]
        lengths = [len(tokenizer.encode(line, add_special_tokens=False).ids) for line in original_lines]
        if any(length not in choices for choices, length in zip(options, lengths, strict=True)):
            raise ValueError(f"The F2 library has no line with lengths {lengths} for {identifier}")
        earlier = "\n".join(choices[length] for choices, length in zip(options, lengths, strict=True)) + "\n"
        query = fresh[identifier]["prompt"]
        if old["prompt"].split("\n", 2)[2] != query:
            raise ValueError(f"The original neutral arm changed the query for {identifier}")
        prompt = earlier + query
        ids, candidates = checked_tokens(tokenizer, prompt, old["candidates"])
        prefix = tokenizer.encode(earlier, add_special_tokens=False).ids
        if (len(ids) != old["token_count"] or candidates != old["candidate_ids"] or ids[:len(prefix)] != prefix
                or ids[len(prefix):] != tokenizer.encode(query, add_special_tokens=False).ids
                or set(prefix) & set(candidates)):
            raise ValueError(f"F2 differs in a matched control for {identifier}")
        rows.append({**old, "arm": "F2", "row_id": f"{identifier}-F2", "prompt": prompt,
                     "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest()})
        matching.append({"variant_id": identifier, "old_row_id": old["row_id"], "earlier_line_lengths": lengths})
    if len(rows) != 640:
        raise ValueError("The follow-up requires all 640 matched variants")
    if args.manifest.exists() or args.audit.exists():
        raise ValueError("The F2 lock already exists")
    write(args.audit, {"matching": matching, "unique_prompts": len({row["prompt"] for row in rows})})
    write(args.manifest, {"design": NAME, "protocol_sha256": digest(LOCK), "design_sha256": digest(Path(__file__)),
                          "audit_sha256": digest(args.audit), "source_manifest_sha256": digest(args.source_manifest),
                          "tokenizer_sha256": source["tokenizer_sha256"], "model": MODEL, "trials": rows})
    print(f"Locked {len(rows)} F2 rows. Manifest SHA-256 {digest(args.manifest)}")


def locked(args):
    manifest = read(args.manifest)
    if (manifest["design"] != NAME or manifest["model"] != MODEL or manifest["protocol_sha256"] != digest(LOCK)
            or manifest["design_sha256"] != digest(Path(__file__)) or manifest["audit_sha256"] != digest(args.audit)
            or len(manifest["trials"]) != 640):
        raise ValueError("The F2 run files differ from the frozen design")
    return manifest


def score(args):
    import torch
    import transformers
    from tokenizers import Tokenizer

    manifest = locked(args)
    hash_value = digest(args.manifest)
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != GPU:
        raise ValueError(f"F2 requires {GPU}")
    snapshot = model_dir(args)
    weights = check_weights(snapshot, manifest["tokenizer_sha256"])
    metadata = {"model": MODEL, "gpu": GPU, "weights": weights, "torch": str(torch.__version__),
                "transformers": transformers.__version__, "dtype": "float16", "attention": "sdpa-math"}
    check_runtime(metadata)
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    model = transformers.AutoModelForCausalLM.from_pretrained(
        snapshot, use_safetensors=False, local_files_only=True, weights_only=True,
        dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0},
    ).eval()
    for group, rows in score_groups(manifest["trials"]):
        target = args.output_dir / f"scores-{group}.json"
        if target.exists():
            document = read(target)
            if document["runtime"] != metadata:
                raise ValueError(f"Runtime changed for {group}")
            validate_scores(document, rows, hash_value, group)
            continue
        values, audit = checked_logits(model, torch.device("cuda:0"), rows, tokenizer, 1)
        document = {"manifest_sha256": hash_value, "group": group, "runtime": metadata, "rows": values, "batch_check": audit}
        validate_scores(document, rows, hash_value, group)
        write(target, document)
        print(f"Saved {target}", flush=True)


def report(args):
    manifest = locked(args)
    if manifest["source_manifest_sha256"] != digest(args.source_manifest):
        raise ValueError("The reference I1 manifest changed")
    reference = load_manifest(args.source_manifest)
    original_report = read(args.source_scores / "report.json")
    matched, new, hashes = defaultdict(dict), [], {}
    for group, rows in score_groups(reference["trials"]):
        name = f"scores-{group}.json"
        source = args.source_scores / name
        if original_report["score_sha256"][name] != digest(source):
            raise ValueError(f"The original scores changed for {group}")
        for row in validate_scores(read(source), rows, digest(args.source_manifest), group):
            matched[row["variant_id"]][row["arm"]] = row
    for group, rows in score_groups(manifest["trials"]):
        target = args.output_dir / f"scores-{group}.json"
        document = read(target)
        check_runtime(document["runtime"])
        if original_report["runtime"] != document["runtime"]:
            raise ValueError("The original and revised scores have different runtimes")
        validated = validate_scores(document, rows, digest(args.manifest), group)
        new.extend(validated)
        hashes[target.name] = digest(target)
        for row in validated:
            matched[row["variant_id"]]["F2"] = row
    result = {"stage": "discovery sensitivity", "original_g0": original_report["g0"], "F2": summarize(new),
              "accuracy": {f"{a}-{b}": paired_interval(matched, a, b, correct, len(CONTRASTS)) for a, b in CONTRASTS},
              "logit_margin": {f"{a}-{b}": paired_interval(matched, a, b, margin, len(CONTRASTS)) for a, b in CONTRASTS},
              "score_sha256": hashes, "manifest_sha256": digest(args.manifest), "reference_report_sha256": digest(args.source_scores / "report.json")}
    write(args.output_dir / "filler-report.json", result)
    with (args.output_dir / "filler-behavior.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("variant_id", "item_id", "F2_prediction", "F2_gold", "F2_logit_1", "F2_logit_2", "F2_margin",
                         "F_prediction", "F_margin", "A_prediction", "A_margin", "G_prediction", "G_margin"))
        for row in new:
            peers = matched[row["variant_id"]]
            writer.writerow((row["variant_id"], row["item_id"], row["prediction"], row["gold"], *row["logits"], margin(row),
                             *(value for arm in "FAG" for value in (peers[arm]["prediction"], margin(peers[arm])))))
    print(f"Saved {args.output_dir / 'filler-report.json'} with {len(new)} rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "score", "report"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--source-scores", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    required = {"prepare": ("source_manifest",), "score": ("output_dir",), "report": ("source_manifest", "source_scores", "output_dir")}
    for field in required[args.action]:
        if getattr(args, field) is None:
            parser.error(f"{args.action} requires --{field.replace('_', '-')}")
    {"prepare": prepare, "score": score, "report": report}[args.action](args)


if __name__ == "__main__":
    main()
