"""Lock and score the A4 checkpoint trajectory and second-family check."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil

from ..conflict_map.design import MODEL, digest, read, write
from ..conflict_map.run import checked_logits, validate_scores
from ..interference_tracing.i1_design import checked_tokens
from .design import check_runtime, locked
from .report import analyze
from .run import groups


LOCK = Path(__file__).with_name("development_protocol.md")
TARGETS = ((MODEL["repo"], "step8000", ".bin"), (MODEL["repo"], "step16000", ".bin"),
           (MODEL["repo"], "step32000", ".bin"), (MODEL["repo"], "step64000", ".bin"),
           ("allenai/OLMo-2-0425-1B", "a1847dff35000b4271fa70afc5db10fd29fedbdf", ".safetensors"))


def model_entry(target):
    from huggingface_hub import HfApi

    repo, revision, extension = target
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    weights = {file.rfilename: {"sha256": file.lfs.sha256, "size": file.size}
               for file in info.siblings if file.rfilename.endswith(extension) and file.lfs is not None}
    if not weights or sum(file["size"] for file in weights.values()) >= 15 * 1024 ** 3:
        raise ValueError(f"Checkpoint weights do not fit the dedicated public cache {repo} {revision}")
    return {"name": revision if repo == MODEL["repo"] else "olmo2-1b", "repo": repo, "revision": revision,
            "commit": info.sha, "weights": weights, "safetensors": extension == ".safetensors"}


def freeze(source, confirmation_report, target):
    manifest = locked(source / "manifest.json", source / "audit.json")
    report = read(confirmation_report)
    if report.get("G-M1") != "passed" or report["manifest_sha256"] != digest(source / "manifest.json"):
        raise ValueError("R5 requires the verified independent A4 replication")
    trials = [row for row in manifest["trials"] if row["arm"] == "no_rule" or row["wording"] == row["clause_order"] == 0]
    if len(trials) != 1040:
        raise ValueError("The development subset must contain 1,040 rows")
    with ThreadPoolExecutor(max_workers=5) as executor:
        entries = list(executor.map(model_entry, TARGETS))
    if target.exists():
        raise ValueError("Choose a fresh development output directory")
    write(target, {"protocol_sha256": digest(LOCK), "source_manifest_sha256": digest(source / "manifest.json"),
                   "confirmation_report_sha256": digest(confirmation_report), "models": entries, "trials": trials})
    print(f"Frozen {len(trials):,} rows and five public follow-up checkpoints. SHA-256 {digest(target)}")


def final_reference(source, source_scores, wanted, output):
    manifest = locked(source / "manifest.json", source / "audit.json")
    known = {row["row_id"] for row in wanted}
    selected = []
    for name, expected in groups(manifest):
        chosen = read(source_scores / f"scores-{name}.json")
        matches = validate_scores(chosen, expected, digest(source / "manifest.json"), name)
        selected.extend(row for row in matches if row["row_id"] in known)
    if len(selected) != len(wanted):
        raise ValueError("Missing final-checkpoint anchor rows")
    value = analyze(selected, variants_per_cell=2)
    write(output / "step143000" / "report.json", {**value, "checkpoint": MODEL, "source": "verified A4 confirmation subset"})
    return value


def score_checkpoint(model, tokenizer, rows, checksum, output, metadata):
    selected, hashes = [], {}
    for group, expected in groups({"trials": rows}):
        path = output / f"scores-{group}.json"
        if path.exists():
            document = read(path)
            if document["runtime"] != metadata:
                raise ValueError(f"Development runtime changed at {group}")
        else:
            scores, parity = checked_logits(model, model.device, expected, tokenizer, 1)
            document = {"manifest_sha256": checksum, "runtime": metadata, "group": group, "batch_check": parity, "rows": scores}
            write(path, document)
        selected.extend(validate_scores(document, expected, checksum, group))
        hashes[path.name] = digest(path)
    metrics = analyze(selected, variants_per_cell=2)
    write(output / "report.json", {**metrics, "score_sha256": hashes, "runtime": metadata})
    return metrics


def clear_cached_weights(cache, workspace):
    # This fixed temporary directory contains only public checkpoint downloads from this study.
    expected = Path("/dev/shm") / f"{workspace.name}-hf"
    if cache.resolve() != expected or Path("/dev/shm") not in cache.resolve().parents:
        raise ValueError("Refusing to clear a directory outside the dedicated checkpoint cache")
    if cache.exists():
        shutil.rmtree(cache)
    cache.mkdir(parents=True, exist_ok=True)


def run(args):
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer

    spec = read(args.manifest)
    audit = read(args.tokenizer_audit)
    if spec["protocol_sha256"] != digest(LOCK) or spec["source_manifest_sha256"] != digest(args.source / "manifest.json"):
        raise ValueError("R5 development lock or anchor differs")
    hardware = locked(args.source / "manifest.json", args.source / "audit.json")
    runtime = {"model": MODEL, "gpu": torch.cuda.get_device_name(0), "dtype": "float16", "torch": str(torch.__version__),
               "transformers": transformers.__version__, "attention": "sdpa-math"}
    check_runtime(runtime, hardware)
    results = {"step143000": final_reference(args.source, args.source_scores, spec["trials"], args.output)}
    for entry in spec["models"]:
        name = entry["name"]
        directory = args.output / name
        path = directory / "report.json"
        if path.is_file():
            results[name] = read(path)
            continue
        clear_cached_weights(args.cache, args.workspace)
        print(f"Downloading verified public snapshot {name}", flush=True)
        snapshot = Path(snapshot_download(entry["repo"], revision=entry["commit"], cache_dir=args.cache,
                                         allow_patterns=["*.json", *entry["weights"]]))
        for filename, expected in entry["weights"].items():
            with (snapshot / filename).open("rb") as stream:
                fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
            if fingerprint != expected["sha256"]:
                raise ValueError(f"Public checkpoint checksum changed {name}/{filename}")
        tokenizer_path = snapshot / "tokenizer.json"
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        tokenizer_hash = digest(tokenizer_path)
        if tokenizer_hash != audit[name]["tokenizer_sha256"] or len(spec["trials"]) != audit[name]["rows"]:
            raise ValueError(f"Tokenizer differs from the pre-run audit at {name}")
        if entry["repo"] == MODEL["repo"] and tokenizer_hash != hardware["tokenizer_sha256"]:
            raise ValueError(f"Pythia tokenizer differs at {name}")
        rows = []
        for row in spec["trials"]:
            ids, choices = checked_tokens(tokenizer, row["prompt"], row["candidates"])
            rows.append({**row, "token_count": len(ids), "candidate_ids": choices})
        effective_manifest = directory / "manifest.json"
        write(effective_manifest, {"source_sha256": digest(args.manifest), "checkpoint": entry, "tokenizer_sha256": tokenizer_hash, "trials": rows})
        model = transformers.AutoModelForCausalLM.from_pretrained(snapshot, use_safetensors=entry["safetensors"],
            local_files_only=True, weights_only=True, dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0}).eval()
        metadata = {**runtime, "model": entry, "tokenizer_sha256": tokenizer_hash}
        results[name] = score_checkpoint(model, tokenizer, rows, digest(effective_manifest), directory, metadata)
        del model
        torch.cuda.empty_cache()
        print(f"Verified score report for {name}", flush=True)
    table = []
    for name in ("step8000", "step16000", "step32000", "step64000", "step143000", "olmo2-1b"):
        value = results[name]
        merged = value["estimates"]["A4_interaction"]
        table.append({"model": name, "competence": value["G-M0"], "interaction": merged,
                      "fresh": value["estimates"]["fresh"], "oracle": value["estimates"]["oracle"]})
    transfer = table[-1]
    transferred = transfer["competence"] and transfer["interaction"]["estimate"] >= .5 and transfer["interaction"]["ci95"][0] > 0
    write(args.output / "report.json", {"manifest_sha256": digest(args.manifest),
          "tokenizer_audit_sha256": digest(args.tokenizer_audit), "trajectory": table, "cross_model_threshold_passed": transferred})
    lines = ["# A4 development and second family", "", "| Checkpoint | Competence | Interaction logit | 95% CI |", "| --- | --- | ---: | --- |"]
    for row in table:
        low, high = row["interaction"]["ci95"]
        lines.append(f"| {row['model']} | {'pass' if row['competence'] else 'fell short'} | "
                     f"{row['interaction']['estimate']:.3f} | {low:.3f} to {high:.3f} |")
    lines.extend(["", f"The OLMo-2 1B behavioral transfer check {'passed' if transferred else 'fell short'}."])
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-scores", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--tokenizer-audit", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        freeze(args.source, args.source_scores / "report.json", args.manifest)
    else:
        if args.tokenizer_audit is None:
            parser.error("run requires --tokenizer-audit")
        run(args)


if __name__ == "__main__":
    main()
