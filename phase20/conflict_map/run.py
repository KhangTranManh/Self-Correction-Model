"""Score the frozen C0–C6 prompts on the pinned Pythia checkpoint."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path

from .design import CRITERIA, MODEL, digest, lock_manifest, read, write


GROUPS = {
    "c0": ("C0",), "c1-c2": ("C1", "C2"), "c3-c4": ("C3", "C4"), "c5-c6": ("C5", "C6"),
}
LOGIT_TOLERANCE = .10


def encode_unique(rows, tokenizer):
    prompts = {}
    positions = []
    audit = {}
    for row in rows:
        prompt, candidates = row["prompt"], tuple(row["candidate_ids"])
        if row["prompt_sha256"] != sha256(prompt.encode("utf-8")).hexdigest():
            raise ValueError(f"Prompt hash mismatch for {row['row_id']}")
        key = prompt, candidates
        if key not in prompts:
            prompts[key] = len(prompts), tokenizer.encode(prompt, add_special_tokens=False).ids
        index, ids = prompts[key]
        if len(ids) != row["token_count"]:
            raise ValueError(f"Token count mismatch for {row['row_id']}")
        positions.append(index)
        audit.setdefault((row["arm"], row["split"], row["pair"], row["order"], row["active"]), index)
    encoded = [(ids, key[1]) for key, (_, ids) in prompts.items()]
    return encoded, positions, sorted(set(audit.values()))


def forward_logits(model, device, encoded, batch_size, *, progress=False):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    groups = defaultdict(list)
    for index, (ids, _) in enumerate(encoded):
        groups[len(ids)].append(index)
    answers = [None] * len(encoded)
    next_update = 10
    done = 0
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for size in sorted(groups):
            group = groups[size]
            for start in range(0, len(group), batch_size):
                batch = group[start:start + batch_size]
                tokens = torch.tensor([encoded[i][0] for i in batch], dtype=torch.long, device=device)
                candidates = torch.tensor([encoded[i][1] for i in batch], dtype=torch.long, device=device)
                logits = model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits[:, -1]
                selected = logits.gather(1, candidates).float()
                if not torch.isfinite(selected).all():
                    raise RuntimeError("Non-finite candidate logits")
                for index, values in zip(batch, selected.tolist(), strict=True):
                    answers[index] = values
                done += len(batch)
                if progress and done * 100 >= next_update * len(encoded):
                    print(f"Scored {done}/{len(encoded)} distinct prompts", flush=True)
                    next_update = (done * 100 // len(encoded) // 10 + 1) * 10
    return answers


def choice(logits):
    return int(logits[1] > logits[0])


def checked_logits(model, device, rows, tokenizer, batch_size):
    import torch

    encoded, positions, samples = encode_unique(rows, tokenizer)
    small = [encoded[index] for index in samples]
    reference = forward_logits(model, device, small, 1)
    for size in dict.fromkeys((batch_size, min(4, batch_size), 1)):
        try:
            scores = forward_logits(model, device, encoded, size, progress=True)
        except torch.OutOfMemoryError:
            if size == 1:
                raise
            torch.cuda.empty_cache()
            continue
        found = [scores[index] for index in samples]
        delta = max(abs(value - expected) for pair, truth in zip(found, reference, strict=True)
                    for value, expected in zip(pair, truth, strict=True))
        different = sum(choice(pair) != choice(truth) for pair, truth in zip(found, reference, strict=True))
        if delta <= LOGIT_TOLERANCE and not different:
            return scores_for_rows(rows, positions, scores), {"passed": True, "batch_size": size, "audit_rows": len(samples),
                                                            "max_logit_delta": delta, "answer_changes": different}
        print(f"Batch {size} check found {different} answer changes and delta {delta:.5f}", flush=True)
    raise RuntimeError("Candidate logits did not pass the scalar comparison")


def scores_for_rows(rows, positions, scores):
    return [{"row_id": row["row_id"], "logits": scores[index],
             "prediction": row["candidates"][choice(scores[index])]} for row, index in zip(rows, positions, strict=True)]


def validate_scores(document, expected, manifest_hash, group):
    if (document["manifest_sha256"] != manifest_hash or document["group"] != group
            or not document["batch_check"]["passed"] or len(document["rows"]) != len(expected)):
        raise ValueError(f"Invalid saved score group {group}")
    for score, row in zip(document["rows"], expected, strict=True):
        if (score["row_id"] != row["row_id"] or len(score["logits"]) != 2
                or not all(math.isfinite(value) for value in score["logits"])
                or score["prediction"] != row["candidates"][choice(score["logits"])]):
            raise ValueError(f"Invalid score for row {row['row_id']}")
    return [{**row, **score} for row, score in zip(expected, document["rows"], strict=True)]


def prior_screen(rows):
    output = []
    for row in rows:
        if row["gold"] is None:
            continue
        logits = row["logits"]
        index = row["candidates"].index(row["gold"])
        margin = logits[index] - logits[1 - index]
        odds = math.exp(-abs(margin))
        probability = (1 if margin >= 0 else odds) / (1 + odds)
        low, high = CRITERIA["weak_prior_range"]
        stratum = "remaining"
        if probability >= CRITERIA["strong_prior"]:
            stratum = "strong"
        elif low <= probability <= high:
            stratum = "weaker"
        output.append({"item_id": row["item_id"], "split": row["split"], "pair": row["pair"], "condition": row["condition"],
                       "familiar_answer": row["gold"], "familiar_probability": probability, "stratum": stratum})
    return output


def validate_screening(document, c0_rows, manifest_hash, c0_hash):
    expected = prior_screen(c0_rows)
    observed = document["observations"]
    if (document["manifest_sha256"] != manifest_hash or document["c0_scores_sha256"] != c0_hash
            or len(observed) != len(expected)):
        raise ValueError("The saved prior screening does not match the verified C0 scores")
    for stored, computed in zip(observed, expected, strict=True):
        if (stored.keys() != computed.keys()
                or any(stored[key] != value for key, value in computed.items() if key != "familiar_probability")
                or not math.isclose(stored["familiar_probability"], computed["familiar_probability"], rel_tol=0, abs_tol=1e-12)):
            raise ValueError(f"Invalid C0 screening observation for {computed['item_id']}")
    return observed


def model_dir(args):
    if args.snapshot is not None:
        return args.snapshot
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MODEL["repo"], revision=MODEL["commit"], cache_dir=args.cache_dir,
                                  allow_patterns=["*.json", "pytorch_model*.bin"], local_files_only=args.offline))


def check_weights(snapshot, tokenizer_hash):
    if digest(snapshot / "tokenizer.json") != tokenizer_hash:
        raise ValueError("The checkpoint tokenizer differs from the frozen tokenizer")
    hashes = {}
    for weight in sorted(snapshot.glob("pytorch_model*.bin")):
        with weight.open("rb") as source:
            digestor = sha256()
            for block in iter(lambda: source.read(16 << 20), b""):
                digestor.update(block)
            hashes[weight.name] = digestor.hexdigest()
    if sha256(json.dumps(hashes, sort_keys=True).encode("utf-8")).hexdigest() != MODEL["weights_sha256"]:
        raise ValueError("The checkpoint weights differ from the pinned Phase 19 checkpoint")
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--preflight", action="store_true", help="Check the manifest and visible GPU without loading weights")
    args = parser.parse_args()
    manifest = lock_manifest(args.manifest)
    manifest_hash = digest(args.manifest)
    if args.batch_size < 1:
        parser.error("Batch size must be positive")

    import torch

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("Use a CUDA GPU for the pinned FP16 run")
    gpu = torch.cuda.get_device_name(device)
    memory = torch.cuda.get_device_properties(device).total_memory / (1 << 30)
    print(f"Manifest {manifest_hash} | {len(manifest['trials'])} rows | {gpu} | {memory:.1f} GiB", flush=True)
    if args.preflight:
        return

    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM, __version__ as transformers_version

    if transformers_version != "4.57.1":
        parser.error("Use Transformers 4.57.1 as specified in the bundle")
    snapshot = model_dir(args)
    hashes = check_weights(snapshot, manifest["tokenizer_sha256"])
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    metadata = {"model": MODEL, "weight_files_sha256": hashes, "torch": str(torch.__version__), "gpu": gpu,
                "transformers": transformers_version, "dtype": "float16", "attention": "sdpa-math"}
    model = AutoModelForCausalLM.from_pretrained(snapshot, use_safetensors=False, local_files_only=True, weights_only=True,
                                                 dtype=torch.float16, attn_implementation="sdpa", device_map={"": str(device)}).eval()
    for group, arms in GROUPS.items():
        rows = [row for row in manifest["trials"] if row["arm"] in arms]
        path = args.output_dir / f"scores-{group}.json"
        if path.is_file():
            document = read(path)
            if document["runtime"] != metadata:
                raise ValueError(f"The scoring runtime differs from {path}. Use a new output directory.")
            print(f"Reusing {path}", flush=True)
        else:
            print(f"Scoring {', '.join(arms)}", flush=True)
            scores, audit = checked_logits(model, device, rows, tokenizer, args.batch_size)
            document = {"manifest_sha256": manifest_hash, "group": group, "runtime": metadata, "batch_check": audit, "rows": scores}
            write(path, document)
        verified = validate_scores(document, rows, manifest_hash, group)
        if group == "c0":
            c0_hash = digest(path)
            screened_path = args.output_dir / "prior-screen.json"
            if screened_path.is_file():
                validate_screening(read(screened_path), verified, manifest_hash, c0_hash)
            else:
                screening = {"manifest_sha256": manifest_hash, "c0_scores_sha256": c0_hash, "observations": prior_screen(verified)}
                write(screened_path, screening)
    print(f"C0–C6 complete at {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
