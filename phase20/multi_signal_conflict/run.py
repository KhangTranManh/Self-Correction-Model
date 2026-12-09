"""Score each locked MSC answer pair on the selected runtime."""

import argparse
from pathlib import Path

from ..conflict_map.design import MODEL, digest, read, write
from ..conflict_map.run import check_weights, checked_logits, model_dir, validate_scores
from ..interference_tracing.i1_run import score_groups
from .design import check_runtime, locked


def groups(manifest):
    for old_name, rows in score_groups(manifest["trials"]):
        yield old_name.replace("i1-", "msc-", 1), rows


def score_manifest(args, manifest, checksum):
    import torch
    import transformers
    from tokenizers import Tokenizer

    gpu = manifest["gpu"]
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != gpu:
        raise ValueError(f"MSC requires {gpu}")
    snapshot = model_dir(args)
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    metadata = {"model": MODEL, "gpu": gpu, "weights": check_weights(snapshot, manifest["tokenizer_sha256"]),
                "torch": str(torch.__version__), "transformers": transformers.__version__, "dtype": "float16", "attention": "sdpa-math"}
    check_runtime(metadata, manifest)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        snapshot, use_safetensors=False, local_files_only=True, weights_only=True,
        dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0},
    ).eval()
    device = torch.device("cuda:0")
    for group, rows in groups(manifest):
        path = args.output / f"scores-{group}.json"
        if path.exists():
            document = read(path)
            if document["runtime"] != metadata:
                raise ValueError(f"Runtime changed for {group}")
            validate_scores(document, rows, checksum, group)
            print(f"Verified {path}", flush=True)
            continue
        print(f"Scoring {group} with {len(rows)} rows", flush=True)
        scores, audit = checked_logits(model, device, rows, tokenizer, 1)
        document = {"manifest_sha256": checksum, "group": group, "runtime": metadata, "rows": scores, "batch_check": audit}
        validate_scores(document, rows, checksum, group)
        write(path, document)
        print(f"Saved {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    path = args.input / "manifest.json"
    manifest = locked(path, args.input / "audit.json")
    score_manifest(args, manifest, digest(path))


if __name__ == "__main__":
    main()
