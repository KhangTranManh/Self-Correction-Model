"""Score the locked I1 discovery pilot on a Colab L4."""

import argparse
from pathlib import Path

from ..conflict_map.design import MODEL, PAIRS, digest, read, write
from ..conflict_map.run import check_weights, checked_logits, model_dir, validate_scores
from .i1_design import GPU, load_manifest


def score_groups(trials):
    for pair in range(len(PAIRS)):
        yield f"i1-pair-{pair + 1:02d}", [row for row in trials if row["pair"] == pair]


def check_runtime(runtime):
    if (runtime["model"] != MODEL or runtime["gpu"] != GPU or runtime["dtype"] != "float16"
            or runtime["attention"] != "sdpa-math" or runtime["transformers"] != "4.57.1"):
        raise ValueError("The saved scores came from a different model or inference setup")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    manifest_hash = digest(args.manifest)
    if manifest["audit_sha256"] != digest(args.audit):
        parser.error("The prompt audit differs from the frozen manifest")
    if args.batch_size < 1:
        parser.error("Batch size must be positive")

    existing_runtime = None
    pending = []
    for group, rows in score_groups(manifest["trials"]):
        path = args.output_dir / f"scores-{group}.json"
        if not path.is_file():
            pending.append((group, rows, path))
            continue
        document = read(path)
        check_runtime(document["runtime"])
        if existing_runtime is None:
            existing_runtime = document["runtime"]
        if existing_runtime != document["runtime"]:
            raise ValueError("The existing I1 groups use different runtimes")
        validate_scores(document, rows, manifest_hash, group)
        print(f"Verified existing scores at {path}")
    if not pending:
        return

    import torch
    import transformers
    from tokenizers import Tokenizer

    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != GPU:
        parser.error(f"The pilot lock requires an {GPU} on CUDA device 0")
    if transformers.__version__ != "4.57.1":
        parser.error("The pilot uses Transformers 4.57.1")
    device = torch.device("cuda:0")
    snapshot = model_dir(args)
    weight_hashes = check_weights(snapshot, manifest["tokenizer_sha256"])
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    metadata = {"model": MODEL, "gpu": GPU, "weights": weight_hashes, "torch": str(torch.__version__),
                "transformers": transformers.__version__, "dtype": "float16", "attention": "sdpa-math"}
    if existing_runtime is not None and existing_runtime != metadata:
        raise ValueError("This runtime differs from the saved groups. Use the original runtime or a new output directory.")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        snapshot, use_safetensors=False, local_files_only=True, weights_only=True,
        dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0},
    ).eval()
    for group, rows, path in pending:
        print(f"Scoring {group} with {len(rows):,} rows on {GPU}", flush=True)
        values, audit = checked_logits(model, device, rows, tokenizer, args.batch_size)
        document = {"manifest_sha256": manifest_hash, "runtime": metadata, "group": group, "batch_check": audit, "rows": values}
        validate_scores(document, rows, manifest_hash, group)
        write(path, document)
        print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
