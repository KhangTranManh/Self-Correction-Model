"""Lock an independent corpus for I2 tuned-lens calibration."""

import argparse
from hashlib import sha256
from pathlib import Path
import re

import numpy as np

from ..conflict_map.design import MODEL, digest, write
from .internal_common import PROTOCOL


DATASET = "Salesforce/wikitext"
REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
FILES = {
    "calibration": ("validation", "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c", 512),
    "held_out": ("test", "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91", 128),
}
LENGTH = 96
SCORE_POSITIONS = tuple(range(5, LENGTH, 6))


def windows(path, tokenizer, count, seed, excluded):
    import pyarrow.parquet as pq

    articles, article = [], -1
    for row, text in enumerate(pq.read_table(path, columns=["text"])["text"].to_pylist()):
        line = text.strip()
        if re.fullmatch(r"= [^=].*[^=] =", line):
            article += 1
        if not line or line.startswith("=") or article < 0:
            continue
        tokens = tokenizer.encode(line, add_special_tokens=False).ids
        for start in range(0, len(tokens) - LENGTH + 1, LENGTH):
            ids = tokens[start:start+LENGTH]
            key = sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()
            if key in excluded:
                continue
            excluded.add(key)
            articles.append({"article": article, "row": row, "start": start, "tokens": ids})
    if len(articles) < count:
        raise ValueError(f"Insufficient disjoint prose windows in {path}")
    rng = np.random.default_rng(seed)
    return [articles[index] for index in sorted(rng.choice(len(articles), size=count, replace=False))]


def main():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Choose a fresh calibration lock")
    tokenizer_path = Path(hf_hub_download(MODEL["repo"], "tokenizer.json", revision=MODEL["commit"], local_files_only=True))
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    partitions, sources, excluded = {}, {}, set()
    for index, (part, (split, checksum, count)) in enumerate(FILES.items()):
        filename = f"wikitext-103-raw-v1/{split}-00000-of-00001.parquet"
        source = Path(hf_hub_download(DATASET, filename, repo_type="dataset", revision=REVISION))
        if digest(source) != checksum:
            raise ValueError(f"Unexpected dataset fingerprint {filename}")
        partitions[part] = windows(source, tokenizer, count, 20+index, excluded)
        sources[part] = {"file": filename, "sha256": checksum}
        print(f"{part}: {count} windows from {len({row['article'] for row in partitions[part]})} articles", flush=True)
    write(args.output, {"protocol_sha256": digest(PROTOCOL), "tokenizer_sha256": digest(tokenizer_path), "model": MODEL,
                        "dataset": DATASET, "dataset_revision": REVISION, "sources": sources,
                        "positions": SCORE_POSITIONS, "partitions": partitions})
    print(f"Locked tuned-lens calibration with SHA-256 {digest(args.output)}", flush=True)


if __name__ == "__main__":
    main()
