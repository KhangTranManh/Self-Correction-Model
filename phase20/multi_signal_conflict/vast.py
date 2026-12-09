"""Bind the A4 discovery manifest to the observed Vast hardware."""

import argparse
from pathlib import Path

from ..conflict_map.design import digest, write
from .design import VAST_LOCK, locked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--torch", required=True)
    args = parser.parse_args()
    source = args.source / "manifest.json"
    audit = args.source / "audit.json"
    target = args.output / "manifest.json"
    if target.exists() or (args.output / "audit.json").exists():
        parser.error("Choose a fresh Vast output directory")
    manifest = locked(source, audit)
    manifest.update(gpu=args.gpu, vast_runtime={"gpu": args.gpu, "torch": args.torch},
                    source_manifest_sha256=digest(source), runtime_lock_sha256=digest(VAST_LOCK))
    write(target, manifest)
    (args.output / "audit.json").write_bytes(audit.read_bytes())
    locked(target, args.output / "audit.json")
    print(f"Frozen Vast manifest {digest(target)}")


if __name__ == "__main__":
    main()
