"""Run the locked MSC pilot on a Colab VM and preserve completed groups."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tarfile


NAME = "phase20-msc-a4-v1"
BASE = Path("/content")


def main():
    bundle = BASE / f"{NAME}.zip"
    root = BASE / NAME
    sys.path.insert(0, str(bundle))
    from phase20.interference_tracing.colab_i1 import run_logged, unpack, utc

    unpack(bundle, root)
    out = root / "out"
    out.mkdir(exist_ok=True)
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
    attempt = {"started_utc": utc(), "bundle_sha256": sha256(bundle.read_bytes()).hexdigest(), "stage": "score", "status": "incomplete"}
    with (out / "run.log").open("a", encoding="utf-8") as log:
        try:
            for module, extra in (("run", ["--cache-dir", "hf-cache"]), ("report", [])):
                attempt["stage"] = module
                run_logged([sys.executable, "-m", f"phase20.multi_signal_conflict.{module}", "--input", ".", "--output", "out", *extra],
                           root, env, log)
            attempt["status"] = "complete"
        finally:
            attempt["finished_utc"] = utc()
            log.flush()
            with (out / "attempts.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(attempt) + "\n")
            records = ("manifest.json", "audit.json", "phase20/multi_signal_conflict/protocol.md", "bundle-SHA256SUMS")
            t4_lock = "phase20/multi_signal_conflict/protocol_t4.md"
            if (root / t4_lock).is_file():
                records += (t4_lock,)
            hashes = out / "SHA256SUMS"
            files = [root / name for name in records] + [path for path in out.iterdir() if path.is_file() and path != hashes]
            hashes.write_text("".join(f"{sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root).as_posix()}\n"
                                      for path in sorted(files)), encoding="utf-8")
            pending = BASE / f"{NAME}-results.tar.gz.pending"
            with tarfile.open(pending, "w:gz") as archive:
                for name in (*records, "out"):
                    archive.add(root / name, arcname=name)
            pending.replace(BASE / f"{NAME}-results.tar.gz")


if __name__ == "__main__":
    main()
