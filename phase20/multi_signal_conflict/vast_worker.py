"""Run and checkpoint the locked Vast A4 job independently of the SSH session."""

import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tarfile
import time

from ..interference_tracing.colab_i1 import run_logged, unpack, utc


def wait_snapshot(workspace, timeout=1200):
    marker = workspace / "snapshot_ready"
    deadline = time.monotonic() + timeout
    while not marker.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError("The checkpoint download has not completed")
        time.sleep(5)
    snapshot = Path(marker.read_text(encoding="utf-8").strip())
    if not (snapshot / "tokenizer.json").is_file():
        raise FileNotFoundError(f"The completed download is missing its tokenizer at {snapshot}")
    return snapshot


def archive(workspace, root, out):
    paths = ("manifest.json", "audit.json", "bundle-SHA256SUMS", "phase20/multi_signal_conflict/protocol.md",
             "phase20/multi_signal_conflict/protocol_vast.md")
    inventory = out / "SHA256SUMS"
    files = [root / name for name in paths] + [path for path in out.iterdir() if path.is_file() and path != inventory]
    inventory.write_text("".join(f"{sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root).as_posix()}\n"
                                 for path in sorted(files)), encoding="utf-8")
    pending = workspace / "results.tar.gz.pending"
    with tarfile.open(pending, "w:gz") as package:
        for name in (*paths, "out"):
            package.add(root / name, arcname=name)
    pending.replace(workspace / "results.tar.gz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    root = workspace / "a4"
    with (workspace / "a4-worker.lock").open("a", encoding="utf-8") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        unpack(args.bundle.resolve(), root)
        out = root / "out"
        out.mkdir(exist_ok=True)
        attempt = {"started_utc": utc(), "bundle_sha256": sha256(args.bundle.read_bytes()).hexdigest(),
                   "stage": "checkpoint", "status": "incomplete"}
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "OPENBLAS_NUM_THREADS": "1"}
        with (out / "run.log").open("a", encoding="utf-8") as log:
            try:
                snapshot = wait_snapshot(workspace)
                print(f"Checkpoint download available at {snapshot}", flush=True)
                for module, extra in (("run", ["--snapshot", str(snapshot)]), ("report", [])):
                    attempt["stage"] = module
                    run_logged([sys.executable, "-m", f"phase20.multi_signal_conflict.{module}", "--input", ".",
                                "--output", "out", *extra], root, env, log)
                attempt["status"] = "complete"
            finally:
                attempt["finished_utc"] = utc()
                log.flush()
                with (out / "attempts.jsonl").open("a", encoding="utf-8") as history:
                    history.write(json.dumps(attempt) + "\n")
                archive(workspace, root, out)


if __name__ == "__main__":
    main()
