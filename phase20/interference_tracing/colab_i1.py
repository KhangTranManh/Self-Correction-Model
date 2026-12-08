"""Run the uploaded I1 pilot bundle and package the discovery results."""

from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
from zipfile import ZipFile


BASE = Path("/content")
NAME = "phase20-i1-pilot-v1"


def unpack(archive, root):
    with ZipFile(archive) as bundle:
        checksums = dict(reversed(line.split("  ", 1)) for line in bundle.read("SHA256SUMS").decode("utf-8").splitlines())
        names = bundle.namelist()
        if len(set(names)) != len(names) or set(names) != set(checksums) | {"SHA256SUMS"}:
            raise ValueError("The I1 bundle has unexpected entries")
        for name, expected in checksums.items():
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or "\\" in name:
                raise ValueError(f"Unsafe bundle path {name}")
            data = bundle.read(name)
            if sha256(data).hexdigest() != expected:
                raise ValueError(f"Bundle entry differs from its checksum {name}")
            output = root / name
            if output.exists():
                if output.read_bytes() != data:
                    raise ValueError(f"Existing file differs from the locked bundle {output}")
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(data)
        (root / "bundle-SHA256SUMS").write_bytes(bundle.read("SHA256SUMS"))


def run_logged(command, root, env, log):
    with subprocess.Popen(command, cwd=root, env=env, text=True, encoding="utf-8", errors="replace",
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)


def utc():
    return datetime.now(timezone.utc).isoformat()


def package_results(root, destination):
    sources = ("manifest.json", "audit.json", "bundle-SHA256SUMS", "phase20/interference_tracing/i1_protocol.md")
    hashes = root / "out" / "SHA256SUMS"
    artifacts = [root / name for name in sources] + [path for path in (root / "out").iterdir() if path.is_file() and path != hashes]
    hashes.write_text("".join(f"{sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root).as_posix()}\n"
                              for path in sorted(artifacts)), encoding="utf-8")
    pending = destination.with_suffix(".gz.pending")
    with tarfile.open(pending, "w:gz") as archive:
        for name in (*sources, "out"):
            archive.add(root / name, arcname=name)
    pending.replace(destination)
    print(f"Saved {destination}")


def main():
    root = BASE / NAME
    bundle = BASE / f"{NAME}.zip"
    unpack(bundle, root)
    out = root / "out"
    out.mkdir(exist_ok=True)
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
    common = ["--manifest", "manifest.json", "--audit", "audit.json"]
    attempt = {"started_utc": utc(), "bundle_sha256": sha256(bundle.read_bytes()).hexdigest(),
               "stage": "scoring", "status": "incomplete"}
    with (out / "run.log").open("a", encoding="utf-8") as log:
        log.write(f"\n[{attempt['started_utc']}] I1 discovery run\n")
        try:
            run_logged([sys.executable, "-m", "phase20.interference_tracing.i1_run", *common,
                        "--output-dir", "out", "--cache-dir", "hf-cache"], root, env, log)
            attempt["stage"] = "report"
            run_logged([sys.executable, "-m", "phase20.interference_tracing.i1_report", *common,
                        "--run-dir", "out"], root, env, log)
            attempt["status"] = "complete"
        finally:
            attempt["finished_utc"] = utc()
            log.flush()
            with (out / "attempts.jsonl").open("a", encoding="utf-8") as history:
                history.write(json.dumps(attempt) + "\n")
            package_results(root, BASE / f"{NAME}-results.tar.gz")


if __name__ == "__main__":
    main()
