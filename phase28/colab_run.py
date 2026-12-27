"""Clean Colab GPU session helper for Phase 28 (isolated from Phase 27 state)."""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import time

from phase24.prepare import check
from phase27 import colab_bundle


def call(*args: str) -> tuple[int, str]:
    completed = subprocess.run(
        args, capture_output=True, encoding="utf8", errors="replace", timeout=300,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    output = re.sub(r"(colab-runtime-proxy-token=)[^&\s]+", r"\1[redacted]",
                    completed.stdout + completed.stderr)
    return completed.returncode, output


def require(*args: str) -> str:
    code, out = call(*args)
    check(code == 0, out)
    if out.strip():
        print(out.strip(), flush=True)
    return out


def _remote(root: Path) -> str:
    return f"/content/phase28-{root.name}"


def download(root: Path, session: str, filename: str, destination: Path) -> tuple[int, str]:
    return call("colab", "download", "-s", session, f"{_remote(root)}/{filename}", str(destination))


def launch(root: Path, session: str) -> None:
    code, _ = download(root, session, "pid", root / "colab-remote-pid")
    if code == 0:
        print("Attached to existing remote run for", root.name, "on", session, flush=True)
        return
    remote = _remote(root)
    runner = remote + "-runner.py"
    colab_bundle.prepare(root)
    # Rewrite remote root inside colab_runner.py from /content/phase27-... to /content/phase28-...
    runner_path = root / "colab_runner.py"
    text = runner_path.read_text(encoding="utf8")
    text = text.replace(f"/content/phase27-{root.name}", remote)
    runner_path.write_text(text, encoding="utf8")

    require("colab", "upload", "-s", session, str(runner_path), runner)
    program = f"""from pathlib import Path
import subprocess, sys
root = Path({remote!r})
status = subprocess.call([sys.executable, '-u', {runner!r}])
(root / 'exit-code').write_text(str(status))
sys.exit(status)
"""
    launcher = f"""import os, sys, subprocess
from pathlib import Path
root = Path({remote!r})
root.mkdir(exist_ok=True)
pid = root / 'pid'
if pid.exists():
    print('Already launched', pid.read_text())
else:
    with (root / 'run.log').open('ab', buffering=0) as log:
        job = subprocess.Popen([sys.executable, '-u', '-c', {program!r}], stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True, env={{**os.environ, 'PYTHONUNBUFFERED': '1'}})
    pid.write_text(str(job.pid))
    print('Started', job.pid)
"""
    path = root / "colab_launch.py"
    path.write_text(launcher, encoding="utf8")
    require("colab", "exec", "-s", session, "-f", str(path), "--timeout", "45")


def run_job(root: Path, session: str, extra_files: tuple[str, ...] = (), gpu: str = "T4",
            poll_seconds: int = 30, stop_after: bool = True) -> None:
    """Allocate session if needed, launch frozen bundle, wait, download raw files, and optionally stop."""
    code, sessions = call("colab", "sessions")
    check(code == 0, sessions)
    if f"[{session}]" not in sessions:
        code, out = call("colab", "new", "-s", session, "--gpu", gpu)
        print(out.strip(), flush=True)
        if code != 0 and gpu == "L4":
            code, out = call("colab", "new", "-s", session, "--gpu", "T4")
            print(out.strip(), flush=True)
        check(code == 0, f"Colab refused GPU for {session}: {out}")

    try:
        launch(root, session)
        marker = root / "colab-exit-code"
        log = root / "colab-live.log"
        missing = 0
        while True:
            status, _ = download(root, session, "exit-code", marker)
            log_status, _ = download(root, session, "run.log", log)
            if log_status:
                missing += 1
                if missing >= 2:
                    c, s = call("colab", "sessions")
                    if c == 0:
                        check(f"[{session}]" in s, f"Colab released {session} before {root.name} finished.")
            else:
                missing = 0
                staged = root / "colab-progress.tmp"
                if download(root, session, "raw/scores.jsonl", staged)[0] == 0:
                    staged.replace(root / "colab-progress.jsonl")
            if log.is_file():
                lines = [s for s in log.read_text(encoding="utf8", errors="replace").splitlines()
                         if any(w in s for w in ("Verified ", "Fetching frozen weights", "Traceback", "Error:", "Loaded"))]
                if lines:
                    print(root.name, lines[-1], flush=True)
            if status == 0 and marker.is_file():
                exit_val = marker.read_text().strip()
                check(exit_val == "0", f"Colab scorer failed (exit {exit_val}); see {log}")
                break
            time.sleep(poll_seconds)

        raw = root / "raw"
        raw.mkdir(exist_ok=True)
        for name in ("runtime.json", "scores.jsonl", "batch-audit.json") + tuple(extra_files):
            for attempt in range(3):
                c, msg = download(root, session, "raw/" + name, raw / name)
                if c == 0:
                    break
                time.sleep(5 * (attempt + 1))
            check(c == 0 and (raw / name).is_file(), f"Failed downloading raw/{name}: {msg}")
    finally:
        if stop_after:
            c, out = call("colab", "stop", "-s", session)
            print(f"Stopped Colab session {session}: {out.strip()}", flush=True)
