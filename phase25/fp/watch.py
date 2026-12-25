"""Submit, poll, and collect verified Phase 25B-FP Kaggle runs."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from phase24.prepare import read, verify_sums
from phase24.track_extension import invoke
from . import OUT

RUNS = {
    "fp0": ("fp-0", "phase-25b-fp0-integrity"),
    "fp1": ("fp-1", "phase-25b-fp1-trace-calibration"),
    "fp2": ("fp-2", "phase-25b-fp2-branch-scan"),
    "fp3": ("fp-3", "phase-25b-fp3-causal-profile"),
    "fp4": ("fp-4", "phase-25b-fp4-confirmation"),
}
STATE = OUT / "run-state.json"
DOC = Path(__file__).with_name("README.md")
START = "<!-- phase25b-fp:start -->"
END = "<!-- phase25b-fp:end -->"


def log_attempt(stage, status, message=""):
    row = dict(time=datetime.now(timezone.utc).isoformat(), run=stage, state=status, message=message)
    root = OUT / RUNS[stage][0]
    root.mkdir(parents=True, exist_ok=True)
    with (root / "attempts.jsonl").open("a", encoding="utf8") as f:
        print(json.dumps(row, ensure_ascii=True), file=f)
    print(stage, status, message, flush=True)


def render(state):
    lines = [START, "## Run status", "", "| Run | Status |", "| --- | --- |"]
    for stage, (folder, slug) in RUNS.items():
        st = state.get(stage, "not_started")
        label = st.replace("_", " ").capitalize()
        url = f"https://www.kaggle.com/code/khangkxcp/{slug}"
        lines.append(f"| {stage.upper()} | {label} |" if st in ("not_started", "waiting_for_gates", "prepared")
                     else f"| [{stage.upper()}]({url}) | {label} |")
        if st == "verified":
            verify_sums(OUT / folder)
    if state.get("fp0") == "verified":
        g = read(OUT / "fp-0/report.json")["gate"]
        lines += [
            "",
            f"FP0 passed G25B-0: max drift `{g['max_drift']:.5f}`, `{g['choice_changes']}` choice changes, "
            f"`{g['exact_shams']}` exact B27–B32 shams, 5/5 adjacent edges active. "
            f"[FP0 report](../../outputs/phase25/block-functional-profile/fp-0/report.json)",
        ]
    if state.get("fp1") == "verified":
        d = read(OUT / "fp-1/report.json")
        g = d["gate"]
        verdict = "passed" if g["passed"] else "fell below criterion"
        lines += [
            "",
            f"FP1 {verdict} G25B-1 on `{d['split']}` (`{d['cohort_overlap']}`). "
            f"Same-format gap: `{100*g['same_format_gap']:+.2f} pp`. "
            f"[FP1 report](../../outputs/phase25/block-functional-profile/fp-1/report.json)",
        ]
    lines.append(END)
    old = DOC.read_text(encoding="utf8")
    section = "\n".join(lines)
    if START in old:
        before, rest = old.split(START, 1)
        _, after = rest.split(END, 1)
        new = before + section + after
    else:
        new = old + "\n\n" + section + "\n"
    if new != old:
        DOC.write_text(new, encoding="utf8")


def save_state(state):
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf8")
    tmp.replace(STATE)
    render(state)


def load_state():
    if STATE.is_file():
        return read(STATE)
    return {k: "not_started" for k in RUNS}


def push(stage):
    folder, _ = RUNS[stage]
    kdir = OUT / folder / "kaggle"
    code, msg = invoke("kaggle", "kernels", "push", "-p", str(kdir))
    state = load_state()
    if code == 0 and "Kernel push error" not in msg:
        state[stage] = "queued"
        log_attempt(stage, "queued", msg.strip())
    else:
        log_attempt(stage, "push_failed", msg.strip())
        raise RuntimeError(f"Kaggle push failed for {stage}: {msg}")
    save_state(state)


def status(stage):
    _, slug = RUNS[stage]
    _, msg = invoke("kaggle", "kernels", "status", f"khangkxcp/{slug}")
    if "KernelWorkerStatus." in msg:
        return msg.split("KernelWorkerStatus.", 1)[1].split('"', 1)[0].strip().lower()
    return msg.strip()


def fetch_and_report(stage):
    folder, slug = RUNS[stage]
    root = OUT / folder
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    code, msg = invoke("kaggle", "kernels", "output", f"khangkxcp/{slug}", "-p", str(raw), "--quiet")
    if code or not (raw / "runtime.json").is_file():
        log_attempt(stage, "output_retry", msg.strip())
        return False
    res = subprocess.run([sys.executable, "-m", "phase25.fp.report", stage], check=False)
    state = load_state()
    if res.returncode == 0:
        state[stage] = "verified"
        log_attempt(stage, "verified")
    else:
        state[stage] = "report_failed"
        log_attempt(stage, "report_failed", f"exit={res.returncode}")
    save_state(state)
    return res.returncode == 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("push", "status", "collect"))
    parser.add_argument("stage", choices=tuple(RUNS))
    args = parser.parse_args()
    if args.action == "push":
        push(args.stage)
    elif args.action == "status":
        print(args.stage, status(args.stage))
    elif args.action == "collect":
        ok = fetch_and_report(args.stage)
        print(args.stage, "collected" if ok else "pending_or_failed")


if __name__ == "__main__":
    main()
