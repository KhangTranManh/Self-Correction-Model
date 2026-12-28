"""Stage 29H-Chat driver: exact paired ChatML evaluation of Qwen/Qwen2.5-3B-Instruct
on the IDENTICAL 64 naturalistic multi-document RAG tickets from Stage 29H."""
import argparse
from pathlib import Path
import time

from phase24.prepare import check
from phase25.prepare import freeze
from phase28.colab_run import call, require
from .rag_freegen_29h import DOMAINS, build_plan as build_29h_plan

ROOT = Path("outputs/phase29/29h2")
SESSION = "phase29-29h2-gpu"


def split_prompt_to_chat_turns(prompt_text, tail):
    """Convert a 2-shot naturalistic RAG prompt into clean ChatML user/assistant turns
    with zero information added or removed, ending with `assistant_prefix = tail`."""
    # Prompt structure: intro + "\n\n" + demo1 + "\n\n" + demo2 + "\n\n" + query
    parts = prompt_text.split("\n\n")
    check(len(parts) == 4, f"Expected 4 blocks (intro + 2 demos + query), got {len(parts)}")
    intro, d1, d2, query = parts

    def _split_demo(demo_block):
        idx = demo_block.rindex(tail)
        user_part = demo_block[:idx].rstrip()
        ans_part = demo_block[idx:].strip()  # e.g., "Final shipping month: February."
        return user_part, ans_part

    u1, a1 = _split_demo(d1)
    u2, a2 = _split_demo(d2)
    q_idx = query.rindex(tail)
    uq = query[:q_idx].rstrip()

    turns = [
        dict(role="system", content=intro),
        dict(role="user", content=u1),
        dict(role="assistant", content=a1),
        dict(role="user", content=u2),
        dict(role="assistant", content=a2),
        dict(role="user", content=uq),
    ]
    return turns, tail


def build_plan():
    base = build_29h_plan()
    cases = []
    for c in base["cases"]:
        lbl_key = tuple(c["labels"])
        tail = DOMAINS[lbl_key]["tail"]
        chat_turns = {}
        for arm, ptxt in c["prompts"].items():
            turns, pref = split_prompt_to_chat_turns(ptxt, tail)
            chat_turns[arm] = turns
        c2 = dict(c)
        c2["chat_turns"] = chat_turns
        c2["assistant_prefix"] = tail
        cases.append(c2)

    return dict(
        stage="29H-Chat naturalistic RAG conflict & multi-token free-generation (Qwen2.5-3B-Instruct native ChatML)",
        model_id="Qwen/Qwen2.5-3B-Instruct",
        label="Qwen2.5-3B-Instruct [chat]",
        check_pool=base["check_pool"],
        answer_pool=base["answer_pool"],
        all_months=base["all_months"],
        arms=base["arms"],
        max_new_tokens=10,
        betas=[1.5, 2.0],
        discovery_cases=base["discovery_cases"],
        confirmatory_cases=base["confirmatory_cases"],
        cases=cases,
    )


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    plan = build_plan()
    freeze(ROOT / "plan.json", plan)
    print(f"Prepared Stage 29H-Chat bundle at {ROOT} ({len(plan['cases'])} identical RAG cases)")


def start_session_with_retries(gpu="T4", max_retries=5, sleep_sec=60):
    code, sessions = call("colab", "sessions")
    check(code == 0, sessions)
    if f"[{SESSION}]" in sessions:
        return
    last_out = ""
    for attempt in range(1, max_retries + 1):
        c, out = call("colab", "new", "-s", SESSION, "--gpu", gpu)
        last_out = out.strip()
        print(f"[attempt {attempt}/{max_retries}] colab new ({gpu}): {last_out}", flush=True)
        if c == 0:
            return
        if attempt < max_retries:
            time.sleep(sleep_sec)
    check(False, f"Colab refused {gpu} for {SESSION}: {last_out}")


def run_colab(gpu="T4"):
    if not (ROOT / "plan.json").is_file():
        prepare()
    start_session_with_retries(gpu=gpu)

    remote = "/content/phase29-29h2"
    try:
        mk = ROOT / "colab_mkdir.py"
        mk.write_text(f"import pathlib\npathlib.Path({remote!r}).mkdir(exist_ok=True)\n", encoding="utf8")
        require("colab", "exec", "-s", SESSION, "-f", str(mk), "--timeout", "45")
        require("colab", "upload", "-s", SESSION, str(ROOT / "plan.json"), f"{remote}/plan.json")
        script_path = Path(__file__).with_name("rag_chat_29h2_gpu.py")
        require("colab", "upload", "-s", SESSION, str(script_path), f"{remote}/run_29h2.py")

        launcher = f"""import os, sys, subprocess
from pathlib import Path
root = Path({remote!r})
pid = root / 'pid'
if pid.exists():
    print('Already launched', pid.read_text())
else:
    cmd = [sys.executable, '-u', '-c',
           "import subprocess,sys; from pathlib import Path; "
           "s=subprocess.call([sys.executable,'-u','{remote}/run_29h2.py']); "
           "Path('{remote}/exit-code').write_text(str(s)); sys.exit(s)"]
    with (root / 'run.log').open('ab', buffering=0) as log:
        job = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                               env={{**os.environ, 'PYTHONUNBUFFERED': '1', 'PHASE29H2_ROOT': {remote!r}}})
    pid.write_text(str(job.pid))
    print('Started', job.pid)
"""
        lpath = ROOT / "colab_launch.py"
        lpath.write_text(launcher, encoding="utf8")
        require("colab", "exec", "-s", SESSION, "-f", str(lpath), "--timeout", "45")

        marker = ROOT / "colab-exit-code"
        log = ROOT / "colab-live.log"
        while True:
            st, _ = call("colab", "download", "-s", SESSION, f"{remote}/exit-code", str(marker))
            call("colab", "download", "-s", SESSION, f"{remote}/run.log", str(log))
            if log.is_file():
                lines = [s for s in log.read_text(encoding="utf8", errors="replace").splitlines()
                         if any(w in s for w in ("Verified ", "Locked ", "Dial2 scan", "Progress ", "Loaded ", "Traceback", "Error:"))]
                if lines:
                    print("29h2", lines[-1], flush=True)
            if st == 0 and marker.is_file():
                ev = marker.read_text().strip()
                check(ev == "0", f"Stage 29H-Chat failed (exit {ev}); inspect {log}")
                break
            time.sleep(20)

        raw = ROOT / "raw"
        raw.mkdir(exist_ok=True)
        for name in ("runtime.json", "results.json", "samples.json"):
            for attempt in range(3):
                c, msg = call("colab", "download", "-s", SESSION, f"{remote}/raw/{name}", str(raw / name))
                if c == 0:
                    break
                time.sleep(5 * (attempt + 1))
            check(c == 0 and (raw / name).is_file(), f"Failed downloading {name}: {msg}")
    finally:
        c, out = call("colab", "stop", "-s", SESSION)
        print(f"Stopped Colab session {SESSION}: {out.strip()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run"])
    parser.add_argument("--gpu", default="T4", choices=["T4", "L4", "A100"])
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        run_colab(gpu=args.gpu)
