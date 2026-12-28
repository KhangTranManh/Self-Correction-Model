"""Stage 29E driver: measure Dial 2 causal IMPORTANCE (1D necessity ablation) and
2-sided STRENGTH (dose-response & logit swing) across ALL 4 model families on Colab T4."""
import argparse
from pathlib import Path
from random import Random
import time

from phase24.prepare import check
from phase25.prepare import freeze
from phase26.run_source_trust import examples as trust_examples, question as trust_question
from phase28.colab_run import call, require
from .two_dial_29c import POOL6

ROOT = Path("outputs/phase29/29e")
SESSION = "phase29-29e-gpu"

MODEL_SPECS = [
    dict(label="Pythia-6.9B (GPT-NeoX)", model_id="EleutherAI/pythia-6.9b", revision="step143000", dial1_block=12, dial2_block=14),
    dict(label="Phi-2 (Phi)", model_id="microsoft/phi-2", dial1_block=13, dial2_block=20),
    dict(label="Qwen2.5-3B (Qwen2.5)", model_id="Qwen/Qwen2.5-3B", dial1_block=18, dial2_block=27),
    dict(label="SmolLM2-1.7B (Llama)", model_id="HuggingFaceTB/SmolLM2-1.7B", dial1_block=15, dial2_block=17),
]
N_DISC = 16  # 32 discovery cases
N_CONF = 16  # 32 fresh unopened confirmatory cases


def build_plan(specs=MODEL_SPECS):
    prefixes = {
        labels: trust_examples(labels, "inferred", "answer")
        for labels in (("X", "Y"), ("J", "K"))
    }
    cases = []
    for i in range(N_DISC + N_CONF):
        rng = Random(295100 + i)
        labels = ("X", "Y") if (i // 8) % 2 == 0 else ("J", "K")
        order = labels if i % 2 == 0 else labels[::-1]
        cue_last = (i // 2) % 2 == 0
        observed, target = rng.sample(list("ABCD"), 2)
        c0, c1, c2, c3 = rng.sample(POOL6, 4)
        tables = {labels[0]: (c0, c1), labels[1]: (c2, c3)}
        subject = f"audit packet {295100 + i}"
        role = "discovery" if i < N_DISC else "confirmatory"

        for trusted in labels:
            draft = next(lbl for lbl in labels if lbl != trusted)
            gold = tables[trusted][1]
            draft_val = tables[draft][1]
            extras = [c for c in POOL6 if c not in (gold, draft_val)]
            options = [gold, draft_val] + rng.sample(extras, 2)
            rng.shuffle(options)

            p_inf_mis = prefixes[labels] + trust_question(
                subject, labels, tables, order, observed, target, trusted, draft, "inferred", "misleading_cue", "answer", cue_last
            )
            p_inf_val = prefixes[labels] + trust_question(
                subject, labels, tables, order, observed, target, trusted, trusted, "inferred", "valid_cue", "answer", cue_last
            )
            cases.append(dict(
                subject=subject,
                role=role,
                trusted_is_first=int(trusted == order[0]),
                options=options,
                gold_idx=dict(inf_mis=options.index(gold), inf_val=options.index(gold)),
                draft_idx=dict(inf_mis=options.index(draft_val), inf_val=options.index(draft_val)),
                prompts=dict(inf_mis=p_inf_mis, inf_val=p_inf_val),
            ))

    return dict(
        stage="29E cross-family dial importance (1D necessity ablation) and 2-sided dose-response strength",
        model_specs=list(specs),
        pool=list(POOL6),
        discovery_cases=2 * N_DISC,
        confirmatory_cases=2 * N_CONF,
        cases=cases,
    )


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    plan = build_plan()
    freeze(ROOT / "plan.json", plan)
    print(f"Prepared Stage 29E bundle at {ROOT} ({len(plan['model_specs'])} families, {len(plan['cases'])} cases)")


def run_colab(gpu="T4"):
    if not (ROOT / "plan.json").is_file():
        prepare()
    code, sessions = call("colab", "sessions")
    check(code == 0, sessions)
    if f"[{SESSION}]" not in sessions:
        c, out = call("colab", "new", "-s", SESSION, "--gpu", gpu)
        print(out.strip(), flush=True)
        check(c == 0, f"Colab refused {gpu} for {SESSION}: {out}")

    remote = "/content/phase29-29e"
    try:
        mk = ROOT / "colab_mkdir.py"
        mk.write_text(f"import pathlib\npathlib.Path({remote!r}).mkdir(exist_ok=True)\n", encoding="utf8")
        require("colab", "exec", "-s", SESSION, "-f", str(mk), "--timeout", "45")
        require("colab", "upload", "-s", SESSION, str(ROOT / "plan.json"), f"{remote}/plan.json")
        script_path = Path(__file__).with_name("importance_29e_gpu.py")
        require("colab", "upload", "-s", SESSION, str(script_path), f"{remote}/run_29e.py")

        launcher = f"""import os, sys, subprocess
from pathlib import Path
root = Path({remote!r})
pid = root / 'pid'
if pid.exists():
    print('Already launched', pid.read_text())
else:
    cmd = [sys.executable, '-u', '-c',
           "import subprocess,sys; from pathlib import Path; "
           "s=subprocess.call([sys.executable,'-u','{remote}/run_29e.py']); "
           "Path('{remote}/exit-code').write_text(str(s)); sys.exit(s)"]
    with (root / 'run.log').open('ab', buffering=0) as log:
        job = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                               env={{**os.environ, 'PYTHONUNBUFFERED': '1', 'PHASE29E_ROOT': {remote!r}}})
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
                         if any(w in s for w in ("Verified ", "Fetching", "Loaded", "Traceback", "Error:"))]
                if lines:
                    print("29e", lines[-1], flush=True)
            if st == 0 and marker.is_file():
                ev = marker.read_text().strip()
                check(ev == "0", f"Stage 29E failed with exit {ev}; inspect {log}")
                break
            time.sleep(20)

        raw = ROOT / "raw"
        raw.mkdir(exist_ok=True)
        for name in ("runtime.json", "results.json"):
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
