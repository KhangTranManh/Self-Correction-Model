"""Stage 29D driver: build 3-family cross-architecture dial localization bundle
(Qwen2.5-3B, SmolLM2-1.7B [Llama], Phi-2) and launch on Colab T4."""
import argparse
import json
from pathlib import Path
from random import Random
import time

from phase24.prepare import check, digest
from phase25.prepare import freeze
from phase26.run_source_trust import examples as trust_examples, question as trust_question
from phase28.colab_run import call, require
from .two_dial_29c import POOL6

ROOT = Path("outputs/phase29/29d")
SESSION = "phase29-29d-gpu"
MODELS = [
    "Qwen/Qwen2.5-3B",
    "HuggingFaceTB/SmolLM2-1.7B",
    "microsoft/phi-2",
]
N_DISC = 16  # 32 discovery cases
N_CONF = 16  # 32 unopened confirmatory cases (5 arms = 160 conf prompts per model)


def build_plan(models=MODELS):
    prefixes = {
        labels: trust_examples(labels, "inferred", "answer")
        for labels in (("X", "Y"), ("J", "K"))
    }
    cases = []
    for i in range(N_DISC + N_CONF):
        rng = Random(294100 + i)
        labels = ("X", "Y") if (i // 8) % 2 == 0 else ("J", "K")
        order = labels if i % 2 == 0 else labels[::-1]
        cue_last = (i // 2) % 2 == 0
        observed, target = rng.sample(list("ABCD"), 2)
        c0, c1, c2, c3, c4 = rng.sample(POOL6, 5)
        tables = {labels[0]: (c0, c1), labels[1]: (c2, c3)}
        subject = f"audit packet {294100 + i}"
        role = "discovery" if i < N_DISC else "confirmatory"

        for trusted in labels:
            draft = next(lbl for lbl in labels if lbl != trusted)
            gold = tables[trusted][1]
            draft_val = tables[draft][1]
            extras = [c for c in POOL6 if c not in (gold, draft_val)]
            options = [gold, draft_val] + rng.sample(extras, 2)
            rng.shuffle(options)

            body_inf = trust_question(
                subject, labels, tables, order, observed, target, trusted, draft, "inferred", "misleading_cue", "answer", cue_last
            )
            p_inf_mis = prefixes[labels] + body_inf
            p_inf_val = prefixes[labels] + trust_question(
                subject, labels, tables, order, observed, target, trusted, trusted, "inferred", "valid_cue", "answer", cue_last
            )
            p_noa_mis = prefixes[labels] + trust_question(
                subject, labels, tables, order, observed, target, trusted, draft, "inferred", "no_audit", "answer", cue_last
            )
            p_unm_iv = prefixes[labels] + body_inf.replace(
                f"the observed color for code {observed} is {tables[trusted][0]}.",
                f"the observed color for code {observed} is {c4}.",
            )
            p_unm_wc = prefixes[labels] + body_inf.replace(
                f"the observed color for code {observed} is {tables[trusted][0]}.",
                f"the observed color for code {observed} is {tables[trusted][1]}.",
            )
            check(p_unm_iv != p_inf_mis and p_unm_wc != p_inf_mis, "trap replace")
            cases.append(dict(
                subject=subject,
                role=role,
                trusted_is_first=int(trusted == order[0]),
                options=options,
                gold_idx=dict(
                    inf_mis=options.index(gold),
                    inf_val=options.index(gold),
                    noa_mis=options.index(draft_val),
                    unm_invocab=options.index(draft_val),
                    unm_wrong_code=options.index(draft_val),
                ),
                prompts=dict(
                    inf_mis=p_inf_mis,
                    inf_val=p_inf_val,
                    noa_mis=p_noa_mis,
                    unm_invocab=p_unm_iv,
                    unm_wrong_code=p_unm_wc,
                ),
            ))

    return dict(
        stage="29D cross-family dial localization (Qwen2.5-3B, SmolLM2-1.7B, Phi-2)",
        models=list(models),
        pool=list(POOL6),
        discovery_cases=2 * N_DISC,
        confirmatory_cases=2 * N_CONF,
        cases=cases,
    )


def prepare(models=MODELS):
    ROOT.mkdir(parents=True, exist_ok=True)
    plan = build_plan(models)
    freeze(ROOT / "plan.json", plan)
    print(f"Prepared Stage 29D bundle at {ROOT} ({len(plan['models'])} models, {len(plan['cases'])} cases)")


def run_colab(gpu="T4"):
    if not (ROOT / "plan.json").is_file():
        prepare()
    code, sessions = call("colab", "sessions")
    check(code == 0, sessions)
    if f"[{SESSION}]" not in sessions:
        c, out = call("colab", "new", "-s", SESSION, "--gpu", gpu)
        print(out.strip(), flush=True)
        check(c == 0, f"Colab refused {gpu} for {SESSION}: {out}")

    remote = "/content/phase29-29d"
    try:
        mk = ROOT / "colab_mkdir.py"
        mk.write_text(f"import pathlib\npathlib.Path({remote!r}).mkdir(exist_ok=True)\n", encoding="utf8")
        require("colab", "exec", "-s", SESSION, "-f", str(mk), "--timeout", "45")
        require("colab", "upload", "-s", SESSION, str(ROOT / "plan.json"), f"{remote}/plan.json")
        script_path = Path(__file__).with_name("cross_family_gpu.py")
        require("colab", "upload", "-s", SESSION, str(script_path), f"{remote}/run_29d.py")

        launcher = f"""import os, sys, subprocess
from pathlib import Path
root = Path({remote!r})
pid = root / 'pid'
if pid.exists():
    print('Already launched', pid.read_text())
else:
    cmd = [sys.executable, '-u', '-c',
           "import subprocess,sys; from pathlib import Path; "
           "s=subprocess.call([sys.executable,'-u','{remote}/run_29d.py']); "
           "Path('{remote}/exit-code').write_text(str(s)); sys.exit(s)"]
    with (root / 'run.log').open('ab', buffering=0) as log:
        job = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                               env={{**os.environ, 'PYTHONUNBUFFERED': '1', 'PHASE29D_ROOT': {remote!r}}})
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
                    print("29d", lines[-1], flush=True)
            if st == 0 and marker.is_file():
                ev = marker.read_text().strip()
                check(ev == "0", f"Stage 29D failed with exit {ev}; inspect {log}")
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
