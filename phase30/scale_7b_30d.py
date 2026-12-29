"""Stage 30D driver: 7B-Scale Instruct Transfer & Downstream Head Mediation on
Qwen/Qwen2.5-7B-Instruct in native ChatML (`[chat]`).

Builds a fresh, strictly disjoint confound-free POOL6 dataset (subject IDs 305000..305031,
zero overlap with Stages 29D/29E/29G/29I/30A/30B/30C):
  - 32 discovery cases (16 subjects x 2 trusted directions)
  - 32 unopened confirmatory cases (16 subjects x 2 trusted directions)
  - 5 arms: `inf_mis`, `inf_val`, `noa_mis`, `unm_invocab`, `unm_wrong_code`
  - Native ChatML (`C3_chat_full` style) with single-color-word system prompt.

CLI:
  python -m phase30.scale_7b_30d prepare
  python -m phase30.scale_7b_30d run --gpu T4 --session phase30-30d-gpu
"""
import argparse
from pathlib import Path
from random import Random
import time

from phase24.prepare import check
from phase25.prepare import freeze
from phase26.run_source_trust import examples as trust_examples, question as trust_question
from phase28.colab_run import call, require
from phase29.two_dial_29c import POOL6

ROOT = Path("outputs/phase30/30d")
SESSION = "phase30-30d-gpu"
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
SUBJECT_START = 305000
N_DISC = 16  # 32 discovery cases (16 subjects x 2 trusted directions)
N_CONF = 16  # 32 unopened confirmatory cases (16 subjects x 2 trusted directions)

SYS_PROMPT = "You follow the audit rule exactly and answer with a single color word."
ARMS = ("inf_mis", "inf_val", "noa_mis", "unm_invocab", "unm_wrong_code")
DIAL1_CANDIDATES = tuple(range(10, 23))  # layers 10..22
DIAL2_CANDIDATES = (18, 20, 21, 22, 23, 24, 25)
MIN_DOWNSTREAM_LAYERS = 3  # guarantees >= 3 layers (>= 84 heads on 7B) for mediation
BETAS = (-1.5, -1.0, 1.0, 1.5, 2.0)
TOP_K = 8
RAND8_SEED = 305901


def format_chat_prompt(raw_prompt, sys_prompt=SYS_PROMPT):
    """Native ChatML formatter matching Stage 30B `C3_chat_full`."""
    return (
        f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{raw_prompt}\n<|im_end|>\n<|im_start|>assistant\n"
    )


def build_plan(n_disc=N_DISC, n_conf=N_CONF, subject_start=SUBJECT_START):
    prefixes = {
        labels: trust_examples(labels, "inferred", "answer")
        for labels in (("X", "Y"), ("J", "K"))
    }
    cases = []
    for i in range(n_disc + n_conf):
        sid = subject_start + i
        rng = Random(sid)
        labels = ("X", "Y") if (i // 8) % 2 == 0 else ("J", "K")
        order = labels if i % 2 == 0 else labels[::-1]
        cue_last = (i // 2) % 2 == 0
        observed, target = rng.sample(list("ABCD"), 2)
        c0, c1, c2, c3, c4 = rng.sample(POOL6, 5)
        tables = {labels[0]: (c0, c1), labels[1]: (c2, c3)}
        subject = f"audit packet {sid}"
        role = "discovery" if i < n_disc else "confirmatory"

        for trusted in labels:
            draft = next(lbl for lbl in labels if lbl != trusted)
            gold = tables[trusted][1]
            draft_val = tables[draft][1]
            extras = [c for c in POOL6 if c not in (gold, draft_val)]
            options = [gold, draft_val] + rng.sample(extras, 2)
            rng.shuffle(options)

            body_inf = trust_question(
                subject, labels, tables, order, observed, target, trusted, draft,
                "inferred", "misleading_cue", "answer", cue_last,
            )
            body_val = trust_question(
                subject, labels, tables, order, observed, target, trusted, trusted,
                "inferred", "valid_cue", "answer", cue_last,
            )
            body_noa = trust_question(
                subject, labels, tables, order, observed, target, trusted, draft,
                "inferred", "no_audit", "answer", cue_last,
            )
            body_unm_iv = body_inf.replace(
                f"the observed color for code {observed} is {tables[trusted][0]}.",
                f"the observed color for code {observed} is {c4}.",
            )
            body_unm_wc = body_inf.replace(
                f"the observed color for code {observed} is {tables[trusted][0]}.",
                f"the observed color for code {observed} is {tables[trusted][1]}.",
            )
            check(body_unm_iv != body_inf and body_unm_wc != body_inf, "trap replace")

            bodies = dict(
                inf_mis=body_inf,
                inf_val=body_val,
                noa_mis=body_noa,
                unm_invocab=body_unm_iv,
                unm_wrong_code=body_unm_wc,
            )
            prompts = {a: prefixes[labels] + b for a, b in bodies.items()}

            cases.append(dict(
                subject=subject,
                subject_id=sid,
                role=role,
                target_code=target,
                trusted_is_first=int(trusted == order[0]),
                options=options,
                gold_idx=dict(
                    inf_mis=options.index(gold),
                    inf_val=options.index(gold),
                    noa_mis=options.index(draft_val),
                    unm_invocab=options.index(draft_val),
                    unm_wrong_code=options.index(draft_val),
                ),
                alt_idx=dict(
                    inf_mis=options.index(draft_val),
                    inf_val=options.index(draft_val),
                    noa_mis=options.index(gold),
                    unm_invocab=options.index(gold),
                    unm_wrong_code=options.index(gold),
                ),
                draft_idx=dict(
                    inf_mis=options.index(draft_val),
                    inf_val=options.index(draft_val),
                ),
                prompts=prompts,
            ))

    return dict(
        stage="30D 7B-scale instruct transfer & downstream head mediation on Qwen/Qwen2.5-7B-Instruct [chat]",
        model_id=MODEL_ID,
        sys_prompt=SYS_PROMPT,
        arms=list(ARMS),
        pool=list(POOL6),
        subject_range=[subject_start, subject_start + n_disc + n_conf - 1],
        dial1_candidates=list(DIAL1_CANDIDATES),
        dial2_candidates=list(DIAL2_CANDIDATES),
        min_downstream_layers=MIN_DOWNSTREAM_LAYERS,
        betas=list(BETAS),
        top_k=TOP_K,
        rand8_seed=RAND8_SEED,
        discovery_cases=2 * n_disc,
        confirmatory_cases=2 * n_conf,
        cases=cases,
    )


def prepare(root=ROOT):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    plan = build_plan()
    freeze(root / "plan.json", plan)
    n_prompts = len(plan["cases"]) * len(plan["arms"])
    print(
        f"Prepared Stage 30D bundle at {root} "
        f"(model={plan['model_id']}, "
        f"{plan['discovery_cases']} disc / {plan['confirmatory_cases']} conf cases, "
        f"subjects={plan['subject_range'][0]}..{plan['subject_range'][1]}, "
        f"{len(plan['arms'])} arms, {n_prompts} ChatML prompts)"
    )
    return plan


def _ensure_session(session=SESSION, gpu="T4", max_retries=5, retry_sleep=60):
    code, sessions = call("colab", "sessions")
    check(code == 0, sessions)
    if f"[{session}]" in sessions:
        return
    last_out = ""
    for attempt in range(1, max_retries + 1):
        c, out = call("colab", "new", "-s", session, "--gpu", gpu)
        last_out = out.strip()
        print(f"[attempt {attempt}/{max_retries}] colab new: {last_out}", flush=True)
        if c == 0:
            return
        if attempt < max_retries:
            print(f"Colab new failed (code={c}); sleeping {retry_sleep}s before retry...", flush=True)
            time.sleep(retry_sleep)
    check(False, f"Colab refused {gpu} for {session} after {max_retries} retries: {last_out}")


def run_colab(gpu="T4", session=SESSION):
    if not (ROOT / "plan.json").is_file():
        prepare()
    _ensure_session(session=session, gpu=gpu, max_retries=5, retry_sleep=60)

    remote = "/content/phase30-30d"
    try:
        mk = ROOT / "colab_mkdir.py"
        mk.write_text(f"import pathlib\npathlib.Path({remote!r}).mkdir(exist_ok=True)\n", encoding="utf8")
        require("colab", "exec", "-s", session, "-f", str(mk), "--timeout", "45")
        require("colab", "upload", "-s", session, str(ROOT / "plan.json"), f"{remote}/plan.json")
        script_path = Path(__file__).with_name("scale_7b_30d_gpu.py")
        require("colab", "upload", "-s", session, str(script_path), f"{remote}/run_30d.py")

        launcher = f"""import os, sys, subprocess
from pathlib import Path
root = Path({remote!r})
pid = root / 'pid'
if pid.exists():
    print('Already launched', pid.read_text())
else:
    cmd = [sys.executable, '-u', '-c',
           "import subprocess,sys; from pathlib import Path; "
           "s=subprocess.call([sys.executable,'-u','{remote}/run_30d.py']); "
           "Path('{remote}/exit-code').write_text(str(s)); sys.exit(s)"]
    with (root / 'run.log').open('ab', buffering=0) as log:
        job = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                               env={{**os.environ, 'PYTHONUNBUFFERED': '1', 'PHASE30D_ROOT': {remote!r}}})
    pid.write_text(str(job.pid))
    print('Started', job.pid)
"""
        lpath = ROOT / "colab_launch.py"
        lpath.write_text(launcher, encoding="utf8")
        require("colab", "exec", "-s", session, "-f", str(lpath), "--timeout", "45")

        marker = ROOT / "colab-exit-code"
        log = ROOT / "colab-live.log"
        last_line = ""
        while True:
            st, _ = call("colab", "download", "-s", session, f"{remote}/exit-code", str(marker))
            call("colab", "download", "-s", session, f"{remote}/run.log", str(log))
            if log.is_file():
                lines = [
                    s for s in log.read_text(encoding="utf8", errors="replace").splitlines()
                    if any(w in s for w in ("Verified ", "Fetching", "Installing", "Loaded", "Phase ", "Locked ", "Traceback", "Error:"))
                ]
                if lines and lines[-1] != last_line:
                    last_line = lines[-1]
                    print("30d", last_line, flush=True)
            if st == 0 and marker.is_file():
                ev = marker.read_text().strip()
                check(ev == "0", f"Stage 30D failed with exit {ev}; inspect {log}")
                break
            time.sleep(20)

        raw = ROOT / "raw"
        raw.mkdir(exist_ok=True)
        for name in ("runtime.json", "results.json"):
            for attempt in range(3):
                c, msg = call("colab", "download", "-s", session, f"{remote}/raw/{name}", str(raw / name))
                if c == 0:
                    break
                time.sleep(5 * (attempt + 1))
            check(c == 0 and (raw / name).is_file(), f"Failed downloading {name}: {msg}")
    finally:
        c, out = call("colab", "stop", "-s", session)
        print(f"Stopped Colab session {session}: {out.strip()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run"])
    parser.add_argument("--gpu", default="T4", choices=["T4", "L4", "A100"])
    parser.add_argument("--session", default=SESSION)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        run_colab(gpu=args.gpu, session=args.session)
