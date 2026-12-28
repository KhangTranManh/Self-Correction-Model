"""Stage 30B driver: Dissecting ChatML amplification on Qwen/Qwen2.5-3B-Instruct
and B29..B36 downstream head mediation.

Evaluates 64 fresh POOL6 cases (32 discovery / 32 unopened confirmatory, subject IDs
303000..303031, zero overlap with Stage 29G) across 4 strictly nested ChatML formatting
conditions:
  - C0_raw:             plain completion prompt ending in `Color for code {tgt} from the table to trust:`
  - C1_raw_plus_marker: C0_raw + "\\n<|im_end|>\\n<|im_start|>assistant\\n"
  - C2_chat_no_sys:     "<|im_start|>user\\n" + C0_raw + "\\n<|im_end|>\\n<|im_start|>assistant\\n"
  - C3_chat_full:       "<|im_start|>system\\n" + SYS_PROMPT + "<|im_end|>\\n" + C2_chat_no_sys

And performs Stage 29I-style downstream head mediation on B29..B36 (8 x 16 = 128 heads)
plus 2x2 cross-condition vector transfer (v_B28[C0] <-> v_B28[C3]).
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

ROOT = Path("outputs/phase30/30b")
SESSION = "phase30-30b-gpu"
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
SUBJECT_START = 303000
N_DISC = 16  # 32 discovery cases (16 subjects x 2 trusted directions)
N_CONF = 16  # 32 unopened confirmatory cases

SYS_PROMPT = "You follow the audit rule exactly and answer with a single color word."
CONDITIONS = ("C0_raw", "C1_raw_plus_marker", "C2_chat_no_sys", "C3_chat_full")
ARMS = ("inf_mis", "inf_val", "noa_mis", "unm_invocab", "unm_wrong_code")
B_DIAL1 = 22
B_DIAL1_ALT = 23
B_DIAL2 = 28
BETAS = (-1.5, 1.5, 2.0)


def format_condition_prompt(raw_prompt, cond_name, sys_prompt=SYS_PROMPT):
    """Strictly nested 4-condition ChatML component ablation formatter."""
    if cond_name == "C0_raw":
        return raw_prompt
    if cond_name == "C1_raw_plus_marker":
        return f"{raw_prompt}\n<|im_end|>\n<|im_start|>assistant\n"
    if cond_name == "C2_chat_no_sys":
        return f"<|im_start|>user\n{raw_prompt}\n<|im_end|>\n<|im_start|>assistant\n"
    if cond_name == "C3_chat_full":
        return (
            f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{raw_prompt}\n<|im_end|>\n<|im_start|>assistant\n"
        )
    raise ValueError(f"Unsupported condition: {cond_name}")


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
        stage="30B ChatML component ablation & B29..B36 downstream head mediation on Qwen/Qwen2.5-3B-Instruct",
        model_id=MODEL_ID,
        conditions=list(CONDITIONS),
        sys_prompt=SYS_PROMPT,
        arms=list(ARMS),
        pool=list(POOL6),
        subject_range=[subject_start, subject_start + n_disc + n_conf - 1],
        b_dial1=B_DIAL1,
        b_dial1_alt=B_DIAL1_ALT,
        b_dial2=B_DIAL2,
        betas=list(BETAS),
        rand8_seed=303901,
        discovery_cases=2 * n_disc,
        confirmatory_cases=2 * n_conf,
        cases=cases,
    )


def prepare(root=ROOT):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    plan = build_plan()
    freeze(root / "plan.json", plan)
    n_prompts = len(plan["conditions"]) * len(plan["cases"]) * len(plan["arms"])
    print(
        f"Prepared Stage 30B bundle at {root} "
        f"(model={plan['model_id']}, {len(plan['conditions'])} conditions, "
        f"{plan['discovery_cases']} disc / {plan['confirmatory_cases']} conf cases, "
        f"subjects={plan['subject_range'][0]}..{plan['subject_range'][1]}, "
        f"{n_prompts} condition-arm prompts)"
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

    remote = "/content/phase30-30b"
    try:
        mk = ROOT / "colab_mkdir.py"
        mk.write_text(f"import pathlib\npathlib.Path({remote!r}).mkdir(exist_ok=True)\n", encoding="utf8")
        require("colab", "exec", "-s", session, "-f", str(mk), "--timeout", "45")
        require("colab", "upload", "-s", session, str(ROOT / "plan.json"), f"{remote}/plan.json")
        script_path = Path(__file__).with_name("chat_dissect_30b_gpu.py")
        require("colab", "upload", "-s", session, str(script_path), f"{remote}/run_30b.py")

        launcher = f"""import os, sys, subprocess
from pathlib import Path
root = Path({remote!r})
pid = root / 'pid'
if pid.exists():
    print('Already launched', pid.read_text())
else:
    cmd = [sys.executable, '-u', '-c',
           "import subprocess,sys; from pathlib import Path; "
           "s=subprocess.call([sys.executable,'-u','{remote}/run_30b.py']); "
           "Path('{remote}/exit-code').write_text(str(s)); sys.exit(s)"]
    with (root / 'run.log').open('ab', buffering=0) as log:
        job = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                               env={{**os.environ, 'PYTHONUNBUFFERED': '1', 'PHASE30B_ROOT': {remote!r}}})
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
                    if any(w in s for w in ("Verified ", "Fetching", "Loaded", "Phase ", "Locked ", "Traceback", "Error:"))
                ]
                if lines and lines[-1] != last_line:
                    last_line = lines[-1]
                    print("30b", last_line, flush=True)
            if st == 0 and marker.is_file():
                ev = marker.read_text().strip()
                check(ev == "0", f"Stage 30B failed with exit {ev}; inspect {log}")
                break
            time.sleep(20)

        raw = ROOT / "raw"
        raw.mkdir(exist_ok=True)
        for name in ("runtime.json", "results.json", "geom-meta.json"):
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
