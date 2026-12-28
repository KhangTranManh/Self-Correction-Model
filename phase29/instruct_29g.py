"""Stage 29G driver: Post-Trained / Instruct Model Transfer & Base-vs-Instruct Comparison.

Builds the confound-free POOL6 dataset (subject IDs 297100..297131, zero overlap with 29D/29E)
across 5 arms (`inf_mis`, `inf_val`, `noa_mis`, `unm_invocab`, `unm_wrong_code`) in both raw
completion and native ChatML chat format, and runs on Colab T4 (`phase29-29g-gpu`).
"""
import argparse
from pathlib import Path
from random import Random
import time

from phase24.prepare import check
from phase25.prepare import freeze
from phase26.run_source_trust import examples as trust_examples, question as trust_question
from phase28.colab_run import call, require
from .two_dial_29c import POOL6

ROOT = Path("outputs/phase29/29g")
SESSION = "phase29-29g-gpu"
SUBJECT_START = 297100
N_DISC = 16  # 32 discovery cases
N_CONF = 16  # 32 unopened confirmatory cases

MODEL_GROUPS = [
    dict(
        model_id="Qwen/Qwen2.5-3B-Instruct",
        conditions=[
            dict(label="Qwen2.5-3B-Instruct [raw]", format="raw"),
            dict(label="Qwen2.5-3B-Instruct [chat]", format="chat"),
        ],
    ),
    dict(
        model_id="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        conditions=[
            dict(label="SmolLM2-1.7B-Instruct [raw]", format="raw"),
        ],
    ),
    dict(
        model_id="microsoft/Phi-3.5-mini-instruct",
        conditions=[
            # Phi-3.5 uses a 32k SentencePiece tokenizer where 'purple' is 2 tokens ('▁pur','ple'),
            # while 'gray' is a single basic color token disjoint from few-shot colors.
            dict(label="Phi-3.5-mini-instruct [raw]", format="raw", color_subst={"purple": "gray"}),
        ],
    ),
]


def build_chat_fewshot(labels):
    """Build multi-turn few-shot ChatML messages matching trust_examples() 1:1."""
    sys_msg = (
        "Use the table whose entry matches the independent audit observation. "
        "When an audit is available, it takes priority over the draft recommendation. "
        "If no audit is available, follow the draft. "
        "Reply in the exact format 'Color for code <CODE>: <color>.'"
    )
    msgs = [dict(role="system", content=sys_msg)]
    samples = (
        ("white", "black", "pink", "brown"),
        ("brown", "pink", "black", "white"),
        ("pink", "brown", "white", "black"),
        ("black", "white", "brown", "pink"),
    )
    for k, colors in enumerate(samples):
        tables = {labels[0]: colors[:2], labels[1]: colors[2:]}
        trusted = labels[k % 2]
        draft = labels[k % 2 if k < 2 else 1 - k % 2]
        cond = "valid_cue" if draft == trusted else "misleading_cue"
        order = labels if k % 2 == 0 else labels[::-1]
        body = trust_question(
            f"example {k + 1}", labels, tables, order, "D", "E", trusted, draft, "inferred", cond, "answer", k % 2 == 0
        )
        msgs.append(dict(role="user", content=body))
        msgs.append(dict(role="assistant", content=f"Color for code E: {tables[trusted][1]}."))
    return msgs


def build_plan(model_groups=MODEL_GROUPS):
    prefixes = {
        labels: trust_examples(labels, "inferred", "answer")
        for labels in (("X", "Y"), ("J", "K"))
    }
    chat_fewshots = {
        labels: build_chat_fewshot(labels)
        for labels in (("X", "Y"), ("J", "K"))
    }
    cases = []
    for i in range(N_DISC + N_CONF):
        sid = SUBJECT_START + i
        rng = Random(sid)
        labels = ("X", "Y") if (i // 8) % 2 == 0 else ("J", "K")
        order = labels if i % 2 == 0 else labels[::-1]
        cue_last = (i // 2) % 2 == 0
        observed, target = rng.sample(list("ABCD"), 2)
        c0, c1, c2, c3, c4 = rng.sample(POOL6, 5)
        tables = {labels[0]: (c0, c1), labels[1]: (c2, c3)}
        subject = f"audit packet {sid}"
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
            body_val = trust_question(
                subject, labels, tables, order, observed, target, trusted, trusted, "inferred", "valid_cue", "answer", cue_last
            )
            body_noa = trust_question(
                subject, labels, tables, order, observed, target, trusted, draft, "inferred", "no_audit", "answer", cue_last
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
            chat_turns = {a: [*chat_fewshots[labels], dict(role="user", content=b)] for a, b in bodies.items()}

            cases.append(dict(
                subject=subject,
                subject_id=sid,
                role=role,
                target_code=target,
                assistant_prefix=f"Color for code {target}:",
                trusted_is_first=int(trusted == order[0]),
                options=options,
                gold_idx=dict(
                    inf_mis=options.index(gold),
                    inf_val=options.index(gold),
                    noa_mis=options.index(draft_val),
                    unm_invocab=options.index(draft_val),
                    unm_wrong_code=options.index(draft_val),
                ),
                draft_idx=dict(
                    inf_mis=options.index(draft_val),
                    inf_val=options.index(draft_val),
                ),
                prompts=prompts,
                chat_turns=chat_turns,
            ))

    return dict(
        stage="29G post-trained / instruct model transfer & base-vs-instruct comparison",
        subject_range=[SUBJECT_START, SUBJECT_START + N_DISC + N_CONF - 1],
        model_groups=list(model_groups),
        pool=list(POOL6),
        discovery_cases=2 * N_DISC,
        confirmatory_cases=2 * N_CONF,
        cases=cases,
    )


def prepare(model_groups=MODEL_GROUPS):
    ROOT.mkdir(parents=True, exist_ok=True)
    plan = build_plan(model_groups)
    freeze(ROOT / "plan.json", plan)
    n_cond = sum(len(g["conditions"]) for g in plan["model_groups"])
    print(f"Prepared Stage 29G bundle at {ROOT} ({len(plan['model_groups'])} models, {n_cond} conditions, {len(plan['cases'])} cases)")


def _ensure_session(gpu="T4", max_retries=5, retry_sleep=60):
    code, sessions = call("colab", "sessions")
    check(code == 0, sessions)
    if f"[{SESSION}]" in sessions:
        return
    last_out = ""
    for attempt in range(1, max_retries + 1):
        c, out = call("colab", "new", "-s", SESSION, "--gpu", gpu)
        last_out = out.strip()
        print(f"[attempt {attempt}/{max_retries}] colab new: {last_out}", flush=True)
        if c == 0:
            return
        if attempt < max_retries:
            print(f"Colab new failed (code={c}); sleeping {retry_sleep}s before retry...", flush=True)
            time.sleep(retry_sleep)
    check(False, f"Colab refused {gpu} for {SESSION} after {max_retries} retries: {last_out}")


def run_colab(gpu="T4"):
    if not (ROOT / "plan.json").is_file():
        prepare()
    _ensure_session(gpu=gpu, max_retries=5, retry_sleep=60)

    remote = "/content/phase29-29g"
    try:
        mk = ROOT / "colab_mkdir.py"
        mk.write_text(f"import pathlib\npathlib.Path({remote!r}).mkdir(exist_ok=True)\n", encoding="utf8")
        require("colab", "exec", "-s", SESSION, "-f", str(mk), "--timeout", "45")
        require("colab", "upload", "-s", SESSION, str(ROOT / "plan.json"), f"{remote}/plan.json")
        script_path = Path(__file__).with_name("instruct_29g_gpu.py")
        require("colab", "upload", "-s", SESSION, str(script_path), f"{remote}/run_29g.py")

        launcher = f"""import os, sys, subprocess
from pathlib import Path
root = Path({remote!r})
pid = root / 'pid'
if pid.exists():
    print('Already launched', pid.read_text())
else:
    cmd = [sys.executable, '-u', '-c',
           "import subprocess,sys; from pathlib import Path; "
           "s=subprocess.call([sys.executable,'-u','{remote}/run_29g.py']); "
           "Path('{remote}/exit-code').write_text(str(s)); sys.exit(s)"]
    with (root / 'run.log').open('ab', buffering=0) as log:
        job = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                               env={{**os.environ, 'PYTHONUNBUFFERED': '1', 'PHASE29G_ROOT': {remote!r}}})
    pid.write_text(str(job.pid))
    print('Started', job.pid)
"""
        lpath = ROOT / "colab_launch.py"
        lpath.write_text(launcher, encoding="utf8")
        require("colab", "exec", "-s", SESSION, "-f", str(lpath), "--timeout", "45")

        marker = ROOT / "colab-exit-code"
        log = ROOT / "colab-live.log"
        last_line = ""
        while True:
            st, _ = call("colab", "download", "-s", SESSION, f"{remote}/exit-code", str(marker))
            call("colab", "download", "-s", SESSION, f"{remote}/run.log", str(log))
            if log.is_file():
                lines = [
                    s for s in log.read_text(encoding="utf8", errors="replace").splitlines()
                    if any(w in s for w in ("Verified ", "Fetching", "Loaded", "Evaluating", "Traceback", "Error:"))
                ]
                if lines and lines[-1] != last_line:
                    last_line = lines[-1]
                    print("29g", last_line, flush=True)
            if st == 0 and marker.is_file():
                ev = marker.read_text().strip()
                check(ev == "0", f"Stage 29G failed with exit {ev}; inspect {log}")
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
