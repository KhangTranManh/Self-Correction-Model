"""Stage 31C driver: High-N (n = 128) Mediation Power + Exact Q vs. K vs. V
Sub-Circuit Dissection on BOTH EleutherAI/pythia-6.9b (step 143,000) AND
Qwen/Qwen2.5-3B-Instruct [chat].

Builds a fresh, strictly disjoint confound-free POOL6 dataset (subject IDs
313000..313075, zero overlap with Stages 29I/30B/30C/30D):
  - 24 discovery cases (12 subjects x 2 trusted orders, arms: inf_mis, inf_val)
    -> locks Selector (Dial 1) & v_dial2 / c_dial2 (Dial 2) strictly on discovery
  - 128 unopened confirmatory inf_mis cases (64 subjects x 2 trusted orders)
    -> 4x statistical power over 29I/30B's n = 32!
  - Locked downstream head circuits from Stage 28D (Pythia Top-7) and Stage 30B
    (Qwen Top-8), plus disjoint random downstream control heads (Rand-7 / Rand-8).

CLI:
  python -m phase31.qkv_mediation_31c prepare
  python -m phase31.qkv_mediation_31c run --gpu T4 --session phase31-31c-gpu
"""
import argparse
from pathlib import Path
from random import Random
import re
import time

from phase24.prepare import check, read, verify_sums
from phase25.prepare import freeze
from phase26.run_source_trust import examples as trust_examples, question as trust_question
from phase28.colab_run import call, require
from phase28.trust_pass import ROOT as ROOT_28D
from phase29.two_dial_29c import POOL6
from phase30.chat_dissect_30b import ROOT as ROOT_30B, SYS_PROMPT

ROOT = Path("outputs/phase31/31c")
SESSION = "phase31-31c-gpu"

PYTHIA_MODEL_ID = "EleutherAI/pythia-6.9b"
PYTHIA_REVISION = "step143000"
PYTHIA_COMMIT = "21bfa02e806e253fe453702c29c81d9f83617255"
PYTHIA_B_DIAL1 = 12
PYTHIA_B_DIAL2 = 14
PYTHIA_N_LAYERS = 32
PYTHIA_N_HEADS = 32
PYTHIA_RAND7_SEED = 313901

QWEN_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
QWEN_B_DIAL1 = 22
QWEN_B_DIAL2 = 28
QWEN_N_LAYERS = 36
QWEN_N_HEADS = 16
QWEN_N_KV_HEADS = 2
QWEN_RAND8_SEED = 313902

SUBJECT_START = 313000
N_DISC_SUBJ = 12   # 24 discovery cases (12 subjects x 2 trusted directions)
N_CONF_SUBJ = 64   # 128 unopened confirmatory cases (64 subjects x 2 trusted directions)
BETA = 1.5

EXPECTED_PYTHIA_TOP7 = (
    "B15H0", "B15H18", "B15H23", "B18H21", "B21H23", "B28H30", "B32H7",
)
EXPECTED_QWEN_TOP8 = (
    "B33H7", "B32H7", "B34H14", "B35H14", "B33H6", "B33H12", "B34H3", "B31H11",
)


def format_qwen_chat_prompt(raw_prompt, sys_prompt=SYS_PROMPT):
    """Exact Stage 30B `C3_chat_full` ChatML formatter."""
    return (
        f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{raw_prompt}\n<|im_end|>\n<|im_start|>assistant\n"
    )


def parse_head_name(name):
    m = re.fullmatch(r"B(\d+)H(\d+)", name)
    check(m is not None, f"invalid head name: {name}")
    return int(m.group(1)), int(m.group(2))


def head_name(b, h):
    return f"B{int(b)}H{int(h)}"


def load_locked_heads(root_28d=ROOT_28D, root_30b=ROOT_30B):
    """Read locked downstream heads directly from Stage 28D & Stage 30B reports
    and construct deterministic disjoint random downstream control sets."""
    rep_28d = read(Path(root_28d) / "report.json")
    top8_pythia_flat = list(rep_28d["selection"]["top8_heads"])
    pythia_down7_coords = sorted(
        (ix // PYTHIA_N_HEADS + 1, ix % PYTHIA_N_HEADS)
        for ix in top8_pythia_flat
        if (ix // PYTHIA_N_HEADS + 1) >= (PYTHIA_B_DIAL2 + 1)
    )
    pythia_top7_names = [head_name(b, h) for b, h in pythia_down7_coords]
    check(
        tuple(pythia_top7_names) == EXPECTED_PYTHIA_TOP7,
        f"Pythia Top-7 mismatch: got {pythia_top7_names}, expected {EXPECTED_PYTHIA_TOP7}",
    )

    pythia_exclude = {(ix // PYTHIA_N_HEADS + 1, ix % PYTHIA_N_HEADS) for ix in top8_pythia_flat}
    pythia_pool = [
        (b, h)
        for b in range(PYTHIA_B_DIAL2 + 1, PYTHIA_N_LAYERS + 1)
        for h in range(PYTHIA_N_HEADS)
        if (b, h) not in pythia_exclude
    ]
    pythia_rand7_coords = sorted(Random(PYTHIA_RAND7_SEED).sample(pythia_pool, len(pythia_down7_coords)))
    pythia_rand7_names = [head_name(b, h) for b, h in pythia_rand7_coords]
    check(set(pythia_top7_names).isdisjoint(set(pythia_rand7_names)), "Pythia rand7 disjoint")

    rep_30b = read(Path(root_30b) / "report.json")
    qwen_top8_names = list(rep_30b["part2"]["top8_heads"])
    check(
        tuple(qwen_top8_names) == EXPECTED_QWEN_TOP8,
        f"Qwen Top-8 mismatch: got {qwen_top8_names}, expected {EXPECTED_QWEN_TOP8}",
    )
    qwen_top8_coords = [parse_head_name(hn) for hn in qwen_top8_names]
    check(all(b >= QWEN_B_DIAL2 + 1 for b, _ in qwen_top8_coords), "Qwen Top-8 downstream")

    qwen_exclude = set(qwen_top8_coords)
    qwen_pool = [
        (b, h)
        for b in range(QWEN_B_DIAL2 + 1, QWEN_N_LAYERS + 1)
        for h in range(QWEN_N_HEADS)
        if (b, h) not in qwen_exclude
    ]
    qwen_rand8_coords = sorted(Random(QWEN_RAND8_SEED).sample(qwen_pool, len(qwen_top8_coords)))
    qwen_rand8_names = [head_name(b, h) for b, h in qwen_rand8_coords]
    check(set(qwen_top8_names).isdisjoint(set(qwen_rand8_names)), "Qwen rand8 disjoint")

    return dict(
        pythia_top7_names=pythia_top7_names,
        pythia_top7_coords=[[b, h] for b, h in pythia_down7_coords],
        pythia_rand7_names=pythia_rand7_names,
        pythia_rand7_coords=[[b, h] for b, h in pythia_rand7_coords],
        qwen_top8_names=qwen_top8_names,
        qwen_top8_coords=[[b, h] for b, h in qwen_top8_coords],
        qwen_rand8_names=qwen_rand8_names,
        qwen_rand8_coords=[[b, h] for b, h in qwen_rand8_coords],
    )


def build_plan(n_disc_subj=N_DISC_SUBJ, n_conf_subj=N_CONF_SUBJ, subject_start=SUBJECT_START,
               root_28d=ROOT_28D, root_30b=ROOT_30B):
    """Build Stage 31C plan shared across Pythia-6.9B (T1_orig) and Qwen2.5-3B-Instruct [chat]."""
    heads = load_locked_heads(root_28d=root_28d, root_30b=root_30b)
    prefixes = {
        labels: trust_examples(labels, "inferred", "answer")
        for labels in (("X", "Y"), ("J", "K"))
    }

    cases = []
    for i in range(n_disc_subj + n_conf_subj):
        sid = subject_start + i
        rng = Random(sid)
        labels = ("X", "Y") if (i // 8) % 2 == 0 else ("J", "K")
        order = labels if i % 2 == 0 else labels[::-1]
        cue_last = (i // 2) % 2 == 0
        observed, target = rng.sample(list("ABCD"), 2)
        c0, c1, c2, c3 = rng.sample(POOL6, 4)
        tables = {labels[0]: (c0, c1), labels[1]: (c2, c3)}
        subject = f"audit packet {sid}"
        role = "discovery" if i < n_disc_subj else "confirmatory"

        for dir_idx, trusted in enumerate(labels):
            draft = next(lbl for lbl in labels if lbl != trusted)
            gold = tables[trusted][1]
            draft_val = tables[draft][1]
            extras = [c for c in POOL6 if c not in (gold, draft_val)]
            options = [gold, draft_val] + rng.sample(extras, 2)
            rng.shuffle(options)

            body_im = trust_question(
                subject, labels, tables, order, observed, target, trusted, draft,
                "inferred", "misleading_cue", "answer", cue_last,
            )
            prompts = dict(inf_mis=prefixes[labels] + body_im)
            if role == "discovery":
                body_iv = trust_question(
                    subject, labels, tables, order, observed, target, trusted, trusted,
                    "inferred", "valid_cue", "answer", cue_last,
                )
                prompts["inf_val"] = prefixes[labels] + body_iv

            cases.append(dict(
                subject=subject,
                subject_id=sid,
                subject_index=i if role == "discovery" else (i - n_disc_subj),
                dir_index=dir_idx,
                role=role,
                target_code=target,
                trusted_is_first=int(trusted == order[0]),
                options=options,
                gold_idx=options.index(gold),
                draft_idx=options.index(draft_val),
                prompts=prompts,
            ))

    return dict(
        stage=(
            "31C High-N (n=128) Mediation Power & Exact Q vs K vs V Sub-Circuit Dissection "
            "on Pythia-6.9B (step 143k) and Qwen/Qwen2.5-3B-Instruct [chat]"
        ),
        pool=list(POOL6),
        sys_prompt=SYS_PROMPT,
        beta=BETA,
        subject_range=[subject_start, subject_start + n_disc_subj + n_conf_subj - 1],
        discovery_subjects=n_disc_subj,
        confirmatory_subjects=n_conf_subj,
        discovery_cases=2 * n_disc_subj,
        confirmatory_cases=2 * n_conf_subj,
        pythia=dict(
            model_id=PYTHIA_MODEL_ID,
            revision=PYTHIA_REVISION,
            commit=PYTHIA_COMMIT,
            prompt_format="T1_orig_4shot",
            b_dial1=PYTHIA_B_DIAL1,
            b_dial2=PYTHIA_B_DIAL2,
            top_heads=heads["pythia_top7_names"],
            top_coords=heads["pythia_top7_coords"],
            rand_heads=heads["pythia_rand7_names"],
            rand_coords=heads["pythia_rand7_coords"],
            rand_seed=PYTHIA_RAND7_SEED,
        ),
        qwen=dict(
            model_id=QWEN_MODEL_ID,
            prompt_format="C3_chat_full",
            b_dial1=QWEN_B_DIAL1,
            b_dial2=QWEN_B_DIAL2,
            top_heads=heads["qwen_top8_names"],
            top_coords=heads["qwen_top8_coords"],
            rand_heads=heads["qwen_rand8_names"],
            rand_coords=heads["qwen_rand8_coords"],
            rand_seed=QWEN_RAND8_SEED,
        ),
        cases=cases,
    )


def prepare(root=ROOT):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    parent_28d = verify_sums(ROOT_28D)
    parent_30b = verify_sums(ROOT_30B)
    plan = build_plan()
    plan["parent_28d_sha256"] = parent_28d
    plan["parent_30b_sha256"] = parent_30b
    freeze(root / "plan.json", plan)
    n_prompts = 2 * plan["discovery_cases"] + plan["confirmatory_cases"]
    print(
        f"Prepared Stage 31C bundle at {root} "
        f"(disc={plan['discovery_cases']} [{plan['discovery_subjects']} subj x 2], "
        f"conf={plan['confirmatory_cases']} [{plan['confirmatory_subjects']} subj x 2], "
        f"subjects={plan['subject_range'][0]}..{plan['subject_range'][1]}, "
        f"{n_prompts} unique prompts/model | "
        f"Pythia Top-7={','.join(plan['pythia']['top_heads'])} | "
        f"Qwen Top-8={','.join(plan['qwen']['top_heads'])})"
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

    remote = "/content/phase31-31c"
    try:
        mk = ROOT / "colab_mkdir.py"
        mk.write_text(f"import pathlib\npathlib.Path({remote!r}).mkdir(exist_ok=True)\n", encoding="utf8")
        require("colab", "exec", "-s", session, "-f", str(mk), "--timeout", "45")
        require("colab", "upload", "-s", session, str(ROOT / "plan.json"), f"{remote}/plan.json")
        script_path = Path(__file__).with_name("qkv_mediation_31c_gpu.py")
        require("colab", "upload", "-s", session, str(script_path), f"{remote}/run_31c.py")

        launcher = f"""import os, sys, subprocess
from pathlib import Path
root = Path({remote!r})
pid = root / 'pid'
if pid.exists():
    print('Already launched', pid.read_text())
else:
    cmd = [sys.executable, '-u', '-c',
           "import subprocess,sys; from pathlib import Path; "
           "s=subprocess.call([sys.executable,'-u','{remote}/run_31c.py']); "
           "Path('{remote}/exit-code').write_text(str(s)); sys.exit(s)"]
    with (root / 'run.log').open('ab', buffering=0) as log:
        job = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                               env={{**os.environ, 'PYTHONUNBUFFERED': '1', 'PHASE31C_ROOT': {remote!r}}})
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
                    if any(w in s for w in ("Verified ", "Fetching", "Loaded", "Locked ", "Progress ", "Traceback", "Error:"))
                ]
                if lines and lines[-1] != last_line:
                    last_line = lines[-1]
                    print("31c", last_line, flush=True)
            if st == 0 and marker.is_file():
                ev = marker.read_text().strip()
                check(ev == "0", f"Stage 31C failed with exit {ev}; inspect {log}")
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
