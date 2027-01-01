"""Stage 31I driver: All-Position Full-Sequence Q / K / V / KV Mediation Dissection
on `Qwen/Qwen2.5-3B-Instruct [chat]` (Qwen2 GQA: 36L, 16 Q heads, 2 KV heads,
head_dim=128, Dial 1 = B22, Dial 2 = B28, downstream B29..B36, `use_cache=False`).

Replicates Stage 31E's full-sequence all-position Q / K / V / KV mediation test
on a second, completely different architecture and model family (Qwen2 GQA vs
Pythia-6.9B GPT-NeoX MHA), using an exact per-head post-`repeat_kv` intervention
inside `Qwen2Attention.forward` so K-only, V-only, and KV-only freezing operate
at strict 1-head granularity (1 out of 16 heads) without leaking into the 7 other
Q heads that share a GQA KV group.

Dataset (reuses POOL6 ChatML `C3_chat_full`, `SYS_PROMPT` from `phase30/chat_dissect_30b.py`):
  - 32 discovery subjects (`302000..302031`, balanced 16/16 trusted_is_first, arms: `inf_mis`, `inf_val`)
    -> locks Selector (B22), `v_B28` / `c_B28` (B28), Top-8 downstream heads in B29..B36,
       and disjoint Rand-8 control heads strictly on discovery.
  - 64 unopened confirmatory subjects (`302100..302163`, balanced 32/32 trusted_is_first,
    paired `inf_mis`, n = 64).

3 Steering Regimes (all `use_cache=False`, exact match to Stage 31E):
  - `R1_last`       : add s * 1.5 * v_B28 at final token T-1 only
  - `R2_all_pos`    : add s * 1.5 * v_B28 at ALL token positions 0..T-1 simultaneously
  - `R3_query_span` : add s * 1.5 * v_B28 across the final `Item:` / `Question:` query span [q_start..T-1]

CLI:
  python -m phase31.qkv_qwen_31i --prepare
  python -m phase31.qkv_qwen_31i --run --gpu T4 --session phase31-31i-gpu
  python -m phase31.qkv_qwen_31i --report
  python -m phase31.qkv_qwen_31i --all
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
from phase30.chat_dissect_30b import SYS_PROMPT, format_condition_prompt

ROOT = Path("outputs/phase31/31i")
SESSION = "phase31-31i-gpu"

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
B_DIAL1 = 22
B_DIAL2 = 28
N_LAYERS = 36
N_HEADS = 16
N_KV_HEADS = 2
HEAD_DIM = 128
BETA = 1.5
TOP_K = 8
RAND8_SEED = 319901

DISC_SUBJECT_START = 302000
N_DISC_SUBJ = 32   # 302000..302031 -> 32 discovery subjects (16/16 balanced trusted_is_first)
CONF_SUBJECT_START = 302100
N_CONF_SUBJ = 64   # 302100..302163 -> 64 unopened confirmatory subjects (32/32 balanced, n=64)

REGIMES = ("R1_last", "R2_all_pos", "R3_query_span")
STEERED_CONDITIONS = (
    "steer_only",
    "freeze_Top8_Out",
    "freeze_Top8_Q",
    "freeze_Top8_K",
    "freeze_Top8_V",
    "freeze_Top8_KV",
    "freeze_Rand8_Out",
    "freeze_Rand8_Q",
)
CONDITIONS = ("native",) + STEERED_CONDITIONS


def _make_subject_case(sid, idx_in_split, role, prefixes, sys_prompt=SYS_PROMPT):
    """Build one balanced POOL6 ChatML (`C3_chat_full`) subject case."""
    rng = Random(sid)
    labels = ("X", "Y") if (idx_in_split // 8) % 2 == 0 else ("J", "K")
    order = labels if idx_in_split % 2 == 0 else labels[::-1]
    cue_last = (idx_in_split // 2) % 2 == 0
    observed, target = rng.sample(list("ABCD"), 2)
    c0, c1, c2, c3 = rng.sample(POOL6, 4)
    tables = {labels[0]: (c0, c1), labels[1]: (c2, c3)}
    subject = f"audit packet {sid}"

    # Balance trusted_is_first exactly 50/50 across the split (even -> first, odd -> second)
    want_first = (idx_in_split % 2 == 0)
    trusted = order[0] if want_first else order[1]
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
    raw_im = prefixes[labels] + body_im
    prompts = dict(
        inf_mis=format_condition_prompt(raw_im, "C3_chat_full", sys_prompt=sys_prompt),
    )
    if role == "discovery":
        body_iv = trust_question(
            subject, labels, tables, order, observed, target, trusted, trusted,
            "inferred", "valid_cue", "answer", cue_last,
        )
        raw_iv = prefixes[labels] + body_iv
        prompts["inf_val"] = format_condition_prompt(raw_iv, "C3_chat_full", sys_prompt=sys_prompt)

    return dict(
        subject=subject,
        subject_id=sid,
        subject_index=idx_in_split,
        role=role,
        target_code=target,
        trusted_is_first=int(trusted == order[0]),
        options=options,
        gold_idx=options.index(gold),
        draft_idx=options.index(draft_val),
        prompts=prompts,
    )


def build_plan(
    n_disc_subj=N_DISC_SUBJ,
    n_conf_subj=N_CONF_SUBJ,
    disc_subject_start=DISC_SUBJECT_START,
    conf_subject_start=CONF_SUBJECT_START,
    sys_prompt=SYS_PROMPT,
):
    """Build Stage 31I plan for Qwen2.5-3B-Instruct [chat] full-sequence Q/K/V/KV mediation."""
    check(n_disc_subj >= 2 and n_disc_subj % 2 == 0, f"n_disc_subj must be even >=2, got {n_disc_subj}")
    check(n_conf_subj >= 2 and n_conf_subj % 2 == 0, f"n_conf_subj must be even >=2, got {n_conf_subj}")

    prefixes = {
        labels: trust_examples(labels, "inferred", "answer")
        for labels in (("X", "Y"), ("J", "K"))
    }

    cases = []
    for i in range(n_disc_subj):
        cases.append(_make_subject_case(disc_subject_start + i, i, "discovery", prefixes, sys_prompt=sys_prompt))
    for i in range(n_conf_subj):
        cases.append(_make_subject_case(conf_subject_start + i, i, "confirmatory", prefixes, sys_prompt=sys_prompt))

    disc_ids = {c["subject_id"] for c in cases[:n_disc_subj]}
    conf_ids = {c["subject_id"] for c in cases[n_disc_subj:]}
    check(disc_ids.isdisjoint(conf_ids), "Discovery and confirmatory subject IDs must be disjoint")

    return dict(
        stage=(
            "31I All-Position Full-Sequence Q/K/V/KV Mediation Dissection "
            "on Qwen/Qwen2.5-3B-Instruct [chat] (Qwen2 GQA, B29..B36 Exact Replay, use_cache=False)"
        ),
        model_id=MODEL_ID,
        prompt_format="C3_chat_full",
        sys_prompt=sys_prompt,
        pool=list(POOL6),
        beta=BETA,
        b_dial1=B_DIAL1,
        b_dial2=B_DIAL2,
        n_layers=N_LAYERS,
        n_heads=N_HEADS,
        n_kv_heads=N_KV_HEADS,
        head_dim=HEAD_DIM,
        top_k=TOP_K,
        rand8_seed=RAND8_SEED,
        disc_subject_range=[disc_subject_start, disc_subject_start + n_disc_subj - 1],
        conf_subject_range=[conf_subject_start, conf_subject_start + n_conf_subj - 1],
        discovery_subjects=n_disc_subj,
        confirmatory_subjects=n_conf_subj,
        discovery_cases=n_disc_subj,
        confirmatory_cases=n_conf_subj,
        regimes=list(REGIMES),
        conditions=list(CONDITIONS),
        cases=cases,
    )


def prepare(root=ROOT):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    plan = build_plan()
    freeze(root / "plan.json", plan)
    n_prompts = 2 * plan["discovery_cases"] + plan["confirmatory_cases"]
    print(
        f"Prepared Stage 31I bundle at {root} "
        f"(model={plan['model_id']}, format={plan['prompt_format']}, "
        f"disc={plan['discovery_cases']} [{plan['disc_subject_range'][0]}..{plan['disc_subject_range'][1]}], "
        f"conf={plan['confirmatory_cases']} [{plan['conf_subject_range'][0]}..{plan['conf_subject_range'][1]}], "
        f"{n_prompts} unique prompts | B{plan['b_dial1']}->B{plan['b_dial2']}, Top-{plan['top_k']} in B{plan['b_dial2']+1}..B{plan['n_layers']})"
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

    remote = "/content/phase31-31i"
    try:
        mk = ROOT / "colab_mkdir.py"
        mk.write_text(f"import pathlib\npathlib.Path({remote!r}).mkdir(exist_ok=True)\n", encoding="utf8")
        require("colab", "exec", "-s", session, "-f", str(mk), "--timeout", "45")
        require("colab", "upload", "-s", session, str(ROOT / "plan.json"), f"{remote}/plan.json")
        script_path = Path(__file__).with_name("qkv_qwen_31i_gpu.py")
        require("colab", "upload", "-s", session, str(script_path), f"{remote}/run_31i.py")

        launcher = f"""import os, sys, subprocess
from pathlib import Path
root = Path({remote!r})
pid = root / 'pid'
if pid.exists():
    print('Already launched', pid.read_text())
else:
    cmd = [sys.executable, '-u', '-c',
           "import subprocess,sys; from pathlib import Path; "
           "s=subprocess.call([sys.executable,'-u','{remote}/run_31i.py']); "
           "Path('{remote}/exit-code').write_text(str(s)); sys.exit(s)"]
    with (root / 'run.log').open('ab', buffering=0) as log:
        job = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                               env={{**os.environ, 'PYTHONUNBUFFERED': '1', 'PHASE31I_ROOT': {remote!r}}})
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
                    if any(w in s for w in ("Verified ", "Fetching", "Loaded", "Locked ", "Phase ", "Progress ", "Traceback", "Error:"))
                ]
                if lines and lines[-1] != last_line:
                    last_line = lines[-1]
                    print("31i", last_line, flush=True)
            if st == 0 and marker.is_file():
                ev = marker.read_text().strip()
                check(ev == "0", f"Stage 31I failed with exit {ev}; inspect {log}")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Build and freeze outputs/phase31/31i/plan.json")
    parser.add_argument("--run", action="store_true", help="Run Stage 31I on Colab GPU")
    parser.add_argument("--report", action="store_true", help="Generate report.md, summary.json, figure, SHA256SUMS")
    parser.add_argument("--all", action="store_true", help="Run prepare -> run -> report")
    parser.add_argument("--gpu", default="T4", choices=["T4", "L4", "A100"])
    parser.add_argument("--session", default=SESSION)
    args = parser.parse_args()

    if not any((args.prepare, args.run, args.report, args.all)):
        parser.error("Specify at least one of --prepare, --run, --report, or --all")

    if args.prepare or args.all:
        prepare()
    if args.run or args.all:
        run_colab(gpu=args.gpu, session=args.session)
    if args.report or args.all:
        from .qkv_qwen_31i_report import analyze
        analyze()


if __name__ == "__main__":
    main()
