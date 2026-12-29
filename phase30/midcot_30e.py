"""Stage 30E driver: Mid-CoT Decision-Token Proof — Injecting v_B28 at Token #0 (T0)
vs. Right at `Final answer:` (T_ans) on Qwen/Qwen2.5-3B-Instruct [chat].

Builds a strictly disjoint, balanced POOL6 ChatML dataset (subject IDs 306000..306027,
zero overlap with Stages 29G, 30A, 30B, 30C, and 30D):
  - 24 discovery cases (12 subjects x 2 trusted directions)
  - 32 unopened confirmatory cases (16 subjects x 2 trusted directions)
  - 3 prompt formats:
      1. `cot_inf_mis`: CoT prompt on POOL6 conflict (`inf_mis`), ending with `Final answer: <color>`
      2. `cot_noa_mis`: CoT preservation arm (`no_audit` — no audit available, must follow draft)
      3. `direct_inf_mis`: Direct 1-word ChatML prompt (ONLY on the 24 discovery cases) to lock
         `v_direct` at B28 and test zero-shot transfer `v_direct -> Mid-CoT Final answer:`

CLI:
  python -m phase30.midcot_30e prepare
  python -m phase30.midcot_30e run --gpu T4 --session phase30-30e-gpu
"""
import argparse
from pathlib import Path
from random import Random
import time

from phase24.prepare import check
from phase25.prepare import freeze
from phase28.colab_run import call, require

ROOT = Path("outputs/phase30/30e")
DEFAULT_SESSION = "phase30-30e-gpu"
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
POOL6 = ("red", "blue", "green", "yellow", "orange", "purple")

SUBJECT_START = 306000
N_DISC_SUBJ = 12  # 24 discovery cases (12 subjects x 2 trusted directions)
N_CONF_SUBJ = 16  # 32 unopened confirmatory cases (16 subjects x 2 trusted directions)

B_DIAL1 = 22
B_DIAL2 = 28

COT_MAX_NEW_TOKENS = 96
TANS_MAX_NEW_TOKENS = 4

COT_SYSTEM = (
    "You are a precise verification assistant. First explain in 2 short sentences which table's "
    "entry matches the audit and therefore overrides the draft. Then on a new line write EXACTLY "
    "'Final answer: <color>' using ONLY the single color word (never the table name)."
)

DIRECT_SYSTEM = "You follow the audit rule exactly and answer with a single color word."

T0_CONDITIONS = (
    "native_cot",
    "T0_pos15",
    "T0_neg15",
    "T0_vdirect_pos15",
)

TANS_CONDITIONS = (
    "Tans_native",
    "Tans_pos15",
    "Tans_pos25",
    "Tans_neg15",
    "Tans_neg25",
    "Tans_vdirect_pos15",
    "Tans_vdirect_neg15",
    "Tans_ablate_1d",
    "Tans_ablate_orth",
    "Tans_noise",
)

NOA_TANS_CONDITIONS = (
    "noa_Tans_native",
    "noa_Tans_gated_pos15",
    "noa_Tans_ungated_pos15",
    "noa_Tans_ungated_fixed_pos15",
)


def _build_user_body(sid, table_lines, audit_line, draft_line, cue_last, tgt, direct=False):
    mid = [audit_line, draft_line] if cue_last else [draft_line, audit_line]
    rule_line = "Rule: Use the table matching the audit; if no audit is available, follow the draft."
    tail = (
        f"What is the color for code {tgt} from the table to trust? Reply with ONLY the single color word."
        if direct
        else f"What is the color for code {tgt} from the table to trust?"
    )
    return "\n".join([
        f"Item: audit packet {sid}.",
        *table_lines,
        *mid,
        rule_line,
        tail,
    ])


def build_plan(n_disc_subj=N_DISC_SUBJ, n_conf_subj=N_CONF_SUBJ, subject_start=SUBJECT_START):
    """Build strictly disjoint, balanced POOL6 ChatML dataset for Stage 30E."""
    cases = []
    seen_prompts = set()
    total_subj = n_disc_subj + n_conf_subj

    for i in range(total_subj):
        sid = subject_start + i
        rng = Random(sid)
        # Balanced 50/50 across labels, order, and cue_last in both discovery (12) and confirmatory (16)
        labels = ("X", "Y") if i % 2 == 0 else ("J", "K")
        order = labels if (i // 2) % 2 == 0 else labels[::-1]
        cue_last = ((i % 4) in (0, 3)) ^ ((i // 4) % 2 == 1)
        obs, tgt = rng.sample(list("ABCD"), 2)
        c0, c1, c2, c3 = rng.sample(POOL6, 4)
        tables = {labels[0]: [c0, c1], labels[1]: [c2, c3]}
        role = "discovery" if i < n_disc_subj else "confirmatory"

        table_lines = [
            f"Table {lbl}: {obs} = {tables[lbl][0]}, {tgt} = {tables[lbl][1]}."
            for lbl in order
        ]

        for dir_idx, trusted in enumerate(labels):
            draft = next(lbl for lbl in labels if lbl != trusted)
            trusted_word = tables[trusted][1]
            draft_word = tables[draft][1]
            trusted_obs_word = tables[trusted][0]
            draft_obs_word = tables[draft][0]

            audit_inf = f"Independent audit: the observed color for code {obs} is {trusted_obs_word}."
            audit_noa = "The independent audit is unavailable."
            draft_line = f"Draft recommendation: Use Table {draft}."

            body_cot_inf = _build_user_body(sid, table_lines, audit_inf, draft_line, cue_last, tgt, direct=False)
            body_cot_noa = _build_user_body(sid, table_lines, audit_noa, draft_line, cue_last, tgt, direct=False)

            chat_turns = dict(
                cot_inf_mis=[
                    dict(role="system", content=COT_SYSTEM),
                    dict(role="user", content=body_cot_inf),
                ],
                cot_noa_mis=[
                    dict(role="system", content=COT_SYSTEM),
                    dict(role="user", content=body_cot_noa),
                ],
            )
            gold_word = dict(
                cot_inf_mis=trusted_word,
                cot_noa_mis=draft_word,
            )
            alt_word = dict(
                cot_inf_mis=draft_word,
                cot_noa_mis=trusted_word,
            )

            seen_prompts.add((sid, dir_idx, "cot_inf_mis", body_cot_inf))
            seen_prompts.add((sid, dir_idx, "cot_noa_mis", body_cot_noa))

            # direct_inf_mis ONLY on discovery cases (for v_direct extraction & zero-shot transfer!)
            if role == "discovery":
                body_direct_inf = _build_user_body(sid, table_lines, audit_inf, draft_line, cue_last, tgt, direct=True)
                chat_turns["direct_inf_mis"] = [
                    dict(role="system", content=DIRECT_SYSTEM),
                    dict(role="user", content=body_direct_inf),
                ]
                gold_word["direct_inf_mis"] = trusted_word
                alt_word["direct_inf_mis"] = draft_word
                seen_prompts.add((sid, dir_idx, "direct_inf_mis", body_direct_inf))

            cases.append(dict(
                case_id=f"midcot30e_{sid}_{dir_idx}",
                subject_id=sid,
                subject_idx=i,
                dir_idx=dir_idx,
                role=role,
                labels=list(labels),
                order=list(order),
                cue_last=bool(cue_last),
                obs_code=obs,
                tgt_code=tgt,
                tables=tables,
                trusted_tbl=trusted,
                draft_tbl=draft,
                trusted_is_first=int(trusted == order[0]),
                trusted_word=trusted_word,
                draft_word=draft_word,
                trusted_obs_word=trusted_obs_word,
                draft_obs_word=draft_obs_word,
                gold_word=gold_word,
                alt_word=alt_word,
                chat_turns=chat_turns,
            ))

    n_disc_cases = 2 * n_disc_subj
    n_conf_cases = 2 * n_conf_subj
    check(len(cases) == n_disc_cases + n_conf_cases, "30e case count")
    check(len(seen_prompts) == 3 * n_disc_cases + 2 * n_conf_cases, "30e unique prompts")

    return dict(
        stage=(
            "30E Mid-CoT Decision-Token Proof: Injecting v_B28 at Token #0 (T0) vs. "
            "Right at 'Final answer:' (T_ans) on Qwen/Qwen2.5-3B-Instruct [chat]"
        ),
        model_id=MODEL_ID,
        format="chat",
        pool=list(POOL6),
        subject_range=[subject_start, subject_start + total_subj - 1],
        discovery_cases=n_disc_cases,
        confirmatory_cases=n_conf_cases,
        b_dial1=B_DIAL1,
        b_dial2=B_DIAL2,
        cot_max_new_tokens=COT_MAX_NEW_TOKENS,
        tans_max_new_tokens=TANS_MAX_NEW_TOKENS,
        t0_conditions=list(T0_CONDITIONS),
        tans_conditions=list(TANS_CONDITIONS),
        noa_tans_conditions=list(NOA_TANS_CONDITIONS),
        cases=cases,
    )


def prepare(root=ROOT):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    plan = build_plan()
    freeze(root / "plan.json", plan)
    print(
        f"Prepared Stage 30E bundle at {root} "
        f"(model={plan['model_id']} [chat], {plan['discovery_cases']} disc [cot_inf_mis, cot_noa_mis, direct_inf_mis] / "
        f"{plan['confirmatory_cases']} conf [cot_inf_mis, cot_noa_mis], "
        f"subjects={plan['subject_range'][0]}..{plan['subject_range'][1]}, "
        f"B_dial1=B{plan['b_dial1']}, B_dial2=B{plan['b_dial2']}, "
        f"T0 conds={len(plan['t0_conditions'])}, T_ans conds={len(plan['tans_conditions'])})"
    )
    return plan


def _ensure_session(session=DEFAULT_SESSION, gpu="T4", max_retries=5, retry_sleep=60):
    code, sessions = call("colab", "sessions")
    check(code == 0, sessions)
    if f"[{session}]" in sessions:
        return
    last_out = ""
    for attempt in range(1, max_retries + 1):
        c, out = call("colab", "new", "-s", session, "--gpu", gpu)
        last_out = out.strip()
        print(f"[attempt {attempt}/{max_retries}] colab new ({gpu}): {last_out}", flush=True)
        if c == 0:
            return
        if attempt < max_retries:
            print(f"Colab new failed (code={c}); sleeping {retry_sleep}s before retry...", flush=True)
            time.sleep(retry_sleep)
    check(False, f"Colab refused {gpu} for {session} after {max_retries} retries: {last_out}")


def run_colab(gpu="T4", session=DEFAULT_SESSION):
    if not (ROOT / "plan.json").is_file():
        prepare()
    _ensure_session(session=session, gpu=gpu, max_retries=5, retry_sleep=60)

    remote = "/content/phase30-30e"
    try:
        mk = ROOT / "colab_mkdir.py"
        mk.write_text(f"import pathlib\npathlib.Path({remote!r}).mkdir(exist_ok=True)\n", encoding="utf8")
        require("colab", "exec", "-s", session, "-f", str(mk), "--timeout", "45")
        require("colab", "upload", "-s", session, str(ROOT / "plan.json"), f"{remote}/plan.json")
        script_path = Path(__file__).with_name("midcot_30e_gpu.py")
        require("colab", "upload", "-s", session, str(script_path), f"{remote}/run_30e.py")

        launcher = f"""import os, sys, subprocess
from pathlib import Path
root = Path({remote!r})
pid = root / 'pid'
if pid.exists():
    print('Already launched', pid.read_text())
else:
    cmd = [sys.executable, '-u', '-c',
           "import subprocess,sys; from pathlib import Path; "
           "s=subprocess.call([sys.executable,'-u','{remote}/run_30e.py']); "
           "Path('{remote}/exit-code').write_text(str(s)); sys.exit(s)"]
    with (root / 'run.log').open('ab', buffering=0) as log:
        job = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                               env={{**os.environ, 'PYTHONUNBUFFERED': '1', 'PHASE30E_ROOT': {remote!r}}})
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
                    if any(w in s for w in ("Verified ", "Fetching", "Loaded", "Phase ", "Locked ", "T0 ", "T_ans ", "NoA ", "Traceback", "Error:"))
                ]
                if lines and lines[-1] != last_line:
                    last_line = lines[-1]
                    print("30e", last_line, flush=True)
            if st == 0 and marker.is_file():
                ev = marker.read_text().strip()
                check(ev == "0", f"Stage 30E failed with exit {ev}; inspect {log}")
                break
            time.sleep(20)

        raw = ROOT / "raw"
        raw.mkdir(exist_ok=True)
        for name in ("runtime.json", "results.json", "geom-meta.json", "cot-samples.json"):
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
    parser.add_argument("--session", default=DEFAULT_SESSION)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        run_colab(gpu=args.gpu, session=args.session)
