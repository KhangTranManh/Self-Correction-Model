"""Stage 30C driver: 2D Dial Phase Diagram (g x beta), Continuous Gate/Selector Sweep,
Physical Two-Layer Opposite-Phase Grid (alpha_B22 x beta_B28), Dead-Zone Distribution Breakdown,
and Corner Free-Generation Sanity Check on Qwen/Qwen2.5-3B-Instruct [chat].

Builds a fresh, strictly disjoint POOL6 ChatML dataset (subject IDs 304000..304027, zero overlap
with Stages 29G, 30A, and 30B):
  - 24 discovery cases (12 subjects x 2 trusted directions)
  - 32 unopened confirmatory cases (16 subjects x 2 trusted directions)
  - 4 arms: `inf_mis`, `inf_val`, `noa_mis`, `unm_wrong_code`

CLI:
  python -m phase30.phase_grid_30c prepare
  python -m phase30.phase_grid_30c run --gpu T4 --session phase30-30c-gpu
"""
import argparse
from pathlib import Path
from random import Random
import time

from phase24.prepare import check
from phase25.prepare import freeze
from phase26.run_source_trust import question as trust_question
from phase28.colab_run import call, require

ROOT = Path("outputs/phase30/30c")
DEFAULT_SESSION = "phase30-30c-gpu"
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
POOL6 = ("red", "blue", "green", "yellow", "orange", "purple")

SUBJECT_START = 304000
N_DISC_SUBJ = 12  # 24 discovery cases (12 subjects x 2 trusted directions)
N_CONF_SUBJ = 16  # 32 unopened confirmatory cases (16 subjects x 2 trusted directions)

ARMS = ("inf_mis", "inf_val", "noa_mis", "unm_wrong_code")
B_DIAL1 = 22
B_DIAL2 = 28

G_GRID = (-1.0, -0.5, 0.0, 0.5, 1.0)
G_FINE = (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0)
ALPHA1_GRID = (-1.0, -0.5, 0.0, 0.5, 1.0)
BETA_GRID = (-1.5, -0.75, 0.0, 0.75, 1.5)
FINE_CUT_BETA = 1.5

INF_MIS_GEN_CORNERS = (
    (0.0, 0.0),
    (1.0, 1.5),
    (1.0, -1.5),
    (-1.0, 1.5),
    (-1.0, -1.5),
)
NOA_MIS_GEN_BETAS = (-1.5, 0.0, 1.5)
GEN_MAX_NEW_TOKENS = 8


def build_chat_fewshot(labels):
    """Build multi-turn few-shot ChatML messages matching Stage 29G [chat] 1:1."""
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
            f"example {k + 1}",
            labels,
            tables,
            order,
            "D",
            "E",
            trusted,
            draft,
            "inferred",
            cond,
            "answer",
            k % 2 == 0,
        )
        msgs.append(dict(role="user", content=body))
        msgs.append(dict(role="assistant", content=f"Color for code E: {tables[trusted][1]}."))
    return msgs


def build_plan(n_disc_subj=N_DISC_SUBJ, n_conf_subj=N_CONF_SUBJ, subject_start=SUBJECT_START):
    """Build strictly disjoint balanced POOL6 ChatML dataset for Stage 30C."""
    chat_fewshots = {
        labels: build_chat_fewshot(labels)
        for labels in (("X", "Y"), ("J", "K"))
    }
    cases = []
    seen_bodies = set()
    total_subj = n_disc_subj + n_conf_subj

    for i in range(total_subj):
        sid = subject_start + i
        rng = Random(sid)
        # Perfectly balanced 50/50 across labels, order, and cue_last in both 12-subj disc and 16-subj conf
        labels = ("X", "Y") if i % 2 == 0 else ("J", "K")
        order = labels if (i // 2) % 2 == 0 else labels[::-1]
        cue_last = ((i % 4) in (0, 3)) ^ ((i // 4) % 2 == 1)
        observed, target = rng.sample(list("ABCD"), 2)
        c0, c1, c2, c3 = rng.sample(POOL6, 4)
        tables = {labels[0]: [c0, c1], labels[1]: [c2, c3]}
        subject = f"audit packet {sid}"
        role = "discovery" if i < n_disc_subj else "confirmatory"

        for dir_idx, trusted in enumerate(labels):
            draft = next(lbl for lbl in labels if lbl != trusted)
            gold_word = tables[trusted][1]
            draft_word = tables[draft][1]
            first_table_word = tables[order[0]][1]
            second_table_word = tables[order[1]][1]
            extras = [c for c in POOL6 if c not in (gold_word, draft_word)]
            options = [gold_word, draft_word] + rng.sample(extras, 2)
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
            body_unm_wc = body_inf.replace(
                f"the observed color for code {observed} is {tables[trusted][0]}.",
                f"the observed color for code {observed} is {tables[trusted][1]}.",
            )
            check(body_unm_wc != body_inf, "unm_wrong_code trap replace")

            bodies = dict(
                inf_mis=body_inf,
                inf_val=body_val,
                noa_mis=body_noa,
                unm_wrong_code=body_unm_wc,
            )
            chat_turns = {}
            for arm in ARMS:
                chat_turns[arm] = [*chat_fewshots[labels], dict(role="user", content=bodies[arm])]
                seen_bodies.add((sid, dir_idx, arm, bodies[arm]))

            cases.append(dict(
                case_id=f"grid30c_{sid}_{dir_idx}",
                subject=subject,
                subject_id=sid,
                subject_idx=i,
                dir_idx=dir_idx,
                role=role,
                labels=list(labels),
                order=list(order),
                cue_last=bool(cue_last),
                obs_code=observed,
                target_code=target,
                tables=tables,
                trusted_tbl=trusted,
                draft_tbl=draft,
                assistant_prefix=f"Color for code {target}:",
                trusted_is_first=int(trusted == order[0]),
                options=options,
                first_table_word=first_table_word,
                second_table_word=second_table_word,
                first_table_idx=options.index(first_table_word),
                second_table_idx=options.index(second_table_word),
                trusted_word=gold_word,
                draft_word=draft_word,
                gold_word=dict(
                    inf_mis=gold_word,
                    inf_val=gold_word,
                    noa_mis=draft_word,
                    unm_wrong_code=draft_word,
                ),
                alt_word=dict(
                    inf_mis=draft_word,
                    inf_val=draft_word,
                    noa_mis=gold_word,
                    unm_wrong_code=gold_word,
                ),
                gold_idx=dict(
                    inf_mis=options.index(gold_word),
                    inf_val=options.index(gold_word),
                    noa_mis=options.index(draft_word),
                    unm_wrong_code=options.index(draft_word),
                ),
                alt_idx=dict(
                    inf_mis=options.index(draft_word),
                    inf_val=options.index(draft_word),
                    noa_mis=options.index(gold_word),
                    unm_wrong_code=options.index(gold_word),
                ),
                draft_idx=options.index(draft_word),
                chat_turns=chat_turns,
            ))

    check(len(cases) == 2 * total_subj, "30c case count")
    check(len(seen_bodies) == len(ARMS) * len(cases), "30c unique prompts")

    return dict(
        stage=(
            "30C 2D Dial Phase Diagram (g x beta), Physical Opposite-Phase Grid (alpha_B22 x beta_B28), "
            "Dead-Zone Distribution Breakdown, & Corner Generation on Qwen/Qwen2.5-3B-Instruct [chat]"
        ),
        model_id=MODEL_ID,
        format="chat",
        pool=list(POOL6),
        arms=list(ARMS),
        subject_range=[subject_start, subject_start + total_subj - 1],
        discovery_cases=2 * n_disc_subj,
        confirmatory_cases=2 * n_conf_subj,
        b_dial1=B_DIAL1,
        b_dial2=B_DIAL2,
        g_grid=list(G_GRID),
        g_fine=list(G_FINE),
        fine_cut_beta=FINE_CUT_BETA,
        alpha1_grid=list(ALPHA1_GRID),
        beta_grid=list(BETA_GRID),
        inf_mis_gen_corners=[list(p) for p in INF_MIS_GEN_CORNERS],
        noa_mis_gen_betas=list(NOA_MIS_GEN_BETAS),
        gen_max_new_tokens=GEN_MAX_NEW_TOKENS,
        cases=cases,
    )


def prepare(root=ROOT):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    plan = build_plan()
    freeze(root / "plan.json", plan)
    print(
        f"Prepared Stage 30C bundle at {root} "
        f"(model={plan['model_id']} [chat], {plan['discovery_cases']} disc / "
        f"{plan['confirmatory_cases']} conf cases x {len(plan['arms'])} arms, "
        f"subjects={plan['subject_range'][0]}..{plan['subject_range'][1]}, "
        f"B_dial1=B{plan['b_dial1']}, B_dial2=B{plan['b_dial2']})"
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

    remote = "/content/phase30-30c"
    try:
        mk = ROOT / "colab_mkdir.py"
        mk.write_text(f"import pathlib\npathlib.Path({remote!r}).mkdir(exist_ok=True)\n", encoding="utf8")
        require("colab", "exec", "-s", session, "-f", str(mk), "--timeout", "45")
        require("colab", "upload", "-s", session, str(ROOT / "plan.json"), f"{remote}/plan.json")
        script_path = Path(__file__).with_name("phase_grid_30c_gpu.py")
        require("colab", "upload", "-s", session, str(script_path), f"{remote}/run_30c.py")

        launcher = f"""import os, sys, subprocess
from pathlib import Path
root = Path({remote!r})
pid = root / 'pid'
if pid.exists():
    print('Already launched', pid.read_text())
else:
    cmd = [sys.executable, '-u', '-c',
           "import subprocess,sys; from pathlib import Path; "
           "s=subprocess.call([sys.executable,'-u','{remote}/run_30c.py']); "
           "Path('{remote}/exit-code').write_text(str(s)); sys.exit(s)"]
    with (root / 'run.log').open('ab', buffering=0) as log:
        job = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                               env={{**os.environ, 'PYTHONUNBUFFERED': '1', 'PHASE30C_ROOT': {remote!r}}})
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
                    if any(w in s for w in ("Verified ", "Fetching", "Loaded", "Locked ", "Exp ", "Traceback", "Error:"))
                ]
                if lines and lines[-1] != last_line:
                    last_line = lines[-1]
                    print("30c", last_line, flush=True)
            if st == 0 and marker.is_file():
                ev = marker.read_text().strip()
                check(ev == "0", f"Stage 30C failed with exit {ev}; inspect {log}")
                break
            time.sleep(20)

        raw = ROOT / "raw"
        raw.mkdir(exist_ok=True)
        for name in ("runtime.json", "results.json", "gen-samples.json"):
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
