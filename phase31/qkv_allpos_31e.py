"""Stage 31E driver: All-Position Full-Sequence Q / K / V / KV Mediation Test on
EleutherAI/pythia-6.9b (revision="step143000").

Fixes Stage 31C's 1-token KV-cache limitation: in 31C, steering `+1.5 * v_B14`
was applied ONLY at the final token while prefix K/V were frozen in the KV cache,
restricting K_last/V_last to the single (last -> last) self-attention entry.
Stage 31E performs 100% exact full-sequence replay from B15..B32 (use_cache=False)
across three steering regimes:
  - R1_last_token : add s * 1.5 * v_B14 at final token [-1] only (replicates 31C)
  - R2_all_pos    : add s * 1.5 * v_B14 at ALL token positions [0..T-1]
  - R3_query_span : add s * 1.5 * v_B14 on the final "Item:" query span [q_start..T-1]

Builds a fresh, strictly disjoint confound-free POOL6 dataset (subject IDs
315000..315043, zero overlap with Stages 29I/30B/30C/30D/31C):
  - 24 discovery cases (12 subjects x 2 trusted orders, arms: inf_mis, inf_val)
    -> locks Selector (B12) and v_B14 (B14) strictly on discovery
  - 64 unopened confirmatory inf_mis cases (32 paired subjects x 2 trusted orders)
  - Locked Pythia Top-7 downstream heads from Stage 28D and disjoint Rand-7 control
    heads (identical to Stage 31C).

CLI:
  python -m phase31.qkv_allpos_31e prepare
  python -m phase31.qkv_allpos_31e run --gpu T4 --session phase31-31e-gpu
"""
import argparse
from pathlib import Path
from random import Random
import time

from phase24.prepare import check, read, verify_sums
from phase25.prepare import freeze
from phase26.run_source_trust import examples as trust_examples, question as trust_question
from phase28.colab_run import call, require
from phase28.trust_pass import ROOT as ROOT_28D
from phase29.two_dial_29c import POOL6
from .qkv_mediation_31c import (
    BETA,
    EXPECTED_PYTHIA_TOP7,
    PYTHIA_B_DIAL1,
    PYTHIA_B_DIAL2,
    PYTHIA_COMMIT,
    PYTHIA_MODEL_ID,
    PYTHIA_N_HEADS,
    PYTHIA_N_LAYERS,
    PYTHIA_RAND7_SEED,
    PYTHIA_REVISION,
    head_name,
)

ROOT = Path("outputs/phase31/31e")
SESSION = "phase31-31e-gpu"

SUBJECT_START = 315000
N_DISC_SUBJ = 12   # 24 discovery cases (12 subjects x 2 trusted directions)
N_CONF_SUBJ = 32   # 64 unopened confirmatory cases (32 paired subjects x 2 trusted directions)


def load_locked_pythia_heads(root_28d=ROOT_28D):
    """Read locked Pythia Top-7 downstream heads from Stage 28D and construct the
    same deterministic disjoint Rand-7 downstream control set used in Stage 31C."""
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

    return dict(
        pythia_top7_names=pythia_top7_names,
        pythia_top7_coords=[[b, h] for b, h in pythia_down7_coords],
        pythia_rand7_names=pythia_rand7_names,
        pythia_rand7_coords=[[b, h] for b, h in pythia_rand7_coords],
    )


def build_plan(n_disc_subj=N_DISC_SUBJ, n_conf_subj=N_CONF_SUBJ, subject_start=SUBJECT_START,
               root_28d=ROOT_28D):
    """Build Stage 31E plan for Pythia-6.9B full-sequence all-position Q/K/V/KV mediation."""
    heads = load_locked_pythia_heads(root_28d=root_28d)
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
            "31E All-Position Full-Sequence Q/K/V/KV Mediation Dissection "
            "on Pythia-6.9B (step 143k, B15..B32 Exact Replay)"
        ),
        pool=list(POOL6),
        beta=BETA,
        subject_range=[subject_start, subject_start + n_disc_subj + n_conf_subj - 1],
        discovery_subjects=n_disc_subj,
        confirmatory_subjects=n_conf_subj,
        discovery_cases=2 * n_disc_subj,
        confirmatory_cases=2 * n_conf_subj,
        regimes=["R1_last_token", "R2_all_pos", "R3_query_span"],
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
        cases=cases,
    )


def prepare(root=ROOT):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    parent_28d = verify_sums(ROOT_28D)
    plan = build_plan()
    plan["parent_28d_sha256"] = parent_28d
    freeze(root / "plan.json", plan)
    n_prompts = 2 * plan["discovery_cases"] + plan["confirmatory_cases"]
    print(
        f"Prepared Stage 31E bundle at {root} "
        f"(disc={plan['discovery_cases']} [{plan['discovery_subjects']} subj x 2], "
        f"conf={plan['confirmatory_cases']} [{plan['confirmatory_subjects']} subj x 2], "
        f"subjects={plan['subject_range'][0]}..{plan['subject_range'][1]}, "
        f"{n_prompts} unique prompts | "
        f"Pythia Top-7={','.join(plan['pythia']['top_heads'])} | "
        f"Rand-7={','.join(plan['pythia']['rand_heads'])})"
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

    remote = "/content/phase31-31e"
    try:
        mk = ROOT / "colab_mkdir.py"
        mk.write_text(f"import pathlib\npathlib.Path({remote!r}).mkdir(exist_ok=True)\n", encoding="utf8")
        require("colab", "exec", "-s", session, "-f", str(mk), "--timeout", "45")
        require("colab", "upload", "-s", session, str(ROOT / "plan.json"), f"{remote}/plan.json")
        script_path = Path(__file__).with_name("qkv_allpos_31e_gpu.py")
        require("colab", "upload", "-s", session, str(script_path), f"{remote}/run_31e.py")

        launcher = f"""import os, sys, subprocess
from pathlib import Path
root = Path({remote!r})
pid = root / 'pid'
if pid.exists():
    print('Already launched', pid.read_text())
else:
    cmd = [sys.executable, '-u', '-c',
           "import subprocess,sys; from pathlib import Path; "
           "s=subprocess.call([sys.executable,'-u','{remote}/run_31e.py']); "
           "Path('{remote}/exit-code').write_text(str(s)); sys.exit(s)"]
    with (root / 'run.log').open('ab', buffering=0) as log:
        job = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                               env={{**os.environ, 'PYTHONUNBUFFERED': '1', 'PHASE31E_ROOT': {remote!r}}})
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
                    print("31e", last_line, flush=True)
            if st == 0 and marker.is_file():
                ev = marker.read_text().strip()
                check(ev == "0", f"Stage 31E failed with exit {ev}; inspect {log}")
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
