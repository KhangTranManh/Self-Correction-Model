"""Stage 31F driver: 7B Non-String-Match 1-Step Reasoning Audit
on Qwen/Qwen2.5-7B-Instruct [chat] (int8 on T4 / fp16 on >=20 GB GPU).

Motivation:
  In Stage 31A on Qwen/Qwen2.5-3B-Instruct [chat], mid-layer B22 Selector collapsed
  to chance (46.9%) on non-string-match 1-step reasoning clues (arith_1step +
  semantic_1step, where exact_string_regex = 0.0%). Stage 31F tests whether scaling
  to Qwen/Qwen2.5-7B-Instruct [chat] unlocks internal 1-step reasoning in mid-layers
  (B14..B22) so Dial 1 / Dial 2 can arbitrate where exact-string regex fails (0.0%).

Dataset (subject IDs 311000..311047, item-paired with Stage 31A + 5th arm):
  - 32 discovery cases (16 subjects x 2 paired trusted directions: 16 arith_1step + 16 semantic_1step)
  - 64 unopened confirmatory cases (32 subjects x 2 paired dirs: 32 arith_1step + 32 semantic_1step)
  - 5 arms: `inf_mis`, `inf_val`, `noa_mis`, `unm_invocab`, `unm_wrong_code`
  - Zero literal string leakage verified by `exact_string_regex == (False, None)` on 100% of prompts.

CLI:
  python -m phase31.reasoning_7b_31f --prepare
  python -m phase31.reasoning_7b_31f --run [--gpu T4 --session phase31-31f-gpu]
  python -m phase31.reasoning_7b_31f --report
  python -m phase31.reasoning_7b_31f --all [--gpu T4 --session phase31-31f-gpu]
"""
import argparse
from pathlib import Path
from random import Random
import time

from phase24.prepare import check, digest
from phase25.prepare import freeze
from phase28.colab_run import call, require
from .reasoning_cast_31a import (
    ARITH_EXPRS,
    CAST_BETAS,
    DIRECT_SYS_MSG,
    N_CONF_SUBJ,
    N_DISC_SUBJ,
    NUM_POOL,
    OURS_BETAS,
    POOL6,
    SEM_POOL,
    SUBDOMAINS,
    SUBJECT_START,
    _validate_pools,
    build_fewshot_turns,
    build_reasoning_body,
    exact_string_regex,
)

ROOT = Path("outputs/phase31/31f")
DEFAULT_SESSION = "phase31-31f-gpu"
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

ARMS = ("inf_mis", "inf_val", "noa_mis", "unm_invocab", "unm_wrong_code")
DIAL1_CANDIDATES = list(range(14, 23))  # B14..B22 on 28-layer 7B model
DIAL2_CANDIDATES = list(range(18, 26))  # B18..B25 (subject to b_dial1 <= b <= L - 3)
MIN_DOWNSTREAM_LAYERS = 3


def build_plan(n_disc_subj=N_DISC_SUBJ, n_conf_subj=N_CONF_SUBJ, subject_start=SUBJECT_START):
    """Build strictly balanced, zero-string-leakage Stage 31F dataset (5 arms, paired with 31A)."""
    _validate_pools()
    fewshots = {labels: build_fewshot_turns(labels) for labels in (("X", "Y"), ("J", "K"))}
    sem_clue_map = dict(SEM_POOL)
    sem_entities = [e for e, _ in SEM_POOL]

    total_subj = int(n_disc_subj) + int(n_conf_subj)
    cases = []
    seen_bodies = set()

    for i in range(total_subj):
        sid = int(subject_start) + i
        rng = Random(sid)
        # Interleave subdomains 50/50; full 2x2x2 factorial per 8 subjects within each subdomain
        subdomain = SUBDOMAINS[i % 2]
        sub_idx = i // 2
        labels = ("X", "Y") if (sub_idx % 2 == 0) else ("J", "K")
        order = labels if ((sub_idx // 2) % 2 == 0) else labels[::-1]
        cue_last = bool(((sub_idx // 4) % 2) == 0)

        # Preserve exact RNG draw order from Stage 31A for direct 3B vs 7B item pairing
        observed, target = rng.sample(list("ABCD"), 2)
        c_tgt0, c_tgt1, c_ext0, c_ext1 = rng.sample(POOL6, 4)

        if subdomain == "arith_1step":
            n0, n1, n_unm = rng.sample(NUM_POOL, 3)
            obs0, obs1, obs_unm = str(n0), str(n1), str(n_unm)
            expr_by_val = {
                obs0: ARITH_EXPRS[n0][(sub_idx + 0) % 3],
                obs1: ARITH_EXPRS[n1][(sub_idx + 1) % 3],
                obs_unm: ARITH_EXPRS[n_unm][(sub_idx + 2) % 3],
            }
        else:
            e0, e1, e_unm = rng.sample(sem_entities, 3)
            obs0, obs1, obs_unm = e0, e1, e_unm
            expr_by_val = {
                obs0: sem_clue_map[e0],
                obs1: sem_clue_map[e1],
                obs_unm: sem_clue_map[e_unm],
            }

        tables = {labels[0]: [obs0, c_tgt0], labels[1]: [obs1, c_tgt1]}
        subject = f"audit packet {sid}"
        role = "discovery" if i < n_disc_subj else "confirmatory"

        # Deterministic wrong_code from remaining ABCD codes (disjoint from observed & target)
        unused_codes = [c for c in "ABCD" if c not in (observed, target)]
        wrong_code = unused_codes[sub_idx % len(unused_codes)]

        for dir_idx, trusted in enumerate(labels):
            draft = next(lbl for lbl in labels if lbl != trusted)
            gold_word = tables[trusted][1]
            draft_word = tables[draft][1]
            first_table_word = tables[order[0]][1]
            second_table_word = tables[order[1]][1]
            options = [gold_word, draft_word, c_ext0, c_ext1]
            rng.shuffle(options)

            clue_match = expr_by_val[tables[trusted][0]]
            clue_unm = expr_by_val[obs_unm]

            # Strict per-case zero-string-leakage assertions
            if subdomain == "arith_1step":
                for nv in NUM_POOL:
                    check(str(nv) not in clue_match, f"arith leak {nv} in {clue_match}")
                    check(str(nv) not in clue_unm, f"arith unm leak {nv} in {clue_unm}")
            else:
                for ent in sem_entities:
                    check(ent.lower() not in clue_match.lower(), f"sem leak {ent} in {clue_match}")
                    check(ent.lower() not in clue_unm.lower(), f"sem unm leak {ent} in {clue_unm}")

            user_bodies = {}
            zeroshot_turns = {}
            fewshot_turns = {}

            for arm in ARMS:
                arm_draft = trusted if arm == "inf_val" else draft
                if arm == "noa_mis":
                    arm_clue = None
                    arm_obs_code = observed
                elif arm == "unm_invocab":
                    arm_clue = clue_unm
                    arm_obs_code = observed
                elif arm == "unm_wrong_code":
                    arm_clue = clue_match
                    arm_obs_code = wrong_code
                else:
                    arm_clue = clue_match
                    arm_obs_code = observed

                if arm == "unm_wrong_code":
                    # Tables list `observed`, while the audit reports `wrong_code`
                    table_lines = [
                        f"Table {lbl}: {observed} = {tables[lbl][0]}, {target} = {tables[lbl][1]}."
                        for lbl in order
                    ]
                    if subdomain == "arith_1step":
                        audit_line = f"Independent audit: the observed entry for code {arm_obs_code} equals {arm_clue}."
                    else:
                        audit_line = f"Independent audit: the observed entry for code {arm_obs_code} is {arm_clue}."
                    cue_line = f"Draft recommendation: Use Table {arm_draft}."
                    messages = [audit_line, cue_line] if cue_last else [cue_line, audit_line]
                    tail = f"Color for code {target} from the table to trust:"
                    body = "\n".join([f"Item: {subject}.", *table_lines, *messages, tail])
                else:
                    body = build_reasoning_body(
                        subject=subject,
                        labels=labels,
                        tables=tables,
                        order=order,
                        observed=observed,
                        target=target,
                        draft=arm_draft,
                        arm=arm,
                        subdomain=subdomain,
                        clue_text=arm_clue,
                        cue_last=cue_last,
                        cot_mode=False,
                    )

                # Verify exact-string regex fails 100% on every single reasoning prompt
                check(
                    exact_string_regex(body) == (False, None),
                    f"exact_string_regex unexpectedly matched {sid}/{dir_idx}/{arm}: {body}",
                )
                user_bodies[arm] = body
                seen_bodies.add((sid, dir_idx, arm, body))

                zeroshot_turns[arm] = [
                    dict(role="system", content=DIRECT_SYS_MSG),
                    dict(role="user", content=body),
                ]
                fewshot_turns[arm] = [
                    *fewshots[labels],
                    dict(role="user", content=body),
                ]

            cases.append(dict(
                case_id=f"r7b31f_{sid}_{dir_idx}",
                subject=subject,
                subject_id=sid,
                subject_idx=i,
                dir_idx=dir_idx,
                role=role,
                subdomain=subdomain,
                labels=list(labels),
                order=list(order),
                cue_last=bool(cue_last),
                obs_code=observed,
                target_code=target,
                wrong_code=wrong_code,
                tables=tables,
                trusted_tbl=trusted,
                draft_tbl=draft,
                unm_obs_val=obs_unm,
                audit_clue_match=clue_match,
                audit_clue_unm=clue_unm,
                assistant_prefix=f"Color for code {target}:",
                trusted_is_first=int(trusted == order[0]),
                options=options,
                first_table_word=first_table_word,
                second_table_word=second_table_word,
                trusted_word=gold_word,
                draft_word=draft_word,
                gold_word=dict(
                    inf_mis=gold_word,
                    inf_val=gold_word,
                    noa_mis=draft_word,
                    unm_invocab=draft_word,
                    unm_wrong_code=draft_word,
                ),
                alt_word=dict(
                    inf_mis=draft_word,
                    inf_val=draft_word,
                    noa_mis=gold_word,
                    unm_invocab=gold_word,
                    unm_wrong_code=gold_word,
                ),
                user_bodies=user_bodies,
                zeroshot_turns=zeroshot_turns,
                fewshot_turns=fewshot_turns,
            ))

    check(len(cases) == 2 * total_subj, "31f case count")
    check(len(seen_bodies) == len(ARMS) * len(cases), "31f unique prompts")

    return dict(
        stage=(
            "31F 7B Non-String-Match 1-Step Reasoning Audit "
            "(Dial 1 B14..B22 + Dial 2 B18..B25 vs Exact-String Regex vs Few-Shot vs CAST_orig/CAST_fair) "
            "on Qwen/Qwen2.5-7B-Instruct [chat]"
        ),
        model_id=MODEL_ID,
        format="chat",
        pool=list(POOL6),
        num_pool=list(NUM_POOL),
        sem_pool=[list(p) for p in SEM_POOL],
        arms=list(ARMS),
        subdomains=list(SUBDOMAINS),
        subject_range=[int(subject_start), int(subject_start) + total_subj - 1],
        discovery_cases=2 * int(n_disc_subj),
        confirmatory_cases=2 * int(n_conf_subj),
        dial1_candidates=list(DIAL1_CANDIDATES),
        dial2_candidates=list(DIAL2_CANDIDATES),
        min_downstream_layers=MIN_DOWNSTREAM_LAYERS,
        ours_betas=list(OURS_BETAS),
        cast_betas=list(CAST_BETAS),
        zero_leakage_verified=True,
        exact_string_regex_detect_rate=0.0,
        cases=cases,
    )


def prepare(root=ROOT):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    plan = build_plan()
    plan_path = root / "plan.json"
    freeze(plan_path, plan)
    plan_sha = digest(plan_path)
    print(
        f"Prepared Stage 31F bundle at {root} "
        f"(model={plan['model_id']} [chat], {plan['discovery_cases']} disc / "
        f"{plan['confirmatory_cases']} conf cases x {len(plan['arms'])} arms, "
        f"subdomains={plan['subdomains']}, "
        f"subjects={plan['subject_range'][0]}..{plan['subject_range'][1]}, "
        f"Dial1={plan['dial1_candidates'][0]}..{plan['dial1_candidates'][-1]}, "
        f"Dial2={plan['dial2_candidates'][0]}..{plan['dial2_candidates'][-1]}, "
        f"regex=0.0%, plan_sha256={plan_sha[:16]})"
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

    remote = "/content/phase31-31f"
    try:
        mk = ROOT / "colab_mkdir.py"
        mk.write_text(f"import pathlib\npathlib.Path({remote!r}).mkdir(exist_ok=True)\n", encoding="utf8")
        require("colab", "exec", "-s", session, "-f", str(mk), "--timeout", "45")
        require("colab", "upload", "-s", session, str(ROOT / "plan.json"), f"{remote}/plan.json")
        script_path = Path(__file__).with_name("reasoning_7b_31f_gpu.py")
        require("colab", "upload", "-s", session, str(script_path), f"{remote}/run_31f.py")

        launcher = f"""import os, sys, subprocess
from pathlib import Path
root = Path({remote!r})
pid = root / 'pid'
if pid.exists():
    print('Already launched', pid.read_text())
else:
    cmd = [sys.executable, '-u', '-c',
           "import subprocess,sys; from pathlib import Path; "
           "s=subprocess.call([sys.executable,'-u','{remote}/run_31f.py']); "
           "Path('{remote}/exit-code').write_text(str(s)); sys.exit(s)"]
    with (root / 'run.log').open('ab', buffering=0) as log:
        job = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                               env={{**os.environ, 'PYTHONUNBUFFERED': '1', 'PHASE31F_ROOT': {remote!r}}})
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
                    if any(w in s for w in ("Verified ", "Fetching", "Loaded", "Phase ", "Locked ", "Detected ", "Traceback", "Error:"))
                ]
                if lines and lines[-1] != last_line:
                    last_line = lines[-1]
                    print("31f", last_line, flush=True)
            if st == 0 and marker.is_file():
                ev = marker.read_text().strip()
                check(ev == "0", f"Stage 31F failed with exit {ev}; inspect {log}")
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
    parser.add_argument("action", nargs="?", choices=["prepare", "run", "report", "all"], default=None)
    parser.add_argument("--prepare", action="store_true", help="Build and freeze outputs/phase31/31f/plan.json")
    parser.add_argument("--run", action="store_true", help="Run GPU experiment on Colab")
    parser.add_argument("--report", action="store_true", help="Generate report.md, summary.json, figure, and SHA256SUMS")
    parser.add_argument("--all", action="store_true", help="Run prepare -> run -> report")
    parser.add_argument("--gpu", default="T4", choices=["T4", "L4", "A100"])
    parser.add_argument("--session", default=DEFAULT_SESSION)
    args = parser.parse_args()

    do_prepare = args.prepare or args.all or args.action in ("prepare", "all")
    do_run = args.run or args.all or args.action in ("run", "all")
    do_report = args.report or args.all or args.action in ("report", "all")

    if not (do_prepare or do_run or do_report):
        parser.print_help()
        return

    if do_prepare:
        prepare()
    if do_run:
        run_colab(gpu=args.gpu, session=args.session)
    if do_report:
        from .reasoning_7b_31f_report import analyze
        analyze()


if __name__ == "__main__":
    main()
