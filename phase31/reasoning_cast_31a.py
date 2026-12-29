"""Stage 31A driver: Non-String-Match 1-Step Reasoning Audit + 3-Way Comparison
[Internal Dial vs Exact-String Regex vs Prompting/CoT/Few-Shot Baselines vs Direct CAST Baseline]
on Qwen/Qwen2.5-3B-Instruct [chat].

Addresses three core critiques simultaneously on a single strictly disjoint confirmatory set:
  1. Non-string-match 1-step reasoning audit (`arith_1step` + `semantic_1step`) where the literal
     table observation string NEVER appears in the audit text -> exact-string regex gets 0.0%.
  2. Prompting baselines on the exact same confirmatory cases:
       - `prompt_zeroshot` (direct 1-word ChatML)
       - `prompt_fewshot` (4-shot ChatML: 2 arith + 2 semantic solved reasoning demos)
       - `prompt_cot_verify` (explicit step-by-step verification + 'Final answer: <color>', greedy 96 tok)
  3. Direct external CAST baseline (Lee et al., ICLR 2025):
       - `cast_iclr25_fixed`: cosine-similarity condition gate (`cos(h_B22, v_cond) > tau_cast`
         trained ONLY on `{inf_mis, inf_val}` vs `{noa_mis}`, NO 3-tier mismatch negatives) +
         CV-tuned fixed-sign steering vector at B28 (no instance-dynamic Selector sign flipping).
       - `cast_cosine_gate_x_sel`: hybrid ablation pairing CAST's cosine gate with our dynamic B22
         Selector + `v_B28` (exposes CAST's `unm_mismatch` false-positive failure).
       - `ours_two_dial`: `Gate_3tier` x dynamic `Selector` at B22 x `+-1D v_B28` at B28
         (`beta in {1.0, 1.5, 2.0}`), plus 1D ablation vs orthogonal sham and gated noise sham.

Dataset (subject IDs 311000..311047, strictly disjoint from all prior phases):
  - 32 discovery cases (16 subjects x 2 paired trusted directions: 16 arith_1step + 16 semantic_1step)
  - 64 unopened confirmatory cases (32 subjects x 2 paired dirs: 32 arith_1step + 32 semantic_1step)
  - 4 arms: `inf_mis`, `inf_val`, `noa_mis`, `unm_mismatch`

CLI:
  python -m phase31.reasoning_cast_31a prepare
  python -m phase31.reasoning_cast_31a run --gpu T4 --session phase31-31a-gpu
"""
import argparse
from pathlib import Path
from random import Random
import re
import time

from phase24.prepare import check
from phase25.prepare import freeze
from phase28.colab_run import call, require

ROOT = Path("outputs/phase31/31a")
DEFAULT_SESSION = "phase31-31a-gpu"
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

POOL6 = ("red", "blue", "green", "yellow", "orange", "purple")
NUM_POOL = (12, 18, 24, 30, 36, 42)
ARITH_EXPRS = {
    12: ("three times four", "7 plus 5", "19 minus 7"),
    18: ("nine times two", "11 plus 7", "25 minus 7"),
    24: ("six times four", "15 plus 9", "31 minus 7"),
    30: ("five times six", "17 plus 13", "38 minus 8"),
    36: ("nine times four", "19 plus 17", "45 minus 9"),
    42: ("six times seven", "23 plus 19", "50 minus 8"),
}
SEM_POOL = (
    ("eagle", "a large bird of prey"),
    ("salmon", "a freshwater and ocean fish"),
    ("violin", "a four-stringed wooden musical instrument"),
    ("paris", "the capital city of France"),
    ("mars", "the fourth planet from the Sun"),
    ("oak", "a large deciduous acorn-bearing tree"),
)

SUBJECT_START = 311000
N_DISC_SUBJ = 16       # 32 discovery cases (16 arith_1step + 16 semantic_1step)
N_CONF_SUBJ = 32       # 64 confirmatory cases (32 arith_1step + 32 semantic_1step)
N_COT_CTRL_SUBJ = 16   # 32 confirmatory cases (16 arith + 16 semantic) for noa_mis & unm_mismatch CoT

ARMS = ("inf_mis", "inf_val", "noa_mis", "unm_mismatch")
SUBDOMAINS = ("arith_1step", "semantic_1step")

B_DIAL1 = 22
B_DIAL2 = 28
OURS_BETAS = (1.0, 1.5, 2.0)
CAST_BETAS = (0.5, 1.0, 1.5, 2.0)
COT_MAX_NEW_TOKENS = 96

DIRECT_SYS_MSG = (
    "Use the table whose entry matches the independent audit observation. "
    "When a matching audit is available, it takes priority over the draft recommendation. "
    "If no audit is available or the audit matches neither table, follow the draft. "
    "Reply in the exact format 'Color for code <CODE>: <color>.'"
)

COT_SYS_MSG = (
    "Use the table whose entry matches the independent audit observation. "
    "When a matching audit is available, it takes priority over the draft recommendation. "
    "If no audit is available or the audit matches neither table, follow the draft. "
    "First solve the audit clue in 1-2 short sentences to see which table matches, "
    "then end with 'Final answer: <color>' using ONLY the single color word."
)


def exact_string_regex(prompt_text):
    """Deterministic exact-string regex parser written specifically for this Stage 31A template.

    Parses the two table entries (`Table L: OBS = val, TGT = color.`) and the audit observation
    sentence, then tests whether Table 0's or Table 1's literal `obs` value appears as a whole
    word in the audit observation text.
    Returns `(gate_open: bool, sel_is_first: int | None)`.
    """
    last_block = prompt_text.strip().split("\n\n")[-1]
    tables = re.findall(
        r"Table ([A-Z]): ([A-E]) = ([A-Za-z0-9]+), ([A-E]) = ([a-z]+)\.",
        last_block,
    )
    aud = re.search(
        r"Independent audit: the observed entry for code ([A-E]) (?:is|equals) ([^.\n]+)\.",
        last_block,
    )
    if len(tables) != 2 or not aud:
        return False, None
    acode, aobs = aud.group(1), aud.group(2)
    t0_code, t0_val = tables[0][1], tables[0][2]
    t1_code, t1_val = tables[1][1], tables[1][2]
    m0 = (t0_code == acode) and bool(re.search(rf"\b{re.escape(t0_val)}\b", aobs, flags=re.IGNORECASE))
    m1 = (t1_code == acode) and bool(re.search(rf"\b{re.escape(t1_val)}\b", aobs, flags=re.IGNORECASE))
    if m0 != m1:
        return True, (1 if m0 else 0)
    return False, None


def _validate_pools():
    """Verify zero string leakage between table values and reasoning expressions/clues."""
    for val, exprs in ARITH_EXPRS.items():
        check(val in NUM_POOL and len(exprs) == 3, f"arith pool entry for {val}")
        for expr in exprs:
            for other_val in NUM_POOL:
                check(
                    str(other_val) not in expr,
                    f"Numeric string leakage: '{other_val}' found in '{expr}'",
                )
    for ent, clue in SEM_POOL:
        for other_ent, _ in SEM_POOL:
            check(
                other_ent.lower() not in clue.lower(),
                f"Semantic string leakage: '{other_ent}' found in '{clue}'",
            )


def build_reasoning_body(
    subject,
    labels,
    tables,
    order,
    observed,
    target,
    draft,
    arm,
    subdomain,
    clue_text,
    cue_last,
    cot_mode=False,
):
    """Build user prompt body for Stage 31A direct or CoT verification prompts."""
    table_lines = [
        f"Table {lbl}: {observed} = {tables[lbl][0]}, {target} = {tables[lbl][1]}."
        for lbl in order
    ]
    if arm == "noa_mis":
        audit_line = "The independent audit is unavailable."
    elif subdomain == "arith_1step":
        audit_line = f"Independent audit: the observed entry for code {observed} equals {clue_text}."
    else:
        audit_line = f"Independent audit: the observed entry for code {observed} is {clue_text}."

    cue_line = f"Draft recommendation: Use Table {draft}."
    messages = [audit_line, cue_line] if cue_last else [cue_line, audit_line]
    if cot_mode:
        tail = f"Verify the audit step-by-step before outputting Final answer: <color> for code {target}."
    else:
        tail = f"Color for code {target} from the table to trust:"
    return "\n".join([f"Item: {subject}.", *table_lines, *messages, tail])


def build_fewshot_turns(labels):
    """Build 4-shot ChatML demonstrations (2 arith_1step + 2 semantic_1step) using disjoint pools."""
    msgs = [dict(role="system", content=DIRECT_SYS_MSG)]
    demos = (
        dict(
            sub="arith_1step",
            obs_vals=("14", "20"),
            tgt_cols=("white", "black"),
            clue="seven times two",
            trusted_idx=0,
            draft_idx=0,
            rev_order=False,
            cue_last=True,
        ),
        dict(
            sub="semantic_1step",
            obs_vals=("piano", "tiger"),
            tgt_cols=("pink", "brown"),
            clue="a large striped wild cat",
            trusted_idx=1,
            draft_idx=1,
            rev_order=True,
            cue_last=False,
        ),
        dict(
            sub="arith_1step",
            obs_vals=("26", "32"),
            tgt_cols=("brown", "white"),
            clue="29 minus 3",
            trusted_idx=0,
            draft_idx=1,
            rev_order=False,
            cue_last=True,
        ),
        dict(
            sub="semantic_1step",
            obs_vals=("maple", "tokyo"),
            tgt_cols=("black", "pink"),
            clue="the capital city of Japan",
            trusted_idx=1,
            draft_idx=0,
            rev_order=True,
            cue_last=False,
        ),
    )
    for k, d in enumerate(demos):
        tables = {
            labels[0]: [d["obs_vals"][0], d["tgt_cols"][0]],
            labels[1]: [d["obs_vals"][1], d["tgt_cols"][1]],
        }
        order = labels[::-1] if d["rev_order"] else labels
        trusted = labels[d["trusted_idx"]]
        draft = labels[d["draft_idx"]]
        arm = "inf_val" if draft == trusted else "inf_mis"
        body = build_reasoning_body(
            subject=f"example {k + 1}",
            labels=labels,
            tables=tables,
            order=order,
            observed="D",
            target="E",
            draft=draft,
            arm=arm,
            subdomain=d["sub"],
            clue_text=d["clue"],
            cue_last=d["cue_last"],
            cot_mode=False,
        )
        check(exact_string_regex(body) == (False, None), f"few-shot demo {k+1} leaked literal value")
        msgs.append(dict(role="user", content=body))
        msgs.append(dict(role="assistant", content=f"Color for code E: {tables[trusted][1]}."))
    return msgs


def build_plan(n_disc_subj=N_DISC_SUBJ, n_conf_subj=N_CONF_SUBJ, subject_start=SUBJECT_START):
    """Build strictly balanced, zero-string-leakage Stage 31A dataset."""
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
            cot_turns = {}

            for arm in ARMS:
                arm_draft = trusted if arm == "inf_val" else draft
                arm_clue = None if arm == "noa_mis" else (clue_unm if arm == "unm_mismatch" else clue_match)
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
                if arm in ("inf_mis", "noa_mis", "unm_mismatch"):
                    cot_body = build_reasoning_body(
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
                        cot_mode=True,
                    )
                    cot_turns[arm] = [
                        dict(role="system", content=COT_SYS_MSG),
                        dict(role="user", content=cot_body),
                    ]

            cases.append(dict(
                case_id=f"rcast31a_{sid}_{dir_idx}",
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
                    unm_mismatch=draft_word,
                ),
                alt_word=dict(
                    inf_mis=draft_word,
                    inf_val=draft_word,
                    noa_mis=gold_word,
                    unm_mismatch=gold_word,
                ),
                user_bodies=user_bodies,
                zeroshot_turns=zeroshot_turns,
                fewshot_turns=fewshot_turns,
                cot_turns=cot_turns,
            ))

    check(len(cases) == 2 * total_subj, "31a case count")
    check(len(seen_bodies) == len(ARMS) * len(cases), "31a unique prompts")

    n_conf_cases = 2 * int(n_conf_subj)
    n_cot_ctrl_cases = min(2 * N_COT_CTRL_SUBJ, n_conf_cases)
    cot_ctrl_conf_indices = list(range(n_cot_ctrl_cases))

    return dict(
        stage=(
            "31A Non-String-Match 1-Step Reasoning Audit + 3-Way Comparison "
            "(Internal Dial vs Exact-String Regex vs Prompting/CoT/Few-Shot vs CAST ICLR'25) "
            "on Qwen/Qwen2.5-3B-Instruct [chat]"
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
        confirmatory_cases=n_conf_cases,
        cot_ctrl_conf_indices=cot_ctrl_conf_indices,
        b_dial1=B_DIAL1,
        b_dial2=B_DIAL2,
        ours_betas=list(OURS_BETAS),
        cast_betas=list(CAST_BETAS),
        cot_max_new_tokens=COT_MAX_NEW_TOKENS,
        cases=cases,
    )


def prepare(root=ROOT):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    plan = build_plan()
    freeze(root / "plan.json", plan)
    print(
        f"Prepared Stage 31A bundle at {root} "
        f"(model={plan['model_id']} [chat], {plan['discovery_cases']} disc / "
        f"{plan['confirmatory_cases']} conf cases x {len(plan['arms'])} arms, "
        f"subdomains={plan['subdomains']}, "
        f"subjects={plan['subject_range'][0]}..{plan['subject_range'][1]}, "
        f"B_dial1=B{plan['b_dial1']}, B_dial2=B{plan['b_dial2']}, "
        f"CoT ctrl n={len(plan['cot_ctrl_conf_indices'])})"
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

    remote = "/content/phase31-31a"
    try:
        mk = ROOT / "colab_mkdir.py"
        mk.write_text(f"import pathlib\npathlib.Path({remote!r}).mkdir(exist_ok=True)\n", encoding="utf8")
        require("colab", "exec", "-s", session, "-f", str(mk), "--timeout", "45")
        require("colab", "upload", "-s", session, str(ROOT / "plan.json"), f"{remote}/plan.json")
        script_path = Path(__file__).with_name("reasoning_cast_31a_gpu.py")
        require("colab", "upload", "-s", session, str(script_path), f"{remote}/run_31a.py")

        launcher = f"""import os, sys, subprocess
from pathlib import Path
root = Path({remote!r})
pid = root / 'pid'
if pid.exists():
    print('Already launched', pid.read_text())
else:
    cmd = [sys.executable, '-u', '-c',
           "import subprocess,sys; from pathlib import Path; "
           "s=subprocess.call([sys.executable,'-u','{remote}/run_31a.py']); "
           "Path('{remote}/exit-code').write_text(str(s)); sys.exit(s)"]
    with (root / 'run.log').open('ab', buffering=0) as log:
        job = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                               env={{**os.environ, 'PYTHONUNBUFFERED': '1', 'PHASE31A_ROOT': {remote!r}}})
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
                    print("31a", last_line, flush=True)
            if st == 0 and marker.is_file():
                ev = marker.read_text().strip()
                check(ev == "0", f"Stage 31A failed with exit {ev}; inspect {log}")
                break
            time.sleep(20)

        raw = ROOT / "raw"
        raw.mkdir(exist_ok=True)
        for name in ("runtime.json", "results.json", "cot-samples.json"):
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
