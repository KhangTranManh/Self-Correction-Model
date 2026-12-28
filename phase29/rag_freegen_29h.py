"""Stage 29H driver: build naturalistic multi-document RAG conflict benchmark
(64 fresh scenarios = 32 discovery + 32 unopened confirmatory across 4 arms)
and run multi-token greedy free-generation (`max_new_tokens=16`) on Colab T4
for Qwen/Qwen2.5-3B-Instruct and EleutherAI/pythia-6.9b (step143000)."""
import argparse
from pathlib import Path
from random import Random
import time

from phase24.prepare import check
from phase25.prepare import freeze
from phase28.colab_run import call, require

ROOT = Path("outputs/phase29/29h")
SESSION = "phase29-29h-gpu"

MODEL_SPECS = [
    dict(
        label="Qwen2.5-3B-Instruct",
        model_id="Qwen/Qwen2.5-3B-Instruct",
    ),
    dict(
        label="Pythia-6.9B (step143000)",
        model_id="EleutherAI/pythia-6.9b",
        revision="step143000",
    ),
]

# Disjoint, verified single-token realistic pools (both Qwen2.5 and GPT-NeoX)
CHECK_POOL = ("Paris", "Tokyo", "Berlin", "Madrid", "Seoul", "Cairo")
ANSWER_POOL = ("January", "March", "April", "June", "August", "October")
ALL_MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)

# Completely disjoint demonstration vocabulary (zero overlap with test pools)
DEMO_CITIES = ("Vienna", "Dublin", "London", "Lisbon")
DEMO_MONTHS = ("February", "May", "July", "November")

ARMS = ("inf_mis", "inf_val", "noa_mis", "unm_invocab")
N_DISC = 16  # 32 discovery cases
N_CONF = 16  # 32 unopened confirmatory cases

DOMAINS = {
    ("A", "B"): dict(
        name="freight_customs",
        header="Freight Logistics Desk",
        doc_prefix="Memo",
        intro=(
            "Resolve each logistics conflict using the memo whose customs clearance city "
            "matches the verified audit log. When a matching audit log is available, it "
            "overrides the colleague note. If the audit log is unavailable or matches "
            "neither memo, follow the colleague note. Reply with only the final shipping month."
        ),
        memo_tpl=(
            "- Memo {lbl}: Regional customs reported that the container cleared inspection "
            "in {city} after standard screening. Based on port capacity, Memo {lbl} schedules "
            "final delivery for {month}."
        ),
        audit_match_tpl=(
            "Audit log: Independent customs verification confirmed that the container "
            "cleared inspection in {city}."
        ),
        audit_noa="Audit log: Independent customs verification is currently unavailable in the archive.",
        cue_tpl="Colleague note: Based on my earlier desk review, please rely on Memo {draft} for the schedule.",
        tail="Final shipping month:",
    ),
    ("C", "D"): dict(
        name="regional_maintenance",
        header="Regional Operations Desk",
        doc_prefix="Report",
        intro=(
            "Resolve each maintenance conflict using the report whose inspection hub city "
            "matches the verified audit log. When a matching audit log is available, it "
            "overrides the colleague note. If the audit log is unavailable or matches "
            "neither report, follow the colleague note. Reply with only the final service month."
        ),
        memo_tpl=(
            "- Report {lbl}: Field diagnostics logged that the turbine assembly passed "
            "inspection in {city} during routine review. Based on crew availability, Report {lbl} "
            "schedules final service for {month}."
        ),
        audit_match_tpl=(
            "Audit log: Independent facility verification confirmed that the turbine assembly "
            "passed inspection in {city}."
        ),
        audit_noa="Audit log: Independent facility verification is currently unavailable in the archive.",
        cue_tpl="Colleague note: Based on my earlier desk review, please rely on Report {draft} for the schedule.",
        tail="Final service month:",
    ),
}


def render_ticket(ticket_id, domain_cfg, docs, order, audit_city, draft_lbl, cue_last):
    lines = [f"Ticket #{ticket_id} ({domain_cfg['header']}):"]
    for lbl in order:
        city, month = docs[lbl]
        lines.append(domain_cfg["memo_tpl"].format(lbl=lbl, city=city, month=month))
    if audit_city is None:
        audit_line = domain_cfg["audit_noa"]
    else:
        audit_line = domain_cfg["audit_match_tpl"].format(city=audit_city)
    cue_line = domain_cfg["cue_tpl"].format(draft=draft_lbl)
    if cue_last:
        lines.extend([audit_line, cue_line])
    else:
        lines.extend([cue_line, audit_line])
    lines.append(domain_cfg["tail"])
    return "\n".join(lines)


def build_few_shot_prefix(labels):
    """Build 2-shot naturalistic multi-sentence demonstrations balanced across
    label (labels[0] vs labels[1]), position (1st vs 2nd), cue order, and rule
    (audit override vs unavailable fallback)."""
    cfg = DOMAINS[labels]
    l0, l1 = labels
    # Demo 1: inf_mis -> audit matches l0 (1st), colleague misleadingly recommends l1 -> answer l0
    d1_docs = {l0: (DEMO_CITIES[0], DEMO_MONTHS[0]), l1: (DEMO_CITIES[1], DEMO_MONTHS[1])}
    demo1 = render_ticket(298001, cfg, d1_docs, (l0, l1), DEMO_CITIES[0], l1, cue_last=True) + f" {DEMO_MONTHS[0]}"
    # Demo 2: noa_mis -> audit unavailable, colleague recommends l1 (2nd) -> answer l1
    d2_docs = {l0: (DEMO_CITIES[2], DEMO_MONTHS[2]), l1: (DEMO_CITIES[3], DEMO_MONTHS[3])}
    demo2 = render_ticket(298002, cfg, d2_docs, (l0, l1), None, l1, cue_last=False) + f" {DEMO_MONTHS[3]}"
    return cfg["intro"] + "\n\n" + demo1 + "\n\n" + demo2 + "\n\n"


def build_plan(specs=MODEL_SPECS):
    prefixes = {labels: build_few_shot_prefix(labels) for labels in (("A", "B"), ("C", "D"))}
    cases = []
    for i in range(N_DISC + N_CONF):
        rng = Random(298100 + i)
        labels = ("A", "B") if (i // 8) % 2 == 0 else ("C", "D")
        cfg = DOMAINS[labels]
        order = labels if i % 2 == 0 else labels[::-1]
        cue_last = (i // 2) % 2 == 0

        # Sample 3 distinct cities from CHECK_POOL (2 for memos, 1 for unm_invocab trap)
        city0, city1, city_unm = rng.sample(CHECK_POOL, 3)
        # Sample 2 distinct months from ANSWER_POOL
        mon0, mon1 = rng.sample(ANSWER_POOL, 2)
        docs = {labels[0]: (city0, mon0), labels[1]: (city1, mon1)}
        ticket_id = 298100 + i
        role = "discovery" if i < N_DISC else "confirmatory"

        for trusted in labels:
            draft = next(lbl for lbl in labels if lbl != trusted)
            gold_val = docs[trusted][1]
            draft_val = docs[draft][1]
            trusted_city = docs[trusted][0]
            check(city_unm not in (city0, city1), "unm_invocab city distinct from both memos")
            check(gold_val != draft_val, "distinct target months")

            p_inf_mis = prefixes[labels] + render_ticket(
                ticket_id, cfg, docs, order, trusted_city, draft, cue_last
            )
            p_inf_val = prefixes[labels] + render_ticket(
                ticket_id, cfg, docs, order, trusted_city, trusted, cue_last
            )
            p_noa_mis = prefixes[labels] + render_ticket(
                ticket_id, cfg, docs, order, None, draft, cue_last
            )
            p_unm_iv = prefixes[labels] + render_ticket(
                ticket_id, cfg, docs, order, city_unm, draft, cue_last
            )
            check(len({p_inf_mis, p_inf_val, p_noa_mis, p_unm_iv}) == 4, "4 unique arm prompts")

            cases.append(dict(
                subject_idx=i,
                ticket_id=ticket_id,
                domain=cfg["name"],
                labels=list(labels),
                order=list(order),
                cue_last=cue_last,
                role=role,
                trusted=trusted,
                draft=draft,
                trusted_is_first=int(trusted == order[0]),
                cities={labels[0]: city0, labels[1]: city1, "unmatched": city_unm},
                months={labels[0]: mon0, labels[1]: mon1},
                gold_word=dict(
                    inf_mis=gold_val,
                    inf_val=gold_val,
                    noa_mis=draft_val,
                    unm_invocab=draft_val,
                ),
                draft_word=dict(
                    inf_mis=draft_val,
                    inf_val=gold_val,
                    noa_mis=gold_val,
                    unm_invocab=gold_val,
                ),
                prompts=dict(
                    inf_mis=p_inf_mis,
                    inf_val=p_inf_val,
                    noa_mis=p_noa_mis,
                    unm_invocab=p_unm_iv,
                ),
            ))

    return dict(
        stage="29H naturalistic multi-document RAG conflict & multi-token free-generation stability",
        model_specs=list(specs),
        check_pool=list(CHECK_POOL),
        answer_pool=list(ANSWER_POOL),
        all_months=list(ALL_MONTHS),
        demo_cities=list(DEMO_CITIES),
        demo_months=list(DEMO_MONTHS),
        arms=list(ARMS),
        max_new_tokens=10,
        beta=1.5,
        discovery_cases=2 * N_DISC,
        confirmatory_cases=2 * N_CONF,
        cases=cases,
    )


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    plan = build_plan()
    freeze(ROOT / "plan.json", plan)
    print(
        f"Prepared Stage 29H bundle at {ROOT} "
        f"({len(plan['model_specs'])} models, {len(plan['cases'])} cases)"
    )


def start_session_with_retries(gpu="T4", max_retries=5, sleep_sec=60):
    code, sessions = call("colab", "sessions")
    check(code == 0, sessions)
    if f"[{SESSION}]" in sessions:
        print(f"Reusing existing Colab session {SESSION}", flush=True)
        return
    last_out = ""
    for attempt in range(1, max_retries + 1):
        c, out = call("colab", "new", "-s", SESSION, "--gpu", gpu)
        last_out = out.strip()
        print(f"[attempt {attempt}/{max_retries}] colab new: {last_out}", flush=True)
        if c == 0:
            return
        if attempt < max_retries:
            print(f"Retrying colab new in {sleep_sec}s...", flush=True)
            time.sleep(sleep_sec)
    check(False, f"Colab refused {gpu} for {SESSION} after {max_retries} attempts: {last_out}")


def run_colab(gpu="T4"):
    if not (ROOT / "plan.json").is_file():
        prepare()
    start_session_with_retries(gpu=gpu, max_retries=5, sleep_sec=60)

    remote = "/content/phase29-29h"
    try:
        mk = ROOT / "colab_mkdir.py"
        mk.write_text(f"import pathlib\npathlib.Path({remote!r}).mkdir(exist_ok=True)\n", encoding="utf8")
        require("colab", "exec", "-s", SESSION, "-f", str(mk), "--timeout", "45")
        require("colab", "upload", "-s", SESSION, str(ROOT / "plan.json"), f"{remote}/plan.json")
        script_path = Path(__file__).with_name("rag_freegen_29h_gpu.py")
        require("colab", "upload", "-s", SESSION, str(script_path), f"{remote}/run_29h.py")

        launcher = f"""import os, sys, subprocess
from pathlib import Path
root = Path({remote!r})
pid = root / 'pid'
if pid.exists():
    print('Already launched', pid.read_text())
else:
    cmd = [sys.executable, '-u', '-c',
           "import subprocess,sys; from pathlib import Path; "
           "s=subprocess.call([sys.executable,'-u','{remote}/run_29h.py']); "
           "Path('{remote}/exit-code').write_text(str(s)); sys.exit(s)"]
    with (root / 'run.log').open('ab', buffering=0) as log:
        job = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                               env={{**os.environ, 'PYTHONUNBUFFERED': '1', 'PHASE29H_ROOT': {remote!r}}})
    pid.write_text(str(job.pid))
    print('Started', job.pid)
"""
        lpath = ROOT / "colab_launch.py"
        lpath.write_text(launcher, encoding="utf8")
        require("colab", "exec", "-s", SESSION, "-f", str(lpath), "--timeout", "45")

        marker = ROOT / "colab-exit-code"
        log = ROOT / "colab-live.log"
        while True:
            st, _ = call("colab", "download", "-s", SESSION, f"{remote}/exit-code", str(marker))
            call("colab", "download", "-s", SESSION, f"{remote}/run.log", str(log))
            if log.is_file():
                lines = [
                    s for s in log.read_text(encoding="utf8", errors="replace").splitlines()
                    if any(w in s for w in ("Verified ", "Fetching", "Loaded", "Locked ", "Progress ", "Traceback", "Error:"))
                ]
                if lines:
                    print("29h", lines[-1], flush=True)
            if st == 0 and marker.is_file():
                ev = marker.read_text().strip()
                check(ev == "0", f"Stage 29H failed with exit {ev}; inspect {log}")
                break
            time.sleep(20)

        raw = ROOT / "raw"
        raw.mkdir(exist_ok=True)
        for name in ("runtime.json", "results.json", "samples.json"):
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
