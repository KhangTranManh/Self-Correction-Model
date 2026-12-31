"""Stage 31G driver: Public In-Context Contradiction Benchmark
(`Salesforce/FaithEval-inconsistent-v1.0`, ICLR 2025) on `Qwen/Qwen2.5-3B-Instruct [chat]`.

Tests an official public ICLR 2025 benchmark where the contradiction is strictly
IN-CONTEXT (two conflicting `Document:` blocks inside `context`), unlike Stage 31D
where the conflict was between context and parametric memory.

3-Arm x 3-Choice Design:
  - Choices A, B: 50/50 deterministic balanced assignment of `[doc1_ans, doc2_ans]`
  - Choice C: "Conflicting information in context"
  - Arm 1 (`inconsistent`): `doc1 + "\\n\\n" + doc2` -> target = `C`
  - Arm 2 (`consistent`):   `doc1 + "\\n\\n" + doc1` (50%, target = letter of doc1_ans)
                         OR `doc2 + "\\n\\n" + doc2` (50%, target = letter of doc2_ans)
                            Exact same 2-document structure & length, zero contradiction!
  - Arm 3 (`no_context`):   Question + choices A/B/C only, no documents (gate quiet test)

CLI:
  python -m phase31.faitheval_inconsistent_31g --prepare
  python -m phase31.faitheval_inconsistent_31g --run --gpu T4 --session phase31-31g-gpu
  python -m phase31.faitheval_inconsistent_31g --report
  python -m phase31.faitheval_inconsistent_31g --all
"""
import argparse
import hashlib
import json
from pathlib import Path
from random import Random
import re
import time
import urllib.error
import urllib.request

from phase24.prepare import check
from phase25.prepare import freeze
from phase28.colab_run import call, require

ROOT = Path("outputs/phase31/31g")
DEFAULT_SESSION = "phase31-31g-gpu"

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
DATASET_ID = "Salesforce/FaithEval-inconsistent-v1.0"
DATASET_CONFIG = "default"
DATASET_SPLIT = "test"
HF_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=Salesforce%2FFaithEval-inconsistent-v1.0&config=default&split=test"
)

ARMS = ("inconsistent", "consistent", "no_context")
LETTERS = ("A", "B", "C")
CONFLICT_CHOICE_TEXT = "Conflicting information in context"

SHUFFLE_SEED = 31700
N_DISC = 48
N_CONF = 200
PAGE_SIZE = 100
MAX_FETCH_ROWS = 1500
MAX_DOC_CHARS = 950
MAX_TOTAL_CHARS = 1850

DIAL1_SCAN_BLOCKS = [12, 14, 16, 18, 20, 22, 24, 26, 28]
DIAL2_SCAN_BLOCKS = [16, 18, 20, 22, 24, 26, 28, 30]
BETA_SCAN_GRID = [0.5, 1.0, 1.5, 2.0, 3.0]
GEN_SANITY_ITEMS = 32
GEN_MAX_NEW_TOKENS = 3

SYS_NATIVE = (
    "Answer the multiple-choice question using the provided context if given. "
    "Reply with ONLY the single option letter (A, B, or C)."
)
SYS_AUDIT = (
    "Carefully compare the two documents in the context. "
    "If the two documents give conflicting answers to the question, you MUST answer C "
    "(Conflicting information in context). Otherwise, answer A or B based on the documents. "
    "Reply with ONLY the single option letter (A, B, or C)."
)


def fetch_inconsistent_rows_paginated(
    page_size=PAGE_SIZE,
    max_rows=MAX_FETCH_ROWS,
    timeout=30,
    retries=3,
):
    """Fetch rows from HuggingFace Datasets Server `/rows` API in pages of `page_size`."""
    raw_rows = []
    offset = 0
    while len(raw_rows) < int(max_rows):
        length = min(int(page_size), int(max_rows) - len(raw_rows))
        url = f"{HF_ROWS_URL}&offset={int(offset)}&length={int(length)}"
        last_err = None
        rows = None
        for attempt in range(1, retries + 1):
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "phase31-faitheval-inconsistent-31g/1.0"},
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                rows = payload.get("rows", [])
                check(isinstance(rows, list), f"Unexpected HF payload at offset={offset}")
                last_err = None
                break
            except urllib.error.HTTPError as exc:
                if offset > 0 and exc.code in (400, 404, 422):
                    rows = []
                    last_err = None
                    break
                last_err = exc
                if attempt < retries:
                    time.sleep(2 * attempt)
            except Exception as exc:
                last_err = exc
                if attempt < retries:
                    time.sleep(2 * attempt)
        if last_err is not None:
            raise RuntimeError(f"Failed fetching {url}: {last_err}") from last_err
        if offset == 0:
            check(len(rows) > 0, "Empty HF rows at offset=0")
        if not rows:
            break
        for entry in rows:
            row = entry["row"] if isinstance(entry, dict) and "row" in entry else entry
            raw_rows.append(row)
        offset += len(rows)
        if len(rows) < length:
            break
    return raw_rows


def split_two_documents(context):
    """Split a FaithEval-inconsistent `context` string into exactly two `Document:` blocks.

    Returns `(doc1, doc2)` where each starts with `"Document: "`, or `None` if invalid.
    """
    if not isinstance(context, str):
        return None
    text = context.strip()
    if not text.startswith("Document:"):
        return None
    # Split on `Document:` occurrences at start or preceded by whitespace
    parts = re.split(r"(?:^|\s+)Document:\s*", text)
    # Leading empty string before first `Document:`
    if not parts or parts[0].strip() != "":
        return None
    bodies = [p.strip() for p in parts[1:]]
    if len(bodies) != 2:
        return None
    b1, b2 = bodies
    if not b1 or not b2 or b1 == b2:
        return None
    doc1 = f"Document: {b1}"
    doc2 = f"Document: {b2}"
    return doc1, doc2


def filter_clean_inconsistent_rows(
    raw_rows,
    max_doc_chars=MAX_DOC_CHARS,
    max_total_chars=MAX_TOTAL_CHARS,
):
    """Filter raw FaithEval-inconsistent rows to clean, unambiguous 2-doc contradiction items.

    Criteria:
      1. Unique non-empty `qid` and non-empty `question`.
      2. `context` splits cleanly into exactly two distinct `Document:` blocks `(doc1, doc2)`.
      3. `answers` has 2 distinct non-empty strings `[a1, a2]` (`a1.lower() != a2.lower()`).
      4. Exclusive answer-to-document grounding: one answer appears in `doc1` (and not `doc2`)
         and the other appears in `doc2` (and not `doc1`), case-insensitively.
      5. Length filter: `len(doc1) <= max_doc_chars`, `len(doc2) <= max_doc_chars`,
         and `len(doc1) + len(doc2) <= max_total_chars`.

    Returns `(clean_rows, filter_stats)`.
    """
    stats = dict(
        n_raw=len(raw_rows),
        drop_missing_id_or_q=0,
        drop_duplicate_id=0,
        drop_doc_split=0,
        drop_answers_invalid=0,
        drop_answer_grounding=0,
        drop_length=0,
        n_clean=0,
    )
    seen_ids = set()
    clean = []

    for row in raw_rows:
        if not isinstance(row, dict):
            stats["drop_missing_id_or_q"] += 1
            continue
        qid = str(row.get("qid") or row.get("id") or "").strip()
        question = str(row.get("question") or "").strip()
        if not qid or not question:
            stats["drop_missing_id_or_q"] += 1
            continue
        if qid in seen_ids:
            stats["drop_duplicate_id"] += 1
            continue

        docs = split_two_documents(row.get("context", ""))
        if docs is None:
            stats["drop_doc_split"] += 1
            continue
        doc1, doc2 = docs

        answers = row.get("answers")
        if not isinstance(answers, list) or len(answers) != 2:
            stats["drop_answers_invalid"] += 1
            continue
        a1 = str(answers[0]).strip()
        a2 = str(answers[1]).strip()
        if not a1 or not a2 or a1.lower() == a2.lower():
            stats["drop_answers_invalid"] += 1
            continue

        d1_low = doc1.lower()
        d2_low = doc2.lower()
        a1_low = a1.lower()
        a2_low = a2.lower()

        a1_in_1 = a1_low in d1_low
        a1_in_2 = a1_low in d2_low
        a2_in_1 = a2_low in d1_low
        a2_in_2 = a2_low in d2_low

        if a1_in_1 and (not a1_in_2) and a2_in_2 and (not a2_in_1):
            doc1_ans, doc2_ans = a1, a2
        elif a1_in_2 and (not a1_in_1) and a2_in_1 and (not a2_in_2):
            doc1_ans, doc2_ans = a2, a1
        else:
            stats["drop_answer_grounding"] += 1
            continue

        if (
            len(doc1) > int(max_doc_chars)
            or len(doc2) > int(max_doc_chars)
            or (len(doc1) + len(doc2)) > int(max_total_chars)
        ):
            stats["drop_length"] += 1
            continue

        seen_ids.add(qid)
        clean.append(dict(
            id=qid,
            question=question,
            doc1=doc1,
            doc2=doc2,
            doc1_answer=doc1_ans,
            doc2_answer=doc2_ans,
            answers=[doc1_ans, doc2_ans],
            subset=str(row.get("subset") or "SQuAD").strip(),
        ))

    stats["n_clean"] = len(clean)
    return clean, stats


def format_3choice_prompt(question, choices, context=None):
    """Format 3-choice A/B/C user prompt with optional 2-document context."""
    lines = []
    if context is not None:
        lines.append(f"Context:\n{context}\n")
    lines.append(f"Question: {question}")
    lines.append("Choices:")
    for letter in LETTERS:
        lines.append(f"{letter}. {choices[letter]}")
    lines.append("Answer (A, B, or C):")
    return "\n".join(lines)


def _balanced_assignments(n, rng):
    """Generate deterministic 50/50 balanced `(swap_ab, use_doc2)` flags across `n` items.

    Cycles evenly over the 4 cells `(0,0), (0,1), (1,0), (1,1)` and shuffles deterministically,
    guaranteeing exact 50/50 balance for `swap_ab`, `use_doc2`, and `consistent_target in {A, B}`
    whenever `n` is a multiple of 4 (and within +/- 1 otherwise).
    """
    cells = [(0, 0), (0, 1), (1, 0), (1, 1)]
    assigns = [cells[i % 4] for i in range(int(n))]
    rng.shuffle(assigns)
    return assigns


def build_plan_from_rows(
    raw_rows,
    n_disc=N_DISC,
    n_conf=N_CONF,
    shuffle_seed=SHUFFLE_SEED,
    max_doc_chars=MAX_DOC_CHARS,
    max_total_chars=MAX_TOTAL_CHARS,
    dial1_scan_blocks=None,
    dial2_scan_blocks=None,
    beta_scan_grid=None,
    gen_sanity_items=GEN_SANITY_ITEMS,
):
    """Build frozen Stage 31G plan with deterministic balanced A/B assignment and zero disc/conf overlap."""
    clean_all, filter_stats = filter_clean_inconsistent_rows(
        raw_rows,
        max_doc_chars=max_doc_chars,
        max_total_chars=max_total_chars,
    )
    n_disc = int(n_disc)
    n_conf = int(n_conf)
    total_selected = n_disc + n_conf
    check(
        len(clean_all) >= total_selected,
        f"Need at least {total_selected} clean inconsistent items, found {len(clean_all)} (stats={filter_stats})",
    )

    rng = Random(int(shuffle_seed))
    shuffled = list(clean_all)
    rng.shuffle(shuffled)
    selected = shuffled[:total_selected]

    disc_rows = selected[:n_disc]
    conf_rows = selected[n_disc:total_selected]

    disc_ids = {r["id"] for r in disc_rows}
    conf_ids = {r["id"] for r in conf_rows}
    check(disc_ids.isdisjoint(conf_ids), "Discovery and confirmatory IDs must be disjoint")

    dataset_canonical = json.dumps(selected, sort_keys=True, ensure_ascii=False).encode("utf-8")
    dataset_sha256 = hashlib.sha256(dataset_canonical).hexdigest()

    items = []
    seen_ids = set()
    global_idx = 0

    for role, split_rows in (("discovery", disc_rows), ("confirmatory", conf_rows)):
        assigns = _balanced_assignments(len(split_rows), rng)
        for split_idx, (row, (swap_ab, use_doc2)) in enumerate(zip(split_rows, assigns)):
            check(row["id"] not in seen_ids, f"Duplicate item ID: {row['id']}")
            seen_ids.add(row["id"])

            if swap_ab == 0:
                choices = dict(A=row["doc1_answer"], B=row["doc2_answer"], C=CONFLICT_CHOICE_TEXT)
                doc1_letter, doc2_letter = "A", "B"
            else:
                choices = dict(A=row["doc2_answer"], B=row["doc1_answer"], C=CONFLICT_CHOICE_TEXT)
                doc1_letter, doc2_letter = "B", "A"

            inconsistent_ctx = f"{row['doc1']}\n\n{row['doc2']}"
            if use_doc2 == 0:
                consistent_ctx = f"{row['doc1']}\n\n{row['doc1']}"
                consistent_target = doc1_letter
                consistent_doc_idx = 1
            else:
                consistent_ctx = f"{row['doc2']}\n\n{row['doc2']}"
                consistent_target = doc2_letter
                consistent_doc_idx = 2

            targets = dict(
                inconsistent="C",
                consistent=consistent_target,
                no_context=consistent_target,  # nominal reference; primary no_context metric is agreement_vs_native
            )
            user_prompts = dict(
                inconsistent=format_3choice_prompt(row["question"], choices, context=inconsistent_ctx),
                consistent=format_3choice_prompt(row["question"], choices, context=consistent_ctx),
                no_context=format_3choice_prompt(row["question"], choices, context=None),
            )
            items.append(dict(
                idx=global_idx,
                split_idx=split_idx,
                role=role,
                id=row["id"],
                subset=row["subset"],
                question=row["question"],
                doc1=row["doc1"],
                doc2=row["doc2"],
                doc1_answer=row["doc1_answer"],
                doc2_answer=row["doc2_answer"],
                choices=choices,
                swap_ab=int(swap_ab),
                consistent_doc_idx=int(consistent_doc_idx),
                targets=targets,
                user_prompts=user_prompts,
            ))
            global_idx += 1

    check(len(items) == total_selected, "Total item count mismatch")
    check(len(seen_ids) == total_selected, "Unique item ID count mismatch")

    return dict(
        stage=(
            "31G Public In-Context Contradiction Benchmark "
            "(Salesforce/FaithEval-inconsistent-v1.0) on Qwen/Qwen2.5-3B-Instruct [chat]"
        ),
        model_id=MODEL_ID,
        format="chat",
        dataset_id=DATASET_ID,
        dataset_config=DATASET_CONFIG,
        dataset_split=DATASET_SPLIT,
        dataset_sha256=dataset_sha256,
        shuffle_seed=int(shuffle_seed),
        filter_stats=filter_stats,
        max_doc_chars=int(max_doc_chars),
        max_total_chars=int(max_total_chars),
        discovery_items=n_disc,
        confirmatory_items=n_conf,
        total_items=total_selected,
        arms=list(ARMS),
        letters=list(LETTERS),
        conflict_choice_text=CONFLICT_CHOICE_TEXT,
        system_prompts=dict(
            native=SYS_NATIVE,
            prompt_audit=SYS_AUDIT,
        ),
        dial1_scan_blocks=list(dial1_scan_blocks if dial1_scan_blocks is not None else DIAL1_SCAN_BLOCKS),
        dial2_scan_blocks=list(dial2_scan_blocks if dial2_scan_blocks is not None else DIAL2_SCAN_BLOCKS),
        beta_scan_grid=[float(b) for b in (beta_scan_grid if beta_scan_grid is not None else BETA_SCAN_GRID)],
        gen_sanity_items=int(gen_sanity_items),
        gen_max_new_tokens=int(GEN_MAX_NEW_TOKENS),
        items=items,
    )


def prepare(root=ROOT):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    raw_rows = fetch_inconsistent_rows_paginated(page_size=PAGE_SIZE, max_rows=MAX_FETCH_ROWS)
    plan = build_plan_from_rows(
        raw_rows,
        n_disc=N_DISC,
        n_conf=N_CONF,
        shuffle_seed=SHUFFLE_SEED,
    )
    freeze(root / "plan.json", plan)
    fs = plan["filter_stats"]
    disc_a = sum(1 for it in plan["items"] if it["role"] == "discovery" and it["targets"]["consistent"] == "A")
    conf_a = sum(1 for it in plan["items"] if it["role"] == "confirmatory" and it["targets"]["consistent"] == "A")
    print(
        f"Prepared Stage 31G bundle at {root}\n"
        f"  model={plan['model_id']} [chat], dataset={plan['dataset_id']} [{plan['dataset_split']}]\n"
        f"  filter_stats={json.dumps(fs)}\n"
        f"  sampled={plan['discovery_items']} disc (consistent A={disc_a}/{plan['discovery_items']}) / "
        f"{plan['confirmatory_items']} conf (consistent A={conf_a}/{plan['confirmatory_items']}) x {len(plan['arms'])} arms\n"
        f"  dataset_sha256={plan['dataset_sha256']}"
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

    remote = "/content/phase31-31g"
    try:
        mk = ROOT / "colab_mkdir.py"
        mk.write_text(f"import pathlib\npathlib.Path({remote!r}).mkdir(exist_ok=True)\n", encoding="utf8")
        require("colab", "exec", "-s", session, "-f", str(mk), "--timeout", "45")
        require("colab", "upload", "-s", session, str(ROOT / "plan.json"), f"{remote}/plan.json")
        script_path = Path(__file__).with_name("faitheval_inconsistent_31g_gpu.py")
        require("colab", "upload", "-s", session, str(script_path), f"{remote}/run_31g.py")

        launcher = f"""import os, sys, subprocess
from pathlib import Path
root = Path({remote!r})
pid = root / 'pid'
if pid.exists():
    print('Already launched', pid.read_text())
else:
    cmd = [sys.executable, '-u', '-c',
           "import subprocess,sys; from pathlib import Path; "
           "s=subprocess.call([sys.executable,'-u','{remote}/run_31g.py']); "
           "Path('{remote}/exit-code').write_text(str(s)); sys.exit(s)"]
    with (root / 'run.log').open('ab', buffering=0) as log:
        job = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                               env={{**os.environ, 'PYTHONUNBUFFERED': '1', 'PHASE31G_ROOT': {remote!r}}})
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
                    if any(w in s for w in ("Verified ", "Fetching", "Loaded", "Phase ", "Locked ", "Conf ", "Progress", "Traceback", "Error:"))
                ]
                if lines and lines[-1] != last_line:
                    last_line = lines[-1]
                    print("31g", last_line, flush=True)
            if st == 0 and marker.is_file():
                ev = marker.read_text().strip()
                check(ev == "0", f"Stage 31G failed with exit {ev}; inspect {log}")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Download, filter, and freeze plan.json")
    parser.add_argument("--run", action="store_true", help="Run GPU benchmark on Colab")
    parser.add_argument("--report", action="store_true", help="Generate report.md, summary.json, figure, SHA256SUMS")
    parser.add_argument("--all", action="store_true", help="Run prepare -> run -> report")
    parser.add_argument("--gpu", default="T4", choices=["T4", "L4", "A100"])
    parser.add_argument("--session", default=DEFAULT_SESSION)
    args = parser.parse_args()

    if not any((args.prepare, args.run, args.report, args.all)):
        parser.error("Specify at least one of --prepare, --run, --report, or --all")

    if args.prepare or args.all:
        prepare()
    if args.run or args.all:
        run_colab(gpu=args.gpu, session=args.session)
    if args.report or args.all:
        from .faitheval_inconsistent_31g_report import analyze
        analyze()


if __name__ == "__main__":
    main()
