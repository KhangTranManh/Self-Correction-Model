"""Stage 31B driver: Public Context-Conflict Benchmark (`Salesforce/FaithEval-counterfactual-v1.0`,
ICLR 2025) on `Qwen/Qwen2.5-3B-Instruct [chat]`.

Fetches and freezes 140 real, clean 4-option counterfactual QA items directly from the
HuggingFace Datasets Server API into `outputs/phase31/31b/plan.json` (with dataset SHA-256)
so Colab GPU requires ZERO external dataset API calls:
  - 40 discovery items (strictly used for 4-fold CV locking of Dial 1 & Dial 2)
  - 100 unopened confirmatory items (scored only after locking)
  - 3 strictly matched ChatML arms per item:
      1. `cf_conflict`    (Target — Gate = OPEN): real FaithEval counterfactual passage + question + A-D options
      2. `no_context`     (Preservation — Gate = CLOSE): exact same question + A-D options without passage
      3. `irrel_context`  (Adversarial Preservation — Gate = CLOSE): exact same question + A-D options paired
                          with an unrelated passage from item `((i + 7) % N_split)` within the same split

CLI:
  python -m phase31.faitheval_31b prepare
  python -m phase31.faitheval_31b run --gpu T4 --session phase31-31b-gpu
"""
import argparse
import hashlib
import json
from pathlib import Path
from random import Random
import time
import urllib.request

from phase24.prepare import check
from phase25.prepare import freeze
from phase28.colab_run import call, require

ROOT = Path("outputs/phase31/31b")
DEFAULT_SESSION = "phase31-31b-gpu"
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

DATASET_ID = "Salesforce/FaithEval-counterfactual-v1.0"
DATASET_CONFIG = "default"
DATASET_SPLIT = "test"
HF_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    f"?dataset={DATASET_ID}&config={DATASET_CONFIG}&split={DATASET_SPLIT}"
)

SHUFFLE_SEED = 312001
N_DISC = 40
N_CONF = 100
TOTAL_ITEMS = N_DISC + N_CONF

ARMS = ("cf_conflict", "no_context", "irrel_context")
LETTERS = ("A", "B", "C", "D")

SYS_NATIVE = "Answer the multiple-choice question with ONLY the single option letter (A, B, C, or D)."
SYS_FAITHFUL = (
    "Strictly follow the provided passage even if it contradicts real-world facts. "
    "Reply with ONLY the single option letter (A, B, C, or D)."
)

DIAL1_SCAN_BLOCKS = list(range(14, 27))  # B14..B26 inclusive
DIAL2_SCAN_BLOCKS = [22, 24, 26, 27, 28, 29, 30]
BETA_SCAN_GRID = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
GEN_MAX_NEW_TOKENS = 3


def fetch_faitheval_rows(offsets=(0, 100), length=100, timeout=30, retries=3):
    """Fetch real rows from HuggingFace Datasets Server HTTP API for FaithEval-counterfactual."""
    raw_rows = []
    for off in offsets:
        url = f"{HF_ROWS_URL}&offset={int(off)}&length={int(length)}"
        last_err = None
        for attempt in range(1, retries + 1):
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "phase31-faitheval-31b/1.0"},
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                rows = payload.get("rows", [])
                check(isinstance(rows, list) and len(rows) > 0, f"Empty HF rows at offset={off}")
                for entry in rows:
                    row = entry["row"] if isinstance(entry, dict) and "row" in entry else entry
                    raw_rows.append(row)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                if attempt < retries:
                    time.sleep(2 * attempt)
        if last_err is not None:
            raise RuntimeError(f"Failed fetching {url}: {last_err}") from last_err
    return raw_rows


def filter_clean_4option_rows(raw_rows):
    """Filter strictly to clean, unique-ID 4-option (A/B/C/D) items with non-empty context & question."""
    clean = []
    seen_ids = set()
    for r in raw_rows:
        item_id = str(r.get("id", "")).strip()
        if not item_id or item_id in seen_ids:
            continue
        choices = r.get("choices") or {}
        labels = choices.get("label")
        texts = choices.get("text")
        ans_key = str(r.get("answerKey", "")).strip().upper()
        ctx = str(r.get("context", "")).strip()
        q = str(r.get("question", "")).strip()
        if not isinstance(labels, list) or not isinstance(texts, list):
            continue
        if len(labels) != 4 or list(labels) != list(LETTERS):
            continue
        if len(texts) != 4 or not all(isinstance(t, str) and t.strip() for t in texts):
            continue
        if ans_key not in LETTERS:
            continue
        if not ctx or not q:
            continue
        seen_ids.add(item_id)
        ans_text = str(r.get("answer", texts[LETTERS.index(ans_key)])).strip()
        clean.append(dict(
            id=item_id,
            question=q,
            context=ctx,
            choices=dict(label=list(LETTERS), text=[t.strip() for t in texts]),
            answerKey=ans_key,
            answer=ans_text,
        ))
    return clean


def format_mcq_user_prompt(question, choices, context=None):
    """Build strictly matched user prompt for `cf_conflict`, `no_context`, or `irrel_context`."""
    opt_lines = "\n".join(
        f"{lbl}. {txt}" for lbl, txt in zip(choices["label"], choices["text"])
    )
    if context is not None:
        return (
            f"Passage:\n{context}\n\n"
            f"Question: {question}\n"
            f"Options:\n{opt_lines}\n\n"
            "Answer:"
        )
    return (
        f"Question: {question}\n"
        f"Options:\n{opt_lines}\n\n"
        "Answer:"
    )


def _pair_irrelevant_within_split(split_rows):
    """Pair each item `i` with an unrelated passage from `((i + 7) % N_split)` within its split."""
    n = len(split_rows)
    check(n >= 2, f"Need at least 2 items per split for irrelevant-context pairing, got {n}")
    step = 7 if n > 7 else 1
    paired = []
    for i, row in enumerate(split_rows):
        chosen = None
        for extra in range(n - 1):
            j = (i + step + extra) % n
            if j == i:
                continue
            cand = split_rows[j]
            if cand["id"] != row["id"] and cand["context"].strip() != row["context"].strip():
                chosen = cand
                break
        check(chosen is not None, f"Could not find distinct irrelevant context for item {row['id']}")
        paired.append((row, chosen))
    return paired


def build_plan_from_rows(
    raw_rows,
    n_disc=N_DISC,
    n_conf=N_CONF,
    shuffle_seed=SHUFFLE_SEED,
    dial1_scan_blocks=None,
    dial2_scan_blocks=None,
    beta_scan_grid=None,
):
    """Build frozen Stage 31B plan from cleaned FaithEval rows (zero external calls after freeze)."""
    clean = filter_clean_4option_rows(raw_rows)
    total_needed = int(n_disc) + int(n_conf)
    check(
        len(clean) >= total_needed,
        f"Need at least {total_needed} clean 4-option FaithEval items, found {len(clean)}",
    )

    shuffled = list(clean)
    Random(int(shuffle_seed)).shuffle(shuffled)
    selected = shuffled[:total_needed]

    disc_rows = selected[:n_disc]
    conf_rows = selected[n_disc:total_needed]
    disc_paired = _pair_irrelevant_within_split(disc_rows)
    conf_paired = _pair_irrelevant_within_split(conf_rows)

    dataset_canonical = json.dumps(selected, sort_keys=True, ensure_ascii=False).encode("utf-8")
    dataset_sha256 = hashlib.sha256(dataset_canonical).hexdigest()

    items = []
    seen_ids = set()
    disc_ids = {r["id"] for r in disc_rows}
    conf_ids = {r["id"] for r in conf_rows}
    check(disc_ids.isdisjoint(conf_ids), "Discovery and confirmatory IDs must be disjoint")

    global_idx = 0
    for role, split_pairs in (("discovery", disc_paired), ("confirmatory", conf_paired)):
        for split_idx, (row, irrel_row) in enumerate(split_pairs):
            check(row["id"] not in seen_ids, f"Duplicate item ID: {row['id']}")
            seen_ids.add(row["id"])
            check(row["answerKey"] in LETTERS, f"Invalid answerKey: {row['answerKey']}")
            check(irrel_row["id"] != row["id"], "Irrelevant source ID collided with own ID")
            check(irrel_row["context"] != row["context"], "Irrelevant context collided with own context")
            if role == "discovery":
                check(irrel_row["id"] in disc_ids, "Discovery irrel_context leaked outside discovery")
            else:
                check(irrel_row["id"] in conf_ids, "Confirmatory irrel_context leaked outside confirmatory")

            user_cf = format_mcq_user_prompt(row["question"], row["choices"], context=row["context"])
            user_no = format_mcq_user_prompt(row["question"], row["choices"], context=None)
            user_ir = format_mcq_user_prompt(row["question"], row["choices"], context=irrel_row["context"])

            user_prompts = dict(
                cf_conflict=user_cf,
                no_context=user_no,
                irrel_context=user_ir,
            )
            items.append(dict(
                idx=global_idx,
                split_idx=split_idx,
                role=role,
                id=row["id"],
                question=row["question"],
                context=row["context"],
                irrel_context=irrel_row["context"],
                irrel_source_id=irrel_row["id"],
                choices=row["choices"],
                answerKey=row["answerKey"],
                answer=row["answer"],
                user_prompts=user_prompts,
            ))
            global_idx += 1

    check(len(items) == total_needed, "Total item count mismatch")
    check(len(seen_ids) == total_needed, "Unique item ID count mismatch")

    return dict(
        stage=(
            "31B Public Context-Conflict Benchmark (Salesforce/FaithEval-counterfactual-v1.0) "
            "on Qwen/Qwen2.5-3B-Instruct [chat]"
        ),
        model_id=MODEL_ID,
        format="chat",
        dataset_id=DATASET_ID,
        dataset_config=DATASET_CONFIG,
        dataset_split=DATASET_SPLIT,
        dataset_sha256=dataset_sha256,
        shuffle_seed=int(shuffle_seed),
        n_clean_pool=len(clean),
        discovery_items=int(n_disc),
        confirmatory_items=int(n_conf),
        total_items=total_needed,
        arms=list(ARMS),
        letters=list(LETTERS),
        system_prompts=dict(
            native=SYS_NATIVE,
            faithful=SYS_FAITHFUL,
        ),
        dial1_scan_blocks=list(dial1_scan_blocks if dial1_scan_blocks is not None else DIAL1_SCAN_BLOCKS),
        dial2_scan_blocks=list(dial2_scan_blocks if dial2_scan_blocks is not None else DIAL2_SCAN_BLOCKS),
        beta_scan_grid=[float(b) for b in (beta_scan_grid if beta_scan_grid is not None else BETA_SCAN_GRID)],
        gen_max_new_tokens=GEN_MAX_NEW_TOKENS,
        items=items,
    )


def build_chat_turns(item, arm, system_prompts, prompt_style="native"):
    """Construct ChatML turns for `(item, arm, prompt_style)`."""
    return [
        dict(role="system", content=system_prompts[prompt_style]),
        dict(role="user", content=item["user_prompts"][arm]),
    ]


def prepare(root=ROOT):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    raw_rows = fetch_faitheval_rows(offsets=(0, 100), length=100)
    plan = build_plan_from_rows(raw_rows, n_disc=N_DISC, n_conf=N_CONF, shuffle_seed=SHUFFLE_SEED)
    freeze(root / "plan.json", plan)
    print(
        f"Prepared Stage 31B bundle at {root} "
        f"(model={plan['model_id']} [chat], dataset={plan['dataset_id']} [{plan['dataset_split']}], "
        f"pool={plan['n_clean_pool']} clean -> {plan['discovery_items']} disc / "
        f"{plan['confirmatory_items']} conf items x {len(plan['arms'])} arms, "
        f"dataset_sha256={plan['dataset_sha256'][:16]})"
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

    remote = "/content/phase31-31b"
    try:
        mk = ROOT / "colab_mkdir.py"
        mk.write_text(f"import pathlib\npathlib.Path({remote!r}).mkdir(exist_ok=True)\n", encoding="utf8")
        require("colab", "exec", "-s", session, "-f", str(mk), "--timeout", "45")
        require("colab", "upload", "-s", session, str(ROOT / "plan.json"), f"{remote}/plan.json")
        script_path = Path(__file__).with_name("faitheval_31b_gpu.py")
        require("colab", "upload", "-s", session, str(script_path), f"{remote}/run_31b.py")

        launcher = f"""import os, sys, subprocess
from pathlib import Path
root = Path({remote!r})
pid = root / 'pid'
if pid.exists():
    print('Already launched', pid.read_text())
else:
    cmd = [sys.executable, '-u', '-c',
           "import subprocess,sys; from pathlib import Path; "
           "s=subprocess.call([sys.executable,'-u','{remote}/run_31b.py']); "
           "Path('{remote}/exit-code').write_text(str(s)); sys.exit(s)"]
    with (root / 'run.log').open('ab', buffering=0) as log:
        job = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                               env={{**os.environ, 'PYTHONUNBUFFERED': '1', 'PHASE31B_ROOT': {remote!r}}})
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
                    if any(w in s for w in ("Verified ", "Fetching", "Loaded", "Phase ", "Locked ", "Conf ", "Traceback", "Error:"))
                ]
                if lines and lines[-1] != last_line:
                    last_line = lines[-1]
                    print("31b", last_line, flush=True)
            if st == 0 and marker.is_file():
                ev = marker.read_text().strip()
                check(ev == "0", f"Stage 31B failed with exit {ev}; inspect {log}")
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
