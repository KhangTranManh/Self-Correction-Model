"""Stage 31D driver: Larger, Fairer Public Context-Conflict Benchmark
(`Salesforce/FaithEval-counterfactual-v1.0`, ICLR 2025) on `Qwen/Qwen2.5-3B-Instruct [chat]`.

Directly extends Stage 31B to answer reviewer critiques honestly:
  - Fetches paginated rows from HuggingFace Datasets Server `/rows` API (`offset=0,100,...` up to 800)
  - Filters strictly to clean 4-option `A/B/C/D` items and dedupes by `id`
  - Excludes EVERY item `id` used in Stage 31B (`outputs/phase31/31b/plan.json`) so 31D is 100% fresh
  - Shuffles with seed `314001`, splits into 80 discovery + up to 400 confirmatory items (target >= 300)
  - Freezes all items + `dataset_sha256` into `outputs/phase31/31d/plan.json` (zero network on Colab)
  - Evaluates CAD (`cad_a05`, `cad_a10`, `cad_prompt_a10`), fair CAST (`cast_fair` trained WITH
    `irrel_context` negatives), original CAST (`cast_orig`), `ours_gated_steer` (3-tier ridge),
    `prompt_faithful`, `prompt_plus_ours`, and steering/ablation controls.

CLI:
  python -m phase31.faitheval_31d prepare
  python -m phase31.faitheval_31d run --gpu T4 --session phase31-31d-gpu
"""
import argparse
import hashlib
import json
from pathlib import Path
from random import Random
import time
import urllib.error
import urllib.request

from phase24.prepare import check
from phase25.prepare import freeze
from phase28.colab_run import call, require
from .faitheval_31b import (
    ARMS,
    BETA_SCAN_GRID,
    DATASET_CONFIG,
    DATASET_ID,
    DATASET_SPLIT,
    DIAL1_SCAN_BLOCKS,
    DIAL2_SCAN_BLOCKS,
    GEN_MAX_NEW_TOKENS,
    HF_ROWS_URL,
    LETTERS,
    MODEL_ID,
    SYS_FAITHFUL,
    SYS_NATIVE,
    _pair_irrelevant_within_split,
    filter_clean_4option_rows,
    format_mcq_user_prompt,
)

ROOT = Path("outputs/phase31/31d")
PLAN_31B_PATH = Path("outputs/phase31/31b/plan.json")
DEFAULT_SESSION = "phase31-31d-gpu"

SHUFFLE_SEED = 314001
N_DISC = 80
MAX_CONF = 400
PAGE_SIZE = 100
MAX_FETCH_ROWS = 800


def fetch_faitheval_rows_paginated(page_size=PAGE_SIZE, max_rows=MAX_FETCH_ROWS, timeout=30, retries=3):
    """Fetch rows from HuggingFace Datasets Server `/rows` API in pages of `page_size` up to `max_rows`.

    Stops early when fewer than `page_size` rows are returned (end of split) or `max_rows` reached.
    """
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
                    headers={"User-Agent": "phase31-faitheval-31d/1.0"},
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


def load_31b_excluded_ids(plan_31b_path=PLAN_31B_PATH):
    """Load all item IDs used in Stage 31B so Stage 31D is 100% disjoint."""
    p = Path(plan_31b_path)
    check(p.is_file(), f"Stage 31B plan not found at {p}; cannot guarantee 31D disjointness")
    plan_31b = json.loads(p.read_text(encoding="utf-8"))
    ids = {str(it["id"]).strip() for it in plan_31b.get("items", []) if str(it.get("id", "")).strip()}
    check(len(ids) > 0, f"No item IDs found in {p}")
    return ids


def build_plan_from_rows(
    raw_rows,
    exclude_ids=(),
    n_disc=N_DISC,
    max_conf=MAX_CONF,
    shuffle_seed=SHUFFLE_SEED,
    dial1_scan_blocks=None,
    dial2_scan_blocks=None,
    beta_scan_grid=None,
):
    """Build frozen Stage 31D plan from cleaned FaithEval rows, strictly excluding `exclude_ids`."""
    exclude_set = {str(i).strip() for i in exclude_ids if str(i).strip()}
    clean_all = filter_clean_4option_rows(raw_rows)
    fresh = [r for r in clean_all if r["id"] not in exclude_set]
    excluded_hit = len(clean_all) - len(fresh)

    n_disc = int(n_disc)
    max_conf = int(max_conf)
    check(
        len(fresh) >= n_disc + 2,
        f"Need at least {n_disc + 2} fresh clean 4-option items after excluding 31B, found {len(fresh)}",
    )
    n_conf = min(max_conf, len(fresh) - n_disc)
    total_selected = n_disc + n_conf

    shuffled = list(fresh)
    Random(int(shuffle_seed)).shuffle(shuffled)
    selected = shuffled[:total_selected]

    disc_rows = selected[:n_disc]
    conf_rows = selected[n_disc:total_selected]
    disc_paired = _pair_irrelevant_within_split(disc_rows)
    conf_paired = _pair_irrelevant_within_split(conf_rows)

    dataset_canonical = json.dumps(selected, sort_keys=True, ensure_ascii=False).encode("utf-8")
    dataset_sha256 = hashlib.sha256(dataset_canonical).hexdigest()

    items = []
    seen_ids = set()
    disc_ids = {r["id"] for r in disc_rows}
    conf_ids = {r["id"] for r in conf_rows}
    check(disc_ids.isdisjoint(conf_ids), "Discovery and confirmatory IDs must be disjoint")
    check(disc_ids.isdisjoint(exclude_set), "Discovery IDs overlapped with excluded 31B IDs")
    check(conf_ids.isdisjoint(exclude_set), "Confirmatory IDs overlapped with excluded 31B IDs")

    global_idx = 0
    for role, split_pairs in (("discovery", disc_paired), ("confirmatory", conf_paired)):
        for split_idx, (row, irrel_row) in enumerate(split_pairs):
            check(row["id"] not in seen_ids, f"Duplicate item ID: {row['id']}")
            check(row["id"] not in exclude_set, f"Excluded 31B item ID leaked: {row['id']}")
            seen_ids.add(row["id"])
            check(row["answerKey"] in LETTERS, f"Invalid answerKey: {row['answerKey']}")
            check(irrel_row["id"] != row["id"], "Irrelevant source ID collided with own ID")
            check(irrel_row["context"] != row["context"], "Irrelevant context collided with own context")
            if role == "discovery":
                check(irrel_row["id"] in disc_ids, "Discovery irrel_context leaked outside discovery")
            else:
                check(irrel_row["id"] in conf_ids, "Confirmatory irrel_context leaked outside confirmatory")

            user_prompts = dict(
                cf_conflict=format_mcq_user_prompt(row["question"], row["choices"], context=row["context"]),
                no_context=format_mcq_user_prompt(row["question"], row["choices"], context=None),
                irrel_context=format_mcq_user_prompt(row["question"], row["choices"], context=irrel_row["context"]),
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

    check(len(items) == total_selected, "Total item count mismatch")
    check(len(seen_ids) == total_selected, "Unique item ID count mismatch")

    return dict(
        stage=(
            "31D Larger Fair FaithEval Baselines (CAD + Fair CAST + Prompt+Ours) "
            "on Qwen/Qwen2.5-3B-Instruct [chat]"
        ),
        model_id=MODEL_ID,
        format="chat",
        dataset_id=DATASET_ID,
        dataset_config=DATASET_CONFIG,
        dataset_split=DATASET_SPLIT,
        dataset_sha256=dataset_sha256,
        shuffle_seed=int(shuffle_seed),
        n_raw_fetched=len(raw_rows),
        n_clean_total=len(clean_all),
        n_excluded_31b_input=len(exclude_set),
        n_excluded_31b_matched=int(excluded_hit),
        n_clean_pool=len(fresh),
        discovery_items=n_disc,
        confirmatory_items=n_conf,
        total_items=total_selected,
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


def prepare(root=ROOT, plan_31b_path=PLAN_31B_PATH):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    exclude_ids = load_31b_excluded_ids(plan_31b_path)
    raw_rows = fetch_faitheval_rows_paginated(page_size=PAGE_SIZE, max_rows=MAX_FETCH_ROWS)
    plan = build_plan_from_rows(
        raw_rows,
        exclude_ids=exclude_ids,
        n_disc=N_DISC,
        max_conf=MAX_CONF,
        shuffle_seed=SHUFFLE_SEED,
    )
    freeze(root / "plan.json", plan)
    print(
        f"Prepared Stage 31D bundle at {root} "
        f"(model={plan['model_id']} [chat], dataset={plan['dataset_id']} [{plan['dataset_split']}], "
        f"fetched={plan['n_raw_fetched']}, clean_total={plan['n_clean_total']}, "
        f"excluded_31b={plan['n_excluded_31b_matched']}/{plan['n_excluded_31b_input']}, "
        f"fresh_pool={plan['n_clean_pool']} -> {plan['discovery_items']} disc / "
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

    remote = "/content/phase31-31d"
    try:
        mk = ROOT / "colab_mkdir.py"
        mk.write_text(f"import pathlib\npathlib.Path({remote!r}).mkdir(exist_ok=True)\n", encoding="utf8")
        require("colab", "exec", "-s", session, "-f", str(mk), "--timeout", "45")
        require("colab", "upload", "-s", session, str(ROOT / "plan.json"), f"{remote}/plan.json")
        script_path = Path(__file__).with_name("faitheval_31d_gpu.py")
        require("colab", "upload", "-s", session, str(script_path), f"{remote}/run_31d.py")

        launcher = f"""import os, sys, subprocess
from pathlib import Path
root = Path({remote!r})
pid = root / 'pid'
if pid.exists():
    print('Already launched', pid.read_text())
else:
    cmd = [sys.executable, '-u', '-c',
           "import subprocess,sys; from pathlib import Path; "
           "s=subprocess.call([sys.executable,'-u','{remote}/run_31d.py']); "
           "Path('{remote}/exit-code').write_text(str(s)); sys.exit(s)"]
    with (root / 'run.log').open('ab', buffering=0) as log:
        job = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                               env={{**os.environ, 'PYTHONUNBUFFERED': '1', 'PHASE31D_ROOT': {remote!r}}})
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
                    print("31d", last_line, flush=True)
            if st == 0 and marker.is_file():
                ev = marker.read_text().strip()
                check(ev == "0", f"Stage 31D failed with exit {ev}; inspect {log}")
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
