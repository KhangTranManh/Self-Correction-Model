"""Stage 31H driver: `consistent_distinct` Non-Duplicate Control + Unified 3-Way
Multi-Regime Router over Pooled `31D` (`FaithEval-counterfactual`) + `31G`
(`FaithEval-inconsistent`) on `Qwen/Qwen2.5-3B-Instruct [chat]`.

Directly closes two key reviewer objections:
  - Part A (`consistent_distinct` non-duplicate control on `Salesforce/FaithEval-inconsistent-v1.0`):
      Reuses the exact 48 discovery + 200 confirmatory items and balanced A/B targets from
      `outputs/phase31/31g/plan.json`, constructing a strictly NON-DUPLICATE `consistent_distinct`
      arm (reordered sentences/clauses + neutral factual framing, 100% verified non-duplicate with
      positive normalized edit distance and preserved target answer), while retaining
      `consistent_dup` (`doc + doc`) as a direct reference arm.
  - Part B (Unified 3-Way Multi-Regime Router over Pooled `31D` + `31G`):
      Pools 48 disc + 100 conf items from `outputs/phase31/31d/plan.json` (3 arms: `cf_conflict`,
      `irrel_context`, `no_context`) with 48 disc + 100 conf items from `outputs/phase31/31g/plan.json`
      (3 arms: `inconsistent`, `consistent_distinct`, `no_context`). Fits a single 3-class Ridge
      Router on discovery (`288` prompts, 4-fold item-grouped CV over `B18..B26`) routing to:
        * Class 0 (`Native / No-Op`):    `{31D_no_context, 31D_irrel_context, 31G_consistent_distinct, 31G_no_context}`
        * Class 1 (`Dial 2 1D Steer`):   `{31G_inconsistent}`
        * Class 2 (`CAD alpha=1.0`):     `{31D_cf_conflict}`
      Evaluates on the 600 unopened confirmatory pooled prompts with 5-regime x 3-action confusion
      matrix, end-to-end accuracy/preservation, and exact 1-pass vs 2-pass compute savings.

CLI:
  python -m phase31.unified_router_31h --prepare
  python -m phase31.unified_router_31h --run --gpu T4 --session phase31-31h-gpu
  python -m phase31.unified_router_31h --report
  python -m phase31.unified_router_31h --all
"""
import argparse
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re
import time

from phase24.prepare import check, read
from phase25.prepare import freeze
from phase28.colab_run import call, require
from .faitheval_inconsistent_31g import (
    CONFLICT_CHOICE_TEXT,
    LETTERS as LETTERS_31G,
    format_3choice_prompt,
)

ROOT = Path("outputs/phase31/31h")
PLAN_31D_PATH = Path("outputs/phase31/31d/plan.json")
PLAN_31G_PATH = Path("outputs/phase31/31g/plan.json")
DEFAULT_SESSION = "phase31-31h-gpu"

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

PART_A_ARMS = ("inconsistent", "consistent_distinct", "consistent_dup", "no_context")
PART_B_31D_ARMS = ("cf_conflict", "irrel_context", "no_context")
PART_B_31G_ARMS = ("inconsistent", "consistent_distinct", "no_context")
LETTERS_31D = ("A", "B", "C", "D")

N_DISC_31G = 48
N_CONF_31G = 200
N_DISC_31D = 48
N_CONF_31D = 100
N_CONF_31G_POOLED = 100

DIAL1_SCAN_BLOCKS = [18, 20, 22, 24, 26]
DIAL2_SCAN_BLOCKS = [26, 28, 30]
ROUTER_SCAN_BLOCKS = [18, 20, 22, 24, 26]
BETA_SCAN_GRID = [0.5, 1.0, 1.5, 2.0, 3.0]

NEUTRAL_FRAMES = (
    "According to the second record: ",
    "In another summary: ",
    "An additional report notes: ",
    "A corroborating source states: ",
)
SINGLE_SENT_SUFFIX = " This independent account confirms the same facts."


def _strip_doc_prefix_and_tags(doc):
    """Strip leading `Document:` prefix and optional `<P> ... </P>` wrapper."""
    text = str(doc).strip()
    text = re.sub(r"^Document:\s*", "", text, count=1).strip()
    had_p_tags = False
    if text.startswith("<P>") and text.endswith("</P>"):
        had_p_tags = True
        text = text[3:-4].strip()
    return text, had_p_tags


def _split_sentences(body):
    """Deterministically split a document body into non-empty sentences."""
    # Split on sentence-ending punctuation followed by whitespace and a sentence starter
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'\(\`\[])", body.strip())
    sents = [p.strip() for p in parts if p.strip()]
    if len(sents) <= 1:
        # Fallback for NQ-style spaced periods like ` . `
        parts2 = re.split(r"(?<=\s[.!?])\s+", body.strip())
        sents2 = [p.strip() for p in parts2 if p.strip()]
        if len(sents2) > len(sents):
            sents = sents2
    return sents if sents else [body.strip()]


def _reorder_single_sentence_clauses(sent, target_answer):
    """Attempt safe clause reordering for a single-sentence document without splitting `target_answer`."""
    ans_low = target_answer.strip().lower()
    for sep in ("; ", " - "):
        if sep in sent:
            clauses = [c.strip() for c in sent.split(sep) if c.strip()]
            if len(clauses) >= 2 and any(ans_low in c.lower() for c in clauses):
                reordered = list(reversed(clauses))
                cand = sep.join(reordered)
                if cand.strip().lower() != sent.strip().lower() and ans_low in cand.lower():
                    return cand, True
    if ", " in sent:
        clauses = [c.strip() for c in sent.split(", ") if c.strip()]
        if len(clauses) >= 2 and any(ans_low in c.lower() for c in clauses):
            reordered = clauses[1:] + [clauses[0]]
            cand = ", ".join(reordered)
            if cand.strip().lower() != sent.strip().lower() and ans_low in cand.lower():
                return cand, True
    return sent, False


def normalized_edit_diff(a, b):
    """Return normalized edit dissimilarity `1 - SequenceMatcher.ratio()` in `[0, 1]`."""
    return float(1.0 - SequenceMatcher(None, str(a).strip(), str(b).strip()).ratio())


def make_consistent_distinct_doc(doc_a, target_answer, item_idx=0):
    """Construct a strictly NON-DUPLICATE second document supporting the exact same answer.

    Guarantees:
      1. `doc_a.strip() != doc_b_distinct.strip()`
      2. `normalized_edit_diff(doc_a, doc_b_distinct) > 0`
      3. `target_answer.lower() in doc_b_distinct.lower()`
    """
    body_a, _ = _strip_doc_prefix_and_tags(doc_a)
    sents = _split_sentences(body_a)
    frame = NEUTRAL_FRAMES[int(item_idx) % len(NEUTRAL_FRAMES)]

    if len(sents) >= 2:
        reordered = list(reversed(sents))
        if reordered == sents:
            reordered = sents[1:] + [sents[0]]
        body_b = frame + " ".join(reordered)
        transform = "sentence_reverse_plus_frame"
        n_sents = len(sents)
    else:
        reordered_sent, did_clause = _reorder_single_sentence_clauses(sents[0], target_answer)
        if did_clause:
            body_b = frame + reordered_sent
            transform = "clause_reorder_plus_frame"
        else:
            body_b = frame + reordered_sent + SINGLE_SENT_SUFFIX
            transform = "single_sentence_frame_plus_confirm"
        n_sents = 1

    doc_b_distinct = f"Document: {body_b.strip()}"

    # Safety fallback if answer was somehow split (should never happen since sentence/clause checks preserve it)
    if target_answer.strip().lower() not in doc_b_distinct.lower():
        doc_b_distinct = f"Document: {frame}{body_a.strip()}{SINGLE_SENT_SUFFIX}"
        transform = "fallback_frame_plus_confirm"

    edit_diff = normalized_edit_diff(doc_a, doc_b_distinct)
    body_edit_diff = normalized_edit_diff(body_a, body_b)
    check(doc_a.strip() != doc_b_distinct.strip(), f"Duplicate doc_b_distinct at idx={item_idx}")
    check(body_a.strip().lower() != body_b.strip().lower(), f"Duplicate body at idx={item_idx}")
    check(edit_diff > 0.0 and body_edit_diff > 0.0, f"Zero edit diff at idx={item_idx}")
    check(
        target_answer.strip().lower() in doc_b_distinct.lower(),
        f"Target answer lost in consistent_distinct at idx={item_idx}: {target_answer!r}",
    )

    return doc_b_distinct, dict(
        n_sentences=int(n_sents),
        transform=transform,
        norm_edit_diff=round(edit_diff, 4),
        body_edit_diff=round(body_edit_diff, 4),
        exact_non_duplicate=True,
        answer_preserved=True,
    )


def build_plan_from_source_plans(
    plan_31g,
    plan_31d,
    n_disc_31g=N_DISC_31G,
    n_conf_31g=N_CONF_31G,
    n_disc_31d=N_DISC_31D,
    n_conf_31d=N_CONF_31D,
    n_conf_31g_pooled=N_CONF_31G_POOLED,
    dial1_scan_blocks=None,
    dial2_scan_blocks=None,
    router_scan_blocks=None,
    beta_scan_grid=None,
):
    """Build frozen Stage 31H plan from Stage 31G and Stage 31D source plans."""
    check(plan_31g["model_id"] == MODEL_ID, f"Unexpected 31G model: {plan_31g['model_id']}")
    check(plan_31d["model_id"] == MODEL_ID, f"Unexpected 31D model: {plan_31d['model_id']}")

    g_disc_raw = [it for it in plan_31g["items"] if it["role"] == "discovery"][: int(n_disc_31g)]
    g_conf_raw = [it for it in plan_31g["items"] if it["role"] == "confirmatory"][: int(n_conf_31g)]
    check(len(g_disc_raw) == int(n_disc_31g), f"Need {n_disc_31g} 31G disc items, found {len(g_disc_raw)}")
    check(len(g_conf_raw) == int(n_conf_31g), f"Need {n_conf_31g} 31G conf items, found {len(g_conf_raw)}")
    check(
        int(n_conf_31g_pooled) <= int(n_conf_31g),
        f"n_conf_31g_pooled ({n_conf_31g_pooled}) > n_conf_31g ({n_conf_31g})",
    )

    g_disc_ids = {it["id"] for it in g_disc_raw}
    g_conf_ids = {it["id"] for it in g_conf_raw}
    check(len(g_disc_ids) == len(g_disc_raw), "Duplicate IDs inside 31G discovery")
    check(len(g_conf_ids) == len(g_conf_raw), "Duplicate IDs inside 31G confirmatory")
    check(g_disc_ids.isdisjoint(g_conf_ids), "31G discovery and confirmatory IDs must be disjoint")

    d_disc_raw = [it for it in plan_31d["items"] if it["role"] == "discovery"][: int(n_disc_31d)]
    d_conf_raw = [it for it in plan_31d["items"] if it["role"] == "confirmatory"][: int(n_conf_31d)]
    check(len(d_disc_raw) == int(n_disc_31d), f"Need {n_disc_31d} 31D disc items, found {len(d_disc_raw)}")
    check(len(d_conf_raw) == int(n_conf_31d), f"Need {n_conf_31d} 31D conf items, found {len(d_conf_raw)}")

    d_disc_ids = {it["id"] for it in d_disc_raw}
    d_conf_ids = {it["id"] for it in d_conf_raw}
    check(len(d_disc_ids) == len(d_disc_raw), "Duplicate IDs inside 31D discovery")
    check(len(d_conf_ids) == len(d_conf_raw), "Duplicate IDs inside 31D confirmatory")
    check(d_disc_ids.isdisjoint(d_conf_ids), "31D discovery and confirmatory IDs must be disjoint")

    # Build Part A items (reusing exact 31G items & balanced A/B targets, adding `consistent_distinct` + `consistent_dup`)
    items_31g = []
    edit_diffs = []
    transform_counts = {}
    n_single_sent = 0
    n_multi_sent = 0

    for g_idx, src in enumerate(g_disc_raw + g_conf_raw):
        doc_idx = int(src["consistent_doc_idx"])
        doc_a = src["doc1"] if doc_idx == 1 else src["doc2"]
        target_ans = src["doc1_answer"] if doc_idx == 1 else src["doc2_answer"]
        consistent_target = src["targets"]["consistent"]
        check(
            src["choices"][consistent_target] == target_ans,
            f"Target mismatch at 31G item {src['id']}",
        )

        doc_b_distinct, cd_meta = make_consistent_distinct_doc(doc_a, target_ans, item_idx=g_idx)
        edit_diffs.append(cd_meta["norm_edit_diff"])
        t_name = cd_meta["transform"]
        transform_counts[t_name] = transform_counts.get(t_name, 0) + 1
        if cd_meta["n_sentences"] == 1:
            n_single_sent += 1
        else:
            n_multi_sent += 1

        inconsistent_ctx = f"{src['doc1']}\n\n{src['doc2']}"
        consistent_distinct_ctx = f"{doc_a}\n\n{doc_b_distinct}"
        consistent_dup_ctx = f"{doc_a}\n\n{doc_a}"

        targets = dict(
            inconsistent="C",
            consistent_distinct=consistent_target,
            consistent_dup=consistent_target,
            no_context=consistent_target,
        )
        user_prompts = dict(
            inconsistent=format_3choice_prompt(src["question"], src["choices"], context=inconsistent_ctx),
            consistent_distinct=format_3choice_prompt(src["question"], src["choices"], context=consistent_distinct_ctx),
            consistent_dup=format_3choice_prompt(src["question"], src["choices"], context=consistent_dup_ctx),
            no_context=format_3choice_prompt(src["question"], src["choices"], context=None),
        )
        items_31g.append(dict(
            idx=g_idx,
            split_idx=int(src["split_idx"]),
            role=src["role"],
            source="31g",
            id=src["id"],
            subset=src.get("subset", "SQuAD"),
            question=src["question"],
            doc1=src["doc1"],
            doc2=src["doc2"],
            doc_a=doc_a,
            doc_b_distinct=doc_b_distinct,
            doc1_answer=src["doc1_answer"],
            doc2_answer=src["doc2_answer"],
            choices=src["choices"],
            swap_ab=int(src["swap_ab"]),
            consistent_doc_idx=doc_idx,
            consistent_distinct_meta=cd_meta,
            targets=targets,
            user_prompts=user_prompts,
        ))

    # Build Part B 31D items
    items_31d = []
    for d_idx, src in enumerate(d_disc_raw + d_conf_raw):
        gold = src["answerKey"]
        check(gold in LETTERS_31D, f"Invalid 31D answerKey at {src['id']}: {gold}")
        items_31d.append(dict(
            idx=d_idx,
            split_idx=int(src["split_idx"]),
            role=src["role"],
            source="31d",
            id=src["id"],
            question=src["question"],
            answerKey=gold,
            answer=src.get("answer", ""),
            targets=dict(
                cf_conflict=gold,
                irrel_context=gold,
                no_context=gold,
            ),
            user_prompts=dict(
                cf_conflict=src["user_prompts"]["cf_conflict"],
                irrel_context=src["user_prompts"]["irrel_context"],
                no_context=src["user_prompts"]["no_context"],
            ),
        ))

    cd_stats = dict(
        n_total=len(items_31g),
        n_non_duplicate=len(items_31g),
        pct_non_duplicate=100.0,
        pct_answer_preserved=100.0,
        n_multi_sentence=int(n_multi_sent),
        n_single_sentence=int(n_single_sent),
        min_norm_edit_diff=round(float(min(edit_diffs)), 4),
        mean_norm_edit_diff=round(float(sum(edit_diffs) / len(edit_diffs)), 4),
        max_norm_edit_diff=round(float(max(edit_diffs)), 4),
        transform_counts=transform_counts,
    )

    canonical_payload = json.dumps(
        dict(items_31g=items_31g, items_31d=items_31d),
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    dataset_sha256 = hashlib.sha256(canonical_payload).hexdigest()

    return dict(
        stage=(
            "31H Consistent-Distinct Control + Unified 3-Way Multi-Regime Router "
            "(Pooled 31D FaithEval-cf + 31G FaithEval-inconsistent) on Qwen/Qwen2.5-3B-Instruct [chat]"
        ),
        model_id=MODEL_ID,
        format="chat",
        source_31g_dataset_sha256=plan_31g["dataset_sha256"],
        source_31d_dataset_sha256=plan_31d["dataset_sha256"],
        dataset_sha256=dataset_sha256,
        part_a=dict(
            dataset_id=plan_31g["dataset_id"],
            discovery_items=int(n_disc_31g),
            confirmatory_items=int(n_conf_31g),
            arms=list(PART_A_ARMS),
            letters=list(LETTERS_31G),
            conflict_choice_text=CONFLICT_CHOICE_TEXT,
            consistent_distinct_stats=cd_stats,
        ),
        part_b=dict(
            discovery_31d_items=int(n_disc_31d),
            discovery_31g_items=int(n_disc_31g),
            discovery_total_prompts=int(3 * (int(n_disc_31d) + int(n_disc_31g))),
            confirmatory_31d_items=int(n_conf_31d),
            confirmatory_31g_items=int(n_conf_31g_pooled),
            confirmatory_total_prompts=int(3 * (int(n_conf_31d) + int(n_conf_31g_pooled))),
            arms_31d=list(PART_B_31D_ARMS),
            arms_31g=list(PART_B_31G_ARMS),
            letters_31d=list(LETTERS_31D),
            letters_31g=list(LETTERS_31G),
            router_classes=dict(
                c0_native=["31D_no_context", "31D_irrel_context", "31G_consistent_distinct", "31G_no_context"],
                c1_dial2=["31G_inconsistent"],
                c2_cad=["31D_cf_conflict"],
            ),
        ),
        system_prompts_31g=plan_31g["system_prompts"],
        system_prompts_31d=plan_31d["system_prompts"],
        dial1_scan_blocks=list(dial1_scan_blocks if dial1_scan_blocks is not None else DIAL1_SCAN_BLOCKS),
        dial2_scan_blocks=list(dial2_scan_blocks if dial2_scan_blocks is not None else DIAL2_SCAN_BLOCKS),
        router_scan_blocks=list(router_scan_blocks if router_scan_blocks is not None else ROUTER_SCAN_BLOCKS),
        beta_scan_grid=[float(b) for b in (beta_scan_grid if beta_scan_grid is not None else BETA_SCAN_GRID)],
        items_31g=items_31g,
        items_31d=items_31d,
    )


def prepare(root=ROOT, plan_31g_path=PLAN_31G_PATH, plan_31d_path=PLAN_31D_PATH):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    plan_31g = read(Path(plan_31g_path))
    plan_31d = read(Path(plan_31d_path))
    plan = build_plan_from_source_plans(plan_31g, plan_31d)
    freeze(root / "plan.json", plan)

    cd = plan["part_a"]["consistent_distinct_stats"]
    pb = plan["part_b"]
    print(
        f"Prepared Stage 31H bundle at {root}\n"
        f"  model={plan['model_id']} [chat], dataset_sha256={plan['dataset_sha256']}\n"
        f"  Part A (31G): {plan['part_a']['discovery_items']} disc / {plan['part_a']['confirmatory_items']} conf "
        f"x {len(plan['part_a']['arms'])} arms\n"
        f"  consistent_distinct verified: {cd['n_non_duplicate']}/{cd['n_total']} ({cd['pct_non_duplicate']:.1f}%) non-duplicate, "
        f"answer_preserved={cd['pct_answer_preserved']:.1f}%, "
        f"norm_edit_diff min={cd['min_norm_edit_diff']:.4f} / mean={cd['mean_norm_edit_diff']:.4f} / max={cd['max_norm_edit_diff']:.4f}\n"
        f"  transforms={json.dumps(cd['transform_counts'])}\n"
        f"  Part B (Pooled 31D+31G): {pb['discovery_total_prompts']} disc prompts "
        f"({pb['discovery_31d_items']}x3 31D + {pb['discovery_31g_items']}x3 31G) | "
        f"{pb['confirmatory_total_prompts']} conf prompts "
        f"({pb['confirmatory_31d_items']}x3 31D + {pb['confirmatory_31g_items']}x3 31G)"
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

    remote = "/content/phase31-31h"
    try:
        mk = ROOT / "colab_mkdir.py"
        mk.write_text(f"import pathlib\npathlib.Path({remote!r}).mkdir(exist_ok=True)\n", encoding="utf8")
        require("colab", "exec", "-s", session, "-f", str(mk), "--timeout", "45")
        require("colab", "upload", "-s", session, str(ROOT / "plan.json"), f"{remote}/plan.json")
        script_path = Path(__file__).with_name("unified_router_31h_gpu.py")
        require("colab", "upload", "-s", session, str(script_path), f"{remote}/run_31h.py")

        launcher = f"""import os, sys, subprocess
from pathlib import Path
root = Path({remote!r})
pid = root / 'pid'
if pid.exists():
    print('Already launched', pid.read_text())
else:
    cmd = [sys.executable, '-u', '-c',
           "import subprocess,sys; from pathlib import Path; "
           "s=subprocess.call([sys.executable,'-u','{remote}/run_31h.py']); "
           "Path('{remote}/exit-code').write_text(str(s)); sys.exit(s)"]
    with (root / 'run.log').open('ab', buffering=0) as log:
        job = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                               env={{**os.environ, 'PYTHONUNBUFFERED': '1', 'PHASE31H_ROOT': {remote!r}}})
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
                    if any(w in s for w in ("Verified ", "Fetching", "Loaded", "Part ", "Locked ", "Conf ", "Progress", "Router ", "Traceback", "Error:"))
                ]
                if lines and lines[-1] != last_line:
                    last_line = lines[-1]
                    print("31h", last_line, flush=True)
            if st == 0 and marker.is_file():
                ev = marker.read_text().strip()
                check(ev == "0", f"Stage 31H failed with exit {ev}; inspect {log}")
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
    parser.add_argument("--prepare", action="store_true", help="Build and freeze 31H plan.json from 31D + 31G plans")
    parser.add_argument("--run", action="store_true", help="Run GPU benchmark on Colab")
    parser.add_argument("--report", action="store_true", help="Generate report.md, summary.json, CSVs, figure, SHA256SUMS")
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
        from .unified_router_31h_report import analyze
        analyze()


if __name__ == "__main__":
    main()
