"""Stage 28F driver: build Qwen2.5-7B cross-architecture bundle and launch on Colab L4/T4."""
import argparse
import json
from pathlib import Path
from random import Random

from phase23.pilot import COLORS
from phase24.prepare import check, digest
from phase25.prepare import freeze
from phase26.run_source_trust import examples as trust_examples, question as trust_question
from phase27.damping_panel import PAIR_SET, FORMS
from phase27.arbitration_design import relabel
from phase27.calibration_repair import QUESTIONS, audit_entries
from phase27.sense_panel_a import ITEMS as SENSES_A
from phase27.sense_panel_b import ITEMS as SENSES_B
from .colab_run import call, require

ROOT = Path("outputs/phase28/28f")
SESSION = "phase28-qwen-l4"
MODEL_ID = "Qwen/Qwen2.5-7B"


def build_plan(model_id: str = MODEL_ID) -> dict:
    # F1: 24 antonym pairs from Phase 27 damping panel x 2 contexts = 48 prompts
    f1_specs = []
    for j, pair in enumerate(PAIR_SET[:24]):
        for c, (labels, k, family, style) in enumerate((("RS", 1, "reliability", 0), ("UV", 0, "relevance", 1))):
            target, other = labels[k], labels[1 - k]
            form = FORMS[style]
            audit = relabel(audit_entries(family, "XY"[k], form, (j + c) % 2), labels)
            chosen = (j + c) % 2
            values = {target: pair[chosen], other: pair[1 - chosen]}
            name = f"routing ledger {628000 + 2 * j + c}"
            text = "\n".join([
                f"Dispatch: {name}.",
                f"Table {other}: Q has value {values[other]}.",
                f"Table {target}: Q has value {values[target]}.",
                audit,
                QUESTIONS[family],
                f"Using Table {target}, Q means",
            ])
            f1_specs.append(dict(
                pair=f"{pair[0]}/{pair[1]}",
                options=list(pair),
                gold=chosen,
                text=text,
            ))

    # F2: All 16 polysemous word pairs from Phase 27 sense panels A & B (64 disc + 64 val)
    f2_pairs = []
    for panel_dict in (SENSES_A, SENSES_B):
        for pair_str, uses in panel_dict.items():
            w0, w1 = pair_str.split("/")
            (uA, (dA_t, dA0, dA1), (vA_t, vA0, vA1)) = uses[0]
            (uB, (dB_t, dB0, dB1), (vB_t, vB0, vB1)) = uses[1]
            f2_pairs.append(dict(
                pair=pair_str,
                words=[w0, w1],
                uses=[uA, uB],
                discovery=dict(
                    A=[dA_t.format(dA0), dA_t.format(dA1)],
                    B=[dB_t.format(dB0), dB_t.format(dB1)],
                ),
                validation=dict(
                    A=[vA_t.format(vA0), vA_t.format(vA1)],
                    B=[vB_t.format(vB0), vB_t.format(vB1)],
                ),
            ))

    # F3: 32 fresh subjects x 2 trusted directions = 64 paired Phase 26H trust cases
    prefixes = {
        (labels, task): trust_examples(labels, "inferred", task)
        for labels in (("X", "Y"), ("J", "K"))
        for task in ("source", "answer")
    }
    f3_specs = []
    for i in range(32):
        rng = Random(286000 + i)
        labels = ("X", "Y") if (i // 8) % 2 == 0 else ("J", "K")
        order = labels if i % 2 == 0 else labels[::-1]
        cue_last = (i // 2) % 2 == 0
        observed, target = rng.sample(list("ABCD"), 2)
        colors = rng.sample(COLORS, 4)
        tables = {labels[0]: colors[:2], labels[1]: colors[2:]}
        options = rng.sample(COLORS, 4)
        label_options = list(labels if (i // 4) % 2 == 0 else labels[::-1])
        subject = f"audit packet {286000 + i}"
        for trusted in labels:
            draft = next(lbl for lbl in labels if lbl != trusted)
            gold = tables[trusted][1]
            draft_val = tables[draft][1]
            arms = {}
            for aname, cond, task in (("mis_ans", "misleading_cue", "answer"),
                                      ("noa_ans", "no_audit", "answer"),
                                      ("mis_src", "misleading_cue", "source"),
                                      ("noa_src", "no_audit", "source")):
                txt = prefixes[labels, task] + trust_question(
                    subject, labels, tables, order, observed, target, trusted, draft, "inferred", cond, task, cue_last
                )
                opts = label_options if task == "source" else options
                exp = trusted if task == "source" else gold
                alt = draft if task == "source" else draft_val
                arms[aname] = dict(text=txt, options=opts, gold=opts.index(exp), alt=opts.index(alt))
            f3_specs.append(dict(subject=subject, trusted=trusted, arms=arms))

    return dict(
        stage="28F Qwen2.5-7B cross-architecture and free-generation generalization",
        model_id=model_id,
        seed=280601,
        f1_specs=f1_specs,
        f2_pairs=f2_pairs,
        f3_specs=f3_specs,
    )


def prepare(model_id: str = MODEL_ID):
    ROOT.mkdir(parents=True, exist_ok=True)
    plan = build_plan(model_id)
    freeze(ROOT / "plan.json", plan)
    print(f"Prepared Stage 28F plan for {model_id}: F1={len(plan['f1_specs'])}, "
          f"F2_pairs={len(plan['f2_pairs'])}, F3={len(plan['f3_specs'])}")


def run_colab(model_id: str = MODEL_ID):
    if not (ROOT / "plan.json").is_file():
        prepare(model_id)
    code, sessions = call("colab", "sessions")
    check(code == 0, sessions)
    if f"[{SESSION}]" not in sessions:
        # Prefer L4 (22.5 GB VRAM) for Qwen2.5-7B FP16/BF16; fallback to T4 if L4 unavailable
        c, out = call("colab", "new", "-s", SESSION, "--gpu", "L4")
        print(out.strip(), flush=True)
        if c != 0:
            c2, out2 = call("colab", "new", "-s", SESSION, "--gpu", "T4")
            print(out2.strip(), flush=True)
            check(c2 == 0, f"Colab refused both L4 and T4 for {SESSION}: {out2}")

    remote = "/content/phase28-28f"
    try:
        mk = ROOT / "colab_mkdir.py"
        mk.write_text(f"import pathlib\npathlib.Path({remote!r}).mkdir(exist_ok=True)\n", encoding="utf8")
        require("colab", "exec", "-s", SESSION, "-f", str(mk), "--timeout", "45")
        require("colab", "upload", "-s", SESSION, str(ROOT / "plan.json"), f"{remote}/plan.json")
        script_path = Path(__file__).with_name("qwen_generalize_gpu.py")
        require("colab", "upload", "-s", SESSION, str(script_path), f"{remote}/run_28f.py")

        launcher = f"""import os, sys, subprocess
from pathlib import Path
root = Path({remote!r})
pid = root / 'pid'
if pid.exists():
    print('Already launched', pid.read_text())
else:
    cmd = [sys.executable, '-u', '-c',
           "import subprocess,sys; from pathlib import Path; "
           "s=subprocess.call([sys.executable,'-u','{remote}/run_28f.py']); "
           "Path('{remote}/exit-code').write_text(str(s)); sys.exit(s)"]
    with (root / 'run.log').open('ab', buffering=0) as log:
        job = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                               env={{**os.environ, 'PYTHONUNBUFFERED': '1', 'PHASE28F_ROOT': {remote!r}}})
    pid.write_text(str(job.pid))
    print('Started', job.pid)
"""
        lpath = ROOT / "colab_launch.py"
        lpath.write_text(launcher, encoding="utf8")
        require("colab", "exec", "-s", SESSION, "-f", str(lpath), "--timeout", "45")

        import time
        marker = ROOT / "colab-exit-code"
        log = ROOT / "colab-live.log"
        while True:
            st, _ = call("colab", "download", "-s", SESSION, f"{remote}/exit-code", str(marker))
            call("colab", "download", "-s", SESSION, f"{remote}/run.log", str(log))
            if log.is_file():
                lines = [s for s in log.read_text(encoding="utf8", errors="replace").splitlines()
                         if any(w in s for w in ("Verified ", "Fetching", "Loaded", "Traceback", "Error:"))]
                if lines:
                    print("28f", lines[-1], flush=True)
            if st == 0 and marker.is_file():
                ev = marker.read_text().strip()
                check(ev == "0", f"Stage 28F failed with exit {ev}; inspect {log}")
                break
            time.sleep(30)

        raw = ROOT / "raw"
        raw.mkdir(exist_ok=True)
        for name in ("runtime.json", "scores.jsonl", "batch-audit.json", "f2-masks.json", "f2-silu.npz"):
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
    parser.add_argument("--model", default=MODEL_ID)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.model)
    else:
        run_colab(args.model)
