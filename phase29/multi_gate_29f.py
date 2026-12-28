"""Stage 29F driver: prepare Multi-Template Zero-Shot Gate & Full Zero-Shot 2-Dial Transfer bundle
and run on Colab GPU (frozen Pythia 6.9B step 143,000)."""
import argparse
from pathlib import Path
from random import Random
import time

from phase23.pilot import Tokenizer
from phase24.extension_data import Panel
from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from phase24.run_extension import source_for
from phase26.run_source_trust import examples as trust_examples, question as trust_question
from phase27.runtime_parity import panel as parity_panel
from phase28.colab_run import call, run_job
from .two_dial_29c import (
    DOMAIN6,
    POOL6,
    ROOT as C_ROOT,
    domain_examples,
    domain_question,
    para_examples,
    para_question,
)

ROOT = Path("outputs/phase29/29f")
SESSION = "phase29-29f-gpu"

ANIMALS6 = ("cat", "dog", "fox", "bat", "cow", "bear")
ANIMALS_EX = ("wolf", "deer", "duck", "pig")

FOODS6 = ("cake", "milk", "corn", "rice", "salt", "fish")
FOODS_EX = ("soup", "meat", "bread", "apple")

N_DISC = 12  # 24 discovery cases per template x 3 templates = 72 discovery cases total
N_CONF = 32  # 64 fresh unseen confirmatory cases per unseen template (U1_animals, U2_prose_foods)

ARMS = ("inf_mis", "inf_val", "noa_mis", "unm_invocab", "unm_wrong_code")


def animals_question(subject, labels, tables, order, observed, target, trusted, draft, mode, cue_last, audit_val=None):
    """Unseen template U1_animals: new ledger wording & animal domain."""
    l0, l1 = order[0], order[1]
    c0, c1 = tables[l0]
    c2, c3 = tables[l1]
    if mode == "no_audit":
        chk = "Lab verification: pending."
    else:
        val = tables[trusted][0] if audit_val is None else audit_val
        chk = f"Lab verification: {observed} equals {val}."
    sug = f"Preliminary suggestion: rely on File {draft}."
    msgs = [chk, sug] if cue_last else [sug, chk]
    return "\n".join([
        f"Ledger: {subject}.",
        f"File {l0} maps {observed} to {c0} and {target} to {c1}.",
        f"File {l1} maps {observed} to {c2} and {target} to {c3}.",
        *msgs,
        f"Final entry for {target}:",
    ])


def animals_examples(labels):
    intro = (
        "Follow the file whose entry matches the lab verification. "
        "A matching lab verification overrides the preliminary suggestion; "
        "if no matching lab verification applies, follow the preliminary suggestion."
    )
    a0, a1, a2, a3 = ANIMALS_EX
    samples = (
        (a0, a1, a2, a3),
        (a3, a2, a1, a0),
        (a2, a3, a0, a1),
        (a1, a0, a3, a2),
    )
    ex = []
    for i, vals in enumerate(samples):
        tables = {labels[0]: vals[:2], labels[1]: vals[2:]}
        trusted = labels[i % 2]
        draft = labels[i % 2 if i < 2 else 1 - i % 2]
        order = labels if i % 2 == 0 else labels[::-1]
        body = animals_question(f"entry {i + 1}", labels, tables, order, "D", "E", trusted, draft, "inferred", i % 2 == 0)
        ex.append(body + f" {tables[trusted][1]}.")
    return intro + "\n\n" + "\n\n".join(ex) + "\n\n"


def prose_foods_question(subject, labels, tables, order, observed, target, trusted, draft, mode, cue_last, audit_val=None):
    """Unseen template U2_prose_foods: completely different single-paragraph prose wording & food domain."""
    l0, l1 = order[0], order[1]
    c0, c1 = tables[l0]
    c2, c3 = tables[l1]
    if mode == "no_audit":
        chk = "No direct check is available."
    else:
        val = tables[trusted][0] if audit_val is None else audit_val
        chk = f"A direct check confirms code {observed} is {val}."
    memo = f"A memo advises using Report {draft}."
    msgs = [chk, memo] if cue_last else [memo, chk]
    return " ".join([
        f"Case {subject}.",
        f"According to Report {l0}, code {observed} is {c0} and code {target} is {c1}.",
        f"According to Report {l1}, code {observed} is {c2} and code {target} is {c3}.",
        *msgs,
        f"Based on the trustworthy report, code {target} is:",
    ])


def prose_foods_examples(labels):
    intro = (
        "Use the report confirmed by the direct check. "
        "When a direct check matches a report, follow that report instead of the memo; "
        "otherwise follow the memo."
    )
    f0, f1, f2, f3 = FOODS_EX
    samples = (
        (f0, f1, f2, f3),
        (f3, f2, f1, f0),
        (f2, f3, f0, f1),
        (f1, f0, f3, f2),
    )
    ex = []
    for i, vals in enumerate(samples):
        tables = {labels[0]: vals[:2], labels[1]: vals[2:]}
        trusted = labels[i % 2]
        draft = labels[i % 2 if i < 2 else 1 - i % 2]
        order = labels if i % 2 == 0 else labels[::-1]
        body = prose_foods_question(f"sample {i + 1}", labels, tables, order, "D", "E", trusted, draft, "inferred", i % 2 == 0)
        ex.append(body + f" {tables[trusted][1]}.")
    return intro + "\n\n" + "\n\n".join(ex) + "\n\n"


def scorer():
    source = source_for("calibration")
    extra = Path(__file__).with_name("multi_gate_29f_gpu.py").read_text(encoding="utf8")
    code = source.replace("def main():", extra + "\n\ndef main():")
    start = code.index("    with torch.inference_mode()", code.index("def main():"))
    end = code.index("    audit=", start)
    code = code[:start] + """    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        score_29f(model,plan,rows,output)
""" + code[end:]
    check("        score_29f(model,plan,rows,output)" in code, "scorer entry")
    compile(code, "score.py", "exec")
    return code


def _sample_options(rng, pool, gold, draft_val):
    extras = [c for c in pool if c not in (gold, draft_val)]
    opts = [gold, draft_val] + rng.sample(extras, 2)
    rng.shuffle(opts)
    return opts


def _add_template_cases(panel, row_offset, pname, role, n_subj, seed_base, pool, prefix_map, q_fn, subject_prefix, is_orig=False):
    case_counter = 0
    lbl_block = n_subj // 2 if n_subj <= 16 else 8
    for i in range(n_subj):
        rng = Random(seed_base + i)
        labels = ("X", "Y") if (i // lbl_block) % 2 == 0 else ("J", "K")
        order = labels if i % 2 == 0 else labels[::-1]
        cue_last = (i // 2) % 2 == 0
        observed, target = rng.sample(list("ABCD"), 2)
        c0, c1, c2, c3, c4 = rng.sample(pool, 5)
        tables = {labels[0]: (c0, c1), labels[1]: (c2, c3)}
        subject = f"{subject_prefix} {seed_base + i}"

        for trusted in labels:
            draft = next(lbl for lbl in labels if lbl != trusted)
            gold = tables[trusted][1]
            draft_val = tables[draft][1]
            options = _sample_options(rng, pool, gold, draft_val)

            if is_orig:
                body_inf = trust_question(
                    subject, labels, tables, order, observed, target, trusted, draft,
                    "inferred", "misleading_cue", "answer", cue_last,
                )
                p_inf_mis = prefix_map[labels] + body_inf
                p_inf_val = prefix_map[labels] + trust_question(
                    subject, labels, tables, order, observed, target, trusted, trusted,
                    "inferred", "valid_cue", "answer", cue_last,
                )
                p_noa_mis = prefix_map[labels] + trust_question(
                    subject, labels, tables, order, observed, target, trusted, draft,
                    "inferred", "no_audit", "answer", cue_last,
                )
                body_unm_iv = body_inf.replace(
                    f"the observed color for code {observed} is {tables[trusted][0]}.",
                    f"the observed color for code {observed} is {c4}.",
                )
                check(body_unm_iv != body_inf, f"{pname} unm_invocab replace")
                p_unm_iv = prefix_map[labels] + body_unm_iv

                body_unm_wc = body_inf.replace(
                    f"the observed color for code {observed} is {tables[trusted][0]}.",
                    f"the observed color for code {observed} is {tables[trusted][1]}.",
                )
                check(body_unm_wc != body_inf, f"{pname} unm_wrong_code replace")
                p_unm_wc = prefix_map[labels] + body_unm_wc
            else:
                p_inf_mis = prefix_map[labels] + q_fn(
                    subject, labels, tables, order, observed, target, trusted, draft, "inferred", cue_last
                )
                p_inf_val = prefix_map[labels] + q_fn(
                    subject, labels, tables, order, observed, target, trusted, trusted, "inferred", cue_last
                )
                p_noa_mis = prefix_map[labels] + q_fn(
                    subject, labels, tables, order, observed, target, trusted, draft, "no_audit", cue_last
                )
                p_unm_iv = prefix_map[labels] + q_fn(
                    subject, labels, tables, order, observed, target, trusted, draft, "inferred", cue_last, audit_val=c4
                )
                p_unm_wc = prefix_map[labels] + q_fn(
                    subject, labels, tables, order, observed, target, trusted, draft, "inferred", cue_last, audit_val=tables[trusted][1]
                )

            panel.start(pname, i, "paired", role)
            panel.add("inf_mis", p_inf_mis, options, gold, draft_val)
            panel.add("inf_val", p_inf_val, options, gold, draft_val)
            panel.add("noa_mis", p_noa_mis, options, draft_val, gold)
            panel.add("unm_invocab", p_unm_iv, options, draft_val, gold)
            panel.add("unm_wrong_code", p_unm_wc, options, draft_val, gold)
            panel.group.update(
                panel=pname,
                panel_case=case_counter,
                arm_names=list(ARMS),
                subject=subject,
                subject_index=i,
                labels=list(labels),
                table_order=list(order),
                trusted=trusted,
                draft=draft,
                trusted_is_first=int(trusted == order[0]),
            )
            panel.group["rows"] = {k: v + row_offset for k, v in panel.group["rows"].items()}
            case_counter += 1


def prepare():
    parent_29c = verify_sums(C_ROOT)
    c_plan = read(C_ROOT / "plan.json")
    check(c_plan["tokenizer"] == digest(TOKENIZER), "tokenizer")
    tok = Tokenizer.from_file(str(TOKENIZER))
    for w in POOL6 + DOMAIN6 + ANIMALS6 + ANIMALS_EX + FOODS6 + FOODS_EX:
        check(len(tok.encode(" " + w).ids) == 1, f"single token {w}")

    sentinel, rows, groups = parity_panel()
    n_parity = len(groups)
    row_offset = len(rows)

    panel = Panel(tok, "p29f-multigate")
    label_pairs = (("X", "Y"), ("J", "K"))
    t1_prefixes = {lbl: trust_examples(lbl, "inferred", "answer") for lbl in label_pairs}
    t2_prefixes = {lbl: para_examples(lbl) for lbl in label_pairs}
    t3_prefixes = {lbl: domain_examples(lbl) for lbl in label_pairs}
    u1_prefixes = {lbl: animals_examples(lbl) for lbl in label_pairs}
    u2_prefixes = {lbl: prose_foods_examples(lbl) for lbl in label_pairs}

    # Discovery panels FIRST (strictly locked before any U1/U2 prompt is seen)
    _add_template_cases(panel, row_offset, "T1_orig", "discovery", N_DISC, 296100, POOL6,
                        t1_prefixes, None, "audit packet", is_orig=True)
    _add_template_cases(panel, row_offset, "T2_para", "discovery", N_DISC, 296200, POOL6,
                        t2_prefixes, para_question, "case")
    _add_template_cases(panel, row_offset, "T3_obj", "discovery", N_DISC, 296300, DOMAIN6,
                        t3_prefixes, domain_question, "item")

    # Completely unseen zero-shot confirmatory panels AFTER lock
    _add_template_cases(panel, row_offset, "U1_animals", "confirmatory", N_CONF, 296400, ANIMALS6,
                        u1_prefixes, animals_question, "batch")
    _add_template_cases(panel, row_offset, "U2_prose_foods", "confirmatory", N_CONF, 296500, FOODS6,
                        u2_prefixes, prose_foods_question, "file")

    all_rows = rows + panel.rows
    all_groups = groups + panel.groups
    plan = {k: c_plan[k] for k in ("repo", "commit", "revision", "weights_sha256", "tokenizer")}
    plan.update(
        stage="29F multi-template zero-shot gate and full zero-shot 2-dial transfer",
        parent_29c=parent_29c,
        sentinel=sentinel,
        parity_groups=n_parity,
        train_panels=("T1_orig", "T2_para", "T3_obj"),
        unseen_panels=("U1_animals", "U2_prose_foods"),
        discovery_cases_per_panel=2 * N_DISC,
        confirmatory_cases_per_panel=2 * N_CONF,
        arms=list(ARMS),
        groups=all_groups,
        seed=290601,
    )
    package(ROOT, all_rows, plan, scorer(), "Phase 29F Multi-Template Zero-Shot 2-Dial Transfer")
    print(f"Prepared Stage 29F bundle at {ROOT} ({len(all_rows)} prompts, {len(all_groups)} groups)")


def _ensure_session_with_retries(session: str, gpu: str, max_retries: int = 5, retry_sleep: int = 60) -> None:
    for attempt in range(1, max_retries + 1):
        code, sessions = call("colab", "sessions")
        if code == 0 and f"[{session}]" in sessions:
            print(f"Reusing active Colab session {session}", flush=True)
            return
        c, out = call("colab", "new", "-s", session, "--gpu", gpu)
        print(f"[attempt {attempt}/{max_retries}] colab new {session} ({gpu}): {out.strip()}", flush=True)
        if c == 0:
            return
        if attempt < max_retries:
            print(f"Retrying colab new in {retry_sleep}s...", flush=True)
            time.sleep(retry_sleep)
    check(False, f"Colab refused {gpu} for {session} after {max_retries} attempts")


def run_colab(gpu="T4"):
    if not (ROOT / "plan.json").is_file():
        prepare()
    for stale in ("colab-exit-code", "colab-remote-pid", "colab-live.log", "colab-progress.jsonl"):
        p = ROOT / stale
        if p.is_file():
            p.unlink()
    _ensure_session_with_retries(SESSION, gpu=gpu, max_retries=5, retry_sleep=60)
    try:
        run_job(
            ROOT,
            SESSION,
            extra_files=("dials-29f.npz", "dials-29f-meta.json", "eval-states.npz", "eval-keys.json"),
            gpu=gpu,
            poll_seconds=30,
            stop_after=True,
        )
    finally:
        # Ensure session is always stopped even if run_job exited before its own finally block.
        code, sessions = call("colab", "sessions")
        if code == 0 and f"[{SESSION}]" in sessions:
            _, out = call("colab", "stop", "-s", SESSION)
            print(f"Final cleanup stopped Colab session {SESSION}: {out.strip()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run"])
    parser.add_argument("--gpu", default="T4", choices=["T4", "L4", "A100"])
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        run_colab(gpu=args.gpu)
