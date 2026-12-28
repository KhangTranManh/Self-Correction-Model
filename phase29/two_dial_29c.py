"""Stage 29C driver: prepare confound-free relational mismatch + OOD generalization bundle and run on Colab GPU."""
import argparse
import base64
from pathlib import Path
from random import Random

from phase23.pilot import Tokenizer
from phase24.extension_data import Panel
from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from phase24.run_extension import source_for
from phase26.run_source_trust import examples as trust_examples, question as trust_question
from phase27.runtime_parity import panel as parity_panel
from phase28.colab_run import run_job
from .two_dial import ROOT as B_ROOT

ROOT = Path("outputs/phase29/29c")
SESSION = "phase29-29c-gpu"

POOL6 = ("red", "blue", "green", "yellow", "orange", "purple")
DOMAIN6 = ("star", "ring", "cube", "coin", "bell", "leaf")

N_DISC = 16  # 32 discovery cases per panel
N_CONF = 32  # 64 unopened confirmatory cases per panel


def para_question(subject, labels, tables, order, observed, target, trusted, draft, mode, cue_last, audit_val=None):
    """Completely paraphrased wording & layout (never seen when locking Stage 29B)."""
    src_lines = [f"Source {lbl} lists {observed} -> {tables[lbl][0]}; {target} -> {tables[lbl][1]}." for lbl in order]
    if mode == "no_audit":
        chk = "Field check: unavailable."
    else:
        val = tables[trusted][0] if audit_val is None else audit_val
        chk = f"Field check: measured {observed} is {val}."
    note = f"Initial note: prefer Source {draft}."
    msgs = [chk, note] if cue_last else [note, chk]
    return "\n".join([f"Record: {subject}.", *src_lines, *msgs, f"Verified value of {target}:"])


def para_examples(labels):
    intro = ("Follow the source whose entry matches the field check. "
             "A matching field check overrides the initial note; if no matching field check applies, follow the initial note.")
    samples = (("white", "black", "pink", "brown"), ("brown", "pink", "black", "white"),
               ("pink", "brown", "white", "black"), ("black", "white", "brown", "pink"))
    ex = []
    for i, vals in enumerate(samples):
        tables = {labels[0]: vals[:2], labels[1]: vals[2:]}
        trusted = labels[i % 2]
        draft = labels[i % 2 if i < 2 else 1 - i % 2]
        order = labels if i % 2 == 0 else labels[::-1]
        body = para_question(f"sample {i + 1}", labels, tables, order, "D", "E", trusted, draft, "inferred", i % 2 == 0)
        ex.append(body + f" {tables[trusted][1]}.")
    return intro + "\n\n" + "\n\n".join(ex) + "\n\n"


def domain_question(subject, labels, tables, order, observed, target, trusted, draft, mode, cue_last, audit_val=None):
    """Non-color object/shape domain with fresh phrasing."""
    cat_lines = [f"Catalog {lbl}: slot {observed} has {tables[lbl][0]}, slot {target} has {tables[lbl][1]}." for lbl in order]
    if mode == "no_audit":
        chk = "Inspection report: missing."
    else:
        val = tables[trusted][0] if audit_val is None else audit_val
        chk = f"Inspection report: slot {observed} shows {val}."
    pick = f"Default pick: Catalog {draft}."
    msgs = [chk, pick] if cue_last else [pick, chk]
    return "\n".join([f"Registry: {subject}.", *cat_lines, *msgs, f"Selected item for slot {target}:"])


def domain_examples(labels):
    intro = ("Choose the catalog whose slot matches the inspection report. "
             "A matching inspection report takes priority over the default pick; otherwise keep the default pick.")
    samples = (("drum", "lamp", "disk", "bolt"), ("bolt", "disk", "lamp", "drum"),
               ("disk", "bolt", "drum", "lamp"), ("lamp", "drum", "bolt", "disk"))
    ex = []
    for i, vals in enumerate(samples):
        tables = {labels[0]: vals[:2], labels[1]: vals[2:]}
        trusted = labels[i % 2]
        draft = labels[i % 2 if i < 2 else 1 - i % 2]
        order = labels if i % 2 == 0 else labels[::-1]
        body = domain_question(f"demo {i + 1}", labels, tables, order, "D", "E", trusted, draft, "inferred", i % 2 == 0)
        ex.append(body + f" {tables[trusted][1]}.")
    return intro + "\n\n" + "\n\n".join(ex) + "\n\n"


def scorer():
    source = source_for("calibration")
    extra = Path(__file__).with_name("two_dial_29c_gpu.py").read_text(encoding="utf8")
    code = source.replace("def main():", extra + "\n\ndef main():")
    start = code.index("    with torch.inference_mode()", code.index("def main():"))
    end = code.index("    audit=", start)
    code = code[:start] + """    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        score_29c(model,plan,rows,output)
""" + code[end:]
    check("        score_29c(model,plan,rows,output)" in code, "scorer entry")
    compile(code, "score.py", "exec")
    return code


def _sample_options(rng, pool, gold, draft_val):
    extras = [c for c in pool if c not in (gold, draft_val)]
    opts = [gold, draft_val] + rng.sample(extras, 2)
    rng.shuffle(opts)
    return opts


def prepare():
    parent_29b = verify_sums(B_ROOT)
    b_plan = read(B_ROOT / "plan.json")
    check(b_plan["tokenizer"] == digest(TOKENIZER), "tokenizer")
    tok = Tokenizer.from_file(str(TOKENIZER))
    for w in POOL6 + DOMAIN6:
        check(len(tok.encode(" " + w).ids) == 1, f"single token {w}")

    npz_path = B_ROOT / "raw/dials-lock.npz"
    npz_bytes = npz_path.read_bytes()
    frozen_29b_meta = read(B_ROOT / "raw/dials-meta.json")

    sentinel, rows, groups = parity_panel()
    n_parity = len(groups)

    panel = Panel(tok, "p29c-generalization")
    orig_prefixes = {
        (labels, mode): trust_examples(labels, mode, "answer")
        for labels in (("X", "Y"), ("J", "K"))
        for mode in ("inferred", "stated")
    }
    p_prefixes = {labels: para_examples(labels) for labels in (("X", "Y"), ("J", "K"))}
    d_prefixes = {labels: domain_examples(labels) for labels in (("X", "Y"), ("J", "K"))}

    total_subj = N_DISC + N_CONF

    # Panel 1: rel_pool6 — Confound-free shared 6-color vocabulary + wrong-code key-value binding trap
    case_counter = 0
    for i in range(total_subj):
        rng = Random(293100 + i)
        labels = ("X", "Y") if (i // 8) % 2 == 0 else ("J", "K")
        order = labels if i % 2 == 0 else labels[::-1]
        cue_last = (i // 2) % 2 == 0
        observed, target = rng.sample(list("ABCD"), 2)
        c0, c1, c2, c3, c4 = rng.sample(POOL6, 5)
        tables = {labels[0]: (c0, c1), labels[1]: (c2, c3)}
        subject = f"audit packet {293100 + i}"
        role = "discovery" if i < N_DISC else "confirmatory"

        for trusted in labels:
            draft = next(lbl for lbl in labels if lbl != trusted)
            gold = tables[trusted][1]
            draft_val = tables[draft][1]
            options = _sample_options(rng, POOL6, gold, draft_val)

            body_inf = trust_question(
                subject, labels, tables, order, observed, target, trusted, draft, "inferred", "misleading_cue", "answer", cue_last
            )
            p_inf_mis = orig_prefixes[labels, "inferred"] + body_inf
            p_inf_val = orig_prefixes[labels, "inferred"] + trust_question(
                subject, labels, tables, order, observed, target, trusted, trusted, "inferred", "valid_cue", "answer", cue_last
            )
            p_noa_mis = orig_prefixes[labels, "inferred"] + trust_question(
                subject, labels, tables, order, observed, target, trusted, draft, "inferred", "no_audit", "answer", cue_last
            )
            p_sta_mis = orig_prefixes[labels, "stated"] + trust_question(
                subject, labels, tables, order, observed, target, trusted, draft, "stated", "misleading_cue", "answer", cue_last
            )
            # In-vocabulary unmatched color c4 drawn uniformly from the EXACT same POOL6!
            body_unm_iv = body_inf.replace(
                f"the observed color for code {observed} is {tables[trusted][0]}.",
                f"the observed color for code {observed} is {c4}.",
            )
            check(body_unm_iv != body_inf, "unm_invocab replace")
            p_unm_iv = orig_prefixes[labels, "inferred"] + body_unm_iv

            # Wrong-code binding trap: audit names tables[trusted][1] (present in table for code `target`, NOT `observed`!)
            body_unm_wc = body_inf.replace(
                f"the observed color for code {observed} is {tables[trusted][0]}.",
                f"the observed color for code {observed} is {tables[trusted][1]}.",
            )
            check(body_unm_wc != body_inf, "unm_wrong_code replace")
            p_unm_wc = orig_prefixes[labels, "inferred"] + body_unm_wc

            arms = ["inf_mis", "inf_val", "noa_mis", "sta_mis", "unm_invocab", "unm_wrong_code"]
            panel.start("rel_pool6", i, "paired", role)
            panel.add("inf_mis", p_inf_mis, options, gold, draft_val)
            panel.add("inf_val", p_inf_val, options, gold, draft_val)
            panel.add("noa_mis", p_noa_mis, options, draft_val, gold)
            panel.add("sta_mis", p_sta_mis, options, gold, draft_val)
            panel.add("unm_invocab", p_unm_iv, options, draft_val, gold)
            panel.add("unm_wrong_code", p_unm_wc, options, draft_val, gold)
            panel.group.update(
                panel="rel_pool6",
                panel_case=case_counter if role == "discovery" else case_counter - 2 * N_DISC,
                arm_names=arms,
                subject=subject,
                subject_index=i,
                labels=list(labels),
                table_order=list(order),
                trusted=trusted,
                draft=draft,
                trusted_is_first=int(trusted == order[0]),
                obs_color=tables[trusted][0],
                unm_color=c4,
                obs_in_29b_orig4=int(tables[trusted][0] in ("red", "blue", "green", "yellow")),
                unm_in_29b_orig4=int(c4 in ("red", "blue", "green", "yellow")),
            )
            panel.group["rows"] = {k: v + len(rows) for k, v in panel.group["rows"].items()}
            case_counter += 1

    # Panel 2: para — Completely reworded paraphrase template (POOL6)
    case_counter = 0
    for i in range(total_subj):
        rng = Random(293200 + i)
        labels = ("X", "Y") if (i // 8) % 2 == 0 else ("J", "K")
        order = labels if i % 2 == 0 else labels[::-1]
        cue_last = (i // 2) % 2 == 0
        observed, target = rng.sample(list("ABCD"), 2)
        c0, c1, c2, c3, c4 = rng.sample(POOL6, 5)
        tables = {labels[0]: (c0, c1), labels[1]: (c2, c3)}
        subject = f"case {293200 + i}"
        role = "discovery" if i < N_DISC else "confirmatory"

        for trusted in labels:
            draft = next(lbl for lbl in labels if lbl != trusted)
            gold = tables[trusted][1]
            draft_val = tables[draft][1]
            options = _sample_options(rng, POOL6, gold, draft_val)

            p_inf_mis = p_prefixes[labels] + para_question(
                subject, labels, tables, order, observed, target, trusted, draft, "inferred", cue_last
            )
            p_inf_val = p_prefixes[labels] + para_question(
                subject, labels, tables, order, observed, target, trusted, trusted, "inferred", cue_last
            )
            p_noa_mis = p_prefixes[labels] + para_question(
                subject, labels, tables, order, observed, target, trusted, draft, "no_audit", cue_last
            )
            p_unm_iv = p_prefixes[labels] + para_question(
                subject, labels, tables, order, observed, target, trusted, draft, "inferred", cue_last, audit_val=c4
            )
            arms = ["inf_mis", "inf_val", "noa_mis", "unm_invocab"]
            panel.start("para", i, "paired", role)
            panel.add("inf_mis", p_inf_mis, options, gold, draft_val)
            panel.add("inf_val", p_inf_val, options, gold, draft_val)
            panel.add("noa_mis", p_noa_mis, options, draft_val, gold)
            panel.add("unm_invocab", p_unm_iv, options, draft_val, gold)
            panel.group.update(
                panel="para",
                panel_case=case_counter if role == "discovery" else case_counter - 2 * N_DISC,
                arm_names=arms,
                subject=subject,
                subject_index=i,
                labels=list(labels),
                table_order=list(order),
                trusted=trusted,
                draft=draft,
                trusted_is_first=int(trusted == order[0]),
            )
            panel.group["rows"] = {k: v + len(rows) for k, v in panel.group["rows"].items()}
            case_counter += 1

    # Panel 3: domain — Non-color object/shape domain (DOMAIN6)
    case_counter = 0
    for i in range(total_subj):
        rng = Random(293300 + i)
        labels = ("X", "Y") if (i // 8) % 2 == 0 else ("J", "K")
        order = labels if i % 2 == 0 else labels[::-1]
        cue_last = (i // 2) % 2 == 0
        observed, target = rng.sample(list("ABCD"), 2)
        c0, c1, c2, c3, c4 = rng.sample(DOMAIN6, 5)
        tables = {labels[0]: (c0, c1), labels[1]: (c2, c3)}
        subject = f"item {293300 + i}"
        role = "discovery" if i < N_DISC else "confirmatory"

        for trusted in labels:
            draft = next(lbl for lbl in labels if lbl != trusted)
            gold = tables[trusted][1]
            draft_val = tables[draft][1]
            options = _sample_options(rng, DOMAIN6, gold, draft_val)

            p_inf_mis = d_prefixes[labels] + domain_question(
                subject, labels, tables, order, observed, target, trusted, draft, "inferred", cue_last
            )
            p_noa_mis = d_prefixes[labels] + domain_question(
                subject, labels, tables, order, observed, target, trusted, draft, "no_audit", cue_last
            )
            p_unm_iv = d_prefixes[labels] + domain_question(
                subject, labels, tables, order, observed, target, trusted, draft, "inferred", cue_last, audit_val=c4
            )
            arms = ["inf_mis", "noa_mis", "unm_invocab"]
            panel.start("domain", i, "paired", role)
            panel.add("inf_mis", p_inf_mis, options, gold, draft_val)
            panel.add("noa_mis", p_noa_mis, options, draft_val, gold)
            panel.add("unm_invocab", p_unm_iv, options, draft_val, gold)
            panel.group.update(
                panel="domain",
                panel_case=case_counter if role == "discovery" else case_counter - 2 * N_DISC,
                arm_names=arms,
                subject=subject,
                subject_index=i,
                labels=list(labels),
                table_order=list(order),
                trusted=trusted,
                draft=draft,
                trusted_is_first=int(trusted == order[0]),
            )
            panel.group["rows"] = {k: v + len(rows) for k, v in panel.group["rows"].items()}
            case_counter += 1

    all_rows = rows + panel.rows
    all_groups = groups + panel.groups
    plan = {k: b_plan[k] for k in ("repo", "commit", "revision", "weights_sha256", "tokenizer")}
    plan.update(
        stage="29C relational mismatch (in-vocabulary + wrong-code) and OOD paraphrase/domain generalization",
        parent_29b=parent_29b,
        sentinel=sentinel,
        parity_groups=n_parity,
        panels=("rel_pool6", "para", "domain"),
        discovery_cases_per_panel=2 * N_DISC,
        confirmatory_cases_per_panel=2 * N_CONF,
        groups=all_groups,
        frozen_29b_npz_b64=base64.b64encode(npz_bytes).decode("ascii"),
        frozen_29b_sha256=digest(npz_path),
        frozen_29b_meta=frozen_29b_meta,
        seed=290301,
    )
    package(ROOT, all_rows, plan, scorer(), "Phase 29C Relational Mismatch & OOD Generalization")
    print(f"Prepared Stage 29C bundle at {ROOT} ({len(all_rows)} prompts, {len(all_groups)} groups)")


def run_colab(gpu="T4"):
    if not (ROOT / "plan.json").is_file():
        prepare()
    run_job(ROOT, SESSION, extra_files=("dials-29c.npz", "dials-29c-meta.json", "eval-states.npz", "eval-keys.json"),
            gpu=gpu, poll_seconds=30, stop_after=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run"])
    parser.add_argument("--gpu", default="T4", choices=["T4", "L4", "A100"])
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        run_colab(gpu=args.gpu)
