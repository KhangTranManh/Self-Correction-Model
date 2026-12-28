"""Stage 29I driver: build bundle for Regex vs. B12, full 3x3 cross-template swapping,
and Stage 28D Top-8 head causal mediation through v_B14 on Pythia-6.9B step 143,000."""
import argparse
from pathlib import Path
from random import Random

from phase23.pilot import Tokenizer
from phase24.extension_data import Panel
from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from phase24.run_extension import source_for
from phase26.run_source_trust import examples as trust_examples, question as trust_question
from phase27.runtime_parity import panel as parity_panel
from phase28.colab_run import run_job
from phase28.trust_pass import ROOT as D_ROOT
from .two_dial_29c import DOMAIN6, POOL6, domain_examples, domain_question, para_examples, para_question
from .multi_gate_29f import ANIMALS6, animals_examples, animals_question

ROOT = Path("outputs/phase29/29i")
SESSION = "phase29-29i-gpu"
N_DISC = 12  # 24 discovery cases per training template (T1, T2, T3)
N_EVAL = 16  # 32 unseen confirmatory cases for cross_3x3 (U1_animals) & mediation_8h (T1_orig)


def _sample_options(rng, pool, gold, draft_val):
    extras = [c for c in pool if c not in (gold, draft_val)]
    opts = [gold, draft_val] + rng.sample(extras, 2)
    rng.shuffle(opts)
    return opts


def scorer():
    source = source_for("calibration")
    extra = Path(__file__).with_name("mechanism_29i_gpu.py").read_text(encoding="utf8")
    code = source.replace("def main():", extra + "\n\ndef main():")
    start = code.index("    with torch.inference_mode()", code.index("def main():"))
    end = code.index("    audit=", start)
    code = code[:start] + """    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        score_29i(model,plan,rows,output)
""" + code[end:]
    check("        score_29i(model,plan,rows,output)" in code, "scorer entry")
    compile(code, "score.py", "exec")
    return code


def prepare():
    parent_28d = verify_sums(D_ROOT)
    d_plan = read(D_ROOT / "plan.json")
    d_rep = read(D_ROOT / "report.json")
    check(d_plan["tokenizer"] == digest(TOKENIZER), "tokenizer")
    tok = Tokenizer.from_file(str(TOKENIZER))

    top8 = list(d_rep["selection"]["top8_heads"])
    down7 = [ix for ix in top8 if (ix // 32 + 1) >= 15]
    check(len(down7) == 7 and len(top8) == 8, f"expected 7 downstream + 1 upstream, got {top8}")
    # Sample 7 deterministic random control heads in B15..B32 disjoint from top8
    rng_h = Random(299001)
    cand_pool = [b * 32 + h for b in range(14, 32) for h in range(32) if (b * 32 + h) not in set(top8)]
    rand7 = sorted(rng_h.sample(cand_pool, 7))

    sentinel, rows, groups = parity_panel()
    n_parity = len(groups)
    panel = Panel(tok, "p29i-mechanism")

    p_orig = {lbl: trust_examples(lbl, "inferred", "answer") for lbl in (("X", "Y"), ("J", "K"))}
    p_para = {lbl: para_examples(lbl) for lbl in (("X", "Y"), ("J", "K"))}
    p_obj = {lbl: domain_examples(lbl) for lbl in (("X", "Y"), ("J", "K"))}
    p_ani = {lbl: animals_examples(lbl) for lbl in (("X", "Y"), ("J", "K"))}

    # 1. Discovery across 3 distinct templates (T1_orig, T2_para, T3_obj): 24 cases each
    for t_ix, (tname, pool, q_kind) in enumerate((
        ("T1_orig", POOL6, "orig"),
        ("T2_para", POOL6, "para"),
        ("T3_obj", DOMAIN6, "obj"),
    )):
        for i in range(N_DISC):
            rng = Random(299100 + 100 * t_ix + i)
            labels = ("X", "Y") if (i // 4) % 2 == 0 else ("J", "K")
            order = labels if i % 2 == 0 else labels[::-1]
            cue_last = (i // 2) % 2 == 0
            obs, tgt = rng.sample(list("ABCD"), 2)
            c0, c1, c2, c3, c4 = rng.sample(pool, 5)
            tables = {labels[0]: (c0, c1), labels[1]: (c2, c3)}
            subj = f"item {299100 + 100 * t_ix + i}"
            for trusted in labels:
                draft = next(lbl for lbl in labels if lbl != trusted)
                gold, dval = tables[trusted][1], tables[draft][1]
                opts = _sample_options(rng, pool, gold, dval)
                if q_kind == "orig":
                    b_im = trust_question(subj, labels, tables, order, obs, tgt, trusted, draft, "inferred", "misleading_cue", "answer", cue_last)
                    p_im = p_orig[labels] + b_im
                    p_iv = p_orig[labels] + trust_question(subj, labels, tables, order, obs, tgt, trusted, trusted, "inferred", "valid_cue", "answer", cue_last)
                    p_noa = p_orig[labels] + trust_question(subj, labels, tables, order, obs, tgt, trusted, draft, "inferred", "no_audit", "answer", cue_last)
                    p_uiv = p_orig[labels] + b_im.replace(f"for code {obs} is {tables[trusted][0]}.", f"for code {obs} is {c4}.")
                    p_uwc = p_orig[labels] + b_im.replace(f"for code {obs} is {tables[trusted][0]}.", f"for code {obs} is {tables[trusted][1]}.")
                elif q_kind == "para":
                    p_im = p_para[labels] + para_question(subj, labels, tables, order, obs, tgt, trusted, draft, "inferred", cue_last)
                    p_iv = p_para[labels] + para_question(subj, labels, tables, order, obs, tgt, trusted, trusted, "inferred", cue_last)
                    p_noa = p_para[labels] + para_question(subj, labels, tables, order, obs, tgt, trusted, draft, "no_audit", cue_last)
                    p_uiv = p_para[labels] + para_question(subj, labels, tables, order, obs, tgt, trusted, draft, "inferred", cue_last, audit_val=c4)
                    p_uwc = p_para[labels] + para_question(subj, labels, tables, order, obs, tgt, trusted, draft, "inferred", cue_last, audit_val=tables[trusted][1])
                else:
                    p_im = p_obj[labels] + domain_question(subj, labels, tables, order, obs, tgt, trusted, draft, "inferred", cue_last)
                    p_iv = p_obj[labels] + domain_question(subj, labels, tables, order, obs, tgt, trusted, trusted, "inferred", cue_last)
                    p_noa = p_obj[labels] + domain_question(subj, labels, tables, order, obs, tgt, trusted, draft, "no_audit", cue_last)
                    p_uiv = p_obj[labels] + domain_question(subj, labels, tables, order, obs, tgt, trusted, draft, "inferred", cue_last, audit_val=c4)
                    p_uwc = p_obj[labels] + domain_question(subj, labels, tables, order, obs, tgt, trusted, draft, "inferred", cue_last, audit_val=tables[trusted][1])
                arms = ["inf_mis", "inf_val", "noa_mis", "unm_invocab", "unm_wrong_code"]
                panel.start("disc-" + tname, i, "paired", "discovery")
                panel.add("inf_mis", p_im, opts, gold, dval)
                panel.add("inf_val", p_iv, opts, gold, dval)
                panel.add("noa_mis", p_noa, opts, dval, gold)
                panel.add("unm_invocab", p_uiv, opts, dval, gold)
                panel.add("unm_wrong_code", p_uwc, opts, dval, gold)
                panel.group.update(part="discovery", template=tname, arm_names=arms,
                                   trusted_is_first=int(trusted == order[0]))
                panel.group["rows"] = {k: v + len(rows) for k, v in panel.group["rows"].items()}

    # 2. Part cross_3x3: 32 unseen confirmatory cases on U1_animals (3 arms: inf_mis, noa_mis, unm_wrong_code)
    cc = 0
    for i in range(N_EVAL):
        rng = Random(299500 + i)
        labels = ("X", "Y") if (i // 4) % 2 == 0 else ("J", "K")
        order = labels if i % 2 == 0 else labels[::-1]
        cue_last = (i // 2) % 2 == 0
        obs, tgt = rng.sample(list("ABCD"), 2)
        c0, c1, c2, c3, c4 = rng.sample(ANIMALS6, 5)
        tables = {labels[0]: (c0, c1), labels[1]: (c2, c3)}
        subj = f"entry {299500 + i}"
        for trusted in labels:
            draft = next(lbl for lbl in labels if lbl != trusted)
            gold, dval = tables[trusted][1], tables[draft][1]
            opts = _sample_options(rng, ANIMALS6, gold, dval)
            p_im = p_ani[labels] + animals_question(subj, labels, tables, order, obs, tgt, trusted, draft, "inferred", cue_last)
            p_noa = p_ani[labels] + animals_question(subj, labels, tables, order, obs, tgt, trusted, draft, "no_audit", cue_last)
            p_uwc = p_ani[labels] + animals_question(subj, labels, tables, order, obs, tgt, trusted, draft, "inferred", cue_last, audit_val=tables[trusted][1])
            arms = ["inf_mis", "noa_mis", "unm_wrong_code"]
            panel.start("cross-3x3", i, "paired", "confirmatory")
            panel.add("inf_mis", p_im, opts, gold, dval)
            panel.add("noa_mis", p_noa, opts, dval, gold)
            panel.add("unm_wrong_code", p_uwc, opts, dval, gold)
            panel.group.update(part="cross_3x3", part_case=cc, arm_names=arms,
                               trusted_is_first=int(trusted == order[0]))
            panel.group["rows"] = {k: v + len(rows) for k, v in panel.group["rows"].items()}
            cc += 1

    # 3. Part mediation_8h: 32 fresh confirmatory T1_orig inf_mis cases (where Stage 28D Top-8 heads live!)
    mc = 0
    for i in range(N_EVAL):
        rng = Random(299700 + i)
        labels = ("X", "Y") if (i // 4) % 2 == 0 else ("J", "K")
        order = labels if i % 2 == 0 else labels[::-1]
        cue_last = (i // 2) % 2 == 0
        obs, tgt = rng.sample(list("ABCD"), 2)
        c0, c1, c2, c3 = rng.sample(POOL6, 4)
        tables = {labels[0]: (c0, c1), labels[1]: (c2, c3)}
        subj = f"audit packet {299700 + i}"
        for trusted in labels:
            draft = next(lbl for lbl in labels if lbl != trusted)
            gold, dval = tables[trusted][1], tables[draft][1]
            opts = _sample_options(rng, POOL6, gold, dval)
            p_im = p_orig[labels] + trust_question(subj, labels, tables, order, obs, tgt, trusted, draft, "inferred", "misleading_cue", "answer", cue_last)
            panel.start("mediation-8h", i, "paired", "confirmatory")
            panel.add("inf_mis", p_im, opts, gold, dval)
            panel.group.update(
                part="mediation_8h", part_case=mc, arm_names=["inf_mis"],
                trusted_is_first=int(trusted == order[0]),
                gold_idx=opts.index(gold), draft_idx=opts.index(dval),
            )
            panel.group["rows"] = {k: v + len(rows) for k, v in panel.group["rows"].items()}
            mc += 1

    all_rows = rows + panel.rows
    all_groups = groups + panel.groups
    plan = {k: d_plan[k] for k in ("repo", "commit", "revision", "weights_sha256", "tokenizer")}
    plan.update(
        stage="29I mechanistic stress tests: Regex vs B12, full 3x3 cross-template swap, and 28D Top-8 head mediation",
        parent_28d=parent_28d,
        sentinel=sentinel,
        parity_groups=n_parity,
        top8_heads=top8,
        rand7_heads=rand7,
        groups=all_groups,
        seed=299901,
    )
    package(ROOT, all_rows, plan, scorer(), "Phase 29I Mechanistic Stress Tests")
    print(f"Prepared Stage 29I bundle at {ROOT} ({len(all_rows)} prompts, {len(all_groups)} groups)")


def run_colab(gpu="T4"):
    if not (ROOT / "plan.json").is_file():
        prepare()
    run_job(ROOT, SESSION, extra_files=("geom-meta.json",), gpu=gpu, poll_seconds=20, stop_after=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run"])
    parser.add_argument("--gpu", default="T4", choices=["T4", "L4", "A100"])
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        run_colab(gpu=args.gpu)
