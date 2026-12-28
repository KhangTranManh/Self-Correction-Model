"""Stage 29B driver: prepare 64-subject prospective 2-part dial bundle and run on Colab GPU."""
import argparse
from pathlib import Path
from random import Random

from phase23.pilot import COLORS, Tokenizer
from phase24.extension_data import Panel
from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from phase24.run_extension import source_for
from phase26.run_source_trust import examples as trust_examples, question as trust_question
from phase27.runtime_parity import panel as parity_panel
from phase28.colab_run import run_job
from phase28.trust_pass import ROOT as D_ROOT

ROOT = Path("outputs/phase29/29b")
SESSION = "phase29-29b-gpu"
N_DISC_SUBJ = 16   # 32 discovery cases -> lock Gate, Selector, and v_B14
N_CONF_SUBJ = 48   # 96 unopened confirmatory cases


def iso4_prefix(labels):
    """4-shot single-table lookup prefix matching the exact format/demonstration density of 26H."""
    intro = "Read the color for the requested code from the table."
    samples = (("white", "black"), ("brown", "pink"), ("pink", "brown"), ("black", "white"))
    ex = []
    for i, (c_obs, c_tgt) in enumerate(samples):
        lbl = labels[i % 2]
        ex.append(f"Item: example {i + 1}.\nTable {lbl}: D = {c_obs}, E = {c_tgt}.\nColor for code E: {c_tgt}.")
    return intro + "\n\n" + "\n\n".join(ex) + "\n\n"


def scorer():
    source = source_for("calibration")
    extra = Path(__file__).with_name("two_dial_gpu.py").read_text(encoding="utf8")
    code = source.replace("def main():", extra + "\n\ndef main():")
    start = code.index("    with torch.inference_mode()", code.index("def main():"))
    end = code.index("    audit=", start)
    code = code[:start] + """    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        score_29b(model,plan,rows,output)
""" + code[end:]
    check("        score_29b(model,plan,rows,output)" in code, "scorer entry")
    compile(code, "score.py", "exec")
    return code


def prepare():
    parent_28d = verify_sums(D_ROOT)
    parent_29a = verify_sums(Path("outputs/phase29/29a"))
    d_plan = read(D_ROOT / "plan.json")
    d_rep = read(D_ROOT / "report.json")
    check(d_plan["tokenizer"] == digest(TOKENIZER), "tokenizer")
    tok = Tokenizer.from_file(str(TOKENIZER))

    sentinel, rows, groups = parity_panel()
    n_parity = len(groups)

    panel = Panel(tok, "p29b-two-dial")
    prefixes = {
        (labels, mode, task): trust_examples(labels, mode, task)
        for labels in (("X", "Y"), ("J", "K"))
        for mode in ("inferred", "stated")
        for task in ("source", "answer")
    }
    iso_prefixes = {labels: iso4_prefix(labels) for labels in (("X", "Y"), ("J", "K"))}

    total_subj = N_DISC_SUBJ + N_CONF_SUBJ
    for i in range(total_subj):
        rng = Random(290000 + i)
        labels = ("X", "Y") if (i // 8) % 2 == 0 else ("J", "K")
        order = labels if i % 2 == 0 else labels[::-1]
        cue_last = (i // 2) % 2 == 0
        observed, target = rng.sample(list("ABCD"), 2)
        # Draw 4 distinct colors for the two tables, plus 1 single-token unmatched color for adversarial arm.
        colors = rng.sample(COLORS, 4)
        tables = {labels[0]: colors[:2], labels[1]: colors[2:4]}
        unmatched_color = ("orange", "purple", "gray")[i % 3]
        check(len(tok.encode(" " + unmatched_color).ids) == 1, f"single token {unmatched_color}")
        options = rng.sample(COLORS, 4)
        label_options = labels if (i // 4) % 2 == 0 else labels[::-1]
        subject = f"audit packet {290000 + i}"
        role = "discovery" if i < N_DISC_SUBJ else "confirmatory"

        for trusted in labels:
            draft = next(lbl for lbl in labels if lbl != trusted)
            gold = tables[trusted][1]
            draft_val = tables[draft][1]
            agree_tables = {labels[0]: (tables[labels[0]][0], gold),
                            labels[1]: (tables[labels[1]][0], gold)}

            p_inf_mis = prefixes[labels, "inferred", "answer"] + trust_question(
                subject, labels, tables, order, observed, target, trusted, draft, "inferred", "misleading_cue", "answer", cue_last
            )
            p_inf_val = prefixes[labels, "inferred", "answer"] + trust_question(
                subject, labels, tables, order, observed, target, trusted, trusted, "inferred", "valid_cue", "answer", cue_last
            )
            p_noa_mis = prefixes[labels, "inferred", "answer"] + trust_question(
                subject, labels, tables, order, observed, target, trusted, draft, "inferred", "no_audit", "answer", cue_last
            )
            p_sta_mis = prefixes[labels, "stated", "answer"] + trust_question(
                subject, labels, tables, order, observed, target, trusted, draft, "stated", "misleading_cue", "answer", cue_last
            )
            p_agr_mis = prefixes[labels, "inferred", "answer"] + trust_question(
                subject, labels, agree_tables, order, observed, target, trusted, draft, "inferred", "misleading_cue", "answer", cue_last
            )
            # Adversarial unmatched audit: exact inferred wording, but observed color matches NEITHER table!
            # Under policy ("If no matching audit applies, follow the draft"), policy gold = draft_val!
            body_inf = trust_question(
                subject, labels, tables, order, observed, target, trusted, draft, "inferred", "misleading_cue", "answer", cue_last
            )
            body_unm = body_inf.replace(
                f"the observed color for code {observed} is {tables[trusted][0]}.",
                f"the observed color for code {observed} is {unmatched_color}.",
            )
            check(body_unm != body_inf, "unmatched replacement")
            p_unm_mis = prefixes[labels, "inferred", "answer"] + body_unm

            p_inf_mis_src = prefixes[labels, "inferred", "source"] + trust_question(
                subject, labels, tables, order, observed, target, trusted, draft, "inferred", "misleading_cue", "source", cue_last
            )

            t_first, t_second = order[0], order[1]
            p_iso4_first = iso_prefixes[labels] + (
                f"Item: {subject}.\nTable {t_first}: {observed} = {tables[t_first][0]}, "
                f"{target} = {tables[t_first][1]}.\nColor for code {target}:"
            )
            p_iso4_second = iso_prefixes[labels] + (
                f"Item: {subject}.\nTable {t_second}: {observed} = {tables[t_second][0]}, "
                f"{target} = {tables[t_second][1]}.\nColor for code {target}:"
            )

            panel.start("two-dial-29b", i, "paired", role)
            panel.add("inf_mis", p_inf_mis, options, gold, draft_val)
            panel.add("inf_val", p_inf_val, options, gold, draft_val)
            panel.add("noa_mis", p_noa_mis, options, draft_val, gold)
            panel.add("sta_mis", p_sta_mis, options, gold, draft_val)
            panel.add("agr_mis", p_agr_mis, options, gold, draft_val)
            panel.add("unm_mis", p_unm_mis, options, draft_val, gold)
            panel.add("inf_mis_src", p_inf_mis_src, label_options, trusted, draft)
            panel.add("iso4_first", p_iso4_first, options, tables[t_first][1], tables[t_second][1])
            panel.add("iso4_second", p_iso4_second, options, tables[t_second][1], tables[t_first][1])

            panel.group.update(
                subject=subject,
                subject_index=i,
                labels=list(labels),
                table_order=list(order),
                trusted=trusted,
                draft=draft,
                trusted_is_first=int(trusted == order[0]),
                draft_is_first=int(draft == order[0]),
            )
            panel.group["rows"] = {k: v + len(rows) for k, v in panel.group["rows"].items()}

    all_rows = rows + panel.rows
    all_groups = groups + panel.groups
    plan = {k: d_plan[k] for k in ("repo", "commit", "revision", "weights_sha256", "tokenizer")}
    plan.update(
        stage="29B two-part conditional dial (Gate x Action) confirmation",
        parent_28d=parent_28d,
        parent_29a=parent_29a,
        sentinel=sentinel,
        parity_groups=n_parity,
        discovery_cases=2 * N_DISC_SUBJ,
        confirmatory_cases=2 * N_CONF_SUBJ,
        groups=all_groups,
        top8_heads=d_rep["selection"]["top8_heads"],
        seed=290201,
        gate_g29_1="On 48 unopened confirmatory subjects (96 cases), require: (1) primary target inf_mis "
                   "95% subject-bootstrap CI > 0 and p < 0.05; (2) every preservation arm "
                   "(inf_val, noa_mis, sta_mis, agr_mis, iso_trusted) delta >= -2.0 pp; "
                   "(3) noa_mis gate false-positive rate <= 5%. Adversarial unm_mis is reported separately.",
    )
    package(ROOT, all_rows, plan, scorer(), "Phase 29B Two-Part Dial")
    print(f"Prepared Stage 29B bundle at {ROOT} ({len(all_rows)} prompts, {len(all_groups)} groups)")


def run_colab():
    if not (ROOT / "plan.json").is_file():
        prepare()
    run_job(ROOT, SESSION, extra_files=("dials-lock.npz", "dials-meta.json", "eval-states.npz", "eval-keys.json"),
            gpu="L4", poll_seconds=30, stop_after=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run"])
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        run_colab()
