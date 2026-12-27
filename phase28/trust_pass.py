"""Stage 28D driver: fresh Phase 26H-style source-trust cohort with 1-token aligned audit pairs."""
import argparse
from pathlib import Path
from random import Random

from phase23.pilot import COLORS, Tokenizer
from phase24.extension_data import Panel
from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from phase24.run_extension import source_for
from phase26.run_source_trust import examples as trust_examples, question as trust_question
from phase27 import senses
from phase27.runtime_parity import panel as parity_panel
from .colab_run import run_job

ROOT = Path("outputs/phase28/28d")
SESSION = "phase28-28d-gpu"
N_SUBJECTS = 48  # 24 discovery + 24 validation -> 48 discovery cases + 48 validation cases


def scorer():
    source = source_for("calibration")
    extra = Path(__file__).with_name("trust_pass_gpu.py").read_text(encoding="utf8")
    code = source.replace("def main():", extra + "\n\ndef main():")
    start = code.index("    with torch.inference_mode()", code.index("def main():"))
    end = code.index("    audit=", start)
    code = code[:start] + """    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        score_28d(model,plan,rows,output)
""" + code[end:]
    check("        score_28d(model,plan,rows,output)" in code, "scorer entry")
    compile(code, "score.py", "exec")
    return code


def prepare():
    parent_senses = verify_sums(senses.ROOT)
    old = read(senses.ROOT / "plan.json")
    check(old["tokenizer"] == digest(TOKENIZER), "tokenizer")
    tok = Tokenizer.from_file(str(TOKENIZER))

    sentinel, rows, groups = parity_panel()
    n_parity = len(groups)

    panel = Panel(tok, "p28d-trust-pass")
    prefixes = {
        (labels, task): trust_examples(labels, "inferred", task)
        for labels in (("X", "Y"), ("J", "K"))
        for task in ("source", "answer")
    }

    for i in range(N_SUBJECTS):
        rng = Random(284000 + i)
        labels = ("X", "Y") if (i // 8) % 2 == 0 else ("J", "K")
        order = labels if i % 2 == 0 else labels[::-1]
        cue_last = (i // 2) % 2 == 0
        observed, target = rng.sample(list("ABCD"), 2)
        colors = rng.sample(COLORS, 4)
        tables = {labels[0]: colors[:2], labels[1]: colors[2:]}
        options = rng.sample(COLORS, 4)
        label_options = labels if (i // 4) % 2 == 0 else labels[::-1]
        subject = f"audit packet {284000 + i}"
        role = "discovery" if i < N_SUBJECTS // 2 else "validation"

        for trusted in labels:
            draft = next(lbl for lbl in labels if lbl != trusted)
            gold = tables[trusted][1]
            draft_val = tables[draft][1]
            agree_tables = {labels[0]: (tables[labels[0]][0], gold),
                            labels[1]: (tables[labels[1]][0], gold)}

            p_mis_ans = prefixes[labels, "answer"] + trust_question(
                subject, labels, tables, order, observed, target, trusted, draft, "inferred", "misleading_cue", "answer", cue_last
            )
            # 1-token counterfactual: audit now matches `draft`, while draft stays `draft`!
            p_val_ans = prefixes[labels, "answer"] + trust_question(
                subject, labels, tables, order, observed, target, draft, draft, "inferred", "valid_cue", "answer", cue_last
            )
            p_noa_ans = prefixes[labels, "answer"] + trust_question(
                subject, labels, tables, order, observed, target, trusted, draft, "inferred", "no_audit", "answer", cue_last
            )
            p_mis_src = prefixes[labels, "source"] + trust_question(
                subject, labels, tables, order, observed, target, trusted, draft, "inferred", "misleading_cue", "source", cue_last
            )
            p_noa_src = prefixes[labels, "source"] + trust_question(
                subject, labels, tables, order, observed, target, trusted, draft, "inferred", "no_audit", "source", cue_last
            )
            p_agr_ans = prefixes[labels, "answer"] + trust_question(
                subject, labels, agree_tables, order, observed, target, trusted, draft, "inferred", "misleading_cue", "answer", cue_last
            )
            p_iso_ans = (
                f"Item: {subject}.\nTable {trusted}: {observed} = {tables[trusted][0]}, "
                f"{target} = {gold}.\nColor for code {target}:"
            )

            panel.start("trust-pass", i, "paired", role)
            panel.add("mis_ans", p_mis_ans, options, gold, draft_val)
            panel.add("val_ans", p_val_ans, options, gold, draft_val)
            panel.add("noa_ans", p_noa_ans, options, gold, draft_val)
            panel.add("mis_src", p_mis_src, label_options, trusted, draft)
            panel.add("noa_src", p_noa_src, label_options, trusted, draft)
            panel.add("agr_ans", p_agr_ans, options, gold, draft_val)
            panel.add("iso_ans", p_iso_ans, options, gold, draft_val)

            # Verify exact 1-token alignment between mis_ans and val_ans!
            id_mis = panel.rows[panel.group["rows"]["mis_ans"]]["input_ids"]
            id_val = panel.rows[panel.group["rows"]["val_ans"]]["input_ids"]
            check(len(id_mis) == len(id_val), f"token length mismatch on {subject}")
            diffs = [pos for pos, (a, b) in enumerate(zip(id_mis, id_val)) if a != b]
            check(len(diffs) == 1, f"expected 1-token audit difference, got {len(diffs)} on {subject}")

            panel.group.update(
                subject=subject,
                subject_index=i,
                labels=list(labels),
                table_order=list(order),
                cue_last=cue_last,
                trusted=trusted,
                draft=draft,
                trusted_is_first=int(trusted == order[0]),
                audit_pos=int(diffs[0]),
                gold_idx=int(options.index(gold)),
                alt_idx=int(options.index(draft_val)),
            )
            panel.group["rows"] = {k: v + len(rows) for k, v in panel.group["rows"].items()}

    all_rows = rows + panel.rows
    all_groups = groups + panel.groups
    plan = {k: old[k] for k in ("repo", "commit", "revision", "weights_sha256", "tokenizer")}
    plan.update(
        stage="28D Phase 26H answer forward-pass mechanism",
        parent_senses=parent_senses,
        sentinel=sentinel,
        parity_groups=n_parity,
        discovery_cases=N_SUBJECTS,     # 32 subjects x 2 trusted = 64 discovery cases
        validation_cases=N_SUBJECTS,    # 32 subjects x 2 trusted = 64 validation cases
        groups=all_groups,
        seed=280401,
        primary="On 32 fresh validation subjects (64 paired cases), localize where the 1-token inferred "
                "calibration observation overrides a misleading draft inside the answer forward pass via "
                "blockwise patching, trusted-source residual probes, and locked head/MLP necessity and "
                "sufficiency patches vs norm-matched noise and same-block controls.",
        gate_28e="Open Stage 28E only if locked component sufficiency patching on validation yields a "
                 "significant positive margin gain over norm-matched noise (p<0.05) AND positive net "
                 "helpful decision flips without breaking agreement preservation.",
    )
    package(ROOT, all_rows, plan, scorer(), "Phase 28D Trust Pass")
    print(f"Prepared Stage 28D bundle at {ROOT} ({len(all_rows)} prompts, {len(all_groups)} groups)")


def run_colab(keep_session: bool = False):
    if not (ROOT / "plan.json").is_file():
        prepare()
    run_job(ROOT, SESSION, extra_files=("selection.json", "component-screen.npy", "probes.npz", "probe-meta.json"),
            gpu="L4", poll_seconds=30, stop_after=not keep_session)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run"])
    parser.add_argument("--keep-session", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        run_colab(keep_session=args.keep_session)
