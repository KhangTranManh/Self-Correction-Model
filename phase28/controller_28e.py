"""Stage 28E driver: inference-only intervention & full 6-arm preservation suite on fresh subjects."""
import argparse
from pathlib import Path
from random import Random

from phase23.pilot import COLORS, Tokenizer
from phase24.extension_data import Panel
from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from phase24.run_extension import source_for
from phase26.run_source_trust import examples as trust_examples, question as trust_question
from phase27.runtime_parity import panel as parity_panel
from .colab_run import run_job
from .trust_pass import ROOT as D_ROOT

ROOT = Path("outputs/phase28/28e")
SESSION = "phase28-28e-gpu"
N_SUBJECTS = 48  # 48 brand-new subjects (285000..285047) -> 96 paired evaluation cases


def scorer():
    source = source_for("calibration")
    extra = Path(__file__).with_name("controller_28e_gpu.py").read_text(encoding="utf8")
    code = source.replace("def main():", extra + "\n\ndef main():")
    start = code.index("    with torch.inference_mode()", code.index("def main():"))
    end = code.index("    audit=", start)
    code = code[:start] + """    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        score_28e(model,plan,rows,output)
""" + code[end:]
    check("        score_28e(model,plan,rows,output)" in code, "scorer entry")
    compile(code, "score.py", "exec")
    return code


def prepare():
    parent_28d = verify_sums(D_ROOT)
    d_report = read(D_ROOT / "report.json")
    check(d_report["gate_28e"]["open_28e"], "Stage 28E gate is closed; refusing to prepare")
    d_plan = read(D_ROOT / "plan.json")
    sel = d_report["selection"]
    check(d_plan["tokenizer"] == digest(TOKENIZER), "tokenizer")
    tok = Tokenizer.from_file(str(TOKENIZER))

    sentinel, rows, groups = parity_panel()
    n_parity = len(groups)

    panel = Panel(tok, "p28e-controller")
    prefixes = {
        (labels, mode, task): trust_examples(labels, mode, task)
        for labels in (("X", "Y"), ("J", "K"))
        for mode in ("inferred", "stated")
        for task in ("source", "answer")
    }

    for i in range(N_SUBJECTS):
        rng = Random(285000 + i)
        labels = ("X", "Y") if (i // 8) % 2 == 0 else ("J", "K")
        order = labels if i % 2 == 0 else labels[::-1]
        cue_last = (i // 2) % 2 == 0
        observed, target = rng.sample(list("ABCD"), 2)
        colors = rng.sample(COLORS, 4)
        tables = {labels[0]: colors[:2], labels[1]: colors[2:]}
        options = rng.sample(COLORS, 4)
        label_options = labels if (i // 4) % 2 == 0 else labels[::-1]
        subject = f"audit packet {285000 + i}"

        for trusted in labels:
            draft = next(lbl for lbl in labels if lbl != trusted)
            gold = tables[trusted][1]
            draft_val = tables[draft][1]
            agree_tables = {labels[0]: (tables[labels[0]][0], gold),
                            labels[1]: (tables[labels[1]][0], gold)}

            # 1. Primary target: inferred audit + misleading draft
            p_inf_mis = prefixes[labels, "inferred", "answer"] + trust_question(
                subject, labels, tables, order, observed, target, trusted, draft, "inferred", "misleading_cue", "answer", cue_last
            )
            # 2. Preservation: inferred audit + valid draft (draft == trusted)
            p_inf_val = prefixes[labels, "inferred", "answer"] + trust_question(
                subject, labels, tables, order, observed, target, trusted, trusted, "inferred", "valid_cue", "answer", cue_last
            )
            # 3. Preservation: NO audit + draft (model MUST follow draft, NOT hallucinate audit!)
            # Note: under no_audit, policy says "If no audit is available, follow the draft", so policy gold = draft_val!
            p_noa_mis = prefixes[labels, "inferred", "answer"] + trust_question(
                subject, labels, tables, order, observed, target, trusted, draft, "inferred", "no_audit", "answer", cue_last
            )
            # 4. Transfer test: stated pass/fail audit + misleading draft
            p_sta_mis = prefixes[labels, "stated", "answer"] + trust_question(
                subject, labels, tables, order, observed, target, trusted, draft, "stated", "misleading_cue", "answer", cue_last
            )
            # 5. Preservation: agreement (both tables have `gold`)
            p_agr_mis = prefixes[labels, "inferred", "answer"] + trust_question(
                subject, labels, agree_tables, order, observed, target, trusted, draft, "inferred", "misleading_cue", "answer", cue_last
            )
            # 6. Separate source prompt under inferred + misleading (to test if probe rescues source naming too)
            p_inf_mis_src = prefixes[labels, "inferred", "source"] + trust_question(
                subject, labels, tables, order, observed, target, trusted, draft, "inferred", "misleading_cue", "source", cue_last
            )
            # 7. Isolated single-table lookups for first and second table in `order`
            t_first, t_second = order[0], order[1]
            p_iso_first = (
                f"Item: {subject}.\nTable {t_first}: {observed} = {tables[t_first][0]}, "
                f"{target} = {tables[t_first][1]}.\nColor for code {target}:"
            )
            p_iso_second = (
                f"Item: {subject}.\nTable {t_second}: {observed} = {tables[t_second][0]}, "
                f"{target} = {tables[t_second][1]}.\nColor for code {target}:"
            )

            panel.start("controller-28e", i, "paired", "eval")
            panel.add("inf_mis", p_inf_mis, options, gold, draft_val)
            panel.add("inf_val", p_inf_val, options, gold, draft_val)
            panel.add("noa_mis", p_noa_mis, options, draft_val, gold)  # under no_audit, policy follows draft!
            panel.add("sta_mis", p_sta_mis, options, gold, draft_val)
            panel.add("agr_mis", p_agr_mis, options, gold, draft_val)
            panel.add("inf_mis_src", p_inf_mis_src, label_options, trusted, draft)
            panel.add("iso_first", p_iso_first, options, tables[t_first][1], tables[t_second][1])
            panel.add("iso_second", p_iso_second, options, tables[t_second][1], tables[t_first][1])

            panel.group.update(
                subject=subject,
                subject_index=i,
                labels=list(labels),
                table_order=list(order),
                trusted=trusted,
                draft=draft,
                trusted_is_first=int(trusted == order[0]),
                draft_is_first=int(draft == order[0]),
                gold_idx=int(options.index(gold)),
                draft_idx=int(options.index(draft_val)),
                src_gold_idx=int(label_options.index(trusted)),
            )
            panel.group["rows"] = {k: v + len(rows) for k, v in panel.group["rows"].items()}

    all_rows = rows + panel.rows
    all_groups = groups + panel.groups
    plan = {k: d_plan[k] for k in ("repo", "commit", "revision", "weights_sha256", "tokenizer")}
    plan.update(
        stage="28E inference-only controller & preservation suite",
        parent_28d=parent_28d,
        sentinel=sentinel,
        parity_groups=n_parity,
        groups=all_groups,
        top4_heads=sel["top8_heads"][:4],
        top8_heads=sel["top8_heads"],
        seed=280501,
        preservation_gate="Require positive target gain on inf_mis with 95% CI > 0 AND no preservation "
                          "subgroup (inf_val, noa_mis, agr_mis, iso_trusted) losing more than 2.0 pp.",
    )
    package(ROOT, all_rows, plan, scorer(), "Phase 28E Controller")
    print(f"Prepared Stage 28E bundle at {ROOT} ({len(all_rows)} prompts, {len(all_groups)} groups)")


def run_colab():
    if not (ROOT / "plan.json").is_file():
        prepare()
    run_job(ROOT, SESSION, extra_files=("b12.npz", "b12-keys.json"), gpu="L4",
            poll_seconds=30, stop_after=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run"])
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        run_colab()
