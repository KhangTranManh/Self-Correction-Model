"""Stage 28B driver: prepare frozen bundle, launch on Colab GPU, and collect artifacts."""
import argparse
from pathlib import Path
import time

from phase24.edges_report import archive
from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from phase27 import senses
from phase27.runtime_parity import panel as parity_panel
from .colab_run import run_job

ROOT = Path("outputs/phase28/28b")
SESSION = "phase28-pythia-t4"


def scorer():
    code = senses.prior.scorer()
    source = Path(__file__).with_name("gelu_scope_gpu.py").read_text(encoding="utf8")
    code = code.replace("def main():", source + "\n\ndef main():")
    code = code.replace("        score_neurons(model,plan,rows,output)",
                        "        score_28b(model,plan,rows,output)")
    check("        score_28b(model,plan,rows,output)" in code, "scorer entry")
    compile(code, "score.py", "exec")
    return code


def prepare():
    parent_senses = verify_sums(senses.ROOT)
    parent_28a = verify_sums(Path("outputs/phase28/28a"))
    old_plan, _, old_raw = archive(senses.ROOT)
    old_prompts = read(senses.ROOT / "prompts.json")
    check(old_plan["tokenizer"] == digest(TOKENIZER), "tokenizer")

    sentinel, rows, groups = parity_panel()
    n = len(groups)
    old_n = old_plan["parity_groups"]
    # Reuse the 128 margin-dose prompts (64 discovery + 64 validation) from 27-senses
    # with archived reference logits for exact bit-for-bit parity verification.
    for j in range(128):
        g = old_plan["groups"][old_n + j]
        r = old_raw[old_n + j]
        check(g["dose"] == "margin", "margin dose")
        row = dict(old_prompts[g["rows"]["query"]])
        ref = [
            r["native"],
            r["pos"]["free"],
            r["pos"]["whole"],
            r["neg"]["free"],
            r["neg"]["whole"],
        ]
        new_g = dict(
            pair=g["pair"],
            sense=g["sense"],
            pole=g["pole"],
            wording=g["wording"],
            role=g["role"],
            dose="margin",
            rows={"query": len(rows)},
            reference=ref,
        )
        rows.append(row)
        groups.append(new_g)

    plan = {k: old_plan[k] for k in ("repo", "commit", "revision", "weights_sha256", "tokenizer", "pairs")}
    plan.update(
        stage="28B B30+B31 pre/post-GELU scope and causal group clamps",
        parent_senses=parent_senses,
        parent_28a=parent_28a,
        sentinel=sentinel,
        parity_groups=n,
        groups=groups,
        layers=[30, 31],
        dose=0.25,
        seed=280201,
        primary="On held-out validation (64 prompts, 16 pairs), compare causal sense-group clamp "
                "advantage (own minus other) for locked top-32 GELU-dip, same-sign, and pre-flip "
                "pools against random-32 and magnitude-matched same-sign controls in B31 and B30. "
                "Exact 2^16 sign-flip permutation tests + 30,000-draw pair bootstrap, Holm-adjusted.",
        secondary="Full 16,384-neuron pre/post-GELU sign-flip taxonomy and exact counterfactual "
                  "(midpoint vs step-size) decomposition for both B31 and B30.",
    )
    package(ROOT, rows, plan, scorer(), "Phase 28B GELU Scope")
    print(f"Prepared Stage 28B bundle at {ROOT} ({len(rows)} prompts, {len(groups)} groups)")


def run_colab(keep_session: bool = False):
    if not (ROOT / "plan.json").is_file():
        prepare()
    run_job(ROOT, SESSION, extra_files=("masks.json", "layers.npz"), gpu="T4",
            poll_seconds=30, stop_after=not keep_session)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run"])
    parser.add_argument("--keep-session", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        run_colab(keep_session=args.keep_session)
