"""Stage 28C driver: prepare frozen upstream-budget bundle and run on Colab T4."""
import argparse
from pathlib import Path

from phase24.edges_report import archive
from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from phase27 import n9046, senses
from phase27.runtime_parity import panel as parity_panel
from .colab_run import run_job

ROOT = Path("outputs/phase28/28c")
SESSION = "phase28-pythia-t4"


def scorer():
    code = senses.prior.scorer()
    source = Path(__file__).with_name("upstream_budget_gpu.py").read_text(encoding="utf8")
    code = code.replace("def main():", source + "\n\ndef main():")
    code = code.replace("        score_neurons(model,plan,rows,output)",
                        "        score_28c(model,plan,rows,output)")
    check("        score_28c(model,plan,rows,output)" in code, "scorer entry")
    compile(code, "score.py", "exec")
    return code


def prepare():
    parent_9046 = verify_sums(n9046.ROOT)
    old_plan, _, old_raw = archive(n9046.ROOT)
    old_prompts = read(n9046.ROOT / "prompts.json")
    check(old_plan["tokenizer"] == digest(TOKENIZER), "tokenizer")

    sentinel, rows, groups = parity_panel()
    n = len(groups)
    old_n = old_plan["parity_groups"]

    for j in range(32):
        g = old_plan["groups"][old_n + j]
        r = old_raw[old_n + j]
        new_rows = {}
        ref = {}
        for k in ("p0", "s0", "p1", "s1"):
            new_rows[k] = len(rows)
            rows.append(dict(old_prompts[g["rows"][k]]))
            rc = r["cases"][k]
            ref[k] = [rc["native"]] + [a["logits"] for a in rc["arms"]]
        groups.append(dict(
            family=g["family"],
            stratum=g["stratum"],
            role=g["role"],
            rows=new_rows,
            reference=ref,
        ))

    plan = {k: old_plan[k] for k in ("repo", "commit", "revision", "weights_sha256", "tokenizer")}
    plan.update(
        stage="28C upstream context budget (direct vs live mediated)",
        parent_9046=parent_9046,
        sentinel=sentinel,
        parity_groups=n,
        groups=groups,
        unit=9046,
        dose=0.25,
        seed=280301,
        primary="On 16 held-out validation scenarios (32 matched pairs, 40 sign-flip opportunities), "
                "measure cumulative pre-GELU input-gap recovery, attenuation-gap recovery, and "
                "donor-aligned sign transfers for top-k (k=1,3,8,16,32,64,128) vs same-block random-k "
                "controls, and compare live mediated transfer against direct residual transfer.",
    )
    package(ROOT, rows, plan, scorer(), "Phase 28C Upstream Budget")
    print(f"Prepared Stage 28C bundle at {ROOT} ({len(rows)} prompts, {len(groups)} groups)")


def run_colab(keep_session: bool = False):
    if not (ROOT / "plan.json").is_file():
        prepare()
    run_job(ROOT, SESSION, extra_files=("selection.json", "native-screen.npy"), gpu="T4",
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
