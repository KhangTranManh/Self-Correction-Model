"""FP4: Independent Confirmation (>=192 fresh originals), Relabel/Wording Generalization & Final Profile Freeze."""
import json
from pathlib import Path

from phase23.pilot import Tokenizer
from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from phase25.prepare import decisions, freeze
from . import ADJACENT_EDGES, BLOCKS, NAMESPACE, OUT, SPEC_SHA256
from .design import build_fp_cohort
from .fp3 import fp3_scorer


def prepare_fp4(repeat=True):
    """Prepare FP4 confirmation on >=192 fresh originals (zero overlap with calibration/discovery)
    strictly after FP3 passes G25B-3 and candidates/edges are locked.
    """
    fp3_root = OUT / "fp-3"
    verify_sums(fp3_root)
    fp3_report = read(fp3_root / "report.json")
    check(fp3_report["gate"]["passed"], "G25B-3 gate must pass before FP4 confirmation")
    model = read(OUT / "fp-0" / "plan.json")
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    cohort = build_fp_cohort(tokenizer, split="confirmation", repeat=repeat)
    check(cohort["originals"] >= 192, "FP4 requires >=192 fresh confirmation originals")

    root = OUT / "fp-4"
    freeze(root / "manifest.json", dict(namespace=NAMESPACE, stage="FP4", spec_sha256=SPEC_SHA256, **cohort))
    plan = {k: model[k] for k in ("repo", "commit", "revision", "weights_sha256", "tokenizer")}
    plan.update(
        namespace=NAMESPACE,
        stage="FP4",
        split="confirmation",
        spec_sha256=SPEC_SHA256,
        fp3_sha256=digest(fp3_root / "report.json"),
        manifest=digest(root / "manifest.json"),
        cohort_overlap="none_fresh_independent_confirmation_192",
        n=cohort["originals"],
        groups=cohort["groups"],
        blocks=list(BLOCKS),
        edges=[list(e) for e in ADJACENT_EDGES],
        thresholds=dict(materiality=0.02, selector_interaction=0.10, draws=10000),
    )
    package(root, cohort["rows"], plan, fp3_scorer(), "Phase 25B FP4 Confirmation")
    freeze(root / "audit.json", dict(status="preflight", namespace=NAMESPACE, originals=cohort["originals"]))
    decisions(
        root,
        "Independent confirmation of locked B27-B32 functional profiles and adjacent edges "
        "on 192 fresh originals with M/N relabeling (G25B-4). Freeze final 6 block profiles and Atlas.",
    )
    print(f"Prepared FP4 at {root} ({cohort['originals']} fresh confirmation originals)")


if __name__ == "__main__":
    prepare_fp4()
