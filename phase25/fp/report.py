"""Verify Phase 25B-FP runs, check gates G25B-0..4, and emit profiles/CSVs."""
import argparse
import json
from pathlib import Path

from phase24.edges_report import archive, write_csv
from phase24.extension_report import correct
from phase24.prepare import check, digest, read
from . import BLOCKS, BOUNDARIES, NAMESPACE, OUT
from .stats import factorial_effects, inherited_ledger_profiles, margin, summarize_family, validate_block_profile


def write_sums(root, names):
    (root / "SHA256SUMS").write_text("".join(f"{digest(root / n)}  {n}\n" for n in names), encoding="utf8")


def score_fp0(root):
    plan, runtime, records = archive(root)
    check(digest(Path(__file__)) == plan["report_sha256"], "frozen FP0 report script")
    check([r["index"] for r in records] == list(range(len(plan["replay"]))) and len(records) == runtime["rows"], "FP0 roster")
    prompts = read(root / "prompts.json")
    check([p["prompt_hash"] for p in prompts] == [r["prompt_hash"] for r in records], "FP0 hash alignment")

    drift = 0.0
    choice_changes = 0
    for old, new in zip(plan["replay"], records):
        drift = max(drift, max(abs(a - b) for a, b in zip(old["logits"], new["logits"])))
        choice_changes += int(max(range(len(new["logits"])), key=new["logits"].__getitem__) != old["candidate_choice"])

    shams = [y for r in runtime["sentinels"] for k in ("attention_sham", "mlp_sham", "residual_sham") for y in r[k].values()]
    decomp = runtime["gpu_decomp"]
    check(len(shams) == 36 and max(shams) == 0.0 and all(r["reconstruction"] == 0.0 for r in runtime["sentinels"]), "B27-32 exact shams")
    check(decomp["max_boundary_sham"] <= 1e-3 and decomp["max_edge_k_sham"] <= 1e-3 and decomp["edge_active"] == 5, "B27-32 GPU decomp & edges")
    passed = drift <= 0.02 and choice_changes == 0 and max(shams) == 0.0
    gate = dict(
        gate="G25B-0",
        passed=passed,
        max_drift=drift,
        choice_changes=choice_changes,
        exact_shams=len(shams),
        gpu_decomp=decomp,
    )
    check(passed, "G25B-0 Integrity failed")
    return dict(namespace=NAMESPACE, stage="FP0", gate=gate, runtime=runtime, cpu=plan["cpu"])


def score_fp1(root):
    plan, runtime, records = archive(root)
    check(digest(root / "manifest.json") == plan["manifest"], "frozen FP1 manifest")
    check(len(records) == plan["n"], "FP1 original count")
    prompts = read(root / "prompts.json")

    behavior_rows = []
    influence_rows = []
    input_rows = []

    for g, rec in zip(plan["groups"], records):
        arms = rec["arms"]

        def native_obj(arm):
            val = arms[arm]
            return val["native"] if "native" in val else val

        def is_correct(arm):
            return correct(native_obj(arm), prompts[g["rows"][arm]])

        for active, other in (("X", "Y"), ("Y", "X")):
            brow = dict(
                original=g["original"],
                stratum=g["stratum"],
                mode=g["mode"],
                cue_first=g["cue_first"],
                active=active,
                base=is_correct(f"{active}_base"),
                select=is_correct(f"{active}_select"),
                isolated=is_correct(f"{active}_isolated"),
                filler=is_correct(f"{active}_filler"),
                missing_key=is_correct(f"{active}_missing_key"),
                relabel=is_correct(f"{active}_relabel"),
            )
            brow["same_format_gap"] = brow["filler"] - brow["base"]
            # Native S32 factorial
            nat_cells = {c: native_obj(f"{active}_{c}")["logits"] for c in ("base", "x_remap", "y_remap", "both")}
            nat_eff = factorial_effects(nat_cells, g["remap"]["X"], g["remap"]["Y"], active)
            brow.update(nat_eff)
            behavior_rows.append(brow)

            # S26..S32 boundary trace (raw_lens and fixed_lens)
            for lens_kind in ("raw_lens", "fixed_lens"):
                prev = None
                for sb in BOUNDARIES:
                    cells = {c: arms[f"{active}_{c}"][lens_kind][str(sb)] for c in ("base", "x_remap", "y_remap", "both")}
                    eff = factorial_effects(cells, g["remap"]["X"], g["remap"]["Y"], active)
                    delta_sel = (eff["E_selected"] - prev["E_selected"]) if prev is not None else 0.0
                    delta_ign = (eff["E_ignored"] - prev["E_ignored"]) if prev is not None else 0.0
                    if g["mode"] == "conflict":
                        pair = [g["remap"][other][0], g["remap"][active][0]]
                        c_val = margin(arms[f"{active}_base"][lens_kind][str(sb)], pair) - margin(arms[f"{other}_base"][lens_kind][str(sb)], pair)
                    else:
                        c_val = 0.0
                    influence_rows.append(
                        dict(
                            original=g["original"],
                            stratum=g["stratum"],
                            mode=g["mode"],
                            active=active,
                            lens=lens_kind,
                            boundary=f"S{sb}",
                            E_selected=eff["E_selected"],
                            E_ignored=eff["E_ignored"],
                            D=eff["D"],
                            delta_selected=delta_sel,
                            delta_ignored=delta_ign,
                            C=c_val,
                            J_selected=eff["J_selected"],
                            J_ignored=eff["J_ignored"],
                        )
                    )
                    prev = eff

            # Input/boundary span norms on base prompt
            base_rec = arms[f"{active}_base"]
            for sb in BOUNDARIES:
                row_in = dict(
                    original=g["original"],
                    stratum=g["stratum"],
                    mode=g["mode"],
                    active=active,
                    boundary=f"S{sb}",
                    query_norm=base_rec["norms"][str(sb)],
                )
                row_in.update(base_rec["span_norms"][str(sb)])
                input_rows.append(row_in)

    write_csv(root / "source_influence.csv", influence_rows)
    write_csv(root / "input_features.csv", input_rows)

    bounds = plan["thresholds"]
    competence = {}
    for k in ("select", "isolated", "filler", "relabel"):
        cells = []
        for s in range(8):
            for active in ("X", "Y"):
                vals = [r[k] for r in behavior_rows if r["stratum"] == s and r["active"] == active]
                cells.append(dict(stratum=s, active=active, correct=sum(vals), n=len(vals)))
        competence[k] = dict(cells=cells, minimum=min(c["correct"] / c["n"] for c in cells))

    comp_pass = all(competence[k]["minimum"] >= bounds["competence"] for k in ("select", "isolated"))
    conflict = [r for r in behavior_rows if r["mode"] == "conflict"]
    native_stats = summarize_family(conflict, ("E_selected", "E_ignored", "D", "same_format_gap", "J_selected", "J_ignored"))
    anchor_ok = native_stats["E_selected"]["ci"][0] > 0.0
    gap = native_stats["same_format_gap"]["mean"]
    gate = dict(
        gate="G25B-1",
        passed=bool(comp_pass and anchor_ok),
        competence_passed=comp_pass,
        anchor_ci_excludes_zero=anchor_ok,
        same_format_gap=gap,
        conflict_bottleneck_claim_qualified=bool(comp_pass and anchor_ok and gap >= bounds["same_format_gap"]),
    )

    # Summarize S26..S32 trajectory for conflict originals
    trajectory = {}
    for lens_kind in ("raw_lens", "fixed_lens"):
        trajectory[lens_kind] = {}
        for sb in BOUNDARIES:
            sub = [r for r in influence_rows if r["mode"] == "conflict" and r["lens"] == lens_kind and r["boundary"] == f"S{sb}"]
            trajectory[lens_kind][f"S{sb}"] = summarize_family(sub, ("E_selected", "E_ignored", "D", "delta_selected", "delta_ignored", "C"))

    # Initialize / update 6 block profile JSONs with FP1 boundary observations (strictly E1 max for observational trace)
    profiles = inherited_ledger_profiles()
    for b in BLOCKS:
        key = f"B{b}"
        p = profiles[key]
        p["local_effects"] = {
            "fp1_raw_lens_delta_selected": trajectory["raw_lens"][f"S{b}"]["delta_selected"],
            "fp1_raw_lens_delta_ignored": trajectory["raw_lens"][f"S{b}"]["delta_ignored"],
            "fp1_fixed_lens_delta_selected": trajectory["fixed_lens"][f"S{b}"]["delta_selected"],
            "fp1_fixed_lens_delta_ignored": trajectory["fixed_lens"][f"S{b}"]["delta_ignored"],
        }
        p["native_effects"] = {"fp1_s32_conflict": native_stats}
        p["evidence_refs"].append(f"outputs/phase25/block-functional-profile/fp-1/report.json")
        validate_block_profile(p)
        (root / f"block_{b}_profile.json").write_text(json.dumps(p, indent=2, allow_nan=False) + "\n", encoding="utf8")
    (root / "block_profiles.json").write_text(json.dumps(profiles, indent=2, allow_nan=False) + "\n", encoding="utf8")

    return dict(
        namespace=NAMESPACE,
        stage="FP1",
        split=plan["split"],
        cohort_overlap=plan["cohort_overlap"],
        gate=gate,
        competence=competence,
        native_conflict=native_stats,
        trajectory=trajectory,
        runtime=runtime,
    )


def main():
    parser = argparse.ArgumentParser(description="Score and verify Phase 25B-FP runs")
    parser.add_argument("stage", choices=("fp0", "fp1"))
    args = parser.parse_args()
    root = OUT / f"fp-{args.stage[-1]}"
    result = score_fp0(root) if args.stage == "fp0" else score_fp1(root)
    (root / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    (root / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    verdict = "Passed" if result["gate"]["passed"] else "Below criterion"
    (root / "report.md").write_text(
        f"# Phase 25B-FP {args.stage.upper()}\n\n**Gate outcome.** {verdict}.\n\n```json\n"
        + json.dumps(result["gate"], indent=2)
        + "\n```\n",
        encoding="utf8",
    )
    names = ["manifest.json", "plan.json", "audit.json", "prompts.json", "decision_log.md",
             "raw/runtime.json", "raw/scores.jsonl", "scores.json", "report.json", "report.md"]
    if args.stage == "fp1":
        names += ["source_influence.csv", "input_features.csv", "block_profiles.json"] + [f"block_{b}_profile.json" for b in BLOCKS]
    write_sums(root, names)
    print(f"Verified {args.stage.upper()}: gate passed={result['gate']['passed']}")


if __name__ == "__main__":
    main()
