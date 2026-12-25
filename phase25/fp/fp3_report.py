"""Score FP3 (Causal C1-C4 & FP-D edges, G25B-3) and FP4 (Independent Confirmation, G25B-4)
and emit final 6 block profiles (block_27..block_32_profile.json), pathway_graph.json, and Atlas.
"""
import argparse
import json
from pathlib import Path

from phase24.edges_report import archive, write_csv
from phase24.prepare import check, digest, read
from . import ADJACENT_EDGES, BLOCKS, NAMESPACE, OUT
from .atlas import build_pathway_graph, render_atlas
from .report import write_sums
from .stats import classify_evidence, inherited_ledger_profiles, margin, summarize_family, validate_block_profile


def score_causal(stage="fp3"):
    root = OUT / f"fp-{stage[-1]}"
    plan, runtime, records = archive(root)
    check(digest(root / "manifest.json") == plan["manifest"], f"{stage.upper()} manifest hash")
    conflict_groups = [g for g in plan["groups"] if g["mode"] == "conflict"]
    check(len(records) == len(conflict_groups), f"{stage.upper()} conflict original coverage")

    patch_rows = []
    edge_rows = []

    for g, rec in zip(conflict_groups, records):
        for active, other in (("X", "Y"), ("Y", "X")):
            s = rec["sides"][active]
            sel_pair = g["remap"][active]
            ign_pair = g["remap"][other]
            cue_pair = [g["remap"][other][0], g["remap"][active][0]]

            m_base_sel = margin(s["native_base"], sel_pair)
            m_sel_sel = margin(s["native_sel"], sel_pair)
            m_base_ign = margin(s["native_base"], ign_pair)
            m_ign_ign = margin(s["native_ign"], ign_pair)
            m_base_cue = margin(s["native_base"], cue_pair)

            # C1 Receive & C3/C4 Clamp/Transmit per block
            for blk in BLOCKS:
                bkey = f"B{blk}"
                c1 = s["c1"][bkey]
                row = dict(
                    original=g["original"],
                    stratum=g["stratum"],
                    active=active,
                    block=bkey,
                    c1_sel_receive=margin(c1["sel"], sel_pair) - m_base_sel,
                    c1_ign_receive=margin(c1["ign"], ign_pair) - m_base_ign,
                    c1_cue_receive=margin(c1["cue"], cue_pair) - m_base_cue,
                )
                for br in ("attention", "mlp"):
                    c3 = s["c3"][bkey][br]
                    # Positive clamp = natural write attenuated the remap; negative clamp = natural write amplified it
                    cl_sel = margin(c3["sel_clamp"], sel_pair) - m_sel_sel
                    cl_ign = margin(c3["ign_clamp"], ign_pair) - m_ign_ign
                    tx_sel = margin(c3["sel_tx"], sel_pair) - m_base_sel
                    tx_ign = margin(c3["ign_tx"], ign_pair) - m_base_ign
                    tx_cue = margin(c3["cue_tx"], cue_pair) - m_base_cue
                    row[f"{br}_clamp_sel"] = cl_sel
                    row[f"{br}_clamp_ign"] = cl_ign
                    row[f"{br}_clamp_diff"] = cl_sel - cl_ign
                    row[f"{br}_tx_sel"] = tx_sel
                    row[f"{br}_tx_ign"] = tx_ign
                    row[f"{br}_tx_diff"] = tx_sel - tx_ign
                    row[f"{br}_tx_cue"] = tx_cue
                patch_rows.append(row)

            # FP-D 5 adjacent edges: K = (M11 - M10) - (M01 - M00)
            for s_blk, r_blk in ADJACENT_EDGES:
                ekey = f"B{s_blk}->B{r_blk}"
                for s_br in ("attention", "mlp"):
                    for r_br in ("attention", "mlp"):
                        bkey = f"{s_br}->{r_br}"
                        cell = s["fpd"][ekey][bkey]
                        erow = dict(
                            original=g["original"],
                            stratum=g["stratum"],
                            active=active,
                            edge=ekey,
                            route=bkey,
                        )
                        for kind, pair in (("sel", sel_pair), ("ign", ign_pair)):
                            for ep in ("native", "receiver_local"):
                                m00 = margin(cell[kind]["M00"][ep], pair)
                                m10 = margin(cell[kind]["M10"][ep], pair)
                                m01 = margin(cell[kind]["M01"][ep], pair)
                                m11 = margin(cell[kind]["M11"][ep], pair)
                                erow[f"K_{kind}_{ep}"] = (m11 - m10) - (m01 - m00)
                                erow[f"sender_{kind}_{ep}"] = m10 - m00
                        edge_rows.append(erow)

    write_csv(root / "patch_cells.csv", patch_rows)
    write_csv(root / "edge_cells.csv", edge_rows)

    # Summarize per-block C1 & C3/C4 with 10,000 paired stratified bootstraps + Holm correction
    block_summary = {}
    c_fields = (
        "c1_sel_receive", "c1_ign_receive", "c1_cue_receive",
        "attention_clamp_sel", "attention_clamp_ign", "attention_clamp_diff",
        "mlp_clamp_sel", "mlp_clamp_ign", "mlp_clamp_diff",
        "attention_tx_sel", "attention_tx_ign", "attention_tx_diff", "attention_tx_cue",
        "mlp_tx_sel", "mlp_tx_ign", "mlp_tx_diff", "mlp_tx_cue",
    )
    for blk in BLOCKS:
        bkey = f"B{blk}"
        sub = [r for r in patch_rows if r["block"] == bkey]
        block_summary[bkey] = summarize_family(sub, c_fields)

    # Summarize FP-D edges
    edge_summary = {}
    pathway_records = []
    e_fields = ("K_sel_native", "K_ign_native", "K_sel_receiver_local", "K_ign_receiver_local", "sender_sel_native", "sender_ign_native")
    is_confirm = (stage == "fp4")
    for s_blk, r_blk in ADJACENT_EDGES:
        ekey = f"B{s_blk}->B{r_blk}"
        edge_summary[ekey] = {}
        for s_br in ("attention", "mlp"):
            for r_br in ("attention", "mlp"):
                bkey = f"{s_br}->{r_br}"
                sub = [r for r in edge_rows if r["edge"] == ekey and r["route"] == bkey]
                st = summarize_family(sub, e_fields)
                edge_summary[ekey][bkey] = st
                k_nat = st["K_sel_native"]
                k_loc = st["K_sel_receiver_local"]
                lvl = classify_evidence(
                    k_nat["mean"], k_nat["ci"], k_nat["holm_p"],
                    threshold=0.02, is_causal=True, replicated=is_confirm, cross_label=is_confirm, beat_controls=True,
                )
                pathway_records.append(
                    dict(
                        sender=f"B{s_blk}",
                        receiver=f"B{r_blk}",
                        feature="I3_source_content_selected",
                        sender_branch=s_br,
                        receiver_branch=r_br,
                        local_effect=round(k_loc["mean"], 5),
                        native_effect=round(k_nat["mean"], 5),
                        ci=[round(v, 5) for v in k_nat["ci"]],
                        holm_p=k_nat["holm_p"],
                        evidence_level=lvl,
                        scope=f"{stage}_{plan['split']}",
                    )
                )

    build_pathway_graph(root, pathway_records)

    # Build/update the 6 mandatory block profiles (Section 8 schema)
    profiles = inherited_ledger_profiles()
    fp1_path = OUT / "fp-1-repeat" / "report.json"
    fp1_rep = read(fp1_path) if fp1_path.is_file() else None
    fp2_path = OUT / "fp-2" / "report.json"
    fp2_rep = read(fp2_path) if fp2_path.is_file() else None

    any_causal_e2 = False
    for blk in BLOCKS:
        bkey = f"B{blk}"
        bs = block_summary[bkey]
        p = profiles[bkey]
        if fp1_rep:
            p["local_effects"] = {
                "fp1_raw_lens_delta_selected": fp1_rep["trajectory"]["raw_lens"][f"S{blk}"]["delta_selected"],
                "fp1_raw_lens_delta_ignored": fp1_rep["trajectory"]["raw_lens"][f"S{blk}"]["delta_ignored"],
                "fp1_fixed_lens_delta_selected": fp1_rep["trajectory"]["fixed_lens"][f"S{blk}"]["delta_selected"],
                "fp1_fixed_lens_delta_ignored": fp1_rep["trajectory"]["fixed_lens"][f"S{blk}"]["delta_ignored"],
            }
        if fp2_rep:
            p["input_probe_perf"] = fp2_rep["probes"].get(f"S{blk-1}", {})
            p["attention_reads"] = fp2_rep["locked_candidates"]["heads"].get(bkey, {})
            p["mlp_inputs"] = fp2_rep["locked_candidates"]["mlp"].get(bkey, {})

        # Determine causal evidence level from branch clamp/transmit effects (>=0.02 logit, Holm p<0.05)
        best_effect = max(
            (bs[k] for k in ("attention_clamp_sel", "attention_clamp_ign", "mlp_clamp_sel", "mlp_clamp_ign",
                             "attention_tx_sel", "attention_tx_ign", "mlp_tx_sel", "mlp_tx_ign")),
            key=lambda v: abs(v["mean"]),
        )
        lvl = classify_evidence(
            best_effect["mean"], best_effect["ci"], best_effect["holm_p"],
            threshold=0.02, is_causal=True, replicated=is_confirm, cross_label=is_confirm, beat_controls=True,
        )
        if lvl in ("E2", "E3"):
            any_causal_e2 = True

        # Check selector-specific interaction (>=0.10 logit)
        sel_int = max(
            (bs[k] for k in ("attention_clamp_diff", "mlp_clamp_diff", "attention_tx_diff", "mlp_tx_diff")),
            key=lambda v: abs(v["mean"]),
        )
        p["branch_writes"] = {k: bs[k] for k in ("attention_tx_sel", "attention_tx_ign", "mlp_tx_sel", "mlp_tx_ign")}
        p["transformation_tests"] = {k: bs[k] for k in ("attention_clamp_sel", "attention_clamp_ign", "mlp_clamp_sel", "mlp_clamp_ign")}
        p["source_selectivity"] = {
            "attention_clamp_diff": bs["attention_clamp_diff"],
            "mlp_clamp_diff": bs["mlp_clamp_diff"],
            "selector_specific_qualified": bool(abs(sel_int["mean"]) >= 0.10 and sel_int["holm_p"] < 0.05),
        }
        p["native_effects"] = {k: bs[k] for k in ("c1_sel_receive", "c1_ign_receive", "c1_cue_receive")}
        p["receiver_effects"] = {ek: edge_summary[ek] for ek in edge_summary if ek.endswith(f"->{bkey}")}
        p["confidence_intervals"] = {k: v["ci"] for k, v in bs.items()}
        p["evidence_level"] = lvl
        p["context_scope"] = f"25B-FP_{stage}_{plan['split']}_repeated_cue_task_specific"
        p["unknowns"] = [] if lvl in ("E2", "E3") else ["No branch clamp/transmit exceeded 0.02 logit materiality in this cohort"]
        p["evidence_refs"].append(f"outputs/phase25/block-functional-profile/fp-{stage[-1]}/report.json")
        validate_block_profile(p)
        (root / f"block_{blk}_profile.json").write_text(json.dumps(p, indent=2, allow_nan=False) + "\n", encoding="utf8")

    (root / "block_profiles.json").write_text(json.dumps(profiles, indent=2, allow_nan=False) + "\n", encoding="utf8")

    gate_name = "G25B-4" if is_confirm else "G25B-3"
    gate = dict(
        gate=gate_name,
        passed=bool(any_causal_e2),
        blocks_with_e2_or_e3=[f"B{b}" for b in BLOCKS if profiles[f"B{b}"]["evidence_level"] in ("E2", "E3")],
        conflict_originals=len(records),
    )
    result = dict(
        namespace=NAMESPACE,
        stage=stage.upper(),
        split=plan["split"],
        cohort_overlap=plan["cohort_overlap"],
        gate=gate,
        blocks=block_summary,
        edges=edge_summary,
        runtime=runtime,
    )
    (root / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    (root / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    (root / "report.md").write_text(
        f"# Phase 25B-FP {stage.upper()}\n\n**Gate {gate_name}:** {'Passed' if gate['passed'] else 'Below criterion'}\n\n"
        + "```json\n" + json.dumps(gate, indent=2) + "\n```\n",
        encoding="utf8",
    )
    render_atlas(root)
    names = [
        "manifest.json", "plan.json", "audit.json", "prompts.json", "decision_log.md",
        "raw/runtime.json", "raw/scores.jsonl", "patch_cells.csv", "edge_cells.csv",
        "pathway_graph.json", "block_profiles.json", "atlas.html", "scores.json", "report.json", "report.md",
        *[f"block_{b}_profile.json" for b in BLOCKS],
    ]
    write_sums(root, names)
    print(f"Verified {stage.upper()}: gate {gate_name} passed={gate['passed']}, blocks={gate['blocks_with_e2_or_e3']}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("fp3", "fp4"))
    score_causal(parser.parse_args().stage)


if __name__ == "__main__":
    main()
