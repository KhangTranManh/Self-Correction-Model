"""Statistical inference, Holm correction, evidence grading, and block profile schemas."""
from phase24.edges_report import holm, stat
from . import BLOCKS, PROFILE_FIELDS


def margin(logits, pair):
    """Fixed new-minus-old candidate logit margin."""
    old_idx, new_idx = pair
    return float(logits[new_idx] - logits[old_idx])


def factorial_effects(cells, remap_x, remap_y, active):
    """Compute locked per-original metrics E_selected, E_ignored, D, J from 4 cells
    (base, x_remap, y_remap, both) under a fixed selector `active` ('X' or 'Y').
    """
    other = "Y" if active == "X" else "X"
    pairs = {"X": remap_x, "Y": remap_y}

    def calc(source):
        up = f"{source.lower()}_remap"
        comp = f"{('y' if source == 'X' else 'x')}_remap"
        m = lambda cell: margin(cells[cell], pairs[source])
        e_val = 0.5 * ((m(up) - m("base")) + (m("both") - m(comp)))
        j_val = (m("both") - m(comp)) - (m(up) - m("base"))
        return e_val, j_val

    e_sel, j_sel = calc(active)
    e_ign, j_ign = calc(other)
    return dict(
        E_selected=e_sel,
        E_ignored=e_ign,
        D=e_sel - e_ign,
        J_selected=j_sel,
        J_ignored=j_ign,
    )


def summarize_family(rows, fields, alpha=0.05):
    """Compute 10,000 paired stratified bootstrap CIs and Holm-adjusted p-values."""
    stats = {f: stat(rows, f, alpha / max(len(fields), 1)) for f in fields}
    holm(list(stats.values()))
    return stats


def classify_evidence(mean_val, ci, holm_p, *, threshold=0.02, is_causal=False,
                      replicated=False, cross_label=False, beat_controls=False):
    """Strict E0/E1/E2/E3 evidence grading per Section 1 & Section 8."""
    ci_excludes_zero = (ci[0] > 0.0) or (ci[1] < 0.0)
    if not is_causal:
        return "E1" if (abs(mean_val) >= threshold and ci_excludes_zero and beat_controls) else "E0"
    if abs(mean_val) >= threshold and ci_excludes_zero and holm_p < 0.05 and beat_controls:
        if replicated and cross_label:
            return "E3"
        return "E2"
    return "E0"


def validate_block_profile(profile):
    """Ensure all 19 mandatory schema fields exist in a block profile dict."""
    missing = [k for k in PROFILE_FIELDS if k not in profile]
    assert not missing, f"Block profile missing fields: {missing}"
    assert profile["block_id"] in [f"B{b}" for b in BLOCKS], f"Invalid block_id: {profile['block_id']}"
    assert profile["evidence_level"] in ("E0", "E1", "E2", "E3"), f"Invalid evidence_level: {profile['evidence_level']}"
    return True


def inherited_ledger_profiles():
    """Return baseline B27-B32 profiles initialized strictly from inherited Phase 22-24
    evidence ledger (Section 2 & Section 8) prior to FP1-FP4 scoring.
    """
    priors = {
        27: ("E1", "Boundary S27 carries selected (+3.16054) and ignored (+2.98830) source effects in P24 binding; S26->S27 creation vs passthrough unmeasured."),
        28: ("E0", "Unassigned; P22 H2/H23 clamps near zero (Holm p=1), P24 scan and B28->29 edges below materiality."),
        29: ("E0", "Unassigned; P24 32 heads/MLP and B28->29/B29->30 edges below 0.02 materiality."),
        30: ("E2", "Amplification candidate in P24 binding (clamp selected -0.10730, ignored -0.10742); source/relation selectivity unknown."),
        31: ("E2", "Context-dependent regulation in rule/binding (P24 fresh rule clamp +0.03324/+0.03056; binding clamp +0.04415/+0.04557); relabel and validity-specificity unconfirmed."),
        32: ("E2", "Late amplification/readout candidate in P24 binding (clamp -0.29736/-0.29386); B32 writes vs final LN/unembedding unseparated."),
    }
    profiles = {}
    for b in BLOCKS:
        level, summary = priors[b]
        prof = dict(
            block_id=f"B{b}",
            input_features={"status": "pending_fp1", "boundary": f"S{b-1}"},
            input_probe_perf={"status": "pending_fp2"},
            attention_reads={"status": "pending_fp2"},
            mlp_inputs={"status": "pending_fp2"},
            branch_writes={"status": "pending_fp2"},
            transformation_tests={"status": "pending_fp3"},
            source_selectivity={"status": "pending_fp3"},
            local_effects={"status": "pending_fp1"},
            receiver_effects={"status": "pending_fp3"},
            native_effects={"status": "pending_fp1"},
            direct_remainder={"status": "pending_fp3"},
            controls={"inherited_only": True},
            confidence_intervals={},
            evidence_level=level,
            context_scope="inherited_phase22_24_prior_unscored_in_25B_FP",
            competing_explanations=[summary],
            unknowns=["S26-S32 I1-I7 decomposition not yet scored in 25B-FP"],
            evidence_refs=["Phase_25B_Block_Functional_Profiling_B27-B32_Spec_v1.0.docx#Section2"],
        )
        validate_block_profile(prof)
        profiles[f"B{b}"] = prof
    return profiles
