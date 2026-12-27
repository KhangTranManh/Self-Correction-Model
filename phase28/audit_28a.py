"""Stage 28A: Zero-GPU CPU audit of post-GELU sign flips across all 16,384 B31 neurons.

Uses the verified, checksum-locked Phase 27 archives:
  1. outputs/phase27/saa/27-senses      (16 polysemous pairs x 2 senses x 2 poles x 3 regimes)
  2. outputs/phase27/saa/27-b31-neurons (56 word pairs x 4 synthetic table-lookup contexts)

Because GELU(x) is strictly increasing for x > 0 and negative only on x < 0 (minimum
near x = -0.7518, GELU(-0.7518) ≈ -0.1700), any prompt with native post-GELU
activation a_native > 0 lies strictly on the positive, monotone right branch (x > 0).
Conversely, a_native < 0 places the unit in the negative GELU region (x < 0), which
contains the non-monotonic trough. This lets us bound on CPU—before spending any GPU
time—how much of B31's context-sensitive response involves post-GELU sign flips and
how much of that is even eligible for the GELU-trough mechanism vs. pre-GELU sign
reversal on the positive branch.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from phase24.edges_report import write_csv
from phase24.prepare import check, digest, read, verify_sums
from phase25.prepare import freeze
from phase27.senses import ROOT as SENSES_ROOT
from phase27.senses_gpu import lock_senses
from phase27.b31_neurons import ROOT as NEURONS_ROOT

ROOT = Path("outputs/phase28/28a")
THRESHOLDS = (0.0, 1e-4, 5e-4, 1e-3)


def classify_sense_pair(s_a: np.ndarray, s_b: np.ndarray, a_nat_a: np.ndarray, a_nat_b: np.ndarray,
                        threshold: float = 0.0) -> dict:
    """Classify every (pair, neuron) cell by post-GELU response sign across senses A and B.

    Args:
        s_a, s_b: float64 arrays of shape (P, U) giving mean signed local attenuation
                  contribution in sense A and sense B (positive = attenuates edit,
                  negative = amplifies edit).
        a_nat_a, a_nat_b: float64 arrays of shape (P, U) giving mean native post-GELU
                          activation in sense A and sense B.
        threshold: minimum |s| to count a sense as nonzero (0.0 = strict nonzero).
    """
    check(s_a.shape == s_b.shape == a_nat_a.shape == a_nat_b.shape, "matched shapes")
    nz_a = np.abs(s_a) > threshold
    nz_b = np.abs(s_b) > threshold
    both_zero = (~nz_a) & (~nz_b)
    one_zero = nz_a ^ nz_b
    both_nz = nz_a & nz_b
    opp = both_nz & ((s_a * s_b) < 0)
    same_pos = both_nz & (s_a > 0) & (s_b > 0)
    same_neg = both_nz & (s_a < 0) & (s_b < 0)
    same = same_pos | same_neg
    check(int(both_zero.sum() + one_zero.sum() + opp.sum() + same.sum()) == s_a.size, "partition")

    # Signed differential magnitude |s_a - s_b| measures total sense selectivity per cell.
    diff_abs = np.abs(s_a - s_b)
    total_diff = float(diff_abs.sum())
    # Among opposite-sign cells, check whether native activation enters the negative GELU region.
    # For a_nat_a > 0 and a_nat_b > 0, both prompts are strictly on x > 0 (monotone right branch),
    # unless individual cue poles straddled 0 — we also check exact per-pole min in the main audit.
    both_pos_nat = (a_nat_a > 0) & (a_nat_b > 0)
    any_neg_nat = (a_nat_a < 0) | (a_nat_b < 0)
    straddle_zero_nat = (a_nat_a * a_nat_b) < 0

    def share(mask: np.ndarray) -> float:
        return float(diff_abs[mask].sum() / total_diff) if total_diff > 0 else 0.0

    return dict(
        threshold=threshold,
        total_cells=int(s_a.size),
        both_zero=int(both_zero.sum()),
        one_zero=int(one_zero.sum()),
        same_sign=int(same.sum()),
        same_pos=int(same_pos.sum()),
        same_neg=int(same_neg.sum()),
        opposite_sign=int(opp.sum()),
        opposite_among_active=float(opp.sum() / max(1, (s_a.size - both_zero.sum()))),
        opposite_among_both_nz=float(opp.sum() / max(1, both_nz.sum())),
        diff_share_one_zero=share(one_zero),
        diff_share_same_sign=share(same),
        diff_share_opposite=share(opp),
        opp_any_neg_native=int((opp & any_neg_nat).sum()),
        opp_straddle_zero_native=int((opp & straddle_zero_nat).sum()),
        opp_both_pos_native=int((opp & both_pos_nat).sum()),
        opp_diff_share_any_neg_native=share(opp & any_neg_nat),
        opp_diff_share_both_pos_native=share(opp & both_pos_nat),
    )


def decompose_sense_masks(scores_val: np.ndarray, masks: list[dict],
                          a_nat_val: np.ndarray, threshold: float = 0.0) -> dict:
    """Decompose the locked Phase 27 top-32 sense-group local advantage by sign category.

    scores_val: shape (16, 2, 2, 16384) -> [pair, sense, pole, neuron]
    a_nat_val:  shape (16, 2, 2, 16384) -> native post-GELU activation
    """
    mean_sense = scores_val.astype(np.float64).mean(axis=2)  # (16, 2, 16384)
    min_nat = a_nat_val.astype(np.float64).min(axis=2)       # (16, 2, 16384)

    cats = ("opposite_neg_trough", "opposite_pos_branch", "same_sign", "one_zero", "both_zero")
    totals = {k: [] for k in cats}
    counts = {k: 0 for k in cats}
    overall_adv = []

    for j, m in enumerate(masks):
        # Match Phase 27 senses_report: own minus other averaged across both senses
        # For sense 0 (A): sum_{u in A} s_0[u] - sum_{u in B} s_0[u]
        # For sense 1 (B): sum_{u in B} s_1[u] - sum_{u in A} s_1[u]
        # Average over sense 0 and sense 1 = 0.5 * (sum_{u in A} (s_0[u] - s_1[u]) + sum_{u in B} (s_1[u] - s_0[u]))
        pair_cat = {k: 0.0 for k in cats}
        pair_tot = 0.0
        for group_name, sign in (("A", 1.0), ("B", -1.0)):
            for u in m[group_name]:
                sa = float(mean_sense[j, 0, u])
                sb = float(mean_sense[j, 1, u])
                contrib = 0.5 * sign * (sa - sb)
                pair_tot += contrib
                nz_a, nz_b = abs(sa) > threshold, abs(sb) > threshold
                if not nz_a and not nz_b:
                    cat = "both_zero"
                elif nz_a ^ nz_b:
                    cat = "one_zero"
                elif sa * sb < 0:
                    # Any of the 4 prompts for this pair has negative native post-GELU activation
                    has_neg = (min_nat[j, 0, u] < 0) or (min_nat[j, 1, u] < 0)
                    cat = "opposite_neg_trough" if has_neg else "opposite_pos_branch"
                else:
                    cat = "same_sign"
                pair_cat[cat] += contrib
                counts[cat] += 1
        overall_adv.append(pair_tot)
        for k in cats:
            totals[k].append(pair_cat[k])

    mean_total = float(np.mean(overall_adv))
    out = dict(
        threshold=threshold,
        total_units=sum(counts.values()),
        mean_local_advantage=mean_total,
        by_category={},
    )
    for k in cats:
        mval = float(np.mean(totals[k]))
        out["by_category"][k] = dict(
            unit_slots=counts[k],
            slot_fraction=counts[k] / max(1, sum(counts.values())),
            mean_contribution=mval,
            share_of_advantage=mval / mean_total if abs(mean_total) > 1e-12 else 0.0,
        )
    check(abs(sum(v["mean_contribution"] for v in out["by_category"].values()) - mean_total) < 1e-12,
          "exact decomposition")
    return out


def audit_senses() -> tuple[dict, list[dict], list[dict]]:
    """Audit all 16,384 B31 neurons across the 16 polysemous pairs in 27-senses."""
    parent_hash = verify_sums(SENSES_ROOT)
    plan = read(SENSES_ROOT / "plan.json")
    masks = read(SENSES_ROOT / "raw/masks.json")
    with np.load(SENSES_ROOT / "raw/units.npz", allow_pickle=False) as z:
        acts = z["activations"].astype(np.float64)   # (192, 3, 16384): [native, pos, neg]
        coefs = z["coefficients"].astype(np.float64)  # (192, 16384)
    check(acts.shape == (192, 3, 16384) and coefs.shape == (192, 16384), "27-senses shapes")

    # Verify exact sign invariance of coefficient across prompts within each (pair, neuron)
    coefs_r = coefs.reshape(3, 16, 4, 16384)
    c_min = coefs_r.min(axis=(0, 2))
    c_max = coefs_r.max(axis=(0, 2))
    coef_sign_flips = int(((c_min < 0) & (c_max > 0)).sum())
    check(coef_sign_flips == 0, f"expected invariant output projection sign per pair, got {coef_sign_flips}")

    # Local attenuation contribution: positive = attenuates edit, negative = amplifies edit
    scores = 0.5 * (acts[:, 2] - acts[:, 1]) * coefs  # (192, 16384)
    check(lock_senses(scores[:64].reshape(16, 2, 2, -1), plan["seed"]) == masks, "mask parity")

    scores_3 = scores.reshape(3, 16, 2, 2, 16384)       # [regime, pair, sense, pole, neuron]
    nat_3 = acts[:, 0].reshape(3, 16, 2, 2, 16384)
    da_3 = (0.5 * (acts[:, 1] - acts[:, 2])).reshape(3, 16, 2, 2, 16384)

    regimes = ("discovery_margin", "validation_margin", "validation_unit")
    regime_summary = {}
    for idx, name in enumerate(regimes):
        s_mean = scores_3[idx].mean(axis=2)   # (16, 2, 16384)
        n_mean = nat_3[idx].mean(axis=2)      # (16, 2, 16384)
        n_min = nat_3[idx].min(axis=2)        # (16, 2, 16384) — catches if ANY pole enters x < 0
        # Per-pole strict native trough check for opposite-sign cells
        s_a, s_b = s_mean[:, 0], s_mean[:, 1]
        by_thresh = {}
        for tau in THRESHOLDS:
            cdict = classify_sense_pair(s_a, s_b, n_mean[:, 0], n_mean[:, 1], threshold=tau)
            # Also exact check using per-pole minimum native activation
            opp = (np.abs(s_a) > tau) & (np.abs(s_b) > tau) & ((s_a * s_b) < 0)
            any_pole_neg = (n_min[:, 0] < 0) | (n_min[:, 1] < 0)
            all_poles_pos = (n_min[:, 0] > 0) & (n_min[:, 1] > 0)
            cdict["opp_any_pole_neg_native"] = int((opp & any_pole_neg).sum())
            cdict["opp_all_poles_pos_native"] = int((opp & all_poles_pos).sum())
            by_thresh[str(tau)] = cdict
        regime_summary[name] = by_thresh

    # Cross-split replication: discovery_margin -> validation_margin & validation_unit
    disc_a, disc_b = scores_3[0].mean(axis=2)[:, 0], scores_3[0].mean(axis=2)[:, 1]
    valm_a, valm_b = scores_3[1].mean(axis=2)[:, 0], scores_3[1].mean(axis=2)[:, 1]
    valu_a, valu_b = scores_3[2].mean(axis=2)[:, 0], scores_3[2].mean(axis=2)[:, 1]
    valm_min_nat = nat_3[1].min(axis=2)  # (16, 2, 16384)

    replication = {}
    for tau in THRESHOLDS:
        d_opp = (np.abs(disc_a) > tau) & (np.abs(disc_b) > tau) & ((disc_a * disc_b) < 0)
        d_dir = np.sign(disc_a - disc_b)  # +1 if A>0>B, -1 if B>0>A
        rep_entry = dict(discovery_opposite=int(d_opp.sum()))
        for vname, va, vb in (("validation_margin", valm_a, valm_b), ("validation_unit", valu_a, valu_b)):
            v_opp_strict = (va * vb) < 0
            v_opp_tau = (np.abs(va) > tau) & (np.abs(vb) > tau) & ((va * vb) < 0)
            same_dir = np.sign(va - vb) == d_dir
            rep_strict = d_opp & v_opp_strict & same_dir
            rep_tau = d_opp & v_opp_tau & same_dir
            rev_strict = d_opp & v_opp_strict & (~same_dir)
            same_sign_val = d_opp & ((va * vb) > 0)
            zero_val = d_opp & ((va == 0) | (vb == 0))
            rep_entry[vname] = dict(
                replicated_same_dir_strict=int(rep_strict.sum()),
                replicated_same_dir_rate=float(rep_strict.sum() / max(1, d_opp.sum())),
                replicated_same_dir_at_tau=int(rep_tau.sum()),
                reversed_dir_strict=int(rev_strict.sum()),
                became_same_sign=int(same_sign_val.sum()),
                became_zero=int(zero_val.sum()),
            )
        replication[str(tau)] = rep_entry

    # Lock-mask decomposition on validation (margin and unit)
    mask_decomp = {
        "validation_margin": decompose_sense_masks(scores_3[1], masks, nat_3[1], threshold=0.0),
        "validation_unit": decompose_sense_masks(scores_3[2], masks, nat_3[2], threshold=0.0),
    }

    # Per-pair breakdown on validation_margin
    pair_rows = []
    pairs = plan["pairs"]
    for j, pair_name in enumerate(pairs):
        sa, sb = valm_a[j], valm_b[j]
        na, nb = valm_min_nat[j, 0], valm_min_nat[j, 1]
        opp = (sa * sb) < 0
        opp_neg = opp & ((na < 0) | (nb < 0))
        opp_pos = opp & (na > 0) & (nb > 0)
        diff_abs = np.abs(sa - sb)
        tot = float(diff_abs.sum())
        # How many of the 64 locked sense units (32 A + 32 B) are opposite-sign on validation?
        lock_idx = masks[j]["A"] + masks[j]["B"]
        lock_opp = int(sum(1 for u in lock_idx if sa[u] * sb[u] < 0))
        lock_opp_neg = int(sum(1 for u in lock_idx if (sa[u] * sb[u] < 0) and (na[u] < 0 or nb[u] < 0)))
        pair_rows.append(dict(
            pair_index=j,
            pair=pair_name,
            opp_cells_val=int(opp.sum()),
            opp_neg_trough_val=int(opp_neg.sum()),
            opp_pos_branch_val=int(opp_pos.sum()),
            opp_diff_share=float(diff_abs[opp].sum() / tot) if tot > 0 else 0.0,
            opp_neg_trough_diff_share=float(diff_abs[opp_neg].sum() / tot) if tot > 0 else 0.0,
            locked64_opp=lock_opp,
            locked64_opp_neg_trough=lock_opp_neg,
            total_b31_abs_sense_diff=tot,
        ))

    # Candidate catalog: every (pair, neuron) that replicates opposite-sign in BOTH
    # discovery_margin and validation_margin (same direction), ranked by min(|val_A|, |val_B|)
    # and by |val_A - val_B| so we can see exactly where neuron 9046 sits in the full 262,144 distribution!
    rep_mask = (disc_a * disc_b < 0) & (valm_a * valm_b < 0) & (np.sign(disc_a - disc_b) == np.sign(valm_a - valm_b))
    rep_both_doses = rep_mask & (valu_a * valu_b < 0) & (np.sign(valu_a - valu_b) == np.sign(disc_a - disc_b))
    p_idx, u_idx = np.where(rep_mask)
    min_mag = np.minimum(np.abs(valm_a[p_idx, u_idx]), np.abs(valm_b[p_idx, u_idx]))
    diff_mag = np.abs(valm_a[p_idx, u_idx] - valm_b[p_idx, u_idx])
    order = np.argsort(-min_mag, kind="stable")

    top_candidates = []
    n9046_rank_min_mag = None
    n9046_rank_diff = None
    diff_order = np.argsort(-diff_mag, kind="stable")
    diff_rank_map = {(int(p_idx[k]), int(u_idx[k])): r + 1 for r, k in enumerate(diff_order)}

    for rank, k in enumerate(order, start=1):
        j, u = int(p_idx[k]), int(u_idx[k])
        if pairs[j] == "hot/cold" and u == 9046:
            n9046_rank_min_mag = rank
            n9046_rank_diff = diff_rank_map[(j, u)]
        if rank <= 50 or (pairs[j] == "hot/cold" and u == 9046):
            has_neg_val = bool((valm_min_nat[j, 0, u] < 0) or (valm_min_nat[j, 1, u] < 0))
            top_candidates.append(dict(
                rank_by_min_mag=rank,
                rank_by_diff=diff_rank_map[(j, u)],
                pair=pairs[j],
                unit=u,
                disc_A=float(disc_a[j, u]),
                disc_B=float(disc_b[j, u]),
                val_margin_A=float(valm_a[j, u]),
                val_margin_B=float(valm_b[j, u]),
                val_unit_A=float(valu_a[j, u]),
                val_unit_B=float(valu_b[j, u]),
                val_min_mag=float(min_mag[k]),
                val_abs_diff=float(diff_mag[k]),
                replicated_unit_dose=bool(rep_both_doses[j, u]),
                val_nat_mean_A=float(nat_3[1, j, 0, :, u].mean()),
                val_nat_mean_B=float(nat_3[1, j, 1, :, u].mean()),
                val_any_neg_native=has_neg_val,
                in_locked_top32=bool(u in masks[j]["A"] or u in masks[j]["B"]),
            ))

    # Distribution across the 16,384 unique neuron IDs: how many pairs does each neuron flip in?
    opp_val_per_unit = ((valm_a * valm_b) < 0).sum(axis=0)        # (16384,)
    rep_per_unit = rep_mask.sum(axis=0)                           # (16384,)
    rep_both_per_unit = rep_both_doses.sum(axis=0)                # (16384,)

    # Check how often individual matched-pole pairs (32 per regime) flip vs mean-across-poles
    pole_opp = {}
    for idx, name in enumerate(regimes):
        # Compare sense 0 pole p vs sense 1 pole p (32 matched pairs x 16384)
        s0 = scores_3[idx, :, 0, :, :]  # (16, 2, 16384)
        s1 = scores_3[idx, :, 1, :, :]
        opp_p = (s0 * s1) < 0
        nz_p = (s0 != 0) & (s1 != 0)
        pole_opp[name] = dict(
            total_pole_unit_pairs=int(opp_p.size),
            opposite_sign=int(opp_p.sum()),
            opposite_among_both_nz=float(opp_p.sum() / max(1, nz_p.sum())),
            mean_opp_units_per_sentence_pair=float(opp_p.sum(axis=-1).mean()),
        )

    summary = dict(
        parent_senses_sha256=parent_hash,
        coef_sign_flips_within_pair=coef_sign_flips,
        regimes=regime_summary,
        pole_level_opposite_sign=pole_opp,
        cross_split_replication=replication,
        locked_mask_decomposition=mask_decomp,
        replicated_catalog_stats=dict(
            total_replicated_margin=int(rep_mask.sum()),
            total_replicated_both_doses=int(rep_both_doses.sum()),
            unique_units_opp_val_ge1=int((opp_val_per_unit >= 1).sum()),
            unique_units_rep_margin_ge1=int((rep_per_unit >= 1).sum()),
            unique_units_rep_margin_ge2=int((rep_per_unit >= 2).sum()),
            unique_units_rep_both_ge1=int((rep_both_per_unit >= 1).sum()),
            max_pairs_single_unit_rep_margin=int(rep_per_unit.max()),
            n9046_hot_cold_rank_by_min_mag=n9046_rank_min_mag,
            n9046_hot_cold_rank_by_diff=n9046_rank_diff,
            da_check_max_abs=float(np.abs(da_3).max()),
        ),
    )
    return summary, pair_rows, top_candidates


def audit_table_neurons() -> dict:
    """Secondary CPU audit on 27-b31-neurons (56 word pairs x 4 lookup contexts)."""
    parent_hash = verify_sums(NEURONS_ROOT)
    with np.load(NEURONS_ROOT / "raw/neurons.npz", allow_pickle=False) as z:
        acts = z["activations"].astype(np.float64)    # (352, 3, 16384): [native, pos, neg]
        coefs = z["coefficients"].astype(np.float64)  # (352, 16384)
    check(acts.shape == (352, 3, 16384) and coefs.shape == (352, 16384), "27-b31-neurons shapes")

    # Cohorts: 0..127 discovery (32 pairs x 4), 128..255 same (32 pairs x 4), 256..351 fresh (24 pairs x 4)
    scores = 0.5 * (acts[:, 2] - acts[:, 1]) * coefs  # (352, 16384)
    native = acts[:, 0]                               # (352, 16384)

    cohort_slices = dict(
        discovery=(0, 128, 32),
        same_new_templates=(128, 256, 32),
        fresh_words=(256, 352, 24),
    )
    out = dict(parent_neurons_sha256=parent_hash, cohorts={})
    for cname, (lo, hi, npairs) in cohort_slices.items():
        sc = scores[lo:hi].reshape(npairs, 4, 16384)
        nt = native[lo:hi].reshape(npairs, 4, 16384)
        # Within-pair sign flip across the 4 lookup contexts (same word pair, different table context)
        has_pos = (sc > 0).any(axis=1)
        has_neg = (sc < 0).any(axis=1)
        flips_within = has_pos & has_neg
        any_neg_nat = (nt < 0).any(axis=1)
        all_pos_nat = (nt > 0).all(axis=1)

        # Share of net B31 attenuation & opposing cancellation from negative-trough vs positive-branch prompts
        net_pos_prompts = sc[nt > 0]
        net_neg_prompts = sc[nt < 0]
        net_zero_prompts = sc[nt == 0]
        total_net = float(sc.sum())
        total_abs = float(np.abs(sc).sum())
        # Separate positive (attenuating) vs negative (amplifying) local contributions
        pos_contrib = np.maximum(sc, 0.0)
        neg_contrib = np.minimum(sc, 0.0)

        out["cohorts"][cname] = dict(
            pairs=npairs,
            prompts=hi - lo,
            within_pair_sign_flip_cells=int(flips_within.sum()),
            within_pair_sign_flip_rate=float(flips_within.mean()),
            within_pair_flip_any_neg_native=int((flips_within & any_neg_nat).sum()),
            within_pair_flip_all_pos_native=int((flips_within & all_pos_nat).sum()),
            prompt_unit_fraction_native_neg=float((nt < 0).mean()),
            prompt_unit_fraction_native_pos=float((nt > 0).mean()),
            prompt_unit_fraction_native_zero=float((nt == 0).mean()),
            mean_total_local_b31_per_prompt=float(sc.sum(axis=-1).mean()),
            net_share_from_native_pos=float(net_pos_prompts.sum() / total_net) if abs(total_net) > 1e-12 else 0.0,
            net_share_from_native_neg=float(net_neg_prompts.sum() / total_net) if abs(total_net) > 1e-12 else 0.0,
            net_share_from_native_zero=float(net_zero_prompts.sum() / total_net) if abs(total_net) > 1e-12 else 0.0,
            abs_share_from_native_pos=float(np.abs(net_pos_prompts).sum() / total_abs),
            abs_share_from_native_neg=float(np.abs(net_neg_prompts).sum() / total_abs),
            attenuation_share_from_native_neg=float(pos_contrib[nt < 0].sum() / max(1e-12, pos_contrib.sum())),
            amplification_share_from_native_neg=float(abs(neg_contrib[nt < 0].sum()) / max(1e-12, abs(neg_contrib.sum()))),
        )
    return out


def analyze():
    ROOT.mkdir(parents=True, exist_ok=True)
    senses_summary, pair_rows, top_candidates = audit_senses()
    table_summary = audit_table_neurons()

    report = dict(
        stage="28A CPU post-GELU sign-flip audit",
        senses=senses_summary,
        table_neurons=table_summary,
    )
    freeze(ROOT / "report.json", report)
    write_csv(ROOT / "senses-by-pair.csv", pair_rows)
    write_csv(ROOT / "replicated-candidates.csv", top_candidates)
    files = ("report.json", "senses-by-pair.csv", "replicated-candidates.csv")
    (ROOT / "SHA256SUMS").write_text(
        "".join(f"{digest(ROOT / f)}  {f}\n" for f in files),
        encoding="ascii",
    )
    verify_sums(ROOT)

    # Concise stdout summary
    vm0 = senses_summary["regimes"]["validation_margin"]["0.0"]
    vm4 = senses_summary["regimes"]["validation_margin"]["0.0001"]
    rep0 = senses_summary["cross_split_replication"]["0.0"]
    md = senses_summary["locked_mask_decomposition"]["validation_margin"]
    cat = senses_summary["replicated_catalog_stats"]
    print("=== 28A SENSES (validation_margin, 16 pairs x 16,384 = 262,144 cells) ===")
    print(f"Strict (tau=0): opposite={vm0['opposite_sign']} ({vm0['opposite_among_both_nz']*100:.2f}% of both-nz), "
          f"same={vm0['same_sign']}, one_zero={vm0['one_zero']}, both_zero={vm0['both_zero']}")
    print(f"  Diff-share |sA-sB|: opposite={vm0['diff_share_opposite']*100:.2f}%, "
          f"same={vm0['diff_share_same_sign']*100:.2f}%, one_zero={vm0['diff_share_one_zero']*100:.2f}%")
    print(f"  Opposite cells native sign (per-pole): any_neg={vm0['opp_any_pole_neg_native']}, "
          f"all_pos={vm0['opp_all_poles_pos_native']}")
    print(f"Threshold tau=1e-4: opposite={vm4['opposite_sign']} ({vm4['opposite_among_both_nz']*100:.2f}% of both-nz), "
          f"diff-share={vm4['diff_share_opposite']*100:.2f}%")
    print(f"Replication disc->val_margin (tau=0): {rep0['validation_margin']['replicated_same_dir_strict']}/"
          f"{rep0['discovery_opposite']} ({rep0['validation_margin']['replicated_same_dir_rate']*100:.2f}%), "
          f"reversed={rep0['validation_margin']['reversed_dir_strict']}")
    print(f"Locked top-32 local advantage decomposition (mean={md['mean_local_advantage']:.5f} logit):")
    for k, v in md["by_category"].items():
        print(f"  {k:22s}: slots={v['unit_slots']:4d} ({v['slot_fraction']*100:5.1f}%), "
              f"contrib={v['mean_contribution']:+.5f} ({v['share_of_advantage']*100:5.1f}%)")
    print(f"Neuron 9046 on hot/cold: rank_by_min_mag={cat['n9046_hot_cold_rank_by_min_mag']}, "
          f"rank_by_diff={cat['n9046_hot_cold_rank_by_diff']} out of {cat['total_replicated_margin']} replicated cells")
    print("=== 28A TABLE NEURONS (27-b31-neurons) ===")
    for cname, cv in table_summary["cohorts"].items():
        print(f"  {cname:18s}: within_pair_flip={cv['within_pair_sign_flip_rate']*100:.2f}%, "
              f"net_from_neg_nat={cv['net_share_from_native_neg']*100:.1f}%, "
              f"amp_from_neg_nat={cv['amplification_share_from_native_neg']*100:.1f}%")


if __name__ == "__main__":
    analyze()
