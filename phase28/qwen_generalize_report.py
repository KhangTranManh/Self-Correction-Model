"""Stage 28F analysis: Qwen2.5-7B late-MLP damping, SiLU-trough sense taxonomy, and free generation."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase24.edges_report import write_csv
from phase24.prepare import check, digest, read, verify_sums
from phase25.prepare import freeze
from .qwen_generalize import ROOT

SILU_MIN = float(brentq(lambda v: expit(v) + v * expit(v) * (1.0 - expit(v)), -3.0, 0.0))


def silu(x: np.ndarray) -> np.ndarray:
    return x * expit(x)


def boot_stats(vec: np.ndarray, seed: int = 280602) -> dict:
    x = np.asarray(vec, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(20000, len(x)))
    ci = np.quantile(x[idx].mean(1), [0.025, 0.975]).tolist()
    signs = rng.choice([-1.0, 1.0], size=(40000, len(x)))
    p = float((np.abs((signs * x).mean(1)) >= abs(x.mean()) - 1e-14).mean())
    return dict(mean=float(x.mean()), ci=ci, p=p, n=int(len(x)),
                positive=int((x > 0).sum()), negative=int((x < 0).sum()))


def m_gold(obs: dict, gold: int) -> float:
    return float(obs["logits"][gold] - obs["logits"][1 - gold])


def analyze():
    rt = read(ROOT / "raw/runtime.json")
    audit = read(ROOT / "raw/batch-audit.json")
    check(digest(ROOT / "raw/f2-masks.json") == audit["f2_masks"], "f2 masks digest")
    check(digest(ROOT / "raw/f2-silu.npz") == audit["f2_silu"], "f2 silu digest")
    scores = json.loads((ROOT / "raw/scores.jsonl").read_text(encoding="utf8"))

    # --- PART F1: Symmetric Late-MLP Damping ---
    f1 = scores["f1"]
    pairs_f1 = sorted({r["pair"] for r in f1})
    pair_map = {p: i for i, p in enumerate(pairs_f1)}
    n_p = len(pairs_f1)

    def by_pair(vals):
        buckets = [[] for _ in range(n_p)]
        for r, v in zip(f1, vals):
            buckets[pair_map[r["pair"]]].append(v)
        return np.array([np.mean(b) for b in buckets], dtype=np.float64)

    atten_margin, atten_unit, atten_orth = [], [], []
    resp_pos, resp_neg, shared_shift = [], [], []
    late_mlps = [str(b) for b in rt["late_mlps"]] + ["all4"]
    clamp_lost = {k: [] for k in late_mlps}
    native_valid_top1, native_acc, free_pos_valid, free_neg_valid = [], [], [], []
    clamp_all4_flips = dict(help=0, harm=0, n=0)

    for r in f1:
        g = r["gold"]
        native_valid_top1.append(int(r["native"]["valid_top1"]))
        native_acc.append(int((not r["native"]["tie"]) and (r["native"]["top_cand"] == g)))
        for prefix, dest in (("margin", atten_margin), ("unit", atten_unit), ("orth", atten_orth)):
            ep, en = r["edits"][prefix + "_pos"], r["edits"][prefix + "_neg"]
            dp = m_gold(ep["free"], g) - m_gold(ep["fixed"], g)
            dn = m_gold(en["free"], g) - m_gold(en["fixed"], g)
            dest.append(0.5 * (dn - dp))
            if prefix == "margin":
                resp_pos.append(dp)
                resp_neg.append(dn)
                shared_shift.append(0.5 * (dp + dn))
                free_pos_valid.append(int(ep["free"]["valid_top1"]))
                free_neg_valid.append(int(en["free"]["valid_top1"]))
                free_hg = 0.5 * (m_gold(ep["free"], g) - m_gold(en["free"], g))
                for k in late_mlps:
                    cl_hg = 0.5 * (m_gold(ep["clamps"][k], g) - m_gold(en["clamps"][k], g))
                    clamp_lost[k].append(cl_hg - free_hg)
                for arm in (ep, en):
                    b_c = int((not arm["free"]["tie"]) and (arm["free"]["top_cand"] == g))
                    c_c = int((not arm["clamps"]["all4"]["tie"]) and (arm["clamps"]["all4"]["top_cand"] == g))
                    clamp_all4_flips["n"] += 1
                    clamp_all4_flips["help"] += int(b_c == 0 and c_c == 1)
                    clamp_all4_flips["harm"] += int(b_c == 1 and c_c == 0)

    f1_summary = dict(
        n_pairs=n_p,
        n_prompts=len(f1),
        native_accuracy=float(np.mean(native_acc)),
        native_valid_top1_rate=float(np.mean(native_valid_top1)),
        margin_attenuation=boot_stats(by_pair(atten_margin)),
        unit_attenuation=boot_stats(by_pair(atten_unit)),
        orth_attenuation=boot_stats(by_pair(atten_orth)),
        unit_minus_orth=boot_stats(by_pair(atten_unit) - by_pair(atten_orth)),
        response_pos=boot_stats(by_pair(resp_pos)),
        response_neg=boot_stats(by_pair(resp_neg)),
        shared_correct_shift=boot_stats(by_pair(shared_shift)),
        late_mlp_clamps={k: boot_stats(by_pair(clamp_lost[k])) for k in late_mlps},
        clamp_all4_flips=clamp_all4_flips,
    )

    # --- PART F2: Polysemous Senses + SiLU-Trough Taxonomy & Causal Clamps ---
    f2 = scores["f2"]
    n_pairs_f2 = rt["f2_pairs"]
    n_disc = 4 * n_pairs_f2
    with np.load(ROOT / "raw/f2-silu.npz", allow_pickle=False) as z:
        gp = z["gate_pre"].astype(np.float64)   # (2*n_disc, 3, U)
        up = z["up"].astype(np.float64)
        gt = z["gated"].astype(np.float64)
        co = z["coef"].astype(np.float64)

    # Validation slice for SiLU taxonomy
    gp_v = gp[n_disc:].reshape(n_pairs_f2, 2, 2, 3, -1)
    up_v = up[n_disc:].reshape(n_pairs_f2, 2, 2, 3, -1)
    gt_v = gt[n_disc:].reshape(n_pairs_f2, 2, 2, 3, -1)
    co_v = co[n_disc:].reshape(n_pairs_f2, 2, 2, -1)

    dz_g = 0.5 * (gp_v[:, :, :, 1, :] - gp_v[:, :, :, 2, :])
    d_silu = 0.5 * (silu(gp_v[:, :, :, 1, :]) - silu(gp_v[:, :, :, 2, :]))
    d_gt = 0.5 * (gt_v[:, :, :, 1, :] - gt_v[:, :, :, 2, :])
    sc_v = -d_gt * co_v  # positive = attenuates edit

    sa, sb = sc_v.mean(axis=2)[:, 0], sc_v.mean(axis=2)[:, 1]
    dza, dzb = dz_g.mean(axis=2)[:, 0], dz_g.mean(axis=2)[:, 1]
    dsa, dsb = d_silu.mean(axis=2)[:, 0], d_silu.mean(axis=2)[:, 1]
    zma, zmb = gp_v[:, :, :, 0, :].mean(axis=2)[:, 0], gp_v[:, :, :, 0, :].mean(axis=2)[:, 1]
    upa, upb = up_v[:, :, :, 0, :].mean(axis=2)[:, 0], up_v[:, :, :, 0, :].mean(axis=2)[:, 1]

    opp_post = (sa * sb) < 0
    # True SiLU-dip: gate_pre delta same sign, SiLU(gate_pre) flips sign, up_val same sign!
    true_silu_dip = opp_post & ((dza * dzb) > 0) & ((dsa * dsb) < 0) & ((upa * upb) > 0)
    up_sign_flip = opp_post & ((upa * upb) < 0)
    pre_gate_flip = opp_post & ((dza * dzb) < 0) & ((upa * upb) > 0)
    straddle_silu_min = ((zma - SILU_MIN) * (zmb - SILU_MIN)) < 0
    diff_abs = np.abs(sa - sb)
    tot_diff = float(diff_abs.sum())

    # Causal clamps on validation F2
    fams = ("all", "same", "dip", "pre", "random")
    per_pair = {f: np.zeros((n_pairs_f2, 2, 2)) for f in fams}
    whole_f2 = np.zeros((n_pairs_f2, 2, 2))
    val_valid_top1 = []
    val_acc_f2 = []
    for r in f2[n_disc:]:
        j, s, p = r["pair_index"], r["sense"], r["pole"]
        val_valid_top1.append(int(r["native"]["valid_top1"]))
        val_acc_f2.append(int((not r["native"]["tie"]) and (r["native"]["top_cand"] == p)))
        free_hg = 0.5 * ((r["pos"]["free"]["logits"][0] - r["pos"]["free"]["logits"][1]) -
                         (r["neg"]["free"]["logits"][0] - r["neg"]["free"]["logits"][1]))
        whole_hg = 0.5 * ((r["pos"]["whole"]["logits"][0] - r["pos"]["whole"]["logits"][1]) -
                          (r["neg"]["whole"]["logits"][0] - r["neg"]["whole"]["logits"][1]))
        whole_f2[j, s, p] = whole_hg - free_hg
        for f in fams:
            own_k, oth_k = f"{f}_{'AB'[s]}", f"{f}_{'AB'[1 - s]}"
            own_hg = 0.5 * ((r["pos"][own_k]["logits"][0] - r["pos"][own_k]["logits"][1]) -
                            (r["neg"][own_k]["logits"][0] - r["neg"][own_k]["logits"][1]))
            oth_hg = 0.5 * ((r["pos"][oth_k]["logits"][0] - r["pos"][oth_k]["logits"][1]) -
                            (r["neg"][oth_k]["logits"][0] - r["neg"][oth_k]["logits"][1]))
            per_pair[f][j, s, p] = (own_hg - free_hg) - (oth_hg - free_hg)

    f2_summary = dict(
        n_pairs=n_pairs_f2,
        silu_minimum=SILU_MIN,
        validation_accuracy=float(np.mean(val_acc_f2)),
        validation_valid_top1_rate=float(np.mean(val_valid_top1)),
        whole_gate_mlp=boot_stats(whole_f2.mean(axis=(1, 2))),
        taxonomy=dict(
            total_cells=int(sa.size),
            opposite_post=int(opp_post.sum()),
            true_silu_dip=int(true_silu_dip.sum()),
            true_silu_dip_straddle_min=int((true_silu_dip & straddle_silu_min).sum()),
            up_branch_sign_flip=int(up_sign_flip.sum()),
            pre_gate_input_flip=int(pre_gate_flip.sum()),
            diff_share_opposite=float(diff_abs[opp_post].sum() / max(1e-12, tot_diff)),
            diff_share_true_silu_dip=float(diff_abs[true_silu_dip].sum() / max(1e-12, tot_diff)),
            diff_share_up_flip=float(diff_abs[up_sign_flip].sum() / max(1e-12, tot_diff)),
        ),
        causal_clamps={f: boot_stats(per_pair[f].mean(axis=(1, 2))) for f in fams},
        dip_minus_random=boot_stats((per_pair["dip"] - per_pair["random"]).mean(axis=(1, 2))),
        same_minus_random=boot_stats((per_pair["same"] - per_pair["random"]).mean(axis=(1, 2))),
    )

    # --- PART F3: Phase 26H Source-Trust Dissociation on Qwen2.5-7B ---
    f3 = scores["f3"]
    f3_arms = ("mis_ans", "noa_ans", "mis_src", "noa_src")
    f3_summary = {}
    ans_right_when_src_wrong = [0, 0]
    for a in f3_arms:
        acc = [int((not r[a]["tie"]) and (r[a]["top_cand"] == r[a]["gold"])) for r in f3]
        val1 = [int(r[a]["valid_top1"]) for r in f3]
        f3_summary[a] = dict(accuracy=float(np.mean(acc)), valid_top1_rate=float(np.mean(val1)), n=len(f3))
    for r in f3:
        sc = int((not r["mis_src"]["tie"]) and (r["mis_src"]["top_cand"] == r["mis_src"]["gold"]))
        ac = int((not r["mis_ans"]["tie"]) and (r["mis_ans"]["top_cand"] == r["mis_ans"]["gold"]))
        if not sc:
            ans_right_when_src_wrong[1] += 1
            ans_right_when_src_wrong[0] += ac
    f3_summary["answer_right_when_source_wrong"] = dict(
        count=ans_right_when_src_wrong[0],
        denom=ans_right_when_src_wrong[1],
        rate=float(ans_right_when_src_wrong[0] / max(1, ans_right_when_src_wrong[1])),
    )

    report = dict(
        stage="28F Qwen2.5-7B cross-architecture and free-generation generalization",
        runtime=rt,
        audit=audit,
        f1_damping=f1_summary,
        f2_senses_silu=f2_summary,
        f3_trust_26h=f3_summary,
    )
    freeze(ROOT / "report.json", report)
    files = ("plan.json", "raw/runtime.json", "raw/scores.jsonl", "raw/batch-audit.json",
             "raw/f2-masks.json", "raw/f2-silu.npz", "report.json")
    (ROOT / "SHA256SUMS").write_text("".join(f"{digest(ROOT / f)}  {f}\n" for f in files), encoding="ascii")
    verify_sums(ROOT)

    print(f"=== 28F ({rt['model_id']}, {rt['gpu']}, {rt['dtype']}) ===")
    print(f"  F1 Damping: margin_atten={f1_summary['margin_attenuation']['mean']:+.5f} "
          f"(pos={f1_summary['response_pos']['mean']:+.5f}, neg={f1_summary['response_neg']['mean']:+.5f}), "
          f"unit-orth={f1_summary['unit_minus_orth']['mean']:+.5f} p={f1_summary['unit_minus_orth']['p']:.5f}")
    print(f"  F1 Late MLPs: " + ", ".join(f"B{k}={f1_summary['late_mlp_clamps'][k]['mean']:+.5f}" for k in late_mlps))
    print(f"  F1 Free top-1 valid: {f1_summary['native_valid_top1_rate']*100:.1f}% (acc={f1_summary['native_accuracy']*100:.1f}%)")
    t2 = f2_summary["taxonomy"]
    print(f"  F2 Senses (B{rt['gate_layer']}, {n_pairs_f2} pairs): opp={t2['opposite_post']}, "
          f"true_silu_dip={t2['true_silu_dip']} ({t2['diff_share_true_silu_dip']*100:.1f}% diff), "
          f"up_flip={t2['up_branch_sign_flip']} ({t2['diff_share_up_flip']*100:.1f}% diff)")
    for f in fams:
        st = f2_summary["causal_clamps"][f]
        print(f"    Causal {f:8s}: {st['mean']:+.5f} [{st['ci'][0]:+.5f}, {st['ci'][1]:+.5f}] p={st['p']:.5f}")
    print(f"  F3 26H Trust ({len(f3)} cases): noa_ans={f3_summary['noa_ans']['accuracy']*100:.1f}% -> "
          f"mis_ans={f3_summary['mis_ans']['accuracy']*100:.1f}% (valid_top1={f3_summary['mis_ans']['valid_top1_rate']*100:.1f}%) | "
          f"noa_src={f3_summary['noa_src']['accuracy']*100:.1f}% -> mis_src={f3_summary['mis_src']['accuracy']*100:.1f}%")


if __name__ == "__main__":
    analyze()
