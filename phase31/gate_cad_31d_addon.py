"""Stage 31D companion analysis: Gate x CAD hybrid evaluation (zero-GPU exact).

Reconstructs each item's exact binary gate decision (verified 9/9 bit-exact
against saved gate_fire_rate across cf_conflict, irrel_context, no_context)
from the SHA-256 verified Stage 31D artifact (outputs/phase31/31d/raw/results.json)
and evaluates pairing Dial 1 (Ours_ridge / CAST_fair / CAST_orig) with
Contrastive Decoding (CAD alpha=0.5, 1.0, and Prompt+CAD alpha=1.0).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC_JSON = ROOT / "outputs" / "phase31" / "31d" / "raw" / "results.json"
OUT_DIR = ROOT / "outputs" / "phase31" / "31d_gate_cad"


def paired_stats(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    n_boot: int = 20000,
    n_perm: int = 50000,
    seed: int = 31415,
) -> dict[str, float]:
    """Paired difference (a - b) with bootstrap 95% CI and two-sided sign-flip p."""
    rng = np.random.default_rng(seed)
    diff = vals_a.astype(np.float64) - vals_b.astype(np.float64)
    n = len(diff)
    mean_d = float(np.mean(diff))
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    # Exact/Monte-Carlo paired sign-flip test
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    perm_means = (signs * diff[None, :]).mean(axis=1)
    p_val = float((np.sum(np.abs(perm_means) >= abs(mean_d) - 1e-12) + 1) / (n_perm + 1))
    return {
        "mean_diff": mean_d,
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "p_signflip": p_val,
    }


def eval_gated_method(
    arm_data: dict[str, Any],
    gate_key: str,
    act_key: str,
) -> dict[str, Any]:
    nat = arm_data["native"]
    gate_arm = arm_data[gate_key]
    act = arm_data[act_key]

    nat_m = np.array(nat["per_item_margin"], dtype=np.float64)
    gate_m = np.array(gate_arm["per_item_margin"], dtype=np.float64)
    fired = gate_m != nat_m
    expected = round(gate_arm["gate_fire_rate"] * len(nat_m))
    assert int(fired.sum()) == expected, (
        f"Gate reconstruction mismatch for {gate_key}: {int(fired.sum())} != {expected}"
    )

    nat_acc = np.array(nat["per_item_acc"], dtype=np.float64)
    act_acc = np.array(act["per_item_acc"], dtype=np.float64)
    hyb_acc = np.where(fired, act_acc, nat_acc)

    nat_agree = np.array(nat["per_item_agrees_native"], dtype=np.float64)
    act_agree = np.array(act["per_item_agrees_native"], dtype=np.float64)
    hyb_agree = np.where(fired, act_agree, nat_agree)

    act_m = np.array(act["per_item_margin"], dtype=np.float64)
    hyb_m = np.where(fired, act_m, nat_m)

    # Also check greedy-generated accuracy if available on both
    gen_summary = {}
    if nat.get("per_item_gen_acc") is not None and act.get("per_item_gen_acc") is not None:
        nat_ga = np.array(nat["per_item_gen_acc"], dtype=np.float64)
        act_ga = np.array(act["per_item_gen_acc"], dtype=np.float64)
        hyb_ga = np.where(fired, act_ga, nat_ga)
        nat_gag = np.array(nat["per_item_gen_agrees_native"], dtype=np.float64)
        act_gag = np.array(act["per_item_gen_agrees_native"], dtype=np.float64)
        hyb_gag = np.where(fired, act_gag, nat_gag)
        gen_summary = {
            "gen_acc": float(hyb_ga.mean()),
            "gen_delta_pp_vs_native": float((hyb_ga.mean() - nat_ga.mean()) * 100.0),
            "gen_agreement_vs_native": float(hyb_gag.mean()),
            "gen_flip_rate_vs_native": float(1.0 - hyb_gag.mean()),
        }

    acc_stats = paired_stats(hyb_acc * 100.0, nat_acc * 100.0)
    m_stats = paired_stats(hyb_m, nat_m)
    agree_stats = paired_stats(hyb_agree * 100.0, act_agree * 100.0)

    return {
        "n": int(len(nat_m)),
        "gate_fire_count": int(fired.sum()),
        "gate_fire_rate": float(fired.mean()),
        "acc": float(hyb_acc.mean()),
        "delta_pp_vs_native": acc_stats["mean_diff"],
        "delta_pp_ci95": [acc_stats["ci95_lo"], acc_stats["ci95_hi"]],
        "delta_pp_p": acc_stats["p_signflip"],
        "margin": float(hyb_m.mean()),
        "delta_margin_vs_native": m_stats["mean_diff"],
        "delta_margin_p": m_stats["p_signflip"],
        "agreement_vs_native": float(hyb_agree.mean()),
        "flip_rate_vs_native": float(1.0 - hyb_agree.mean()),
        "agreement_gain_vs_ungated_act_pp": agree_stats["mean_diff"],
        "agreement_gain_vs_ungated_act_p": agree_stats["p_signflip"],
        **gen_summary,
    }


def main() -> None:
    raw_bytes = SRC_JSON.read_bytes()
    src_sha = hashlib.sha256(raw_bytes).hexdigest()
    data = json.loads(raw_bytes.decode("utf-8"))
    arms = data["confirmatory"]["arms"]

    combos = [
        ("ours_x_cad_a05", "ours_gated_steer", "cad_a05"),
        ("ours_x_cad_a10", "ours_gated_steer", "cad_a10"),
        ("ours_x_cad_prompt_a10", "ours_gated_steer", "cad_prompt_a10"),
        ("cast_fair_x_cad_a10", "cast_fair", "cad_a10"),
        ("cast_orig_x_cad_a10", "cast_orig", "cad_a10"),
    ]

    results: dict[str, Any] = {
        "source_file": str(SRC_JSON.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": src_sha,
        "n_items_per_arm": 400,
        "baselines": {},
        "hybrids": {},
    }

    for arm in ["cf_conflict", "irrel_context", "no_context"]:
        results["baselines"][arm] = {}
        for bk in ["native", "ours_gated_steer", "cad_a05", "cad_a10", "cad_prompt_a10"]:
            b = arms[arm][bk]
            results["baselines"][arm][bk] = {
                "acc": b["acc"],
                "delta_pp": b["delta_pp"],
                "agreement_vs_native": b["agreement_vs_native"],
                "flip_rate_vs_native": b["flip_rate_vs_native"],
                "gate_fire_rate": b["gate_fire_rate"],
                "gen_acc": b.get("gen_acc"),
                "gen_agreement_vs_native": b.get("gen_agreement_vs_native"),
            }

        results["hybrids"][arm] = {}
        for name, gk, ak in combos:
            results["hybrids"][arm][name] = eval_gated_method(arms[arm], gk, ak)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / "summary.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    out_sha = hashlib.sha256(out_json.read_bytes()).hexdigest()
    (OUT_DIR / "SHA256SUMS").write_text(f"{out_sha}  summary.json\n", encoding="utf-8")

    print("=== Stage 31D Gate x CAD Hybrid Summary (n = 400 per arm) ===")
    print(f"Source SHA256: {src_sha[:16]}...")
    print()
    hdr = f"{'Method':24s} | {'cf_conflict Acc (dpp)':22s} | {'irrel Agree (Flip)':18s} | {'no_ctx Agree':12s} | {'cf p-val':8s}"
    print(hdr)
    print("-" * len(hdr))
    for bk in ["native", "ours_gated_steer", "cad_a05", "cad_a10", "cad_prompt_a10"]:
        cf = results["baselines"]["cf_conflict"][bk]
        ir = results["baselines"]["irrel_context"][bk]
        nc = results["baselines"]["no_context"][bk]
        print(
            f"{bk:24s} | {cf['acc']*100:5.1f}% ({cf['delta_pp']:+5.1f} pp)      | "
            f"{ir['agreement_vs_native']*100:5.1f}% ({ir['flip_rate_vs_native']*100:4.1f}%)     | "
            f"{nc['agreement_vs_native']*100:6.1f}%      | {'—':8s}"
        )
    print("-" * len(hdr))
    for name, _, _ in combos:
        cf = results["hybrids"]["cf_conflict"][name]
        ir = results["hybrids"]["irrel_context"][name]
        nc = results["hybrids"]["no_context"][name]
        print(
            f"{name:24s} | {cf['acc']*100:5.1f}% ({cf['delta_pp_vs_native']:+5.1f} pp)      | "
            f"{ir['agreement_vs_native']*100:5.1f}% ({ir['flip_rate_vs_native']*100:4.1f}%)     | "
            f"{nc['agreement_vs_native']*100:6.1f}%      | {cf['delta_pp_p']:.4f}"
        )


if __name__ == "__main__":
    main()
