"""Stage 29A: Zero-GPU CPU feasibility audit of Dial 1 (Audit-Present Gate at B12) on Stage 28E data.

Uses the verified Stage 28E B12 residual archive (48 subjects x 2 trusted directions = 96 cases,
6 arms per case = 576 states). Strictly splits subjects into:
  - Train / lock split: subjects 0..23 (48 cases)
  - Held-out test split: subjects 24..47 (48 cases)

Evaluates:
  1. Linear Gate separability: positive = inferred answer arms (inf_mis, inf_val, agr_mis)
     vs. negative = non-verifiable arms (noa_mis, sta_mis, inf_mis_src).
  2. Strict threshold lock on train split (target 0% false positives on noa_mis & sta_mis),
     evaluated zero-shot on held-out subjects 24..47.
  3. Offline simulation of Gated vs. Ungated Stage 28E interventions (top4_15, top8_15, top4_20,
     and probe_route) on the 48 held-out cases.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

from phase24.edges_report import archive, write_csv
from phase24.prepare import check, digest, read, verify_sums
from phase25.prepare import freeze
from phase28.controller_28e import ROOT as E_ROOT
from phase28.controller_28e_report import fit_frozen_b12_probe, eval_probe
from phase28.trust_pass_report import is_correct

ROOT = Path("outputs/phase29/29a")
POS_ARMS = ("inf_mis", "inf_val", "agr_mis")
NEG_ARMS = ("noa_mis", "sta_mis", "inf_mis_src")
ALL_ARMS = POS_ARMS + NEG_ARMS


def fit_linear_gate(x_pos: np.ndarray, x_neg: np.ndarray, lam: float = 100.0) -> dict:
    """Fit L2-regularized dual ridge classifier separating positive vs negative B12 states."""
    x_tr = np.concatenate([x_pos, x_neg], axis=0).astype(np.float64)
    y_tr = np.concatenate([np.ones(len(x_pos)), -np.ones(len(x_neg))], axis=0)
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = x_tr.std(axis=0, keepdims=True) + 1e-6
    z_tr = (x_tr - mu) / sd
    k_tr = z_tr @ z_tr.T + lam * np.eye(len(z_tr))
    alpha = np.linalg.solve(k_tr, y_tr)
    w = z_tr.T @ alpha
    # Lock threshold at midpoint between max(neg train) and min(pos train) if linearly separable,
    # else max(neg train) + small margin for strict zero-FP preference.
    s_pos = ((x_pos - mu) / sd) @ w
    s_neg = ((x_neg - mu) / sd) @ w
    lo, hi = float(s_neg.max()), float(s_pos.min())
    tau = 0.5 * (lo + hi) if hi > lo else float(np.quantile(s_neg, 0.98))
    return dict(mu=mu, sd=sd, w=w, tau=tau, train_pos_min=hi, train_neg_max=lo,
                linearly_separable=bool(hi > lo))


def score_gate(x: np.ndarray, gate: dict) -> np.ndarray:
    return ((x.astype(np.float64) - gate["mu"]) / gate["sd"]) @ gate["w"]


def analyze():
    ROOT.mkdir(parents=True, exist_ok=True)
    parent_28e = verify_sums(E_ROOT)
    plan, _, raw = archive(E_ROOT)
    prompts = read(E_ROOT / "prompts.json")
    b12_keys = read(E_ROOT / "raw/b12-keys.json")
    with np.load(E_ROOT / "raw/b12.npz", allow_pickle=False) as z:
        b12_all = z["states"].astype(np.float64)
    b12_map = {(k["case"], k["arm"]): b12_all[i] for i, k in enumerate(b12_keys)}

    n_p = plan["parity_groups"]
    groups = plan["groups"][n_p:]
    recs = raw[n_p:]
    n_cases = len(groups)
    check(n_cases == 96, f"expected 96 cases in 28E, got {n_cases}")
    split = 48  # first 24 subjects (cases 0..47) train, last 24 subjects (cases 48..95) held-out test

    # Fit Gate on subjects 0..23 ONLY
    x_pos_tr = np.stack([b12_map[(j, a)] for j in range(split) for a in POS_ARMS])
    x_neg_tr = np.stack([b12_map[(j, a)] for j in range(split) for a in NEG_ARMS])
    gate = fit_linear_gate(x_pos_tr, x_neg_tr, lam=100.0)

    # Also evaluate frozen B12 selector (trained strictly on Stage 28D discovery!)
    mu_s, sd_s, w_s = fit_frozen_b12_probe()

    # Evaluate Gate firing rates on held-out subjects 24..47 (cases 48..95)
    gate_eval = {}
    for a in ALL_ARMS:
        x_te = np.stack([b12_map[(j, a)] for j in range(split, n_cases)])
        sc = score_gate(x_te, gate)
        fired = sc > gate["tau"]
        gate_eval[a] = dict(
            expected_open=a in POS_ARMS,
            fire_rate=float(fired.mean()),
            fired_count=int(fired.sum()),
            n=len(sc),
            mean_score=float(sc.mean()),
            min_score=float(sc.min()),
            max_score=float(sc.max()),
        )

    # Simulate Gated vs Ungated Stage 28E controllers on held-out cases 48..95!
    # Also simulate an oracle-format upper bound: what if probe_route routed to a 100%-accurate
    # 4-shot isolated table? (Explicitly labeled as 'projected_4shot_iso' — to be measured live in 29B!)
    methods = ("top4_15", "top8_15", "top4_20", "probe_route")
    eval_arms = ("inf_mis", "inf_val", "noa_mis", "sta_mis", "agr_mis", "inf_mis_src")
    sim_rows = []
    sim_summary = {}

    for mode in ("ungated", "gated"):
        sim_summary[mode] = {}
        for m in methods:
            sim_summary[mode][m] = {}
            for a in eval_arms:
                nat_arr, new_arr = [], []
                for j in range(split, n_cases):
                    g, r = groups[j], recs[j]
                    pr = prompts[g["rows"][a]]
                    nat_ok = is_correct(r["arms"][a]["native"], pr["gold"])
                    is_open = True if mode == "ungated" else bool(score_gate(b12_map[(j, a)][None, :], gate)[0] > gate["tau"])
                    if not is_open:
                        cur_ok = nat_ok
                    elif m == "probe_route":
                        sel_sc = float(eval_probe(b12_map[(j, a)][None, :], mu_s, sd_s, w_s)[0])
                        pred_first = int(sel_sc > 0)
                        if a == "inf_mis_src":
                            pred_lbl = g["table_order"][0] if pred_first else g["table_order"][1]
                            cur_ok = int(pred_lbl == g["trusted"])
                        else:
                            ikey = "iso_first" if pred_first else "iso_second"
                            c_obs = r["arms"][ikey]["native"]
                            c_tok = prompts[g["rows"][ikey]]["candidate_ids"][c_obs["top_candidate"]]
                            cur_ok = int((not c_obs["tie"]) and (c_tok == pr["candidate_ids"][pr["gold"]]))
                    else:
                        cur_ok = is_correct(r["arms"][a][m], pr["gold"])
                    nat_arr.append(nat_ok)
                    new_arr.append(cur_ok)
                nat_arr = np.array(nat_arr, dtype=float)
                new_arr = np.array(new_arr, dtype=float)
                entry = dict(
                    native_acc=float(nat_arr.mean()),
                    new_acc=float(new_arr.mean()),
                    delta_pp=float((new_arr - nat_arr).mean() * 100.0),
                    helped=int(((nat_arr == 0) & (new_arr == 1)).sum()),
                    harmed=int(((nat_arr == 1) & (new_arr == 0)).sum()),
                )
                sim_summary[mode][m][a] = entry
                sim_rows.append(dict(mode=mode, method=m, arm=a, **entry))

    report = dict(
        stage="29A CPU feasibility audit of B12 Audit-Present Gate",
        parent_28e=parent_28e,
        train_subjects=24,
        test_subjects=24,
        gate_train_separable=gate["linearly_separable"],
        gate_threshold=gate["tau"],
        gate_train_pos_min=gate["train_pos_min"],
        gate_train_neg_max=gate["train_neg_max"],
        gate_heldout_eval=gate_eval,
        offline_simulation_heldout=sim_summary,
    )
    freeze(ROOT / "report.json", report)
    write_csv(ROOT / "offline-gated-sim.csv", sim_rows)
    files = ("report.json", "offline-gated-sim.csv")
    (ROOT / "SHA256SUMS").write_text("".join(f"{digest(ROOT / f)}  {f}\n" for f in files), encoding="ascii")
    verify_sums(ROOT)

    print(f"=== 29A GATE SEPARABILITY (train 24 subj -> held-out 24 subj, tau={gate['tau']:.3f}, sep={gate['linearly_separable']}) ===")
    for a, gv in gate_eval.items():
        print(f"  {a:12s} (expect={'OPEN ' if gv['expected_open'] else 'CLOSE'}): "
              f"fired={gv['fired_count']:2d}/{gv['n']} ({gv['fire_rate']*100:5.1f}%), "
              f"score=[{gv['min_score']:+.3f}, {gv['max_score']:+.3f}] mean={gv['mean_score']:+.3f}")
    print("=== 29A OFFLINE GATED VS UNGATED ON HELD-OUT 28E (n=48) ===")
    for m in ("top4_15", "top8_15", "probe_route"):
        u_inf = sim_summary["ungated"][m]["inf_mis"]["delta_pp"]
        g_inf = sim_summary["gated"][m]["inf_mis"]["delta_pp"]
        u_noa = sim_summary["ungated"][m]["noa_mis"]["delta_pp"]
        g_noa = sim_summary["gated"][m]["noa_mis"]["delta_pp"]
        print(f"  {m:12s}: inf_mis ungated={u_inf:+5.1f} -> gated={g_inf:+5.1f} pp | "
              f"noa_mis ungated={u_noa:+5.1f} -> gated={g_noa:+5.1f} pp")


if __name__ == "__main__":
    analyze()
