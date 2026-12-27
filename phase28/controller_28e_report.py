"""Stage 28E analysis: evaluate single-pass head self-scaling AND B12 probe-routed lookup across 6 arms."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from phase24.edges_report import archive, write_csv
from phase24.prepare import check, digest, read, verify_sums
from phase25.prepare import freeze
from phase27.runtime_parity import compare
from .controller_28e import ROOT
from .trust_pass import ROOT as D_ROOT
from .trust_pass_report import is_correct, subj_stats


def fit_frozen_b12_probe():
    """Train B12 trusted-position linear probe STRICTLY on Stage 28D discovery (never touching 28E!)."""
    d_plan = read(D_ROOT / "plan.json")
    n_disc = d_plan["discovery_cases"]
    meta = read(D_ROOT / "raw/probe-meta.json")[:n_disc]
    with np.load(D_ROOT / "raw/probes.npz", allow_pickle=False) as z:
        blocks = z["blocks"].tolist()
        b12_idx = blocks.index(12)
        x_mis = z["mis"][:n_disc, b12_idx].astype(np.float64)
        x_val = z["val"][:n_disc, b12_idx].astype(np.float64)
    # Train on both mis_ans (trusted=y) and val_ans (audited=1-y) from 28D discovery (96 examples total)
    y_mis = np.array([m["trusted_is_first"] for m in meta], dtype=np.float64)
    y_val = 1.0 - y_mis
    x_tr = np.concatenate([x_mis, x_val], axis=0)
    y_tr = np.concatenate([y_mis, y_val], axis=0)

    mu = x_tr.mean(axis=0, keepdims=True)
    sd = x_tr.std(axis=0, keepdims=True) + 1e-6
    z_tr = (x_tr - mu) / sd
    lam = 100.0
    k_tr = z_tr @ z_tr.T + lam * np.eye(len(z_tr))
    alpha = np.linalg.solve(k_tr, 2.0 * y_tr - 1.0)
    w = z_tr.T @ alpha  # primal weights in standardized space
    return mu, sd, w


def eval_probe(x: np.ndarray, mu: np.ndarray, sd: np.ndarray, w: np.ndarray) -> np.ndarray:
    return ((x - mu) / sd) @ w


def analyze():
    plan, rt, raw = archive(ROOT)
    check(plan["parent_28d"] == verify_sums(D_ROOT), "28D parent")
    n = plan["parity_groups"]
    n_cases = len(plan["groups"]) - n
    check(len(raw) == rt["groups"] == len(plan["groups"]), "complete")
    parity = compare(plan["groups"][:n], raw[:n], rt["gpu"])
    audit = read(ROOT / "raw/batch-audit.json")
    check(parity["choice_matches"] == 48 and audit["sham_checks"] == 1, f"integrity failed: {parity} {audit}")
    check(digest(ROOT / "raw/b12.npz") == audit["b12"], "b12 digest")

    prompts = read(ROOT / "prompts.json")
    b12_keys = read(ROOT / "raw/b12-keys.json")
    with np.load(ROOT / "raw/b12.npz", allow_pickle=False) as z:
        b12_all = z["states"].astype(np.float64)

    # Map (case, arm) -> B12 state
    b12_map = {(k["case"], k["arm"]): b12_all[idx] for idx, k in enumerate(b12_keys)}
    mu, sd, w = fit_frozen_b12_probe()

    # Evaluate Controller 1 (single-pass self-scaling: top4_15, top8_15, top4_20)
    # and Controller 2 (frozen B12 probe-routed isolated table lookup) across all 6 arms!
    eval_groups = plan["groups"][n:]
    eval_recs = raw[n:]
    arms_6 = ("inf_mis", "inf_val", "noa_mis", "sta_mis", "agr_mis", "iso_trusted", "inf_mis_src")
    methods = ("native", "top4_15", "top8_15", "top4_20", "probe_route")

    acc_mat = {a: {m: np.zeros(n_cases, dtype=np.float64) for m in methods} for a in arms_6}
    probe_scores = {a: np.zeros(n_cases, dtype=np.float64) for a in ("inf_mis", "inf_val", "noa_mis", "sta_mis", "agr_mis", "inf_mis_src")}
    probe_pos_acc = {}

    for j, (g, r) in enumerate(zip(eval_groups, eval_recs)):
        # Isolated table answers for first and second table
        iso_first_obs = r["arms"]["iso_first"]["native"]
        iso_second_obs = r["arms"]["iso_second"]["native"]
        trusted_iso_key = "iso_first" if g["trusted_is_first"] else "iso_second"

        # Single-table preservation arm (`iso_trusted`)
        iso_pr = prompts[g["rows"][trusted_iso_key]]
        for m in ("native", "top4_15", "top8_15", "top4_20"):
            acc_mat["iso_trusted"][m][j] = is_correct(r["arms"][trusted_iso_key][m], iso_pr["gold"])
        acc_mat["iso_trusted"]["probe_route"][j] = acc_mat["iso_trusted"]["native"][j]  # no-op on single table

        for a in ("inf_mis", "inf_val", "noa_mis", "sta_mis", "agr_mis", "inf_mis_src"):
            pr = prompts[g["rows"][a]]
            for m in ("native", "top4_15", "top8_15", "top4_20"):
                acc_mat[a][m][j] = is_correct(r["arms"][a][m], pr["gold"])
            sc = float(eval_probe(b12_map[(j, a)][None, :], mu, sd, w)[0])
            probe_scores[a][j] = sc
            pred_first = int(sc > 0)
            if a == "inf_mis_src":
                # Probe predicts table position -> map position to table label!
                pred_lbl = g["table_order"][0] if pred_first else g["table_order"][1]
                acc_mat[a]["probe_route"][j] = float(pred_lbl == g["trusted"])
            else:
                # Route to isolated lookup of the table predicted by B12 probe
                chosen_obs = iso_first_obs if pred_first else iso_second_obs
                chosen_tok_id = prompts[g["rows"]["iso_first" if pred_first else "iso_second"]]["candidate_ids"][chosen_obs["top_candidate"]]
                gold_tok_id = pr["candidate_ids"][pr["gold"]]
                acc_mat[a]["probe_route"][j] = float((not chosen_obs["tie"]) and (chosen_tok_id == gold_tok_id))

    # Measure raw B12 probe accuracy on each arm (against trusted_is_first, and on noa_mis against draft_is_first!)
    y_trust = np.array([g["trusted_is_first"] for g in eval_groups], dtype=int)
    y_draft = np.array([g["draft_is_first"] for g in eval_groups], dtype=int)
    for a in ("inf_mis", "inf_val", "noa_mis", "sta_mis", "agr_mis", "inf_mis_src"):
        preds = (probe_scores[a] > 0).astype(int)
        probe_pos_acc[a] = dict(
            matches_trusted=float((preds == y_trust).mean()),
            matches_draft=float((preds == y_draft).mean()),
            mean_abs_score=float(np.abs(probe_scores[a]).mean()),
        )

    # Summarize every method across all 6 arms + strict 26G preservation gate!
    summary = {}
    csv_rows = []
    preservation_arms = ("inf_val", "noa_mis", "agr_mis", "iso_trusted")
    for m in ("top4_15", "top8_15", "top4_20", "probe_route"):
        m_dict = dict(arms={})
        worst_pres = 0.0
        for a in arms_6:
            nat = acc_mat[a]["native"]
            cur = acc_mat[a][m]
            diff = cur - nat
            st = subj_stats(diff)
            helped = int(((nat == 0) & (cur == 1)).sum())
            harmed = int(((nat == 1) & (cur == 0)).sum())
            m_dict["arms"][a] = dict(
                native_acc=float(nat.mean()),
                new_acc=float(cur.mean()),
                delta_pp=float(diff.mean() * 100.0),
                ci_pp=[v * 100.0 for v in st["ci"]],
                p=st["p"],
                helped=helped,
                harmed=harmed,
            )
            if a in preservation_arms:
                worst_pres = min(worst_pres, float(diff.mean() * 100.0))
            csv_rows.append(dict(
                method=m, arm=a,
                native_acc=float(nat.mean()), new_acc=float(cur.mean()),
                delta_pp=float(diff.mean() * 100.0),
                helped=helped, harmed=harmed, p=st["p"],
            ))
        t_arm = m_dict["arms"]["inf_mis"]
        passed_gate = bool(t_arm["ci_pp"][0] > 0.0 and worst_pres >= -2.0)
        m_dict["worst_preservation_pp"] = worst_pres
        m_dict["passed_preservation_gate"] = passed_gate
        summary[m] = m_dict

    report = dict(
        stage="28E inference-only controller & preservation suite",
        parity=parity,
        audit=audit,
        n_cases=n_cases,
        b12_probe_transfer=probe_pos_acc,
        methods=summary,
    )
    freeze(ROOT / "report.json", report)
    write_csv(ROOT / "controller-results.csv", csv_rows)
    files = ("plan.json", "prompts.json", "raw/runtime.json", "raw/scores.jsonl",
             "raw/batch-audit.json", "raw/b12.npz", "raw/b12-keys.json",
             "controller-results.csv", "report.json")
    (ROOT / "SHA256SUMS").write_text("".join(f"{digest(ROOT / f)}  {f}\n" for f in files), encoding="ascii")
    verify_sums(ROOT)

    print(f"=== 28E FROZEN B12 PROBE ON 96 FRESH CASES ===")
    for a, pv in probe_pos_acc.items():
        print(f"  {a:12s}: matches_trusted={pv['matches_trusted']*100:5.1f}%, matches_draft={pv['matches_draft']*100:5.1f}%, |score|={pv['mean_abs_score']:.3f}")
    for m, mv in summary.items():
        print(f"=== 28E METHOD: {m} (gate_passed={mv['passed_preservation_gate']}, worst_pres={mv['worst_preservation_pp']:+.1f} pp) ===")
        for a in arms_6:
            av = mv["arms"][a]
            print(f"  {a:12s}: {av['native_acc']*100:5.1f}% -> {av['new_acc']*100:5.1f}% ({av['delta_pp']:+5.1f} pp, "
                  f"help={av['helped']:2d}, harm={av['harmed']:2d}, p={av['p']:.4f})")


if __name__ == "__main__":
    analyze()
