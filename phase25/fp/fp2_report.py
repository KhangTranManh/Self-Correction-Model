"""Score FP2 branch scan (192 heads, 98,304 neurons) & held-out cross-condition probes (G25B-2)."""
import json
from pathlib import Path
import numpy as np
import torch

from phase24.edges_report import archive, write_csv
from phase24.prepare import check, digest, read
from . import BLOCKS, BOUNDARIES, NAMESPACE, OUT
from .report import write_sums


def _ridge_probe(X_train, y_train, X_test, y_test, lam=1.0):
    """Fast closed-form binary ridge linear probe returning balanced accuracy."""
    mu = X_train.mean(axis=0, keepdims=True)
    sd = X_train.std(axis=0, keepdims=True) + 1e-6
    Xt = (X_train - mu) / sd
    Xe = (X_test - mu) / sd
    # Dual ridge (N x N) is fast when D=4096 >> N
    y_signed = 2.0 * y_train - 1.0
    K = Xt @ Xt.T + lam * np.eye(len(Xt), dtype=np.float64)
    alpha = np.linalg.solve(K, y_signed)
    w = Xt.T @ alpha
    preds = (Xe @ w >= 0.0).astype(np.int64)
    pos = (y_test == 1)
    neg = (y_test == 0)
    tpr = float((preds[pos] == 1).mean()) if pos.any() else 0.0
    tnr = float((preds[neg] == 0).mean()) if neg.any() else 0.0
    return 0.5 * (tpr + tnr)


def score_fp2(root=None):
    root = root or (OUT / "fp-2")
    plan, runtime, records = archive(root)
    check(digest(root / "manifest.json") == plan["manifest"], "FP2 manifest hash")
    raw = root / "raw"
    mlp_scan = torch.load(raw / "mlp_scan.pt", map_location="cpu", weights_only=False)
    probe_shards = torch.load(raw / "probe_shards.pt", map_location="cpu", weights_only=False)
    check(digest(raw / "mlp_scan.pt") == runtime["mlp_scan"], "FP2 mlp_scan hash")
    check(digest(raw / "probe_shards.pt") == runtime["probe_shards"], "FP2 probe_shards hash")

    # 1. Summarize 192 heads (attention mass + signed OV writes) across conflict originals
    conflict_recs = [r for r in records if r["mode"] == "conflict" and r["heads"]]
    branch_rows = []
    head_candidates = {}
    for blk in BLOCKS:
        bkey = f"B{blk}"
        vals = {m: [] for m in ("mass_sel", "mass_ign", "mass_cue", "ov_sel", "ov_ign", "ov_cue")}
        for r in conflict_recs:
            for side in ("X", "Y"):
                h = r["heads"][side][bkey]
                for m in vals:
                    vals[m].append(h[m])
        arr = {m: np.array(v, dtype=np.float64) for m, v in vals.items()}  # [N_sides, 32]
        means = {m: arr[m].mean(axis=0) for m in arr}
        sel_minus_ign = means["ov_sel"] - means["ov_ign"]
        for h_idx in range(32):
            branch_rows.append(
                dict(
                    block=bkey,
                    branch="attention_head",
                    unit=h_idx,
                    mass_sel=float(means["mass_sel"][h_idx]),
                    mass_ign=float(means["mass_ign"][h_idx]),
                    mass_cue=float(means["mass_cue"][h_idx]),
                    ov_sel=float(means["ov_sel"][h_idx]),
                    ov_ign=float(means["ov_ign"][h_idx]),
                    ov_cue=float(means["ov_cue"][h_idx]),
                    ov_diff=float(sel_minus_ign[h_idx]),
                )
            )
        # Lock top-2 head groups (max 2 groups/block per Section 6 C6): top-8 by |ov_sel+ov_ign| and top-8 by |ov_diff|
        top_mag = [int(i) for i in np.argsort(-np.abs(means["ov_sel"] + means["ov_ign"]))[:8]]
        top_sel = [int(i) for i in np.argsort(-np.abs(sel_minus_ign))[:8]]
        head_candidates[bkey] = dict(magnitude_top8=top_mag, selectivity_top8=top_sel)

    # 2. Summarize 98,304 MLP neurons and lock top-2 groups (64 neurons each) per block
    n_sides = max(int(mlp_scan["n_conflict_sides"]), 1)
    mlp_candidates = {}
    for bi, blk in enumerate(BLOCKS):
        bkey = f"B{blk}"
        m_sel = (mlp_scan["mlp_sum_sel"][bi] / n_sides).numpy()
        m_ign = (mlp_scan["mlp_sum_ign"][bi] / n_sides).numpy()
        m_cue = (mlp_scan["mlp_sum_cue"][bi] / n_sides).numpy()
        m_both = 0.5 * (m_sel + m_ign)
        m_diff = m_sel - m_ign
        top_pos = [int(i) for i in np.argsort(-m_both)[:64]]
        top_neg = [int(i) for i in np.argsort(m_both)[:64]]
        top_sel_n = [int(i) for i in np.argsort(-np.abs(m_diff))[:64]]
        mlp_candidates[bkey] = dict(
            positive_64=top_pos,
            negative_64=top_neg,
            selectivity_64=top_sel_n,
            sum_sel=float(m_sel.sum()),
            sum_ign=float(m_ign.sum()),
            sum_cue=float(m_cue.sum()),
        )
        branch_rows.append(
            dict(
                block=bkey,
                branch="mlp_total",
                unit=-1,
                mass_sel=0.0,
                mass_ign=0.0,
                mass_cue=0.0,
                ov_sel=float(m_sel.sum()),
                ov_ign=float(m_ign.sum()),
                ov_cue=float(m_cue.sum()),
                ov_diff=float(m_diff.sum()),
            )
        )
    write_csv(root / "branch_writes.csv", branch_rows)

    # 3. Held-out cross-condition semantic probing on S26..S32 query representations
    # Train on base prompts from strata 0..3 (48 originals); test on:
    #   (a) held-out originals (strata 4..7, base X/Y)
    #   (b) cross-label generalization (strata 4..7, relabel J/K!)
    #   (c) random-label control (permuted labels)
    #   (d) table-order control (I1 physical order X-first vs Y-first)
    rng = np.random.default_rng(25027)
    probe_rows = []
    probe_summary = {}
    for sb in BOUNDARIES:
        X_tr, y_tr_sel, y_tr_ord = [], [], []
        X_te, y_te_sel, y_te_ord = [], [], []
        X_rl, y_rl_sel = [], []
        for meta, vecs in probe_shards:
            v = vecs[sb].float().numpy()
            y_sel = 1 if meta["active"] == "X" else 0
            y_ord = 1 if meta["order"][0] == "X" else 0
            if not meta["is_relabel"] and meta["stratum"] < 4:
                X_tr.append(v)
                y_tr_sel.append(y_sel)
                y_tr_ord.append(y_ord)
            elif not meta["is_relabel"] and meta["stratum"] >= 4:
                X_te.append(v)
                y_te_sel.append(y_sel)
                y_te_ord.append(y_ord)
            elif meta["is_relabel"] and meta["stratum"] >= 4:
                X_rl.append(v)
                y_rl_sel.append(y_sel)
        X_tr, y_tr_sel, y_tr_ord = np.stack(X_tr), np.array(y_tr_sel), np.array(y_tr_ord)
        X_te, y_te_sel, y_te_ord = np.stack(X_te), np.array(y_te_sel), np.array(y_te_ord)
        X_rl, y_rl_sel = np.stack(X_rl), np.array(y_rl_sel)

        acc_sel_id = _ridge_probe(X_tr, y_tr_sel, X_te, y_te_sel)
        acc_sel_relabel = _ridge_probe(X_tr, y_tr_sel, X_rl, y_rl_sel)
        acc_order = _ridge_probe(X_tr, y_tr_ord, X_te, y_te_ord)
        y_rand = rng.permutation(y_tr_sel)
        acc_rand = _ridge_probe(X_tr, y_rand, X_te, y_te_sel)

        best_ctrl = max(acc_rand, 0.50)
        e1_sel = (acc_sel_id >= 0.80) and ((acc_sel_id - best_ctrl) >= 0.10)
        e1_relabel = (acc_sel_relabel >= 0.80) and ((acc_sel_relabel - best_ctrl) >= 0.10)
        e1_order = (acc_order >= 0.80) and ((acc_order - best_ctrl) >= 0.10)
        row = dict(
            boundary=f"S{sb}",
            selector_heldout_bal_acc=acc_sel_id,
            selector_crosslabel_bal_acc=acc_sel_relabel,
            order_heldout_bal_acc=acc_order,
            random_label_control=acc_rand,
            e1_selector=e1_sel,
            e1_crosslabel=e1_relabel,
            e1_order=e1_order,
        )
        probe_rows.append(row)
        probe_summary[f"S{sb}"] = row

    write_csv(root / "probe_metrics.csv", probe_rows)

    passed = all(r["e1_selector"] for r in probe_rows)
    gate = dict(
        gate="G25B-2",
        passed=bool(passed),
        min_selector_bal_acc=min(r["selector_heldout_bal_acc"] for r in probe_rows),
        min_crosslabel_bal_acc=min(r["selector_crosslabel_bal_acc"] for r in probe_rows),
        max_random_control=max(r["random_label_control"] for r in probe_rows),
        evidence_note="E1 representation only; does not establish causal utilization.",
    )
    result = dict(
        namespace=NAMESPACE,
        stage="FP2",
        split=plan["split"],
        cohort_overlap=plan["cohort_overlap"],
        gate=gate,
        probes=probe_summary,
        locked_candidates=dict(heads=head_candidates, mlp=mlp_candidates),
        runtime=runtime,
    )
    (root / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    (root / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    (root / "report.md").write_text(
        f"# Phase 25B-FP FP2 Branch Scan & Semantic Probing\n\n**Gate G25B-2:** {'Passed' if passed else 'Below criterion'}\n\n"
        + "```json\n" + json.dumps(gate, indent=2) + "\n```\n",
        encoding="utf8",
    )
    names = [
        "manifest.json", "plan.json", "audit.json", "prompts.json", "decision_log.md",
        "raw/runtime.json", "raw/scores.jsonl", "raw/mlp_scan.pt", "raw/probe_shards.pt",
        "branch_writes.csv", "probe_metrics.csv", "scores.json", "report.json", "report.md",
    ]
    write_sums(root, names)
    print(f"Verified FP2: gate G25B-2 passed={passed}")
    return result


if __name__ == "__main__":
    score_fp2()
