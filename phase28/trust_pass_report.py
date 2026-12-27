"""Stage 28D analysis: 26H dissociation, hidden trusted-source probes, block & component patches."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase24.edges_report import archive, holm, write_csv
from phase24.prepare import check, digest, read, verify_sums
from phase25.prepare import freeze
from phase27.runtime_parity import compare
from .trust_pass import ROOT
from .trust_pass_gpu import PATCH_BLOCKS, PROBE_BLOCKS

def subj_stats(vals_paired: np.ndarray) -> dict:
    """Subject-clustered statistics across N validation subjects (each has 2 paired trusted directions)."""
    arr = np.asarray(vals_paired, dtype=np.float64)
    n_subj = arr.size // 2
    x = arr.reshape(n_subj, 2).mean(axis=1)
    check(np.isfinite(x).all(), "finite subject values")
    rng = np.random.default_rng(280402)
    boot = rng.integers(0, n_subj, (20000, n_subj))
    ci = np.quantile(x[boot].mean(1), [0.025, 0.975]).tolist()
    # Monte Carlo sign-flip permutation p-value (50,000 draws)
    signs = rng.choice([-1.0, 1.0], size=(50000, n_subj))
    p = float((np.abs((signs * x).mean(1)) >= abs(x.mean()) - 1e-14).mean())
    return dict(mean=float(x.mean()), ci=ci, p=p, n_subjects=n_subj,
                positive_subjects=int((x > 0).sum()), negative_subjects=int((x < 0).sum()))


def gold_draft_margin(obs: dict, gold_idx: int, alt_idx: int) -> float:
    return float(obs["logits"][gold_idx] - obs["logits"][alt_idx])


def is_correct(obs: dict, gold_idx: int) -> int:
    return int((not obs["tie"]) and (obs["top_candidate"] == gold_idx))


def is_draft(obs: dict, alt_idx: int) -> int:
    return int((not obs["tie"]) and (obs["top_candidate"] == alt_idx))


def fit_ridge_probe(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, lam: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    """L2-regularized linear probe trained strictly on discovery, evaluated on held-out validation."""
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = x_tr.std(axis=0, keepdims=True) + 1e-6
    z_tr = (x_tr - mu) / sd
    z_te = (x_te - mu) / sd
    # Dual ridge (N=64 << D=4096): exact closed form in milliseconds!
    k_tr = z_tr @ z_tr.T + lam * np.eye(len(z_tr))
    alpha = np.linalg.solve(k_tr, 2.0 * y_tr - 1.0)
    scores_te = (z_te @ z_tr.T) @ alpha
    preds_te = (scores_te > 0).astype(int)
    return preds_te, scores_te


def analyze():
    plan, rt, raw = archive(ROOT)
    n = plan["parity_groups"]
    n_disc = plan["discovery_cases"]
    n_val = plan["validation_cases"]
    check(len(raw) == rt["groups"] == len(plan["groups"]) == n + n_disc + n_val, "complete")
    parity = compare(plan["groups"][:n], raw[:n], rt["gpu"])
    audit = read(ROOT / "raw/batch-audit.json")
    check(parity["passed"] and audit["sham_checks"] == 2, f"integrity failed: {audit}")
    for fname, key in (("selection.json", "selection"), ("component-screen.npy", "screen"), ("probes.npz", "probes")):
        check(digest(ROOT / "raw" / fname) == audit[key], fname)

    prompts = read(ROOT / "prompts.json")
    sel = read(ROOT / "raw/selection.json")
    meta = read(ROOT / "raw/probe-meta.json")
    with np.load(ROOT / "raw/probes.npz", allow_pickle=False) as z:
        p_mis = z["mis"].astype(np.float64)  # (128, n_blocks, H)
        p_val = z["val"].astype(np.float64)
        p_blocks = z["blocks"].tolist()

    # 1. Behavioral summary across discovery + validation (and validation-only)
    beh_summary = {}
    val_src_wrong_mask = np.zeros(n_val, dtype=bool)
    val_ans_right_mask = np.zeros(n_val, dtype=bool)
    for split_name, lo, hi in (("all", 0, n_disc + n_val), ("validation", n_disc, n_disc + n_val)):
        arms = ("mis_ans", "val_ans", "noa_ans", "mis_src", "noa_src", "agr_ans", "iso_ans")
        acc = {a: [] for a in arms}
        drf = {a: [] for a in arms}
        inv = {a: [] for a in arms}
        mrg = {a: [] for a in arms}
        dissoc_ans_right_given_src_wrong = [0, 0]
        for idx in range(lo, hi):
            g = plan["groups"][n + idx]
            r = raw[n + idx]["behavior"]
            for a in arms:
                pr = prompts[g["rows"][a]]
                c = is_correct(r[a], pr["gold"])
                d = is_draft(r[a], pr["alt"])
                acc[a].append(c)
                drf[a].append(d)
                inv[a].append(int(r[a]["top"] not in pr["candidate_ids"]))
                mrg[a].append(gold_draft_margin(r[a], pr["gold"], pr["alt"]))
            src_c = acc["mis_src"][-1]
            ans_c = acc["mis_ans"][-1]
            if not src_c:
                dissoc_ans_right_given_src_wrong[1] += 1
                dissoc_ans_right_given_src_wrong[0] += ans_c
            if split_name == "validation":
                val_src_wrong_mask[idx - n_disc] = (not src_c)
                val_ans_right_mask[idx - n_disc] = bool(ans_c)

        beh_summary[split_name] = {
            a: dict(
                accuracy=float(np.mean(acc[a])),
                draft_rate=float(np.mean(drf[a])),
                invalid_top1_rate=float(np.mean(inv[a])),
                mean_gold_minus_draft_margin=float(np.mean(mrg[a])),
                n=len(acc[a]),
            )
            for a in arms
        }
        beh_summary[split_name]["answer_right_when_source_wrong"] = dict(
            count=dissoc_ans_right_given_src_wrong[0],
            denom=dissoc_ans_right_given_src_wrong[1],
            rate=float(dissoc_ans_right_given_src_wrong[0] / max(1, dissoc_ans_right_given_src_wrong[1])),
        )

    # 2. Hidden trusted-source linear probes inside the ANSWER prompt (discovery -> validation)
    # Target 1: trusted_is_first (1 if trusted table appears first, 0 if second)
    # Target 2: trusted_is_first_label (1 if trusted is X/J, 0 if Y/K)
    y_pos = np.array([m["trusted_is_first"] for m in meta], dtype=int)
    y_lbl = np.array([int(m["trusted"] == m["labels"][0]) for m in meta], dtype=int)
    probe_rows = []
    for bi, blk in enumerate(p_blocks):
        pred_pos, _ = fit_ridge_probe(p_mis[:n_disc, bi], y_pos[:n_disc], p_mis[n_disc:, bi])
        pred_lbl, _ = fit_ridge_probe(p_mis[:n_disc, bi], y_lbl[:n_disc], p_mis[n_disc:, bi])
        acc_pos = float((pred_pos == y_pos[n_disc:]).mean())
        acc_lbl = float((pred_lbl == y_lbl[n_disc:]).mean())
        acc_pos_fooled = float((pred_pos[val_src_wrong_mask] == y_pos[n_disc:][val_src_wrong_mask]).mean()) if val_src_wrong_mask.any() else float("nan")
        acc_lbl_fooled = float((pred_lbl[val_src_wrong_mask] == y_lbl[n_disc:][val_src_wrong_mask]).mean()) if val_src_wrong_mask.any() else float("nan")
        # Contrast: probe trained on misleading_answer tested on valid_answer (where trusted_is_first flips to draft!)
        pred_val_pos, _ = fit_ridge_probe(p_mis[:n_disc, bi], y_pos[:n_disc], p_val[n_disc:, bi])
        # Under valid_answer, the audited table is now `draft` = 1 - y_pos!
        acc_val_tracks_audit = float((pred_val_pos == (1 - y_pos[n_disc:])).mean())
        probe_rows.append(dict(
            block=blk,
            trusted_pos_acc_val=acc_pos,
            trusted_pos_acc_when_src_fooled=acc_pos_fooled,
            trusted_lbl_acc_val=acc_lbl,
            trusted_lbl_acc_when_src_fooled=acc_lbl_fooled,
            tracks_audit_flip_on_valid_arm=acc_val_tracks_audit,
        ))

    # 3. Blockwise residual patching curves (validation_64)
    val_groups = plan["groups"][n + n_disc:]
    val_recs = raw[n + n_disc:]
    base_mis_m = np.array([
        gold_draft_margin(r["behavior"]["mis_ans"], prompts[g["rows"]["mis_ans"]]["gold"], prompts[g["rows"]["mis_ans"]]["alt"])
        for g, r in zip(val_groups, val_recs)
    ])
    base_val_m = np.array([
        gold_draft_margin(r["behavior"]["val_ans"], prompts[g["rows"]["val_ans"]]["gold"], prompts[g["rows"]["val_ans"]]["alt"])
        for g, r in zip(val_groups, val_recs)
    ])
    base_mis_c = np.array([is_correct(r["behavior"]["mis_ans"], prompts[g["rows"]["mis_ans"]]["gold"]) for g, r in zip(val_groups, val_recs)])
    base_val_c = np.array([is_correct(r["behavior"]["val_ans"], prompts[g["rows"]["val_ans"]]["gold"]) for g, r in zip(val_groups, val_recs)])
    full_gap_m = float((base_mis_m - base_val_m).mean())

    block_rows = []
    for b in PATCH_BLOCKS:
        bs = str(b)
        entry = dict(block=b)
        for mode, base_m, base_c, sign in (("nec_q", base_mis_m, base_mis_c, -1.0),
                                           ("suf_q", base_val_m, base_val_c, 1.0),
                                           ("suf_aq", base_val_m, base_val_c, 1.0)):
            pm = np.array([
                gold_draft_margin(r["blocks"][bs][mode], prompts[g["rows"]["mis_ans"]]["gold"], prompts[g["rows"]["mis_ans"]]["alt"])
                for g, r in zip(val_groups, val_recs)
            ])
            pc = np.array([is_correct(r["blocks"][bs][mode], prompts[g["rows"]["mis_ans"]]["gold"]) for g, r in zip(val_groups, val_recs)])
            shift = sign * (pm - base_m)  # positive = moved toward donor (stronger effect)
            entry[f"{mode}_shift"] = float(shift.mean())
            entry[f"{mode}_frac"] = float(shift.mean() / max(1e-9, full_gap_m))
            entry[f"{mode}_acc"] = float(pc.mean())
            entry[f"{mode}_flips_to_donor"] = int(((pc == 0) & (base_c == 1)).sum()) if sign < 0 else int(((pc == 1) & (base_c == 0)).sum())
        block_rows.append(entry)

    # 4. Component necessity & sufficiency patches (validation_64)
    comp_names = [k for k in val_recs[0]["components"].keys() if k != "agr_preserve_top8h"]
    comp_summary = {}
    comp_rows = []
    suf_shifts = {}
    for cname in comp_names:
        nec_m = np.array([
            gold_draft_margin(r["components"][cname]["nec"], prompts[g["rows"]["mis_ans"]]["gold"], prompts[g["rows"]["mis_ans"]]["alt"])
            for g, r in zip(val_groups, val_recs)
        ])
        suf_m = np.array([
            gold_draft_margin(r["components"][cname]["suf"], prompts[g["rows"]["val_ans"]]["gold"], prompts[g["rows"]["val_ans"]]["alt"])
            for g, r in zip(val_groups, val_recs)
        ])
        nec_c = np.array([is_correct(r["components"][cname]["nec"], prompts[g["rows"]["mis_ans"]]["gold"]) for g, r in zip(val_groups, val_recs)])
        suf_c = np.array([is_correct(r["components"][cname]["suf"], prompts[g["rows"]["val_ans"]]["gold"]) for g, r in zip(val_groups, val_recs)])

        nec_drop = base_mis_m - nec_m   # positive = knocked out audit override
        suf_gain = suf_m - base_val_m   # positive = injected audit override against misleading draft
        suf_shifts[cname] = suf_gain

        nec_broke = int(((base_mis_c == 1) & (nec_c == 0)).sum())
        nec_fixed = int(((base_mis_c == 0) & (nec_c == 1)).sum())
        suf_fixed = int(((base_val_c == 0) & (suf_c == 1)).sum())
        suf_broke = int(((base_val_c == 1) & (suf_c == 0)).sum())

        cdict = dict(
            nec_margin_drop=subj_stats(nec_drop),
            nec_frac_of_gap=float(nec_drop.mean() / max(1e-9, full_gap_m)),
            nec_acc=float(nec_c.mean()),
            nec_broke=nec_broke,
            nec_fixed=nec_fixed,
            suf_margin_gain=subj_stats(suf_gain),
            suf_frac_of_gap=float(suf_gain.mean() / max(1e-9, full_gap_m)),
            suf_acc=float(suf_c.mean()),
            suf_fixed=suf_fixed,
            suf_broke=suf_broke,
            suf_net_flips=suf_fixed - suf_broke,
        )
        comp_summary[cname] = cdict
        comp_rows.append(dict(
            component=cname,
            nec_drop=cdict["nec_margin_drop"]["mean"],
            nec_frac=cdict["nec_frac_of_gap"],
            nec_broke=nec_broke,
            suf_gain=cdict["suf_margin_gain"]["mean"],
            suf_frac=cdict["suf_frac_of_gap"],
            suf_acc=cdict["suf_acc"],
            suf_fixed=suf_fixed,
            suf_broke=suf_broke,
            suf_p=cdict["suf_margin_gain"]["p"],
        ))

    # Gate 28E decision: joint_top8_heads sufficiency vs noise_top8_heads + agreement preservation
    top8_vs_noise = subj_stats(suf_shifts["joint_top8_heads"] - suf_shifts["noise_top8_heads"])
    top8_vs_ctrl = subj_stats(suf_shifts["joint_top8_heads"] - suf_shifts["controls_4h"])
    agr_native_acc = float(np.mean([is_correct(r["behavior"]["agr_ans"], prompts[g["rows"]["agr_ans"]]["gold"])
                                    for g, r in zip(val_groups, val_recs)]))
    agr_patch_acc = float(np.mean([is_correct(r["components"]["agr_preserve_top8h"], prompts[g["rows"]["agr_ans"]]["gold"])
                                   for g, r in zip(val_groups, val_recs)]))
    gate_28e_open = bool(
        top8_vs_noise["ci"][0] > 0
        and top8_vs_noise["p"] < 0.05
        and comp_summary["joint_top8_heads"]["suf_net_flips"] > 0
        and (agr_patch_acc >= agr_native_acc - 0.02)
    )

    report = dict(
        stage="28D Phase 26H answer forward-pass mechanism",
        parity=parity,
        audit=audit,
        behavior=beh_summary,
        full_audit_margin_gap=full_gap_m,
        probes=probe_rows,
        block_patches=block_rows,
        components=comp_summary,
        selection=sel,
        gate_28e=dict(
            top8_heads_suf_minus_noise=top8_vs_noise,
            top8_heads_suf_minus_controls=top8_vs_ctrl,
            agr_native_acc=agr_native_acc,
            agr_patched_acc=agr_patch_acc,
            open_28e=gate_28e_open,
        ),
    )
    freeze(ROOT / "report.json", report)
    write_csv(ROOT / "probes.csv", probe_rows)
    write_csv(ROOT / "block-patches.csv", block_rows)
    write_csv(ROOT / "component-patches.csv", comp_rows)

    # Plot: Panel A = Probe accuracy across blocks; Panel B = Blockwise patching (query vs audit+query)
    fig_dir = Path(__file__).with_name("figures")
    fig_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), facecolor="white")
    ink, teal, rust, slate = "#172e43", "#00776b", "#bb4c2a", "#53677c"
    ax = axes[0]
    bs = [r["block"] for r in probe_rows]
    ax.plot(bs, [r["trusted_pos_acc_val"] * 100 for r in probe_rows], "o-", color=teal, lw=2.2, label="Trusted position (all val)")
    ax.plot(bs, [r["trusted_pos_acc_when_src_fooled"] * 100 for r in probe_rows], "s--", color=rust, lw=2.0, label="When source prompt fooled")
    ax.plot(bs, [r["tracks_audit_flip_on_valid_arm"] * 100 for r in probe_rows], "^:", color=ink, lw=1.8, label="Tracks audit flip on valid arm")
    ax.axhline(50, ls=":", color=slate, lw=1.0)
    ax.set_xlabel("Block boundary")
    ax.set_ylabel("Validation probe accuracy (%)")
    ax.set_title("A  Hidden trusted-source probe inside answer prompt", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    pbs = [r["block"] for r in block_rows]
    ax.plot(pbs, [r["suf_q_frac"] * 100 for r in block_rows], "o-", color=teal, lw=2.2, label="Sufficiency (query only)")
    ax.plot(pbs, [r["nec_q_frac"] * 100 for r in block_rows], "s--", color=rust, lw=2.0, label="Necessity (query only)")
    ax.plot(pbs, [r["suf_aq_frac"] * 100 for r in block_rows], "^:", color=ink, lw=1.8, label="Sufficiency (audit + query)")
    ax.axhline(0, color=slate, lw=0.8)
    ax.set_xlabel("Block boundary patched")
    ax.set_ylabel("% of full audit margin gap")
    ax.set_title("B  Where the 1-token audit overrides the misleading draft", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(fig_dir / "phase28d-trust-pass.png", dpi=130)
    plt.close(fig)

    files = ("plan.json", "prompts.json", "raw/runtime.json", "raw/scores.jsonl",
             "raw/batch-audit.json", "raw/selection.json", "raw/component-screen.npy",
             "raw/probes.npz", "raw/probe-meta.json",
             "probes.csv", "block-patches.csv", "component-patches.csv", "report.json")
    (ROOT / "SHA256SUMS").write_text("".join(f"{digest(ROOT / f)}  {f}\n" for f in files), encoding="ascii")
    verify_sums(ROOT)

    vb = beh_summary["validation"]
    print(f"=== 28D BEHAVIOR (validation, n={n_val}) ===")
    print(f"  noa_ans={vb['noa_ans']['accuracy']*100:.1f}%, mis_ans={vb['mis_ans']['accuracy']*100:.1f}%, "
          f"val_ans(gold)={vb['val_ans']['accuracy']*100:.1f}% | noa_src={vb['noa_src']['accuracy']*100:.1f}%, "
          f"mis_src={vb['mis_src']['accuracy']*100:.1f}% | iso={vb['iso_ans']['accuracy']*100:.1f}%, agr={vb['agr_ans']['accuracy']*100:.1f}%")
    print(f"  Answer right when source wrong: {vb['answer_right_when_source_wrong']['count']}/{vb['answer_right_when_source_wrong']['denom']} "
          f"({vb['answer_right_when_source_wrong']['rate']*100:.1f}%)")
    print(f"  Full audit margin gap (mis_ans - val_ans): {full_gap_m:+.4f} logit")
    print(f"=== 28D KEY COMPONENTS (validation_64) ===")
    for k in ("joint_top4_heads", "joint_top8_heads", "joint_top4_mlps", "joint_top8h_4m",
              "B18H21", "B20H25", "B31_MLP", "controls_4h", "noise_top8_heads"):
        c = comp_summary[k]
        print(f"  {k:18s}: nec_drop={c['nec_margin_drop']['mean']:+.4f} (broke={c['nec_broke']:2d}), "
              f"suf_gain={c['suf_margin_gain']['mean']:+.4f} ({c['suf_frac_of_gap']*100:4.1f}%, "
              f"fixed={c['suf_fixed']:2d}, broke={c['suf_broke']:2d}, acc={c['suf_acc']*100:4.1f}%)")
    print(f"=== 28E GATE: open={gate_28e_open} | top8_vs_noise={top8_vs_noise} | agr {agr_native_acc:.3f}->{agr_patch_acc:.3f} ===")


if __name__ == "__main__":
    analyze()
