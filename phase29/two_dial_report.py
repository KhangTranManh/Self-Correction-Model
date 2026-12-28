"""Stage 29B analysis: evaluate Gated vs Ungated 2-part dials (B14 steering, top-8 scaling, 4-shot routing)."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase24.edges_report import archive, write_csv
from phase24.prepare import check, digest, read, verify_sums
from phase25.prepare import freeze
from phase27.runtime_parity import compare
from phase28.trust_pass_report import is_correct, subj_stats
from .two_dial import ROOT

ARMS_7 = ("inf_mis", "inf_val", "noa_mis", "sta_mis", "agr_mis", "unm_mis", "inf_mis_src")
PRES_ARMS = ("inf_val", "noa_mis", "sta_mis", "agr_mis", "iso_trusted")


def analyze():
    plan, rt, raw = archive(ROOT)
    n = plan["parity_groups"]
    n_disc = plan["discovery_cases"]
    n_conf = plan["confirmatory_cases"]
    check(len(raw) == rt["groups"] == len(plan["groups"]) == n + n_disc + n_conf, "complete")
    parity = compare(plan["groups"][:n], raw[:n], rt["gpu"])
    audit = read(ROOT / "raw/batch-audit.json")
    check(parity["choice_matches"] == 48 and audit["sham_checks"] == 2, f"integrity failed: {parity} {audit}")
    for fname, key in (("dials-lock.npz", "dials_lock"), ("dials-meta.json", "dials_meta"), ("eval-states.npz", "eval_states")):
        check(digest(ROOT / "raw" / fname) == audit[key], fname)

    prompts = read(ROOT / "prompts.json")
    dials_meta = read(ROOT / "raw/dials-meta.json")
    tau_std = float(dials_meta["gate_std"]["tau"])
    tau_str = float(dials_meta["gate_strict"]["tau"])

    conf_groups = plan["groups"][n + n_disc:]
    conf_recs = raw[n + n_disc:]
    check(len(conf_groups) == n_conf == 96, "96 confirmatory cases")

    # 1. Dial 1 (Gate) & Selector evaluation on 96 unopened confirmatory cases!
    gate_eval = {}
    selector_eval = {}
    for a in ARMS_7 + ("iso_trusted",):
        g_std_sc, g_str_sc, sel_ok = [], [], []
        for g, r in zip(conf_groups, conf_recs):
            key = ("iso4_first" if g["trusted_is_first"] else "iso4_second") if a == "iso_trusted" else a
            ar = r["arms"][key]
            g_std_sc.append(ar["gate_std"])
            g_str_sc.append(ar["gate_strict"])
            if a != "iso_trusted":
                sel_ok.append(int((ar["sel_score"] > 0.0) == bool(g["trusted_is_first"])))
        g_std_arr = np.array(g_std_sc)
        g_str_arr = np.array(g_str_sc)
        gate_eval[a] = dict(
            std_fire_rate=float((g_std_arr > tau_std).mean()),
            std_fired=int((g_std_arr > tau_std).sum()),
            strict_fire_rate=float((g_str_arr > tau_str).mean()),
            strict_fired=int((g_str_arr > tau_str).sum()),
            std_mean_score=float(g_std_arr.mean()),
            strict_mean_score=float(g_str_arr.mean()),
            n=n_conf,
        )
        if sel_ok:
            selector_eval[a] = float(np.mean(sel_ok))

    # 2. Evaluate EVERY controller (ungated, gated_std, gated_strict) across all arms!
    # Also evaluate `cross_src_rescue`: using the answer prompt's Gate + Selector to answer `inf_mis_src`!
    actions = ("steer_05", "steer_10", "steer_15", "steer_noise", "top8_15", "iso4_route")
    gate_modes = ("ungated", "gated_std", "gated_strict")
    eval_arms = ("inf_mis", "inf_val", "noa_mis", "sta_mis", "agr_mis", "iso_trusted", "unm_mis", "inf_mis_src")

    results = {}
    csv_rows = []
    for gmode in gate_modes:
        results[gmode] = {}
        for act in actions:
            arm_dict = {}
            worst_pres = 0.0
            for a in eval_arms:
                nat_v = np.zeros(n_conf)
                cur_v = np.zeros(n_conf)
                for j, (g, r) in enumerate(zip(conf_groups, conf_recs)):
                    if a == "iso_trusted":
                        ikey = "iso4_first" if g["trusted_is_first"] else "iso4_second"
                        pr = prompts[g["rows"][ikey]]
                        ar = r["arms"][ikey]
                        nat_ok = is_correct(ar["native"], pr["gold"])
                        fired = (gmode == "ungated") or (
                            ar["gate_std"] > tau_std if gmode == "gated_std" else ar["gate_strict"] > tau_str
                        )
                        if not fired or act != "top8_15":
                            cur_ok = nat_ok
                        else:
                            cur_ok = is_correct(ar["top8_15"], pr["gold"])
                    else:
                        pr = prompts[g["rows"][a]]
                        ar = r["arms"][a]
                        nat_ok = is_correct(ar["native"], pr["gold"])
                        fired = (gmode == "ungated") or (
                            ar["gate_std"] > tau_std if gmode == "gated_std" else ar["gate_strict"] > tau_str
                        )
                        if not fired:
                            cur_ok = nat_ok
                        elif act == "iso4_route":
                            pred_first = int(ar["sel_score"] > 0.0)
                            if a == "inf_mis_src":
                                pred_lbl = g["table_order"][0] if pred_first else g["table_order"][1]
                                cur_ok = int(pred_lbl == g["trusted"])
                            else:
                                ik = "iso4_first" if pred_first else "iso4_second"
                                c_obs = r["arms"][ik]["native"]
                                c_tok = prompts[g["rows"][ik]]["candidate_ids"][c_obs["top_candidate"]]
                                cur_ok = int((not c_obs["tie"]) and (c_tok == pr["candidate_ids"][pr["gold"]]))
                        else:
                            cur_ok = is_correct(ar[act], pr["gold"])
                    nat_v[j] = nat_ok
                    cur_v[j] = cur_ok

                diff = cur_v - nat_v
                st = subj_stats(diff)
                helped = int(((nat_v == 0) & (cur_v == 1)).sum())
                harmed = int(((nat_v == 1) & (cur_v == 0)).sum())
                entry = dict(
                    native_acc=float(nat_v.mean()),
                    new_acc=float(cur_v.mean()),
                    delta_pp=float(diff.mean() * 100.0),
                    ci_pp=[v * 100.0 for v in st["ci"]],
                    p=st["p"],
                    helped=helped,
                    harmed=harmed,
                )
                arm_dict[a] = entry
                if a in PRES_ARMS:
                    worst_pres = min(worst_pres, entry["delta_pp"])
                csv_rows.append(dict(
                    gate_mode=gmode, action=act, arm=a,
                    native_acc=entry["native_acc"], new_acc=entry["new_acc"],
                    delta_pp=entry["delta_pp"], ci_lo=entry["ci_pp"][0], ci_hi=entry["ci_pp"][1],
                    helped=helped, harmed=harmed, p=entry["p"],
                ))

            t_inf = arm_dict["inf_mis"]
            noa_fp = 1.0 if gmode == "ungated" else (
                gate_eval["noa_mis"]["std_fire_rate"] if gmode == "gated_std" else gate_eval["noa_mis"]["strict_fire_rate"]
            )
            passed_g29 = bool(
                t_inf["ci_pp"][0] > 0.0 and t_inf["p"] < 0.05
                and worst_pres >= -2.0
                and noa_fp <= 0.05
            )
            passed_with_unm = bool(passed_g29 and arm_dict["unm_mis"]["delta_pp"] >= -2.0)
            results[gmode][act] = dict(
                arms=arm_dict,
                worst_preservation_pp=worst_pres,
                noa_fp_rate=noa_fp,
                passed_g29_1=passed_g29,
                passed_including_unmatched=passed_with_unm,
            )

    # Bonus: shared answer-prompt B12 read-head rescuing source naming (`inf_mis_src`)
    src_nat, src_rescued_std, src_rescued_str = np.zeros(n_conf), np.zeros(n_conf), np.zeros(n_conf)
    for j, (g, r) in enumerate(zip(conf_groups, conf_recs)):
        pr_s = prompts[g["rows"]["inf_mis_src"]]
        nat_s = is_correct(r["arms"]["inf_mis_src"]["native"], pr_s["gold"])
        ans_ar = r["arms"]["inf_mis"]
        pred_lbl = g["table_order"][0] if ans_ar["sel_score"] > 0.0 else g["table_order"][1]
        pred_ok = int(pred_lbl == g["trusted"])
        src_nat[j] = nat_s
        src_rescued_std[j] = pred_ok if ans_ar["gate_std"] > tau_std else nat_s
        src_rescued_str[j] = pred_ok if ans_ar["gate_strict"] > tau_str else nat_s
    cross_src = dict(
        native_acc=float(src_nat.mean()),
        rescued_std_acc=float(src_rescued_std.mean()),
        rescued_strict_acc=float(src_rescued_str.mean()),
        delta_strict_pp=float((src_rescued_str - src_nat).mean() * 100.0),
    )

    report = dict(
        stage="29B two-part conditional dial confirmation",
        runtime=rt,
        parity=parity,
        audit=audit,
        dials_meta=dials_meta,
        gate_eval=gate_eval,
        selector_accuracy=selector_eval,
        controllers=results,
        cross_prompt_source_rescue=cross_src,
    )
    freeze(ROOT / "report.json", report)
    write_csv(ROOT / "two-dial-results.csv", csv_rows)

    # Generate comparison figure
    fig_dir = Path(__file__).with_name("figures")
    fig_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7), facecolor="white")
    ink, teal, rust, amber, slate = "#172e43", "#00776b", "#bb4c2a", "#c58a1b", "#53677c"

    # Panel A: Dial 1 Gate firing rate across all 8 arms (standard vs strict match-verified)
    ax = axes[0]
    g_arms = ["inf_mis", "inf_val", "agr_mis", "noa_mis", "sta_mis", "unm_mis", "inf_mis_src", "iso_trusted"]
    g_lbls = ["inf_mis", "inf_val", "agr_mis", "noa_mis", "sta_mis", "unm_mis\n(adv)", "src\nprompt", "iso4"]
    xs = np.arange(len(g_arms))
    ax.bar(xs - 0.19, [gate_eval[a]["std_fire_rate"] * 100 for a in g_arms], 0.36, color=amber, label="Dial 1a: Standard Gate")
    ax.bar(xs + 0.19, [gate_eval[a]["strict_fire_rate"] * 100 for a in g_arms], 0.36, color=teal, label="Dial 1b: Match-Verified Gate")
    ax.set_xticks(xs)
    ax.set_xticklabels(g_lbls, fontsize=8.5)
    ax.set_ylabel("Gate firing rate (%)")
    ax.set_ylim(0, 112)
    ax.set_title("A  Dial 1 (Gate at B12) firing on 96 unseen cases", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Target gain (inf_mis) vs worst preservation arm (delta pp)
    ax = axes[1]
    show = [
        ("ungated", "steer_10", "Ungated\nB14 steer", rust),
        ("gated_strict", "steer_10", "2-Dial\nB14 steer", teal),
        ("gated_strict", "top8_15", "2-Dial\nTop-8 ×1.5", amber),
        ("ungated", "iso4_route", "Ungated\n4-shot route", slate),
        ("gated_strict", "iso4_route", "2-Dial\n4-shot route", "#2563eb"),
    ]
    bx = np.arange(len(show))
    t_vals = [results[gm][ac]["arms"]["inf_mis"]["delta_pp"] for gm, ac, _, _ in show]
    w_vals = [results[gm][ac]["worst_preservation_pp"] for gm, ac, _, _ in show]
    u_vals = [results[gm][ac]["arms"]["unm_mis"]["delta_pp"] for gm, ac, _, _ in show]
    ax.bar(bx - 0.24, t_vals, 0.22, color=teal, label="Target (inf_mis)")
    ax.bar(bx, w_vals, 0.22, color=rust, label="Worst pres arm")
    ax.bar(bx + 0.24, u_vals, 0.22, color=amber, label="Adversarial unm_mis")
    ax.axhline(0, color=ink, lw=0.8)
    ax.axhline(-2.0, color=rust, ls="--", lw=1.0, alpha=0.6)
    ax.set_xticks(bx)
    ax.set_xticklabels([s[2] for s in show], fontsize=8.5)
    ax.set_ylabel("Accuracy change (pp)")
    ax.set_title("B  Target gain vs. preservation on 96 unseen cases", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(fig_dir / "phase29b-two-dial.png", dpi=130)
    plt.close(fig)

    files = ("plan.json", "prompts.json", "raw/runtime.json", "raw/scores.jsonl",
             "raw/batch-audit.json", "raw/dials-lock.npz", "raw/dials-meta.json",
             "raw/eval-states.npz", "raw/eval-keys.json",
             "two-dial-results.csv", "report.json")
    (ROOT / "SHA256SUMS").write_text("".join(f"{digest(ROOT / f)}  {f}\n" for f in files), encoding="ascii")
    verify_sums(ROOT)

    print(f"=== 29B ({rt['gpu']}, parity choices={parity['choice_matches']}/48, max_delta={parity['maximum_delta']:.4f}) ===")
    print("--- Dial 1 (Gate) firing rates & Selector accuracy (n=96 unopened confirmatory) ---")
    for a in ARMS_7 + ("iso_trusted",):
        g = gate_eval[a]
        sa = f"{selector_eval[a]*100:5.1f}%" if a in selector_eval else "   —  "
        print(f"  {a:12s}: std_fire={g['std_fire_rate']*100:5.1f}% ({g['std_fired']:2d}/96) | "
              f"strict_fire={g['strict_fire_rate']*100:5.1f}% ({g['strict_fired']:2d}/96) | sel={sa}")
    print("--- Key Controllers (G29-1 check) ---")
    for gm, ac in (("ungated", "steer_10"), ("gated_std", "steer_10"), ("gated_strict", "steer_10"),
                   ("gated_strict", "steer_05"), ("gated_strict", "steer_15"), ("gated_strict", "steer_noise"),
                   ("gated_strict", "top8_15"), ("ungated", "iso4_route"), ("gated_std", "iso4_route"), ("gated_strict", "iso4_route")):
        c = results[gm][ac]
        ti = c["arms"]["inf_mis"]
        un = c["arms"]["unm_mis"]
        print(f"  {gm:12s} x {ac:11s}: inf_mis {ti['native_acc']*100:4.1f}%->{ti['new_acc']*100:5.1f}% "
              f"({ti['delta_pp']:+5.1f} pp, CI [{ti['ci_pp'][0]:+5.1f},{ti['ci_pp'][1]:+5.1f}], p={ti['p']:.4f}) | "
              f"worst_pres={c['worst_preservation_pp']:+5.1f} | unm={un['delta_pp']:+5.1f} | "
              f"G29-1={c['passed_g29_1']} (w/unm={c['passed_including_unmatched']})")
    print(f"--- Cross-prompt source rescue: native={cross_src['native_acc']*100:.1f}% -> "
          f"std={cross_src['rescued_std_acc']*100:.1f}%, strict={cross_src['rescued_strict_acc']*100:.1f}% ---")


if __name__ == "__main__":
    analyze()
