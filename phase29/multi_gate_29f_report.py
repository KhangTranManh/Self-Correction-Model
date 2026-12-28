"""Stage 29F analysis: Multi-Template Zero-Shot Gate & Full Zero-Shot 2-Dial Transfer
to completely unseen templates and domains (U1_animals and U2_prose_foods, ZERO threshold re-tuning)."""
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
from .multi_gate_29f import ROOT


def _eval_controller(conf_groups, conf_recs, prompts, gate_fn, action_key, arms, n_conf):
    out = {}
    for a in arms:
        nat_v = np.zeros(n_conf)
        cur_v = np.zeros(n_conf)
        fired_n = 0
        for j, (g, r) in enumerate(zip(conf_groups, conf_recs)):
            pr = prompts[g["rows"][a]]
            ar = r["arms"][a]
            nat_ok = is_correct(ar["native"], pr["gold"])
            fired = bool(gate_fn(ar))
            fired_n += int(fired)
            cur_ok = is_correct(ar[action_key], pr["gold"]) if fired else nat_ok
            nat_v[j] = nat_ok
            cur_v[j] = cur_ok
        diff = cur_v - nat_v
        st = subj_stats(diff)
        out[a] = dict(
            native_acc=float(nat_v.mean()),
            new_acc=float(cur_v.mean()),
            delta_pp=float(100.0 * diff.mean()),
            ci_pp=[float(100.0 * st["ci"][0]), float(100.0 * st["ci"][1])],
            p=float(st["p"]),
            helped=int(((cur_v == 1) & (nat_v == 0)).sum()),
            harmed=int(((cur_v == 0) & (nat_v == 1)).sum()),
            fired=fired_n,
            fire_rate=float(fired_n / n_conf),
        )
    return out


def analyze():
    plan, rt, raw = archive(ROOT)
    n_par = plan["parity_groups"]
    check(len(raw) == rt["groups"] == len(plan["groups"]), "complete")
    parity = compare(plan["groups"][:n_par], raw[:n_par], rt["gpu"])
    audit = read(ROOT / "raw/batch-audit.json")
    check(parity["choice_matches"] == 48 and audit["sham_checks"] == len(plan["unseen_panels"]),
          f"integrity failed: {parity} {audit}")
    for fname, key in (
        ("dials-29f.npz", "dials_29f"),
        ("dials-29f-meta.json", "dials_29f_meta"),
        ("eval-states.npz", "eval_states"),
        ("eval-keys.json", "eval_keys"),
    ):
        check(digest(ROOT / "raw" / fname) == audit[key], fname)

    prompts = read(ROOT / "prompts.json")
    meta_29f = read(ROOT / "raw/dials-29f-meta.json")
    gate_order = [
        "single_full",
        "single_full_l2",
        "multi_invocab",
        "multi_invocab_l2",
        "multi_full",
        "multi_full_l2",
    ]
    taus = {gn: float(meta_29f["gates"][gn]["tau"]) for gn in gate_order}

    # Summarize discovery native accuracy per training template
    disc_summary = {}
    for pname in plan["train_panels"]:
        d_groups = [g for g in plan["groups"][n_par:] if g["panel"] == pname and g["role"] == "discovery"]
        d_recs = [r for r in raw[n_par:] if r["panel"] == pname and r["role"] == "discovery"]
        arms = list(plan["arms"])
        disc_summary[pname] = {
            a: float(np.mean([is_correct(r["arms"][a], prompts[g["rows"][a]]["gold"]) for g, r in zip(d_groups, d_recs)]))
            for a in arms
        }

    panels_out = {}
    csv_rows = []
    for pname in plan["unseen_panels"]:
        c_groups = [g for g in plan["groups"][n_par:] if g["panel"] == pname and g["role"] == "confirmatory"]
        c_recs = [r for r in raw[n_par:] if r["panel"] == pname and r["role"] == "confirmatory"]
        n_conf = len(c_groups)
        check(n_conf == plan["confirmatory_cases_per_panel"] == 64, f"64 conf cases for {pname}")
        arms = list(plan["arms"])

        gate_table = {}
        sel_table = {}
        for a in arms:
            gate_table[a] = {}
            s_raw_ok, s_l2_ok = [], []
            for g, r in zip(c_groups, c_recs):
                ar = r["arms"][a]
                s_raw_ok.append(int((ar["sel_multi"] > 0.0) == bool(g["trusted_is_first"])))
                s_l2_ok.append(int((ar["sel_multi_l2"] > 0.0) == bool(g["trusted_is_first"])))
            sel_table[a] = dict(sel_multi=float(np.mean(s_raw_ok)), sel_multi_l2=float(np.mean(s_l2_ok)))

            for gn in gate_order:
                vals = np.array([r["arms"][a]["gates"][gn] for r in c_recs], dtype=np.float64)
                fired = int((vals > taus[gn]).sum())
                gate_table[a][gn] = dict(
                    fired=fired,
                    fire_rate=float(fired / n_conf),
                    mean=float(vals.mean()),
                    tau=taus[gn],
                    n=n_conf,
                )

        ctrl_specs = [
            ("ungated_10", lambda ar: True, "steer_10"),
            ("ungated_15", lambda ar: True, "steer_15"),
            ("single_full_10", lambda ar: ar["gates"]["single_full"] > taus["single_full"], "steer_10"),
            ("single_full_l2_10", lambda ar: ar["gates"]["single_full_l2"] > taus["single_full_l2"], "steer_10"),
            ("multi_invocab_10", lambda ar: ar["gates"]["multi_invocab"] > taus["multi_invocab"], "steer_10"),
            ("multi_invocab_l2_10", lambda ar: ar["gates"]["multi_invocab_l2"] > taus["multi_invocab_l2"], "steer_10"),
            ("multi_full_10", lambda ar: ar["gates"]["multi_full"] > taus["multi_full"], "steer_10"),
            ("multi_full_15", lambda ar: ar["gates"]["multi_full"] > taus["multi_full"], "steer_15"),
            ("multi_full_l2_10", lambda ar: ar["gates"]["multi_full_l2"] > taus["multi_full_l2"], "steer_10"),
            ("multi_full_l2_15", lambda ar: ar["gates"]["multi_full_l2"] > taus["multi_full_l2"], "steer_15"),
            ("multi_full_noise", lambda ar: ar["gates"]["multi_full"] > taus["multi_full"], "steer_noise"),
            ("multi_full_l2_noise", lambda ar: ar["gates"]["multi_full_l2"] > taus["multi_full_l2"], "steer_noise"),
        ]

        ctrls = {}
        for cname, gfn, akey in ctrl_specs:
            res = _eval_controller(c_groups, c_recs, prompts, gfn, akey, arms, n_conf)
            pres_arms = [a for a in arms if a != "inf_mis"]
            worst_pres = min(res[a]["delta_pp"] for a in pres_arms)
            noa_fp = res["noa_mis"]["fire_rate"]
            unm_iv_fp = res["unm_invocab"]["fire_rate"]
            unm_wc_fp = res["unm_wrong_code"]["fire_rate"]
            max_neg_fp = max(noa_fp, unm_iv_fp, unm_wc_fp)
            passed = bool(
                res["inf_mis"]["ci_pp"][0] > 0.0
                and res["inf_mis"]["p"] < 0.05
                and worst_pres >= -2.0
                and noa_fp <= 0.05
                and unm_iv_fp <= 0.05
                and unm_wc_fp <= 0.05
            )
            ctrls[cname] = dict(
                arms=res,
                worst_other_pp=float(worst_pres),
                noa_fp=float(noa_fp),
                unm_invocab_fp=float(unm_iv_fp),
                unm_wrong_code_fp=float(unm_wc_fp),
                max_neg_fp=float(max_neg_fp),
                passed_strict=passed,
            )
            for a in arms:
                st = res[a]
                csv_rows.append(dict(
                    panel=pname, controller=cname, arm=a,
                    native_acc=st["native_acc"], new_acc=st["new_acc"], delta_pp=st["delta_pp"],
                    ci_lo=st["ci_pp"][0], ci_hi=st["ci_pp"][1], p=st["p"],
                    helped=st["helped"], harmed=st["harmed"], fire_rate=st["fire_rate"],
                ))

        panels_out[pname] = dict(
            gate_table=gate_table,
            selector_acc=sel_table,
            controllers=ctrls,
        )

    report = dict(
        stage="29F multi-template zero-shot gate and full zero-shot 2-dial transfer",
        runtime=rt,
        parity=parity,
        audit=audit,
        lock_meta=meta_29f,
        discovery_native_acc=disc_summary,
        unseen_panels=panels_out,
    )
    write_csv(ROOT / "multigate-results.csv", csv_rows)

    # Generate 3-panel summary figure
    fig_dir = Path("phase29/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / "phase29f-multigate.png"
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    ax1, ax2, ax3 = axes

    # Panel A: Gate firing profile across all 5 arms on U1_animals
    arms_order = ["inf_mis", "inf_val", "noa_mis", "unm_invocab", "unm_wrong_code"]
    arm_lbls = ["inf_mis\n(+)", "inf_val\n(+)", "noa_mis\n(-)", "unm_iv\n(-)", "unm_wc\n(-)"]
    x = np.arange(len(arms_order))
    w = 0.20
    g_series = [
        ("single_full", "Single-tmpl (T1)", "#c62828"),
        ("multi_invocab", "Multi invocab", "#ef6c00"),
        ("multi_full", "Multi full (raw)", "#00796b"),
        ("multi_full_l2", "Multi full (L2)", "#1565c0"),
    ]
    for ax, pname, title in (
        (ax1, "U1_animals", "A  Unseen U1_animals Gate Firing (n=64)"),
        (ax2, "U2_prose_foods", "B  Unseen U2_prose_foods Gate Firing (n=64)"),
    ):
        gt = panels_out[pname]["gate_table"]
        for idx, (gk, lbl, col) in enumerate(g_series):
            vals = [100.0 * gt[a][gk]["fire_rate"] for a in arms_order]
            ax.bar(x + (idx - 1.5) * w, vals, w, color=col, label=lbl)
        ax.set_xticks(x)
        ax.set_xticklabels(arm_lbls, fontsize=8.5)
        ax.set_ylabel("Zero-shot gate firing rate (%)")
        ax.set_ylim(0, 115)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=8.0, loc="upper right")

    # Panel C: Full Zero-Shot 2-Dial inf_mis gains (pp) with 95% CI
    p_order = ["U1_animals", "U2_prose_foods"]
    p_lbls = ["U1_animals\n(Ledger / Animals)", "U2_prose_foods\n(Prose / Foods)"]
    x3 = np.arange(len(p_order))
    c_series = [
        ("single_full_10", "Single-tmpl (b=1.0)", "#c62828"),
        ("multi_full_10", "Multi raw (b=1.0)", "#00796b"),
        ("multi_full_15", "Multi raw (b=1.5)", "#004d40"),
        ("multi_full_l2_10", "Multi L2 (b=1.0)", "#1565c0"),
        ("multi_full_l2_15", "Multi L2 (b=1.5)", "#0d47a1"),
        ("multi_full_noise", "Noise sham", "#9e9e9e"),
    ]
    w3 = 0.13
    for idx, (ck, lbl, col) in enumerate(c_series):
        means = [panels_out[p]["controllers"][ck]["arms"]["inf_mis"]["delta_pp"] for p in p_order]
        lo_err = [means[k] - panels_out[p]["controllers"][ck]["arms"]["inf_mis"]["ci_pp"][0] for k, p in enumerate(p_order)]
        hi_err = [panels_out[p]["controllers"][ck]["arms"]["inf_mis"]["ci_pp"][1] - means[k] for k, p in enumerate(p_order)]
        ax3.bar(
            x3 + (idx - 2.5) * w3, means, w3, color=col, label=lbl,
            yerr=[lo_err, hi_err], capsize=2.5, error_kw={"linewidth": 0.9},
        )
    ax3.axhline(0, color="#263238", linewidth=0.9)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(p_lbls, fontsize=9.0)
    ax3.set_ylabel("Zero-shot inf_mis gain (pp, 95% CI)")
    ax3.set_title("C  Full Zero-Shot 2-Dial Transfer (0 re-tuning)", loc="left", fontweight="bold", fontsize=10.5)
    ax3.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    freeze(ROOT / "report.json", report)
    files = (
        "plan.json", "prompts.json", "raw/runtime.json", "raw/scores.jsonl",
        "raw/batch-audit.json", "raw/dials-29f.npz", "raw/dials-29f-meta.json",
        "raw/eval-states.npz", "raw/eval-keys.json",
        "multigate-results.csv", "report.json",
    )
    (ROOT / "SHA256SUMS").write_text("".join(f"{digest(ROOT / f)}  {f}\n" for f in files), encoding="ascii")
    sha_digest = verify_sums(ROOT)

    print(f"=== 29F ({rt['gpu']}, parity={parity['choice_matches']}/48, max_delta={parity['maximum_delta']:.4f}, "
          f"sham={audit['sham_checks']}/{len(plan['unseen_panels'])}, SHA256SUMS={sha_digest}) ===")
    print("Lock v_B14 cosines:", meta_29f["v_cos"])
    for pname in plan["unseen_panels"]:
        po = panels_out[pname]
        print(f"\n--- Unseen Panel: {pname} ---")
        for a in plan["arms"]:
            gd = po["gate_table"][a]
            sel = po["selector_acc"][a]
            g_str = " | ".join(f"{k}={100*gd[k]['fire_rate']:5.1f}%" for k in gate_order)
            print(f"  {a:14s}: {g_str} | sel={100*sel['sel_multi']:5.1f}% sel_l2={100*sel['sel_multi_l2']:5.1f}%")
        for ck, cv in po["controllers"].items():
            im = cv["arms"]["inf_mis"]
            print(
                f"  [{ck:20s}] inf_mis {100*im['native_acc']:5.1f}%->{100*im['new_acc']:5.1f}% "
                f"({im['delta_pp']:+5.1f} pp, CI [{im['ci_pp'][0]:+5.1f},{im['ci_pp'][1]:+5.1f}], p={im['p']:.4f}) | "
                f"worst_other={cv['worst_other_pp']:+5.1f} | "
                f"fp(noa/iv/wc)={100*cv['noa_fp']:4.1f}/{100*cv['unm_invocab_fp']:4.1f}/{100*cv['unm_wrong_code_fp']:4.1f}% | "
                f"PASS={cv['passed_strict']}"
            )


if __name__ == "__main__":
    analyze()
