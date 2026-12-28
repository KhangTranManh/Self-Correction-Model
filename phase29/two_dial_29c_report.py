"""Stage 29C analysis: relational mismatch (confound-free POOL6 + wrong-code binding)
and OOD generalization (paraphrase + non-color shapes domain)."""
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
from .two_dial_29c import ROOT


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
    check(parity["choice_matches"] == 48 and audit["sham_checks"] == 3, f"integrity failed: {parity} {audit}")
    for fname, key in (("dials-29c.npz", "dials_29c"), ("dials-29c-meta.json", "dials_29c_meta"), ("eval-states.npz", "eval_states")):
        check(digest(ROOT / "raw" / fname) == audit[key], fname)

    prompts = read(ROOT / "prompts.json")
    meta_29c = read(ROOT / "raw/dials-29c-meta.json")
    tau_29b_std = float(plan["frozen_29b_meta"]["gate_std"]["tau"])
    tau_29b_str = float(plan["frozen_29b_meta"]["gate_strict"]["tau"])

    panels_out = {}
    csv_rows = []

    for pname in plan["panels"]:
        c_groups = [g for g in plan["groups"][n_par:] if g["panel"] == pname and g["role"] == "confirmatory"]
        c_recs = [r for r in raw[n_par:] if r["panel"] == pname and r["role"] == "confirmatory"]
        n_conf = len(c_groups)
        check(n_conf == plan["confirmatory_cases_per_panel"] == 64, f"64 conf cases for {pname}")
        arms = list(c_groups[0]["arm_names"])

        # Gate firing & selector accuracy table
        gate_names = ["29b_std", "29b_strict"] + [f"loc_{gn}" for gn in meta_29c[pname]["gates"]]
        gate_table = {}
        sel_table = {}
        for a in arms:
            gate_table[a] = {}
            s29b_ok, sloc_ok = [], []
            for g, r in zip(c_groups, c_recs):
                ar = r["arms"][a]
                s29b_ok.append(int((ar["sel_29b"] > 0.0) == bool(g["trusted_is_first"])))
                sloc_ok.append(int((ar["sel_loc"] > 0.0) == bool(g["trusted_is_first"])))
            sel_table[a] = dict(sel_29b=float(np.mean(s29b_ok)), sel_loc=float(np.mean(sloc_ok)))

            for gname in gate_names:
                if gname == "29b_std":
                    vals = [r["arms"][a]["gate_29b_std"] for r in c_recs]
                    tau = tau_29b_std
                elif gname == "29b_strict":
                    vals = [r["arms"][a]["gate_29b_strict"] for r in c_recs]
                    tau = tau_29b_str
                else:
                    gn = gname[4:]
                    vals = [r["arms"][a]["gates_loc"][gn] for r in c_recs]
                    tau = float(meta_29c[pname]["gates"][gn]["tau"])
                arr = np.array(vals, dtype=np.float64)
                fired = int((arr > tau).sum())
                gate_table[a][gname] = dict(fired=fired, fire_rate=float(fired / n_conf), mean=float(arr.mean()), n=n_conf)

        # Extra confound diagnostic on rel_pool6: how did frozen 29B gate_strict behave on
        # inf_mis when obs_color is in original 4 colors vs {orange, purple}?
        confound_diag = None
        if pname == "rel_pool6":
            orig4 = [r["arms"]["inf_mis"]["gate_29b_strict"] > tau_29b_str for g, r in zip(c_groups, c_recs) if g["obs_in_29b_orig4"] == 1]
            ext2 = [r["arms"]["inf_mis"]["gate_29b_strict"] > tau_29b_str for g, r in zip(c_groups, c_recs) if g["obs_in_29b_orig4"] == 0]
            unm_orig4 = [r["arms"]["unm_invocab"]["gate_29b_strict"] > tau_29b_str for g, r in zip(c_groups, c_recs) if g["unm_in_29b_orig4"] == 1]
            unm_ext2 = [r["arms"]["unm_invocab"]["gate_29b_strict"] > tau_29b_str for g, r in zip(c_groups, c_recs) if g["unm_in_29b_orig4"] == 0]
            confound_diag = dict(
                inf_mis_orig4_fire=dict(fired=int(sum(orig4)), n=len(orig4), rate=float(np.mean(orig4)) if orig4 else 0.0),
                inf_mis_orange_purple_fire=dict(fired=int(sum(ext2)), n=len(ext2), rate=float(np.mean(ext2)) if ext2 else 0.0),
                unm_invocab_orig4_fire=dict(fired=int(sum(unm_orig4)), n=len(unm_orig4), rate=float(np.mean(unm_orig4)) if unm_orig4 else 0.0),
                unm_invocab_orange_purple_fire=dict(fired=int(sum(unm_ext2)), n=len(unm_ext2), rate=float(np.mean(unm_ext2)) if unm_ext2 else 0.0),
            )

        # Controllers:
        tau_inv = float(meta_29c[pname]["gates"]["invocab"]["tau"])
        tau_std_loc = float(meta_29c[pname]["gates"]["std"]["tau"])
        ctrl_specs = [
            ("zs_29b_ungated", lambda ar: True, "steer_29b_zs"),
            ("zs_29b_gated_std", lambda ar: ar["gate_29b_std"] > tau_29b_std, "steer_29b_zs"),
            ("zs_29b_vec_loc_gate_sel", lambda ar: ar["gates_loc"]["invocab"] > tau_inv, "steer_29b_locsel"),
            ("loc_ungated", lambda ar: True, "steer_loc_10"),
            ("loc_gated_std", lambda ar: ar["gates_loc"]["std"] > tau_std_loc, "steer_loc_10"),
            ("loc_gated_invocab", lambda ar: ar["gates_loc"]["invocab"] > tau_inv, "steer_loc_10"),
            ("loc_gated_noise", lambda ar: ar["gates_loc"]["invocab"] > tau_inv, "steer_noise"),
        ]
        if pname == "rel_pool6":
            tau_full = float(meta_29c[pname]["gates"]["full"]["tau"])
            ctrl_specs.append(("loc_gated_full", lambda ar: ar["gates_loc"]["full"] > tau_full, "steer_loc_10"))

        ctrls = {}
        for cname, gfn, akey in ctrl_specs:
            res = _eval_controller(c_groups, c_recs, prompts, gfn, akey, arms, n_conf)
            pres_arms = [a for a in arms if a != "inf_mis"]
            worst_pres = min(res[a]["delta_pp"] for a in pres_arms)
            noa_fp = res["noa_mis"]["fire_rate"]
            unm_fp = res["unm_invocab"]["fire_rate"]
            passed = bool(
                res["inf_mis"]["ci_pp"][0] > 0.0
                and res["inf_mis"]["p"] < 0.05
                and worst_pres >= -2.0
                and noa_fp <= 0.05
                and unm_fp <= 0.05
            )
            ctrls[cname] = dict(arms=res, worst_other_pp=float(worst_pres), noa_fp=noa_fp, unm_fp=unm_fp, passed_strict=passed)
            for a in arms:
                st = res[a]
                csv_rows.append(dict(
                    panel=pname, controller=cname, arm=a,
                    native_acc=st["native_acc"], new_acc=st["new_acc"], delta_pp=st["delta_pp"],
                    ci_lo=st["ci_pp"][0], ci_hi=st["ci_pp"][1], p=st["p"],
                    helped=st["helped"], harmed=st["harmed"], fire_rate=st["fire_rate"],
                ))

        panels_out[pname] = dict(
            lock_meta=meta_29c[pname],
            gate_table=gate_table,
            selector_acc=sel_table,
            confound_diag=confound_diag,
            controllers=ctrls,
        )

    report = dict(
        stage="29C relational mismatch and OOD generalization",
        runtime=rt,
        parity=parity,
        audit=audit,
        panels=panels_out,
    )
    write_csv(ROOT / "generalization-results.csv", csv_rows)

    # Generate 2-panel summary figure
    fig_dir = Path("phase29/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / "phase29c-generalization.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))

    # Panel A: Gate firing rates on confound-free rel_pool6
    rp_arms = ["inf_mis", "inf_val", "noa_mis", "sta_mis", "unm_invocab", "unm_wrong_code"]
    rp_lbls = ["inf_mis", "inf_val", "noa_mis", "sta_mis", "unm_invocab\n(same POOL6)", "unm_wrong\ncode"]
    x = np.arange(len(rp_arms))
    w = 0.25
    gt = panels_out["rel_pool6"]["gate_table"]
    ax1.bar(x - w, [100 * gt[a]["loc_std"]["fire_rate"] for a in rp_arms], w, color="#c88a1e", label="loc_std (no unm)")
    ax1.bar(x, [100 * gt[a]["loc_invocab"]["fire_rate"] for a in rp_arms], w, color="#00796b", label="loc_invocab (confound-free)")
    ax1.bar(x + w, [100 * gt[a]["loc_full"]["fire_rate"] for a in rp_arms], w, color="#1565c0", label="loc_full (+wrong_code)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(rp_lbls, fontsize=8.5)
    ax1.set_ylabel("Gate firing rate (%)")
    ax1.set_ylim(0, 114)
    ax1.set_title("A  Confound-free Gate at B12 (POOL6, n=64)", loc="left", fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: inf_mis gain across 3 panels (zero-shot 29B vs 29B vec+loc sel vs local 2-dial vs noise)
    p_order = ["rel_pool6", "para", "domain"]
    p_lbls = ["POOL6\n(same wording)", "Paraphrase\n(new wording)", "Shapes\n(new domain)"]
    x2 = np.arange(len(p_order))
    w2 = 0.19
    series = [
        ("zs_29b_gated_std", "Zero-shot 29B (no refit)", "#c88a1e"),
        ("zs_29b_vec_loc_gate_sel", "Frozen v_B14 + local B12", "#1565c0"),
        ("loc_gated_invocab", "Refitted 2-Dial (B12×B14)", "#00796b"),
        ("loc_gated_noise", "Orthogonal noise sham", "#9e9e9e"),
    ]
    for idx, (ck, lbl, col) in enumerate(series):
        vals = [panels_out[p]["controllers"][ck]["arms"]["inf_mis"]["delta_pp"] for p in p_order]
        ax2.bar(x2 + (idx - 1.5) * w2, vals, w2, color=col, label=lbl)
    ax2.axhline(0, color="#263238", linewidth=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(p_lbls, fontsize=9)
    ax2.set_ylabel("inf_mis accuracy gain (pp)")
    ax2.set_title("B  B14 steering transfer across OOD shifts (n=64)", loc="left", fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.2, loc="upper right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    freeze(ROOT / "report.json", report)
    files = ("plan.json", "prompts.json", "raw/runtime.json", "raw/scores.jsonl",
             "raw/batch-audit.json", "raw/dials-29c.npz", "raw/dials-29c-meta.json",
             "raw/eval-states.npz", "raw/eval-keys.json",
             "generalization-results.csv", "report.json")
    (ROOT / "SHA256SUMS").write_text("".join(f"{digest(ROOT / f)}  {f}\n" for f in files), encoding="ascii")
    verify_sums(ROOT)

    print(f"=== 29C ({rt['gpu']}, parity={parity['choice_matches']}/48, max_delta={parity['maximum_delta']:.4f}) ===")
    for pname in plan["panels"]:
        po = panels_out[pname]
        print(f"\n--- Panel: {pname} (cos(v_B14, 29B) = {po['lock_meta']['cos_v_b14_with_29b']:+.3f}) ---")
        if po["confound_diag"]:
            cd = po["confound_diag"]
            print("  [29B gate_strict confound check on rel_pool6]:",
                  f"inf_mis orig4={cd['inf_mis_orig4_fire']['fired']}/{cd['inf_mis_orig4_fire']['n']}",
                  f"vs orange/purple={cd['inf_mis_orange_purple_fire']['fired']}/{cd['inf_mis_orange_purple_fire']['n']} |",
                  f"unm orig4={cd['unm_invocab_orig4_fire']['fired']}/{cd['unm_invocab_orig4_fire']['n']}",
                  f"vs orange/purple={cd['unm_invocab_orange_purple_fire']['fired']}/{cd['unm_invocab_orange_purple_fire']['n']}")
        for a, gd in po["gate_table"].items():
            sel = po["selector_acc"][a]
            g_str = " | ".join(f"{k}={100*v['fire_rate']:5.1f}%" for k, v in gd.items())
            print(f"  {a:14s}: {g_str} | sel29b={100*sel['sel_29b']:5.1f}% sel_loc={100*sel['sel_loc']:5.1f}%")
        for ck, cv in po["controllers"].items():
            im = cv["arms"]["inf_mis"]
            print(f"  [{ck:24s}] inf_mis {100*im['native_acc']:5.1f}%->{100*im['new_acc']:5.1f}% "
                  f"({im['delta_pp']:+5.1f} pp, CI [{im['ci_pp'][0]:+5.1f},{im['ci_pp'][1]:+5.1f}], p={im['p']:.4f}) | "
                  f"worst_other={cv['worst_other_pp']:+5.1f} | noa_fp={100*cv['noa_fp']:4.1f}% unm_fp={100*cv['unm_fp']:4.1f}% | "
                  f"PASS={cv['passed_strict']}")


if __name__ == "__main__":
    analyze()
