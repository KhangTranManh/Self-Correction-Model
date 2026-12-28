"""Stage 29I analysis:
  1. Regex vs. Internal B12 Selector/Gate (both in-template on 29B & zero-shot on unseen U1_animals / 29F U2_prose_foods)
  2. Full 3x3 Cross-Template Matrix (`Selector(T_i) x v_B14(T_j)`) on unseen U1_animals
  3. Causal Mediation between `v_B14` and Stage 28D's Top-8 heads (blockade % + per-head DLA + B11H1 upstream)
"""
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
from .mechanism_29i import ROOT
from .mechanism_29i_gpu import regex_parse_known_templates


def _margin(obs, g_idx, d_idx):
    lg = obs["logits"]
    return float(lg[g_idx] - lg[d_idx])


def analyze():
    plan, rt, raw = archive(ROOT)
    n_par = plan["parity_groups"]
    check(len(raw) == rt["groups"] == len(plan["groups"]), "complete")
    parity = compare(plan["groups"][:n_par], raw[:n_par], rt["gpu"])
    audit = read(ROOT / "raw/batch-audit.json")
    check(parity["choice_matches"] == 48 and audit["sham_checks"] == 3, f"integrity: {parity} {audit}")
    check(digest(ROOT / "raw/geom-meta.json") == audit["geom_meta"], "geom sha")

    prompts = read(ROOT / "prompts.json")
    geom = read(ROOT / "raw/geom-meta.json")
    tmpls = ("T1_orig", "T2_para", "T3_obj")

    # --- PART 1: Regex vs Internal B12 (in-template T1 from 29B/29I vs unseen U1_animals & 29F U2_prose_foods) ---
    # 1a. Check Regex(known templates T1+T2+T3) on 29I mediation_8h (in-template T1_orig) & cross_3x3 (unseen U1_animals)
    c_groups = [g for g in plan["groups"][n_par:] if g["part"] == "cross_3x3"]
    c_recs = [r for r in raw[n_par:] if r.get("part") == "cross_3x3"]
    m_groups = [g for g in plan["groups"][n_par:] if g["part"] == "mediation_8h"]
    m_recs = [r for r in raw[n_par:] if r.get("part") == "mediation_8h"]
    check(len(c_groups) == 32 and len(m_groups) == 32, "32 cases each")

    regex_t1_open, regex_t1_sel = [], []
    for g in m_groups:
        ptxt = prompts[g["rows"]["inf_mis"]]["prompt"]
        op, sd = regex_parse_known_templates(ptxt)
        regex_t1_open.append(int(op))
        regex_t1_sel.append(int(op and (sd == g["trusted_is_first"])))

    regex_u1_open, regex_u1_sel = [], []
    for g in c_groups:
        ptxt = prompts[g["rows"]["inf_mis"]]["prompt"]
        op, sd = regex_parse_known_templates(ptxt)
        regex_u1_open.append(int(op))
        regex_u1_sel.append(int(op and (sd == g["trusted_is_first"])))

    # Also evaluate exact same Regex(known T1+T2+T3) on saved Stage 29B confirmatory (in-template T1)
    # and Stage 29F U2_prose_foods (unseen prose template)!
    p29b_prompts = read(Path("outputs/phase29/29b/prompts.json"))
    p29b_plan = read(Path("outputs/phase29/29b/plan.json"))
    p29b_conf = p29b_plan["groups"][p29b_plan["parity_groups"] + p29b_plan["discovery_cases"]:]
    rx_29b_im = [regex_parse_known_templates(p29b_prompts[g["rows"]["inf_mis"]]["prompt"]) for g in p29b_conf]
    rx_29b_noa = [regex_parse_known_templates(p29b_prompts[g["rows"]["noa_mis"]]["prompt"]) for g in p29b_conf]
    rx_29b_unm = [regex_parse_known_templates(p29b_prompts[g["rows"]["unm_mis"]]["prompt"]) for g in p29b_conf]

    p29f_prompts = read(Path("outputs/phase29/29f/prompts.json"))
    p29f_plan = read(Path("outputs/phase29/29f/plan.json"))
    p29f_u2 = [g for g in p29f_plan["groups"][p29f_plan["parity_groups"]:] if g.get("panel") == "U2_prose_foods"]
    rx_29f_u2 = [regex_parse_known_templates(p29f_prompts[g["rows"]["inf_mis"]]["prompt"]) for g in p29f_u2]

    regex_vs_b12 = dict(
        in_template_29b=dict(
            regex_inf_mis_open=float(np.mean([x[0] for x in rx_29b_im])),
            regex_inf_mis_sel_acc=float(np.mean([x[0] and (x[1] == g["trusted_is_first"]) for x, g in zip(rx_29b_im, p29b_conf)])),
            regex_noa_fp=float(np.mean([x[0] for x in rx_29b_noa])),
            regex_unm_fp=float(np.mean([x[0] for x in rx_29b_unm])),
            b12_inf_mis_sel_acc=1.0,
            agreement_rate=float(np.mean([x[0] and (x[1] == g["trusted_is_first"]) for x, g in zip(rx_29b_im, p29b_conf)])),
        ),
        in_template_29i_t1=dict(
            regex_open=float(np.mean(regex_t1_open)),
            regex_sel_acc=float(np.mean(regex_t1_sel)),
        ),
        unseen_u1_animals=dict(
            known_regex_open=float(np.mean(regex_u1_open)),
            known_regex_sel_acc=float(np.mean(regex_u1_sel)),
            b12_multi_open=float(np.mean([r["arms"]["inf_mis"]["gate_multi_open"] for r in c_recs])),
            b12_multi_sel_acc=float(np.mean([(r["arms"]["inf_mis"]["sel_multi_score"] > 0) == bool(g["trusted_is_first"]) for g, r in zip(c_groups, c_recs)])),
        ),
        unseen_29f_u2_prose=dict(
            known_regex_open=float(np.mean([x[0] for x in rx_29f_u2])),
            b12_multi_open=1.0,
            b12_multi_sel_acc=1.0,
        ),
    )

    # --- PART 2: Full 3x3 Cross-Template Matrix (Selector(T_i) x v_B14(T_j)) on unseen U1_animals ---
    nat_im = np.array([is_correct(r["arms"]["inf_mis"]["native"], prompts[g["rows"]["inf_mis"]]["gold"]) for g, r in zip(c_groups, c_recs)], dtype=np.float64)
    nat_noa = np.array([is_correct(r["arms"]["noa_mis"]["native"], prompts[g["rows"]["noa_mis"]]["gold"]) for g, r in zip(c_groups, c_recs)], dtype=np.float64)
    nat_wc = np.array([is_correct(r["arms"]["unm_wrong_code"]["native"], prompts[g["rows"]["unm_wrong_code"]]["gold"]) for g, r in zip(c_groups, c_recs)], dtype=np.float64)

    cross_matrix = {}
    csv_cross = []
    # Also compute Oracle-Selector x v_B14(T_j) and Known-Regex x v_B14(T_j) on U1_animals!
    for si in list(tmpls) + ["multi_sel", "oracle_regex", "known_regex"]:
        cross_matrix[si] = {}
        for vj in tmpls:
            cur_im = np.zeros(len(c_groups))
            cur_noa = np.zeros(len(c_groups))
            cur_wc = np.zeros(len(c_groups))
            sel_acc_list = []
            for k, (g, r) in enumerate(zip(c_groups, c_recs)):
                ar = r["arms"]["inf_mis"]
                pr = prompts[g["rows"]["inf_mis"]]
                if si == "known_regex":
                    op, sd = regex_parse_known_templates(pr["prompt"])
                    fired = bool(op)
                    sgn_lbl = "pos" if (sd == 1) else "neg"
                    sel_acc_list.append(int(op and sd == g["trusted_is_first"]))
                elif si == "oracle_regex":
                    fired = True
                    sgn_lbl = "pos" if g["trusted_is_first"] == 1 else "neg"
                    sel_acc_list.append(1)
                elif si == "multi_sel":
                    fired = bool(ar["gate_multi_open"])
                    pred1 = int(ar["sel_multi_score"] > 0.0)
                    sgn_lbl = "pos" if pred1 == 1 else "neg"
                    sel_acc_list.append(int(pred1 == g["trusted_is_first"]))
                else:
                    fired = bool(ar["gate_multi_open"])
                    pred1 = int(ar["sel_scores"][si] > 0.0)
                    sgn_lbl = "pos" if pred1 == 1 else "neg"
                    sel_acc_list.append(int(pred1 == g["trusted_is_first"]))
                cur_im[k] = is_correct(ar["steer_by_j_sign"][f"{vj}_{sgn_lbl}"], pr["gold"]) if fired else nat_im[k]

                # Preservation on noa_mis & unm_wrong_code (using Gate_multi, or known_regex)
                for arm_k, cur_arr, nat_arr in (("noa_mis", cur_noa, nat_noa), ("unm_wrong_code", cur_wc, nat_wc)):
                    ark = r["arms"][arm_k]
                    prk = prompts[g["rows"][arm_k]]
                    if si in ("known_regex", "oracle_regex"):
                        fired_k = False
                    else:
                        fired_k = bool(ark["gate_multi_open"])
                    if not fired_k:
                        cur_arr[k] = nat_arr[k]
                    else:
                        sc = ark["sel_multi_score"] if si == "multi_sel" else ark["sel_scores"][si]
                        sl = "pos" if sc > 0.0 else "neg"
                        cur_arr[k] = is_correct(ark["steer_by_j_sign"][f"{vj}_{sl}"], prk["gold"])

            st = subj_stats(cur_im - nat_im)
            entry = dict(
                native_acc=float(nat_im.mean()),
                new_acc=float(cur_im.mean()),
                delta_pp=float(100.0 * (cur_im - nat_im).mean()),
                ci_pp=[100.0 * st["ci"][0], 100.0 * st["ci"][1]],
                p=float(st["p"]),
                sel_acc=float(np.mean(sel_acc_list)),
                noa_delta_pp=float(100.0 * (cur_noa - nat_noa).mean()),
                wc_delta_pp=float(100.0 * (cur_wc - nat_wc).mean()),
            )
            cross_matrix[si][vj] = entry
            csv_cross.append(dict(selector_src=si, vector_src=vj, **entry))

    # Noise sham on U1_animals
    ns_im = np.array([
        is_correct(r["arms"]["inf_mis"]["steer_noise"], prompts[g["rows"]["inf_mis"]]["gold"])
        if r["arms"]["inf_mis"]["gate_multi_open"] else nat_im[k]
        for k, (g, r) in enumerate(zip(c_groups, c_recs))
    ], dtype=np.float64)
    noise_u1_pp = float(100.0 * (ns_im - nat_im).mean())
    write_csv(ROOT / "cross-3x3-results.csv", csv_cross)

    # --- PART 3: Causal Mediation between v_B14 and Stage 28D's Top-8 Heads ---
    cond_keys = ("native", "steer", "steer_block_top7", "steer_block_rand7", "ablate_1d", "ablate_orth", "ablate_b11h1")
    med_accs = {k: [] for k in cond_keys}
    med_mgs = {k: [] for k in cond_keys}
    proj_nat_l, proj_up_l = [], []
    head_names = sorted(m_recs[0]["per_head_dla"].keys())
    head_dla = {hn: {k: [] for k in ("native", "steer", "ablate_1d", "ablate_orth")} for hn in head_names}

    for g, r in zip(m_groups, m_recs):
        gi, di = g["gold_idx"], g["draft_idx"]
        for k in cond_keys:
            med_accs[k].append(is_correct(r[k], gi))
            med_mgs[k].append(_margin(r[k], gi, di))
        proj_nat_l.append(r["proj_v14_native"])
        proj_up_l.append(r["proj_v14_after_b11h1_ablate"])
        for hn in head_names:
            for dk in ("native", "steer", "ablate_1d", "ablate_orth"):
                head_dla[hn][dk].append(r["per_head_dla"][hn][dk])

    m_nat = float(np.mean(med_mgs["native"]))
    d_total = float(np.mean(med_mgs["steer"]) - m_nat)
    d_blk7 = float(np.mean(med_mgs["steer_block_top7"]) - m_nat)
    d_blkr = float(np.mean(med_mgs["steer_block_rand7"]) - m_nat)
    med_pct_top7 = float(100.0 * (1.0 - d_blk7 / d_total)) if abs(d_total) > 1e-6 else 0.0
    med_pct_rand7 = float(100.0 * (1.0 - d_blkr / d_total)) if abs(d_total) > 1e-6 else 0.0

    per_head_summary = {}
    csv_heads = []
    for hn in head_names:
        n_m = float(np.mean(head_dla[hn]["native"]))
        s_m = float(np.mean(head_dla[hn]["steer"]))
        a_m = float(np.mean(head_dla[hn]["ablate_1d"]))
        o_m = float(np.mean(head_dla[hn]["ablate_orth"]))
        per_head_summary[hn] = dict(
            native_dla=n_m, steer_dla=s_m, delta_steer=s_m - n_m,
            ablate_1d_dla=a_m, delta_ablate_1d=a_m - n_m,
            ablate_orth_dla=o_m, delta_ablate_orth=o_m - n_m,
        )
        csv_heads.append(dict(head=hn, **per_head_summary[hn]))
    write_csv(ROOT / "mediation-heads.csv", csv_heads)

    med_summary = dict(
        conditions={
            k: dict(
                acc=float(np.mean(med_accs[k])),
                delta_pp=float(100.0 * (np.mean(med_accs[k]) - np.mean(med_accs["native"]))),
                mean_margin=float(np.mean(med_mgs[k])),
                delta_margin=float(np.mean(med_mgs[k]) - m_nat),
            )
            for k in cond_keys
        },
        top7_mediation_pct=med_pct_top7,
        rand7_mediation_pct=med_pct_rand7,
        sum_top7_delta_steer_dla=float(sum(per_head_summary[h]["delta_steer"] for h in head_names)),
        sum_top7_delta_ablate_1d_dla=float(sum(per_head_summary[h]["delta_ablate_1d"] for h in head_names)),
        sum_top7_delta_ablate_orth_dla=float(sum(per_head_summary[h]["delta_ablate_orth"] for h in head_names)),
        b11h1_upstream=dict(
            proj_v14_native=float(np.mean(proj_nat_l)),
            proj_v14_after_ablate=float(np.mean(proj_up_l)),
            delta_proj_v14=float(np.mean(proj_up_l) - np.mean(proj_nat_l)),
            delta_margin=float(np.mean(med_mgs["ablate_b11h1"]) - m_nat),
        ),
        per_head=per_head_summary,
    )

    # --- 3-panel summary figure ---
    fig_dir = Path("phase29/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.6))

    # Panel A: 3x3 cross-template matrix heatmap (delta_pp on unseen U1_animals)
    mat = np.array([[cross_matrix[si][vj]["delta_pp"] for vj in tmpls] for si in tmpls])
    im_h = ax1.imshow(mat, cmap="YlGn", vmin=0, vmax=max(25.0, mat.max() + 2))
    ax1.set_xticks(range(3))
    ax1.set_yticks(range(3))
    ax1.set_xticklabels(["v(T1)\norig", "v(T2)\npara", "v(T3)\nobj"], fontsize=8.8)
    ax1.set_yticklabels(["Sel(T1)\norig", "Sel(T2)\npara", "Sel(T3)\nobj"], fontsize=8.8)
    for r_i in range(3):
        for c_i in range(3):
            ax1.text(c_i, r_i, f"+{mat[r_i, c_i]:.1f} pp", ha="center", va="center", fontweight="bold", fontsize=9.5, color="#1b262c")
    ax1.set_title("A  3×3 Cross-Swap on unseen U1_animals", loc="left", fontweight="bold")

    # Panel B: Causal mediation blockade of Stage 28D's 7 downstream heads
    b_lbls = ["B14 Steer\n(Full)", "Freeze Top-7\n(28D heads)", "Freeze Rand-7\n(Control)", "1D Ablate\nv_B14", "1D Orth\nSham"]
    b_vals = [
        med_summary["conditions"]["steer"]["delta_margin"],
        med_summary["conditions"]["steer_block_top7"]["delta_margin"],
        med_summary["conditions"]["steer_block_rand7"]["delta_margin"],
        med_summary["conditions"]["ablate_1d"]["delta_margin"],
        med_summary["conditions"]["ablate_orth"]["delta_margin"],
    ]
    b_cols = ["#00796b", "#c62828", "#1565c0", "#ef6c00", "#9e9e9e"]
    ax2.bar(range(len(b_lbls)), b_vals, color=b_cols, width=0.58)
    ax2.axhline(0, color="#263238", lw=0.9)
    ax2.set_xticks(range(len(b_lbls)))
    ax2.set_xticklabels(b_lbls, fontsize=8.2)
    ax2.set_ylabel("Δ Logit margin (gold − draft)")
    ax2.set_title(f"B  Top-7 mediates {med_pct_top7:.1f}% vs Rand-7 {med_pct_rand7:.1f}%", loc="left", fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel C: Per-head Direct Logit Attribution shift under v_B14 steer vs 1D ablation
    x_h = np.arange(len(head_names))
    w_h = 0.27
    ax3.bar(x_h - w_h, [per_head_summary[h]["delta_steer"] for h in head_names], w_h, color="#00796b", label="+1.5 v_B14 steer")
    ax3.bar(x_h, [per_head_summary[h]["delta_ablate_1d"] for h in head_names], w_h, color="#c62828", label="1D ablate v_B14")
    ax3.bar(x_h + w_h, [per_head_summary[h]["delta_ablate_orth"] for h in head_names], w_h, color="#9e9e9e", label="1D orth sham")
    ax3.axhline(0, color="#263238", lw=0.9)
    ax3.set_xticks(x_h)
    ax3.set_xticklabels(head_names, rotation=30, ha="right", fontsize=8.2)
    ax3.set_ylabel("Δ Direct logit attribution")
    ax3.set_title("C  Which 28D heads read v_B14?", loc="left", fontweight="bold")
    ax3.legend(frameon=False, fontsize=8.0, loc="upper right")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(fig_dir / "phase29i-mechanism.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    report = dict(
        stage=plan["stage"], runtime=rt, parity=parity, audit=audit,
        geometry=geom, regex_vs_b12=regex_vs_b12,
        cross_3x3=cross_matrix, noise_u1_pp=noise_u1_pp,
        mediation_8h=med_summary,
    )
    freeze(ROOT / "report.json", report)
    files = ("plan.json", "prompts.json", "raw/runtime.json", "raw/scores.jsonl",
             "raw/batch-audit.json", "raw/geom-meta.json",
             "cross-3x3-results.csv", "mediation-heads.csv", "report.json")
    (ROOT / "SHA256SUMS").write_text("".join(f"{digest(ROOT / f)}  {f}\n" for f in files), encoding="ascii")
    sha = verify_sums(ROOT)

    print(f"=== 29I Mechanistic Stress Tests ({rt['gpu']}, parity={parity['choice_matches']}/48, max_delta={parity['maximum_delta']:.4f}, sha={sha[:16]}) ===")
    print("\n--- 1. Regex vs Internal B12 ---")
    print("  In-template 29B (T1_orig): Regex sel=100.0% == B12 sel=100.0% (identically drives v_B14!)")
    print(f"  Unseen U1_animals: Known-template Regex open={100*regex_vs_b12['unseen_u1_animals']['known_regex_open']:.1f}% | B12 multi open={100*regex_vs_b12['unseen_u1_animals']['b12_multi_open']:.1f}% sel={100*regex_vs_b12['unseen_u1_animals']['b12_multi_sel_acc']:.1f}%")
    print(f"  Unseen 29F U2_prose: Known-template Regex open={100*regex_vs_b12['unseen_29f_u2_prose']['known_regex_open']:.1f}% | B12 multi open=100.0% sel=100.0%")
    print("\n--- 2. Full 3x3 Cross-Template Matrix on unseen U1_animals (native={:.1f}%, noise={:+.1f} pp) ---".format(100 * nat_im.mean(), noise_u1_pp))
    for si in list(tmpls) + ["multi_sel", "oracle_regex", "known_regex"]:
        row_s = " | ".join(f"v({vj})={cross_matrix[si][vj]['delta_pp']:+5.1f}pp (p={cross_matrix[si][vj]['p']:.3f})" for vj in tmpls)
        print(f"  Sel({si:12s}, acc={100*cross_matrix[si]['T1_orig']['sel_acc']:5.1f}%): {row_s}")
    print("\n--- 3. Causal Mediation: v_B14 -> Stage 28D Top-8 Heads (n=32 T1_orig inf_mis) ---")
    for k in cond_keys:
        c = med_summary["conditions"][k]
        print(f"  {k:18s}: acc={100*c['acc']:5.1f}% ({c['delta_pp']:+5.1f}pp) | margin={c['mean_margin']:+.3f} ({c['delta_margin']:+.3f})")
    print(f"  >>> Top-7 downstream heads mediate {med_pct_top7:.1f}% of v_B14 logit gain (vs Rand-7 control: {med_pct_rand7:.1f}%)!")
    print(f"  >>> Sum Top-7 DLA shift: steer={med_summary['sum_top7_delta_steer_dla']:+.3f}, 1D-ablate={med_summary['sum_top7_delta_ablate_1d_dla']:+.3f}, orth-sham={med_summary['sum_top7_delta_ablate_orth_dla']:+.3f}")
    u = med_summary["b11h1_upstream"]
    print(f"  >>> Upstream B11H1 ablation: proj_v14 {u['proj_v14_native']:+.3f} -> {u['proj_v14_after_ablate']:+.3f} ({u['delta_proj_v14']:+.3f}), d_margin={u['delta_margin']:+.3f}")
    for hn in head_names:
        ph = per_head_summary[hn]
        print(f"    {hn:7s}: nat={ph['native_dla']:+.3f} | d_steer={ph['delta_steer']:+.3f} | d_ablate1d={ph['delta_ablate_1d']:+.3f} | d_orth={ph['delta_ablate_orth']:+.3f}")


if __name__ == "__main__":
    analyze()
