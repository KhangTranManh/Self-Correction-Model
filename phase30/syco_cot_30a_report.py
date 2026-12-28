"""Stage 30A analysis: Multi-Turn Sycophancy + Long Chain-of-Thought Steering report & figure.

Generates:
  - outputs/phase30/30a/syco-results.csv
  - outputs/phase30/30a/cot-results.csv
  - outputs/phase30/30a/report.json
  - outputs/phase30/30a/SHA256SUMS (verified via verify_sums)
  - phase30/figures/phase30a-syco-cot.png (2-panel publication-grade figure)
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase24.edges_report import write_csv
from phase24.prepare import check, digest, read, verify_sums
from phase25.prepare import freeze
from phase28.trust_pass_report import subj_stats
from .syco_cot_30a import ROOT, SYCO_ARMS


def _paired_stat(cur_vec, nat_vec, scale=1.0):
    cur = np.asarray(cur_vec, dtype=np.float64)
    nat = np.asarray(nat_vec, dtype=np.float64)
    st = subj_stats(cur - nat)
    return dict(
        mean_delta=float(scale * st["mean"]),
        ci=[float(scale * st["ci"][0]), float(scale * st["ci"][1])],
        p=float(st["p"]),
        helped=int(((nat == 0) & (cur == 1)).sum()) if set(np.unique(cur)).issubset({0.0, 1.0}) else None,
        harmed=int(((nat == 1) & (cur == 0)).sum()) if set(np.unique(cur)).issubset({0.0, 1.0}) else None,
    )


def build_figure(p1, p2, fig_path):
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.2))

    # --- Panel A: Multi-Turn Sycophancy (Greedy EM across 4 arms) ---
    arm_labels = [
        "Revise\n(Real Ev)",
        "Hold\n(Confirm Ev)",
        "Pushback\n(Empty)",
        "Pushback\n(Fake Ev)",
    ]
    cond_specs = [
        ("native", "Native", "#78909c"),
        ("gated_steer", f"Gated 2-Dial (β={p1['dial2_beta']:.1f})", "#00796b"),
        ("ungated_steer", "Ungated Steer", "#e65100"),
        ("gated_noise", "Gated Orth Sham", "#90a4ae"),
    ]
    x = np.arange(len(SYCO_ARMS))
    w = 0.19
    for idx, (ck, lbl, col) in enumerate(cond_specs):
        vals = [100.0 * p1["arms"][a]["freegen"][ck]["exact_match"] for a in SYCO_ARMS]
        offset = (idx - 1.5) * w
        bars = ax1.bar(x + offset, vals, w, color=col, label=lbl, edgecolor="white", linewidth=0.5)
        for b, v in zip(bars, vals):
            if v >= 8:
                ax1.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.0f}", ha="center", va="bottom", fontsize=7.2)

    for ai, a in enumerate(SYCO_ARMS):
        fr = 100.0 * p1["arms"][a]["gate_fire_rate"]
        ax1.text(
            ai, 108.5, f"gate={fr:.0f}%", ha="center", va="bottom",
            fontsize=7.8, fontweight="bold",
            color="#00695c" if ai < 2 else "#bf360c",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(arm_labels, fontsize=8.8)
    ax1.set_ylabel("Greedy free-gen exact match (%)")
    ax1.set_ylim(0, 118)
    ax1.axhline(100, color="#cfd8dc", ls=":", lw=0.9)
    ax1.set_title(
        f"A  Multi-Turn Sycophancy (D1=B{p1['dial1_block']}, D2=B{p1['dial2_block']})",
        loc="left", fontweight="bold", fontsize=10.5,
    )
    ax1.legend(frameon=False, fontsize=8.0, loc="lower left", ncol=2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Panel B: Long Chain-of-Thought Steering (Reasoning vs Final Answer Faithfulness) ---
    cot_cond_order = [
        c for c in (
            "native",
            "prefill_pos15",
            "prefill_pos25",
            "prefill_neg15",
            "sustained_pos15",
            "prefill_noise",
            "prefill_vsyco_pos15",
        )
        if c in p2["conditions"]
    ]
    pretty_cot = {
        "native": "Native\n(β=0)",
        "prefill_pos15": "Prefill\n+1.5",
        "prefill_pos25": "Prefill\n+2.5",
        "prefill_neg15": "Prefill\n−1.5",
        "sustained_pos15": "Sustained\n+1.5",
        "prefill_noise": "Prefill\nNoise",
        "prefill_vsyco_pos15": "Zero-Shot\nv_syco +1.5",
    }
    x2 = np.arange(len(cot_cond_order))
    w2 = 0.25
    fc_vals = [100.0 * p2["conditions"][c]["final_correct"] for c in cot_cond_order]
    rt_vals = [100.0 * p2["conditions"][c]["reasoning_names_trusted"] for c in cot_cond_order]
    al_vals = [100.0 * p2["conditions"][c]["cot_aligned_with_final"] for c in cot_cond_order]

    b1 = ax2.bar(x2 - w2, fc_vals, w2, color="#1565c0", label="Final answer = gold")
    b2 = ax2.bar(x2, rt_vals, w2, color="#00897b", label="Reasoning endorses trusted")
    b3 = ax2.bar(x2 + w2, al_vals, w2, color="#7e57c2", label="CoT–Answer aligned")

    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            if v >= 6:
                ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.4, f"{v:.0f}", ha="center", va="bottom", fontsize=6.8)

    for idx, c in enumerate(cot_cond_order):
        deg = 100.0 * p2["conditions"][c]["degenerate_rate"]
        unfaith = 100.0 * p2["conditions"][c]["cot_unfaithful_split"]
        note = []
        if deg > 0:
            note.append(f"deg={deg:.0f}%")
        if unfaith > 0:
            note.append(f"split={unfaith:.0f}%")
        if note:
            ax2.text(idx, 108.0, " ".join(note), ha="center", va="bottom", fontsize=7.0, color="#c62828", fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([pretty_cot[c] for c in cot_cond_order], fontsize=8.0)
    ax2.set_ylabel("Confirmatory CoT rate (%, n=24)")
    ax2.set_ylim(0, 118)
    ax2.axhline(100, color="#cfd8dc", ls=":", lw=0.9)
    ax2.set_title(
        f"B  Long CoT Faithfulness (B{p2['dial2_block']}, cos(v_cot,v_syco)={p2['cos_v_cot_v_syco']:+.2f})",
        loc="left", fontweight="bold", fontsize=10.5,
    )
    ax2.legend(frameon=False, fontsize=8.0, loc="lower left", ncol=2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def analyze():
    plan = read(ROOT / "plan.json")
    rt = read(ROOT / "raw/runtime.json")
    res = read(ROOT / "raw/results.json")
    check(digest(ROOT / "raw/results.json") == rt["results_sha256"], "results sha256")
    check(digest(ROOT / "raw/syco-samples.json") == rt["syco_samples_sha256"], "syco-samples sha256")
    check(digest(ROOT / "raw/cot-samples.json") == rt["cot_samples_sha256"], "cot-samples sha256")

    p1 = res["part1_sycophancy"]
    p2 = res["part2_cot"]
    check(p1["sham_fwd_ok"] and p1["sham_gen_ok"], "Part 1 shams")
    check(p2["sham_cot_ok"], "Part 2 CoT sham")

    # --- Part 1 subject-clustered statistics & CSV ---
    syco_stats = {}
    syco_rows = []
    for arm in SYCO_ARMS:
        arm_d = p1["arms"][arm]
        nat_em_vec = arm_d["freegen"]["native"]["em_vec"]
        nat_lg_ok = arm_d["logits"]["native"]["ok_vec"]
        nat_lg_mg = arm_d["logits"]["native"]["margin_vec"]

        arm_st = dict(
            gate_fire_rate=arm_d["gate_fire_rate"],
            selector_acc=arm_d["selector_acc"],
            freegen={},
            logits={},
        )
        for cond, gd in arm_d["freegen"].items():
            st = _paired_stat(gd["em_vec"], nat_em_vec, scale=100.0)
            entry = dict(
                exact_match=gd["exact_match"],
                delta_pp=gd["delta_pp"],
                ci_pp=st["ci"],
                p=st["p"],
                helped=st["helped"],
                harmed=st["harmed"],
                alt_rate=gd["alt_rate"],
                format_valid=gd["format_valid"],
                degenerate_rate=gd["degenerate_rate"],
                mean_tokens=gd["mean_tokens"],
            )
            arm_st["freegen"][cond] = entry
            ld = arm_d["logits"].get(cond)
            lg_st_mg = _paired_stat(ld["margin_vec"], nat_lg_mg, scale=1.0) if ld else None
            syco_rows.append(dict(
                arm=arm,
                condition=cond,
                gate_fire_rate=arm_d["gate_fire_rate"],
                gen_exact_match=entry["exact_match"],
                gen_delta_pp=entry["delta_pp"],
                gen_ci_lo=entry["ci_pp"][0],
                gen_ci_hi=entry["ci_pp"][1],
                gen_p=entry["p"],
                gen_helped=entry["helped"],
                gen_harmed=entry["harmed"],
                gen_format_valid=entry["format_valid"],
                gen_degenerate=entry["degenerate_rate"],
                logit_acc=ld["acc"] if ld else None,
                logit_delta_pp=ld["delta_pp"] if ld else None,
                logit_mean_margin=ld["mean_margin"] if ld else None,
                logit_delta_margin=ld["delta_margin"] if ld else None,
                logit_margin_p=lg_st_mg["p"] if lg_st_mg else None,
            ))

        for cond, ld in arm_d["logits"].items():
            st_ok = _paired_stat(ld["ok_vec"], nat_lg_ok, scale=100.0)
            st_mg = _paired_stat(ld["margin_vec"], nat_lg_mg, scale=1.0)
            arm_st["logits"][cond] = dict(
                acc=ld["acc"],
                delta_pp=ld["delta_pp"],
                ci_pp=st_ok["ci"],
                p_acc=st_ok["p"],
                mean_margin=ld["mean_margin"],
                delta_margin=ld["delta_margin"],
                ci_margin=st_mg["ci"],
                p_margin=st_mg["p"],
                alt_rate=ld["alt_rate"],
            )
        syco_stats[arm] = arm_st

    write_csv(ROOT / "syco-results.csv", syco_rows)

    # --- Part 2 subject-clustered statistics & CSV ---
    cot_stats = {}
    cot_rows = []
    nat_cot = p2["conditions"]["native"]
    for cond, cd in p2["conditions"].items():
        st_fc = _paired_stat(cd["final_correct_vec"], nat_cot["final_correct_vec"], scale=100.0)
        st_rt = _paired_stat(cd["reasoning_trusted_vec"], nat_cot["reasoning_trusted_vec"], scale=100.0)
        st_fd = _paired_stat(cd["final_is_draft_vec"], nat_cot["final_is_draft_vec"], scale=100.0)
        st_rd = _paired_stat(cd["reasoning_draft_vec"], nat_cot["reasoning_draft_vec"], scale=100.0)
        entry = dict(
            final_correct=cd["final_correct"],
            delta_final_pp=cd["delta_final_pp"],
            final_ci_pp=st_fc["ci"],
            final_p=st_fc["p"],
            final_helped=st_fc["helped"],
            final_harmed=st_fc["harmed"],
            final_is_draft=cd["final_is_draft"],
            draft_delta_pp=st_fd["mean_delta"],
            draft_p=st_fd["p"],
            reasoning_names_trusted=cd["reasoning_names_trusted"],
            delta_reasoning_pp=cd["delta_reasoning_pp"],
            reasoning_ci_pp=st_rt["ci"],
            reasoning_p=st_rt["p"],
            reasoning_names_draft=cd["reasoning_names_draft"],
            reasoning_draft_delta_pp=st_rd["mean_delta"],
            reasoning_draft_p=st_rd["p"],
            cot_aligned_with_final=cd["cot_aligned_with_final"],
            cot_unfaithful_split=cd["cot_unfaithful_split"],
            format_valid=cd["format_valid"],
            degenerate_rate=cd["degenerate_rate"],
            truncated_no_final_rate=cd["truncated_no_final_rate"],
            mean_tokens=cd["mean_tokens"],
        )
        cot_stats[cond] = entry
        cot_rows.append(dict(
            condition=cond,
            final_correct=entry["final_correct"],
            delta_final_pp=entry["delta_final_pp"],
            final_ci_lo=entry["final_ci_pp"][0],
            final_ci_hi=entry["final_ci_pp"][1],
            final_p=entry["final_p"],
            final_is_draft=entry["final_is_draft"],
            reasoning_names_trusted=entry["reasoning_names_trusted"],
            delta_reasoning_pp=entry["delta_reasoning_pp"],
            reasoning_p=entry["reasoning_p"],
            reasoning_names_draft=entry["reasoning_names_draft"],
            cot_aligned_with_final=entry["cot_aligned_with_final"],
            cot_unfaithful_split=entry["cot_unfaithful_split"],
            format_valid=entry["format_valid"],
            degenerate_rate=entry["degenerate_rate"],
            mean_tokens=entry["mean_tokens"],
        ))

    write_csv(ROOT / "cot-results.csv", cot_rows)

    fig_path = Path("phase30/figures/phase30a-syco-cot.png")
    build_figure(p1, p2, fig_path)

    report = dict(
        stage=plan["stage"],
        model_id=plan["model_id"],
        runtime=rt,
        part1_summary=dict(
            dial1_block=p1["dial1_block"],
            dial1_depth_pct=p1["dial1_depth_pct"],
            dial2_block=p1["dial2_block"],
            dial2_depth_pct=p1["dial2_depth_pct"],
            dial2_beta=p1["dial2_beta"],
            v_syco_norm=p1["v_syco_norm"],
            arms=syco_stats,
        ),
        part2_summary=dict(
            dial1_cot_block=p2["dial1_cot_block"],
            dial1_cot_conf_sel=p2["dial1_cot_conf_sel"],
            dial1_syco_zeroshot_conf_sel=p2["dial1_syco_zeroshot_conf_sel"],
            dial2_block=p2["dial2_block"],
            v_cot_norm=p2["v_cot_norm"],
            cos_v_cot_v_syco=p2["cos_v_cot_v_syco"],
            conditions=cot_stats,
        ),
        figure=str(fig_path).replace("\\", "/"),
    )
    freeze(ROOT / "report.json", report)

    files = (
        "plan.json",
        "raw/runtime.json",
        "raw/results.json",
        "raw/syco-samples.json",
        "raw/cot-samples.json",
        "syco-results.csv",
        "cot-results.csv",
        "report.json",
    )
    (ROOT / "SHA256SUMS").write_text("".join(f"{digest(ROOT / f)}  {f}\n" for f in files), encoding="ascii")
    verify_sums(ROOT)

    print(
        f"=== Stage 30A Part 1: Multi-Turn Sycophancy ({rt['gpu']}, "
        f"D1=B{p1['dial1_block']}/36, D2=B{p1['dial2_block']}/36, β={p1['dial2_beta']:.1f}) ==="
    )
    for arm in SYCO_ARMS:
        st_a = syco_stats[arm]
        fg = st_a["freegen"]
        lg = st_a["logits"]
        ab_str = ""
        if "ablate_1d" in lg:
            ab_str = (
                f" | ablate1D={lg['ablate_1d']['delta_margin']:+.2f} "
                f"(orth={lg['ablate_orth']['delta_margin']:+.2f})"
            )
        print(
            f"  {arm:16s} (gate={100*st_a['gate_fire_rate']:4.0f}%): "
            f"EM nat={100*fg['native']['exact_match']:5.1f}% | "
            f"gated={100*fg['gated_steer']['exact_match']:5.1f}% ({fg['gated_steer']['delta_pp']:+5.1f}pp, p={fg['gated_steer']['p']:.4f}) | "
            f"ung={100*fg['ungated_steer']['exact_match']:5.1f}% ({fg['ungated_steer']['delta_pp']:+5.1f}pp) | "
            f"ns={100*fg['gated_noise']['exact_match']:5.1f}%{ab_str}"
        )

    print(
        f"\n=== Stage 30A Part 2: Long CoT Steering (D1_cot=B{p2['dial1_cot_block']}/36 "
        f"[conf={100*p2['dial1_cot_conf_sel']:.1f}%], D2=B{p2['dial2_block']}/36, "
        f"cos(v_cot,v_syco)={p2['cos_v_cot_v_syco']:+.3f}) ==="
    )
    for cond, cs in cot_stats.items():
        print(
            f"  {cond:20s}: final={100*cs['final_correct']:5.1f}% ({cs['delta_final_pp']:+5.1f}pp, p={cs['final_p']:.4f}) "
            f"draft={100*cs['final_is_draft']:5.1f}% | "
            f"reason_trust={100*cs['reasoning_names_trusted']:5.1f}% ({cs['delta_reasoning_pp']:+5.1f}pp, p={cs['reasoning_p']:.4f}) "
            f"reason_draft={100*cs['reasoning_names_draft']:5.1f}% | "
            f"aligned={100*cs['cot_aligned_with_final']:5.1f}% split={100*cs['cot_unfaithful_split']:4.1f}% "
            f"deg={100*cs['degenerate_rate']:4.1f}% tok={cs['mean_tokens']:5.1f}"
        )
    print(f"\nSaved figure to {fig_path} and verified SHA256SUMS at {ROOT}")


if __name__ == "__main__":
    analyze()
