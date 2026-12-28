"""Stage 29H analysis & reporting: naturalistic multi-document RAG conflict &
multi-token free-generation stability (`prefill_only` vs `sustained_all_tokens`)."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase24.edges_report import write_csv
from phase24.prepare import check, digest, read, verify_sums
from phase25.prepare import freeze
from .rag_freegen_29h import ARMS, ROOT
from .rag_freegen_29h_gpu import CONDITIONS


def analyze():
    plan = read(ROOT / "plan.json")
    rt = read(ROOT / "raw/runtime.json")
    results = read(ROOT / "raw/results.json")
    samples = read(ROOT / "raw/samples.json")

    check(digest(ROOT / "raw/results.json") == rt["results_sha256"], "results sha256")
    check(digest(ROOT / "raw/samples.json") == rt["samples_sha256"], "samples sha256")

    csv_rows = []
    summary = {}
    for spec in plan["model_specs"]:
        lbl = spec["label"]
        r = results[lbl]
        check(r["sham_fwd_ok"], f"forward sham failed on {lbl}")
        check(r["sham_gen_ok"], f"generate sham failed on {lbl}")
        check(r["online_equiv_checked"]["open"], f"online open equiv not checked on {lbl}")
        check(r["online_equiv_checked"]["closed"], f"online closed equiv not checked on {lbl}")

        fg = r["freegen"]
        for arm in ARMS:
            ad = fg[arm]
            for cond in CONDITIONS:
                cd = ad["conditions"][cond]
                csv_rows.append(dict(
                    model=lbl,
                    arm=arm,
                    condition=cond,
                    gate_fire_rate=ad["gate_fire_rate"],
                    logit_native_acc=ad["logit_native_acc"],
                    **cd,
                ))

        im = fg["inf_mis"]["conditions"]
        other_arms = ("inf_val", "noa_mis", "unm_invocab")
        summary[lbl] = dict(
            model_id=r["model_id"],
            n_layers=r["n_layers"],
            hidden_size=r["hidden_size"],
            dial1_block=r["best_dial1_block"],
            dial1_depth_pct=round(100.0 * r["best_dial1_depth"], 1),
            dial1_disc_cv_sel=r["best_dial1_stats"]["disc_cv_sel_inf_mis"],
            dial1_disc_cv_gate_bal=r["best_dial1_stats"]["disc_cv_gate_inv_bal"],
            dial1_conf_sel=r["best_dial1_stats"]["conf_sel_inf_mis"],
            dial1_conf_gate_bal=r["best_dial1_stats"]["conf_gate_inv_bal"],
            dial2_block=r["best_dial2_block"],
            dial2_depth_pct=round(100.0 * r["best_dial2_depth"], 1),
            beta=r["beta"],
            inf_mis_native_em=im["native"]["exact_match"],
            inf_mis_gated_prefill_em=im["gated_prefill"]["exact_match"],
            inf_mis_gated_prefill_delta_pp=im["gated_prefill"]["delta_pp"],
            inf_mis_gated_sustained_em=im["gated_sustained"]["exact_match"],
            inf_mis_gated_sustained_delta_pp=im["gated_sustained"]["delta_pp"],
            inf_mis_ungated_em=im["ungated_prefill"]["exact_match"],
            inf_mis_noise_em=im["gated_noise_prefill"]["exact_match"],
            inf_mis_noise_delta_pp=im["gated_noise_prefill"]["delta_pp"],
            inf_mis_valid_native=im["native"]["format_valid"],
            inf_mis_valid_prefill=im["gated_prefill"]["format_valid"],
            inf_mis_valid_sustained=im["gated_sustained"]["format_valid"],
            inf_mis_degen_native=im["native"]["degenerate"],
            inf_mis_degen_prefill=im["gated_prefill"]["degenerate"],
            inf_mis_degen_sustained=im["gated_sustained"]["degenerate"],
            worst_other_gated_prefill_pp=min(fg[a]["conditions"]["gated_prefill"]["delta_pp"] for a in other_arms),
            worst_other_gated_sustained_pp=min(fg[a]["conditions"]["gated_sustained"]["delta_pp"] for a in other_arms),
            worst_other_ungated_pp=min(fg[a]["conditions"]["ungated_prefill"]["delta_pp"] for a in other_arms),
            gate_fire_inf_mis=fg["inf_mis"]["gate_fire_rate"],
            gate_fire_inf_val=fg["inf_val"]["gate_fire_rate"],
            gate_fire_noa_mis=fg["noa_mis"]["gate_fire_rate"],
            gate_fire_unm_iv=fg["unm_invocab"]["gate_fire_rate"],
            n_samples_saved=len(samples.get(lbl, [])),
        )

    write_csv(ROOT / "rag-freegen-results.csv", csv_rows)

    # 2x2 publication figure: Top row = Free-gen exact-match across 4 arms for each model;
    # Bottom row = Prefill-only vs Sustained stability (exact match, format validity, degeneration) on inf_mis
    fig_dir = Path("phase29/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6))

    arm_labels = ["inf_mis\n(override)", "inf_val\n(agree)", "noa_mis\n(fallback)", "unm_invocab\n(unmatched)"]
    cond_meta = [
        ("native", "Native", "#546e7a"),
        ("gated_prefill", "2-Dial Prefill", "#00796b"),
        ("gated_sustained", "2-Dial Sustained", "#ef6c00"),
        ("ungated_prefill", "Ungated Prefill", "#c62828"),
        ("gated_noise_prefill", "Orth Noise Sham", "#9e9e9e"),
    ]
    model_labels = [s["label"] for s in plan["model_specs"]]

    for col, lbl in enumerate(model_labels):
        ax = axes[0, col]
        fg = results[lbl]["freegen"]
        x = np.arange(len(ARMS))
        w = 0.16
        offsets = np.linspace(-2 * w, 2 * w, len(cond_meta))
        for off, (ck, cname, color) in zip(offsets, cond_meta):
            vals = [100.0 * fg[a]["conditions"][ck]["exact_match"] for a in ARMS]
            ax.bar(x + off, vals, w, color=color, label=cname)
        s = summary[lbl]
        ax.set_xticks(x)
        ax.set_xticklabels(arm_labels, fontsize=8.8)
        ax.set_ylim(0, 112)
        ax.set_ylabel("Free-gen exact-match (%)")
        ax.set_title(
            f"{'AB'[col]}  {lbl} (D1=B{s['dial1_block']}, D2=B{s['dial2_block']})",
            loc="left", fontweight="bold", fontsize=10.5,
        )
        if col == 0:
            ax.legend(frameon=False, fontsize=7.8, ncol=2, loc="upper right")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Bottom panel: Stability & degeneration breakdown on inf_mis (native vs prefill vs sustained vs noise)
        axb = axes[1, col]
        stab_conds = [
            ("native", "Native"),
            ("gated_prefill", "Prefill-only"),
            ("gated_sustained", "Sustained\n(all tokens)"),
            ("gated_noise_prefill", "Orth Noise"),
        ]
        im = fg["inf_mis"]["conditions"]
        xb = np.arange(len(stab_conds))
        wb = 0.24
        em_v = [100.0 * im[ck]["exact_match"] for ck, _ in stab_conds]
        val_v = [100.0 * im[ck]["format_valid"] for ck, _ in stab_conds]
        deg_v = [100.0 * im[ck]["degenerate"] for ck, _ in stab_conds]
        axb.bar(xb - wb, em_v, wb, color="#00796b", label="Exact-match acc (%)")
        axb.bar(xb, val_v, wb, color="#1565c0", label="Format valid (%)")
        axb.bar(xb + wb, deg_v, wb, color="#c62828", label="Degeneration (%)")
        axb.set_xticks(xb)
        axb.set_xticklabels([n for _, n in stab_conds], fontsize=8.8)
        axb.set_ylim(0, 115)
        axb.set_ylabel("Rate on inf_mis (%)")
        axb.set_title(
            f"{'CD'[col]}  {lbl}: Prefill-only vs Sustained stability (max_new_tokens={plan['max_new_tokens']})",
            loc="left", fontweight="bold", fontsize=10.2,
        )
        if col == 0:
            axb.legend(frameon=False, fontsize=8.0, loc="upper right")
        axb.spines["top"].set_visible(False)
        axb.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(fig_dir / "phase29h-rag-freegen.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    report = dict(stage=plan["stage"], runtime=rt, summary=summary, models=results)
    freeze(ROOT / "report.json", report)

    files = (
        "plan.json",
        "raw/runtime.json",
        "raw/results.json",
        "raw/samples.json",
        "rag-freegen-results.csv",
        "report.json",
    )
    (ROOT / "SHA256SUMS").write_text(
        "".join(f"{digest(ROOT / f)}  {f}\n" for f in files), encoding="ascii"
    )
    sums_sha = verify_sums(ROOT)

    print(f"=== 29H Naturalistic RAG Conflict & Multi-Token Free-Gen ({rt['gpu']}) ===")
    print(f"SHA256SUMS verified (digest={sums_sha})")
    for lbl in model_labels:
        s = summary[lbl]
        fg = results[lbl]["freegen"]
        print(
            f"\n  {lbl} ({s['n_layers']}L, H={s['hidden_size']}): "
            f"Dial1=B{s['dial1_block']} ({s['dial1_depth_pct']:.1f}%, conf sel={100*s['dial1_conf_sel']:.1f}%, "
            f"gate_bal={100*s['dial1_conf_gate_bal']:.1f}%) | "
            f"Dial2=B{s['dial2_block']} ({s['dial2_depth_pct']:.1f}%, beta={s['beta']})"
        )
        for arm in ARMS:
            c = fg[arm]["conditions"]
            print(
                f"    {arm:11s} (gate={100*fg[arm]['gate_fire_rate']:4.0f}%): "
                f"nat={100*c['native']['exact_match']:5.1f}% | "
                f"gp={100*c['gated_prefill']['exact_match']:5.1f}% ({c['gated_prefill']['delta_pp']:+5.1f}pp, val={100*c['gated_prefill']['format_valid']:4.0f}%, deg={100*c['gated_prefill']['degenerate']:4.1f}%) | "
                f"gs={100*c['gated_sustained']['exact_match']:5.1f}% ({c['gated_sustained']['delta_pp']:+5.1f}pp, val={100*c['gated_sustained']['format_valid']:4.0f}%, deg={100*c['gated_sustained']['degenerate']:4.1f}%) | "
                f"ung={100*c['ungated_prefill']['exact_match']:5.1f}% ({c['ungated_prefill']['delta_pp']:+5.1f}pp) | "
                f"ns={100*c['gated_noise_prefill']['exact_match']:5.1f}% ({c['gated_noise_prefill']['delta_pp']:+5.1f}pp)"
            )


if __name__ == "__main__":
    analyze()
